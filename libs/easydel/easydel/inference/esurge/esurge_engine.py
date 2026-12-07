# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""eSurge Engine - High-Performance Inference Engine for EasyDeL.

This module provides the eSurge engine, a high-performance text generation system
built on JAX that offers efficient batched inference with advanced features like
continuous batching and comprehensive monitoring.

Key Components:
    - eSurge: Main engine class for text generation
    - RequestOutput: Container for generation results and metrics
    - CompletionOutput: Individual completion within a batch

Features:
    - **Continuous Batching**: Background scheduler thread processes requests
      continuously for optimal throughput.
    - **Context Management**: Automatic prompt truncation and token reservation
      with configurable strategies.
    - **Streaming Support**: Real-time token streaming with delta updates.
    - **Monitoring**: Built-in Prometheus metrics and console monitor (Grafana-ready).

Usage Example:
    >>> from easydel.inference.esurge import eSurge, eSurgeContextConfig, eSurgeRuntimeConfig
    >>> from easydel.inference.sampling_params import SamplingParams
    >>>
    >>> # Initialize engine
    >>> engine = eSurge(
    ...     model="model-name",
    ...     runtime=eSurgeRuntimeConfig.from_dict(max_model_len=8192),
    ...     context=eSurgeContextConfig.from_dict(reserve_tokens=800),
    ... )
    >>>
    >>> # Stream generation
    >>> for output in engine.stream("Tell me about AI"):
    ...     print(output.delta_text, end="", flush=True)
    >>>
    >>> # Batch generation
    >>> outputs = engine.generate(
    ...     ["Question 1?", "Question 2?"],
    ...     SamplingParams(max_tokens=100, temperature=0.7)
    ... )

Technical Details:
    The engine uses a multi-threaded architecture with:
    - Main thread: Handles API calls and request submission
    - Scheduler thread (:class:`~.engine.loop.EngineLoop`): Continuously
      processes queued requests
    - Output worker (:class:`~.engine.output_pipeline.OutputPipeline`):
      Detokenizes and parses outputs off the hot path
    - JAX computation: Executes model forward passes

    The engine class itself is a composition root over explicit components in
    :mod:`easydel.inference.esurge.engine` — request admission, the scheduler
    loop, the output pipeline, the idle watchdog, and the monitoring stack.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import os
import queue
import re
import signal
import threading
import time
import traceback
import typing
import weakref
from collections.abc import AsyncIterator, Iterator, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from types import SimpleNamespace
from typing import Any, Literal, overload

import jax
import spectrax as spx
from jax import numpy as jnp
from spectrax.common_types import NOT_GIVEN

from easydel.axis import register_attention_data_parallel_axis
from easydel.inference.sampling_params import SamplingParams
from easydel.inference.speculative import DrafterProtocol
from easydel.utils import Registry, flags

if typing.TYPE_CHECKING:
    from easydel.modules.auto.auto_modeling import PreTrainedLoading
from easydel.workers.esurge.pipeline import WorkerManager

from ..stream_protocol import (
    RequestOutputLike,
    StreamEventFrame,
    compute_stream_delta_text,
    iter_chat_completion_stream_responses,
    iter_responses_stream_frames,
)
from ..typed_models import ResponsesFinalizationOptions
from .config import (
    eSurgeCacheRuntimeConfig,
    eSurgeConfig,
    eSurgeContextConfig,
    eSurgeDistributedConfig,
    eSurgeDrafterConfig,
    eSurgeParsingConfig,
    eSurgeRuntimeConfig,
    eSurgeVisionConfig,
    eSurgeWorkerConfig,
)
from .distributed import make_config_fingerprint
from .distributed.coordinator import create_step_coordinator
from .distributed.request_plane import create_request_plane
from .distributed.wire import EngineSpec
from .engine import build_engine_assets
from .engine.admission import RequestAdmission, clone_sampling_params
from .engine.bootstrap import normalize_decoding_engine, select_decoding_engine
from .engine.chat_templating import format_chat_prompt, normalize_stop_sequences
from .engine.core_driver import FINISH_ABORT, FINISH_STOP, EngineCoreDriver
from .engine.idle import IdleMonitor
from .engine.loop import EngineLoop
from .engine.monitoring_stack import MonitoringStack
from .engine.output_pipeline import OutputPipeline
from .engine.registry import RequestRegistry
from .logger import logger
from .metrics import get_metrics_collector, log_metrics_summary
from .multimodal import MultiModalManager
from .runners import eSurgeRunner

if typing.TYPE_CHECKING:
    from easydel.infra import EasyDeLBaseModule

    from ..openai_api_modules import ChatCompletionStreamResponse
    from .request import AdmissionRecord

# Configuration constants


DEFAULT_DECODE_INTERVAL_TOKENS = 4  # Decode every N tokens
DEFAULT_DECODE_INTERVAL_SECS = 0.02  # Or decode every N seconds (20ms)
WORKER_DRAIN_MAX_RETRIES = 3  # Maximum retry attempts for worker drain
WORKER_DRAIN_INITIAL_DELAY = 0.1  # Initial retry delay in seconds
_SCHEDULER_HEARTBEAT_WARN_S = flags.get_float(flags.EASYDEL_HEARTBEAT_WARN_S)
_SCHEDULER_HEARTBEAT_WARN_INTERVAL_S = flags.get_float(flags.EASYDEL_HEARTBEAT_WARN_INTERVAL_S)
SamplingCallable = typing.Callable[[SamplingParams, dict[str, typing.Any]], SamplingParams | None] | None


#: The only mesh axis in EasyDeL's ``("pp","dp","fsdp","ep","tp","sp")`` order
#: that carries no model, sequence, expert, or stage sharding, and therefore the
#: only safe home for request/KV-page data parallelism.
PURE_DATA_MESH_AXIS = "dp"

#: Mesh axes that shard the model itself. Using one of these as the eSurge DP
#: axis is legal but forces per-layer activation resharding; see
#: :meth:`eSurge._warn_if_data_parallel_axis_shards_the_model`.
MODEL_SHARDING_MESH_AXES = ("pp", "fsdp", "ep", "tp", "sp")

# Engines holding the process-wide ``gc.freeze`` (``freeze_startup_heap``); the last release unfreezes.
_HEAP_FREEZE = {"holders": 0}
_HEAP_FREEZE_LOCK = threading.Lock()


def _freeze_heap() -> tuple[int, float]:
    """Collect garbage once, then move every surviving object out of the collector's reach (``gc.freeze``).

    Counts one more holder; :func:`_release_heap_freeze` drops it.

    Returns:
        ``(objects frozen, seconds the collection took)``.
    """
    with _HEAP_FREEZE_LOCK:
        start = time.perf_counter()
        gc.collect()
        took = time.perf_counter() - start
        gc.freeze()
        _HEAP_FREEZE["holders"] += 1
        return gc.get_freeze_count(), took


def _release_heap_freeze() -> None:
    """Drop one hold of :func:`_freeze_heap`; the last one returns the frozen objects to the collector."""
    with _HEAP_FREEZE_LOCK:
        if _HEAP_FREEZE["holders"] <= 0:
            return
        _HEAP_FREEZE["holders"] -= 1
        if _HEAP_FREEZE["holders"] == 0:
            gc.unfreeze()


def data_parallel_axis_shards_model(axis: str, axis_sizes: typing.Mapping[str, int]) -> bool:
    """Return whether a DP axis choice also carries model sharding.

    Request/KV-page data parallelism belongs on a pure data axis. When it lands
    on a model-sharding axis of size > 1 instead, attention splits requests over
    the same axis the weights are split on and activations reshard between
    attention and the model body on every layer.

    Args:
        axis: Configured ``data_parallelism_axis``.
        axis_sizes: Mesh axis name to size, e.g. ``dict(mesh.shape)``.

    Returns:
        True when ``axis`` is a model-sharding axis whose mesh size exceeds 1.
        A size-1 axis is harmless because it induces no request splitting.
    """
    if axis == PURE_DATA_MESH_AXIS or axis not in MODEL_SHARDING_MESH_AXES:
        return False
    return int(axis_sizes.get(axis, 1) or 1) > 1


def _normalize_data_parallelism_axis(axis: str) -> str:
    """Normalize and validate a data-parallel axis name.

    Strips whitespace and ensures the result is non-empty.

    Args:
        axis: Raw axis name string to normalize.

    Returns:
        The stripped, validated axis name.

    Raises:
        ValueError: If the axis name is empty after stripping.
    """
    axis_name = str(axis).strip()
    if not axis_name:
        raise ValueError("`data_parallelism_axis` must be a non-empty string.")
    return axis_name


def _resolve_cache_attention_axis(cache_config) -> str:
    """Resolve KV-page sharding independently from request data parallelism."""
    axis = cache_config.attention_data_parallel_axis
    if axis is None:
        axis = cache_config.data_parallelism_axis
    return _normalize_data_parallelism_axis(axis)


@dataclass
class CompletionOutput:
    """Output of a single completion.

    Represents the generated output for a single completion within a batch request.
    Contains the generated text, token IDs, and optional probability information.

    Attributes:
        index: Position of this completion in the batch (0-indexed).
        text: The generated text string.
        token_ids: List of token IDs that were generated.
        cumulative_logprob: Cumulative log probability of the generated sequence.
        logprobs: Per-token log probabilities as dict mapping token_id to logprob.
        finish_reason: Reason for completion termination ('stop', 'length', 'eos_token', etc.).
        weight_version_segments: Policy-version provenance of ``token_ids`` as ``(start_token_index, version)``
            pairs in token order: token ``i`` was sampled from logits computed with the engine weight version of the
            last segment whose start is ``<= i``. ``None`` when the producer did not record versions.
        oldest_kv_weight_version: Oldest engine weight version that computed any KV entry this completion attended to
            (prompt prefill, earlier decode steps): set to the sampling version at the first token, and lowered to
            the outgoing version when an ``update_model_weights(keep_requests=True)`` swap happens while the request
            holds KV. KV freed by preemption and recomputed counts as new. ``None`` before any KV or token was
            recorded, or when the producer did not record versions.
    """

    index: int
    text: str
    token_ids: list[int]
    cumulative_logprob: float | None = None
    logprobs: list[dict[int, float]] | None = None
    finish_reason: str | None = None
    tool_calls: list | None = None
    reasoning_content: str | None = None
    raw_text: str | None = None
    weight_version_segments: list[tuple[int, int]] | None = None
    oldest_kv_weight_version: int | None = None

    @property
    def oldest_weight_version(self) -> int | None:
        """Oldest engine weight version that produced any token of this completion, or ``None``."""
        segments = self.weight_version_segments
        return min(version for _, version in segments) if segments else None

    @property
    def newest_weight_version(self) -> int | None:
        """Newest engine weight version that produced any token of this completion, or ``None``."""
        segments = self.weight_version_segments
        return max(version for _, version in segments) if segments else None


@dataclass
class RequestOutput:
    """Output of a generation request with comprehensive metrics.

    Contains the complete output for a generation request including generated text,
    performance metrics, and streaming support fields. Used for both batch and
    streaming generation modes.

    Attributes:
        request_id: Unique identifier for this request.
        prompt: Original prompt text.
        prompt_token_ids: Tokenized prompt as list of token IDs.
        outputs: List of CompletionOutput objects (one per n in sampling params).
        finished: Whether generation has completed.
        metrics: Dictionary of performance metrics (tokens, timing, etc.).
        accumulated_text: Full generated text accumulated so far.
        delta_text: Only the latest decoded text chunk (for streaming).
        tokens_per_second: Current generation throughput.
        num_generated_tokens: Total number of tokens generated.
        time_spent_generating: Total time spent in generation.
        first_token_time: Time to first token (TTFT) in seconds.
        processing_time: Total processing time including queuing.
        update_seq: Sequence number incremented on any update.
        delta_seq: Sequence number incremented only when delta_text changes.
    """

    request_id: str
    prompt: str | list[str]
    prompt_token_ids: list[list[int]] | list[int]
    outputs: list[CompletionOutput]
    finished: bool = False
    metrics: dict[str, Any] | None = None

    accumulated_text: str = ""  # full text so far
    delta_text: str = ""  # only the latest decoded chunk
    raw_accumulated_text: str = ""  # decoded text before reasoning/tool separation
    raw_delta_text: str = ""  # latest raw decoded chunk before separation
    tokens_per_second: float = 0.0
    num_generated_tokens: int = 0
    time_spent_generating: float = 0.0
    first_token_time: float | None = None
    processing_time: float = 0.0

    update_seq: int = 0
    delta_seq: int = 0

    tool_calls: list | None = None
    delta_tool_calls: list | None = None
    reasoning_content: str | None = None
    delta_reasoning_content: str | None = None
    tool_call_delta_history: list | None = field(default_factory=list, repr=False, compare=False)

    @property
    def oldest_weight_version(self) -> int | None:
        """Oldest engine weight version behind any generated token of any sample, or ``None`` before the first."""
        versions = [comp.oldest_weight_version for comp in self.outputs]
        versions = [version for version in versions if version is not None]
        return min(versions) if versions else None

    @property
    def newest_weight_version(self) -> int | None:
        """Newest engine weight version behind any generated token of any sample, or ``None`` before the first."""
        versions = [comp.newest_weight_version for comp in self.outputs]
        versions = [version for version in versions if version is not None]
        return max(versions) if versions else None

    @property
    def oldest_kv_weight_version(self) -> int | None:
        """Oldest engine weight version behind any KV entry of any sample, or ``None`` when none was recorded."""
        versions = [comp.oldest_kv_weight_version for comp in self.outputs]
        versions = [version for version in versions if version is not None]
        return min(versions) if versions else None

    def get_text(self) -> str:
        """Get the generated text from the first completion output.

        Returns:
            Generated text string, or empty string if no outputs.
        """
        if self.accumulated_text:
            return self.accumulated_text
        return self.outputs[0].text if self.outputs else ""

    def get_summary(self) -> dict[str, Any]:
        """Get a summary of the request output.

        Returns:
            Dictionary containing key metrics: request_id, text, throughput,
            token count, timing, completion status and finish reason.
        """
        return {
            "request_id": self.request_id,
            "text": self.get_text(),
            "tokens_per_second": self.tokens_per_second,
            "num_generated_tokens": self.num_generated_tokens,
            "time_spent_generating": self.time_spent_generating,
            "finished": self.finished,
            "finish_reason": self.outputs[0].finish_reason if self.outputs else None,
        }


@Registry.register("serve", "esurge")
class eSurge:
    """High-level engine interface for text generation with eSurge.

    eSurge is a high-performance inference engine built on JAX that provides:
    - Efficient batched inference with paged attention
    - Continuous batching with background scheduling
    - Streaming generation with delta text tracking
    - Comprehensive monitoring and metrics
    - Thread-safe request handling
    - Dynamic context management with automatic prompt truncation

    The engine runs a background scheduler thread that continuously processes
    requests from the queue, enabling high throughput and low latency.

    Key Features:
        - **Context Management**: Automatically manages context length with configurable
          truncation strategies and token reservation.
        - **Streaming Support**: Efficient incremental decoding with configurable
          intervals for optimal performance.
        - **Monitoring**: Built-in Prometheus metrics and console monitoring (visualize with Grafana).

    The class is a composition root: request admission lives in
    :class:`~.engine.admission.RequestAdmission`, the scheduler thread in
    :class:`~.engine.loop.EngineLoop`, output parsing in
    :class:`~.engine.output_pipeline.OutputPipeline`, the idle watchdog in
    :class:`~.engine.idle.IdleMonitor`, and Prometheus/Grafana process
    management in :class:`~.engine.monitoring_stack.MonitoringStack`.

    Example:
        >>> # Initialize engine
        >>> engine = eSurge(
        ...     model="model-name",
        ...     runtime=eSurgeRuntimeConfig.from_dict(max_model_len=8192),
        ...     context=eSurgeContextConfig.from_dict(reserve_tokens=800),
        ... )
        >>> engine.initiate()
        >>>
        >>> # Generate with streaming
        >>> for output in engine.stream("Tell me a story"):
        ...     print(output.delta_text, end="", flush=True)
    """

    def __init__(
        self,
        *,
        model: str | EasyDeLBaseModule,
        processor: Any | None = None,
        loading_kwargs: PreTrainedLoading | typing.Mapping[str, Any] | None = None,
        config: eSurgeConfig | typing.Mapping[str, Any] | None = None,
        runtime: eSurgeRuntimeConfig | typing.Mapping[str, Any] | None = None,
        cache: eSurgeCacheRuntimeConfig | typing.Mapping[str, Any] | None = None,
        context: eSurgeContextConfig | typing.Mapping[str, Any] | None = None,
        workers: eSurgeWorkerConfig | typing.Mapping[str, Any] | None = None,
        parsing: eSurgeParsingConfig | typing.Mapping[str, Any] | None = None,
        vision: eSurgeVisionConfig | typing.Mapping[str, Any] | None = None,
        distributed: eSurgeDistributedConfig | typing.Mapping[str, Any] | None = None,
        drafter: DrafterProtocol | bool | typing.Mapping[str, Any] | None = None,
        drafter_config: eSurgeDrafterConfig | typing.Mapping[str, Any] | None = None,
        spec_debug_max_traces: int | None = None,
        spec_adaptive_conf_threshold: float | None = None,
        decoding_engine: str | None = None,
    ):
        """Initialize the eSurge engine.

        The engine accepts sectioned configs (each a ``TypedDict``-backed
        ``ConfigDict`` from :mod:`easydel.inference.esurge.config`). Each config
        argument may be passed as the typed object, a plain mapping with the
        same field names, or ``None`` (in which case all defaults are used).

        Args:
            model (str | EasyDeLBaseModule): Model id/path to load, or an
                already-loaded EasyDeL module.
            processor (Any | None): Unified text/multimodal processor. May be a
                tokenizer or an HF processor. When omitted for a string ``model``,
                it is auto-loaded from the same id/path.
            loading_kwargs (PreTrainedLoading | Mapping[str, Any] | None):
                Optional pretrained-loader kwargs forwarded to
                ``AutoEasyDeLModelForCausalLM.from_pretrained`` when ``model`` is
                a string id/path.
            config (eSurgeConfig | Mapping[str, Any] | None): Aggregate of all
                sections in one object (e.g. from an eLarge YAML ``esurge:``
                block). Mutually exclusive with the per-section arguments
                below; sections absent from the aggregate use their defaults.
            runtime (eSurgeRuntimeConfig | Mapping[str, Any] | None): Runtime
                and execution config. Fields (see :class:`eSurgeRuntimeConfig`):

                - ``esurge_name`` (str | None): Optional human-readable engine name.
                - ``kernel_tile_policy`` (KernelTilePolicy): GDN/Pallas kernel
                  tile policy.
                - ``max_model_len`` (int): Maximum sequence length (prompt + new).
                - ``min_input_pad`` (int): Minimum padded input length per step.
                - ``min_token_pad`` (int | None): Minimum padded total token count;
                  normal decode buckets are floored at 16 tokens.
                - ``max_num_seqs`` (int): Maximum number of concurrent sequences.
                - ``max_num_seq_buckets`` (list[int] | tuple[int, ...] | None):
                  Optional bucket sizes for batch padding.
                - ``async_scheduling`` (bool): Enable async scheduler thread.
                - ``max_num_batched_tokens`` (int | None | _Empty): Per-step
                  token budget. ``NOT_GIVEN`` triggers backend-specific defaults.
                - ``use_aot_forward`` (bool): Compile the forward pass ahead-of-time.
                - ``compile_runner`` (bool): Pre-compile runner buckets at startup.
                - ``runner_verbose`` (bool): Verbose runner logging.
                - ``overlap_execution`` (bool): Overlap host/device work across
                  steps.
                - ``sampler_metrics`` (bool): Emit per-step sampler metrics.
                - ``long_prefill_token_threshold`` (int | None): Threshold for
                  splitting long prefills.
                - ``enable_window_aware_runtime_cap`` (bool): Cap total tokens by
                  attention sliding window.
                - ``mpmd_scheduler`` (MpMdSchedulers | None): Optional MPMD scheduler.

                Consumed via ``Unpack[eSurgeRuntimeConfig]`` in
                :meth:`eSurgeRuntimeConfig.from_dict`.
            cache (eSurgeCacheRuntimeConfig | Mapping[str, Any] | None):
                KV-cache config. Fields (see :class:`eSurgeCacheRuntimeConfig`):

                - ``hbm_utilization`` (float): Fraction of HBM allocated to the
                  KV cache, in ``(0, 1]``.
                - ``page_size`` (int): KV-cache page size in tokens.
                - ``enable_prefix_caching`` (bool): Enable prefix-caching reuse.
                - ``max_cache_tokens`` (int | None): Optional hard cap on total
                  cached tokens.
                - ``cache_capacity_margin`` (float): Safety margin in ``(0, 1]``.
                - ``data_parallelism_axis`` (str): Mesh axis used for KV-page DP.
                - ``destroy_pages_on_pause`` (bool): Free pages on engine pause.
                - ``recurrent_prefix_snapshots`` (int): Recurrent-state snapshot
                  slots that let linear-attention/SSM models use prefix caching.

                Consumed via ``Unpack[eSurgeCacheRuntimeConfig]``.
            context (eSurgeContextConfig | Mapping[str, Any] | None):
                Context-window handling config. Fields
                (see :class:`eSurgeContextConfig`):

                - ``reserve_tokens`` (int | None): Tokens reserved for generation;
                  defaults to ``max_num_seqs`` when ``None``.
                - ``auto_truncate_prompt`` (bool): Truncate prompts that exceed
                  the limit.
                - ``auto_cap_new_tokens`` (bool): Cap ``max_new_tokens`` to fit
                  the remaining context window.
                - ``strict_context`` (bool): Raise instead of truncating when
                  context overflows.
                - ``truncate_mode`` (Literal["left", "right", "middle"]): Strategy
                  for prompt truncation.
                - ``prefer_preserve_prompt`` (bool): Prefer cutting generation
                  budget over the prompt.
                - ``decode_truncated_prompt`` (bool): Re-decode truncated prompt
                  text for accurate echoing.

                Consumed via ``Unpack[eSurgeContextConfig]``.
            workers (eSurgeWorkerConfig | Mapping[str, Any] | None):
                Tokenizer/detokenizer worker config. Fields
                (see :class:`eSurgeWorkerConfig`):

                - ``detokenizer_max_states`` (int): Max concurrent detokenizer
                  streaming states.
                - ``tokenizer_endpoint`` (str | None): Out-of-process tokenizer
                  endpoint URL.
                - ``worker_startup_timeout`` (float | None): Startup timeout, secs.
                - ``max_request_outputs`` (int | None): Cap of retained finished
                  outputs.
                - ``idle_reset_seconds`` (float | None): Auto-reset cache after
                  N idle seconds; ``None`` disables.
                - ``idle_reset_min_interval`` (float): Minimum spacing (secs)
                  between idle resets.

                Consumed via ``Unpack[eSurgeWorkerConfig]``.
            parsing (eSurgeParsingConfig | Mapping[str, Any] | None):
                Tool/reasoning/sampling parser config. Fields
                (see :class:`eSurgeParsingConfig`):

                - ``sampling_params_callback`` (Callable | None): Optional hook
                  to mutate ``SamplingParams`` per request.
                - ``extra_eos_token_ids`` (list[int] | None): Extra EOS ids
                  appended to the tokenizer's defaults.
                - ``extra_stops`` (str | list[str] | None): Extra stop strings.
                - ``ignore_stop_strings_in_reasoning`` (bool): Suppress stop
                  strings inside reasoning blocks.
                - ``silent_mode`` (bool): Silence info-level logging.
                - ``tool_parser`` (Any | None): Tool parser name; ``None``
                  triggers auto-detection.
                - ``reasoning_parser`` (Any | None): Reasoning parser name;
                  ``None`` triggers auto-detection.

                Consumed via ``Unpack[eSurgeParsingConfig]``.
            vision (eSurgeVisionConfig | Mapping[str, Any] | None):
                Multimodal/vision config. Fields
                (see :class:`eSurgeVisionConfig`):

                - ``resolution_buckets`` (list[tuple[int, int]] | None): Discrete
                  vision resolutions for caching/precompilation.
                - ``vision_cache_capacity_mb`` (int): Vision encoder cache size.
                - ``compile_vision_encoder`` (bool): Precompile/use a bucketed
                  JIT helper for multimodal vision features when supported.
                - ``vision_patch_buckets`` (list[int] | None): Optional raw
                  patch-count buckets for vision precompile.

                Consumed via ``Unpack[eSurgeVisionConfig]``.
            distributed (eSurgeDistributedConfig | Mapping[str, Any] | None):
                Multi-host step-coordination config. Fields
                (see :class:`eSurgeDistributedConfig`):

                - ``coordination`` (Literal["replicated", "zmq"]):
                  ``"replicated"`` (default) assumes an outer driver calls the
                  engine identically on every host; ``"zmq"`` builds the
                  leader/worker step-replication plane needed for
                  single-ingress serving on a pod.
                - ``distributed_auth_token`` (str | None): Shared auth token;
                  required for ``coordination="zmq"``.
                - ``distributed_leader_addr`` (str | None): Leader host/IP;
                  defaults to the JAX coordinator host, then DNS discovery.
                - ``distributed_service_name`` (str | None): DNS / discovery
                  service name (worker-side leader lookup).
                - ``distributed_control_port`` (int): Control-plane TCP port.
                - ``distributed_control_bind_host`` (str): Leader bind host.
                - ``distributed_step_timeout_s`` / ``distributed_connect_timeout_s``
                  / ``distributed_ready_timeout_s`` (float): Failure-detection
                  and startup budgets.
                - ``distributed_heartbeat_interval_s`` /
                  ``distributed_heartbeat_timeout_s`` (float): Liveness beacons.
                - ``distributed_verify_digest_interval`` (int): Sampled-token
                  digest cross-check every K steps (0 disables).
                - ``distributed_max_inflight_steps`` (int): Leader/worker step
                  skew bound.

                Consumed via ``Unpack[eSurgeDistributedConfig]``.
            drafter (DrafterProtocol | bool | Mapping[str, Any] | None):
                Explicit drafter object, ``True`` for auto drafter discovery,
                or a config mapping treated as ``drafter_config`` for concise
                calls. ``drafter=True`` is the plug-and-play path: eSurge asks
                the loaded model for its own drafter (``model.drafter("auto")``
                — e.g. the built-in MTP head on Qwen3.5/3.6 checkpoints) with
                the tuned defaults (4 draft tokens, persistent MTP KV). No
                drafter class or method name needed.
            decoding_engine: Explicit serving backend: ``"ring"`` uses registered
                paged ring attention and ``"triton"`` uses GPU unified paged
                attention. ``None``/``"auto"`` preserve automatic backend selection.
                Applies equally to loaded models and string model ids; unsupported
                model/cache combinations raise rather than silently substituting.
            spec_debug_max_traces: Maximum speculative verify traces to retain.
                ``None`` uses the runtime setting (default zero, capture disabled).
            spec_adaptive_conf_threshold: Draft early-exit confidence in [0, 1].
                ``None`` uses the runtime setting (default zero, fixed-length drafting).
                Explicit values override runtime settings, including zero.
            drafter_config (eSurgeDrafterConfig | Mapping[str, Any] | None):
                Declarative drafter settings. When enabled, eSurge calls
                ``model.drafter(method=..., num_draft_tokens=..., ...)`` after
                the target model is loaded. An assistant drafter model is
                configured via ``drafter_config={"method": "gemma4_assistant",
                "assistant_model": ...}``.

        Raises:
            ValueError: If processor/tokenizer cannot be inferred, if a
                ``runtime``/``cache``/``distributed`` field violates an invariant
                (positive numbers, valid mode strings), if ``max_model_len <=
                reserve_tokens``, or if ``coordination="zmq"`` is requested
                without a ``distributed_auth_token``.
        """
        from easydel.modules.auto.auto_modeling import PreTrainedLoading

        self.decoding_engine = normalize_decoding_engine(decoding_engine)
        loading_data = dict(loading_kwargs or {})
        configured_model = loading_data.pop("pretrained_model_name_or_path", None)
        if configured_model is not None and configured_model != model:
            logger.warning(
                "`loading_kwargs.pretrained_model_name_or_path` is ignored; use the top-level `model` argument."
            )
        if processor is None:
            processor = loading_data.pop("processor", None)
        else:
            loading_data.pop("processor", None)
        loading_data.pop("tokenizer", None)
        loading_data["pretrained_model_name_or_path"] = model
        loading_data["processor"] = processor
        self.loading_kwargs = PreTrainedLoading.coerce_config(loading_data)

        # Before anything compiles: a directory the user set wins; on Google Cloud an owned regional bucket is used.
        from easydel.utils.compilation_cache import cache_namespace, configure_compilation_cache

        self.compilation_cache_dir = configure_compilation_cache(cache_namespace(model))

        if isinstance(drafter, Mapping):
            if drafter_config is not None:
                raise ValueError("Pass either `drafter` as a config mapping or `drafter_config`, not both.")
            drafter_config = drafter
            drafter = None

        if config is not None:
            sections = {
                "runtime": runtime,
                "cache": cache,
                "context": context,
                "workers": workers,
                "parsing": parsing,
                "vision": vision,
                "distributed": distributed,
                "drafter_config": drafter_config,
            }
            conflicting = sorted(name for name, value in sections.items() if value is not None)
            if conflicting:
                raise ValueError(
                    f"Pass either `config` or per-section arguments, not both (got both `config` and {conflicting})."
                )
            aggregate = eSurgeConfig.coerce_config(config)
            runtime = aggregate.runtime
            cache = aggregate.cache
            context = aggregate.context
            workers = aggregate.workers
            parsing = aggregate.parsing
            vision = aggregate.vision
            distributed = aggregate.distributed
            drafter_config = aggregate.drafter

        self.runtime_config = eSurgeRuntimeConfig.coerce_config(runtime)
        if spec_debug_max_traces is None:
            spec_debug_max_traces = self.runtime_config.get("spec_debug_max_traces", 0)
        if spec_adaptive_conf_threshold is None:
            spec_adaptive_conf_threshold = self.runtime_config.get("spec_adaptive_conf_threshold", 0.0)
        if (
            isinstance(spec_debug_max_traces, bool)
            or not isinstance(spec_debug_max_traces, int)
            or spec_debug_max_traces < 0
        ):
            raise ValueError("spec_debug_max_traces must be a non-negative integer")
        spec_adaptive_conf_threshold = float(spec_adaptive_conf_threshold)
        if not 0.0 <= spec_adaptive_conf_threshold <= 1.0:
            raise ValueError("spec_adaptive_conf_threshold must be finite and in [0, 1]")
        self.spec_debug_max_traces = spec_debug_max_traces
        self.spec_adaptive_conf_threshold = spec_adaptive_conf_threshold
        self.cache_config = eSurgeCacheRuntimeConfig.coerce_config(cache)
        self.context_config = eSurgeContextConfig.coerce_config(context)
        self.worker_config = eSurgeWorkerConfig.coerce_config(workers)
        self.parsing_config = eSurgeParsingConfig.coerce_config(parsing)
        self.vision_config = eSurgeVisionConfig.coerce_config(vision)
        self.distributed_config = eSurgeDistributedConfig.coerce_config(distributed)
        self.drafter_config = eSurgeDrafterConfig.coerce_config(drafter_config)

        # Mutable engine-level override; also settable later via
        # :meth:`set_sampling_params_callback`.
        self._sampling_params_callback = self.parsing_config.sampling_params_callback

        # Locals only for values that get transformed (resolved, normalized, or
        # mutated). Pure config field reads use ``self.X_config.field`` directly.
        dtype = self.loading_kwargs.dtype if self.loading_kwargs.dtype is not None else jnp.bfloat16

        self._info = logger.info if not self.parsing_config.silent_mode else lambda *args, **kwargs: None

        reserve_tokens = self.context_config.reserve_tokens
        if reserve_tokens is None:
            reserve_tokens = self.runtime_config.max_num_seqs
        self.reserve_tokens = reserve_tokens

        if self.runtime_config.max_model_len <= reserve_tokens:
            raise ValueError(
                f"Configuration error: max_model_len={self.runtime_config.max_model_len} "
                f"<= reserve_tokens={reserve_tokens}"
            )

        self.data_parallelism_axis = _normalize_data_parallelism_axis(self.cache_config.data_parallelism_axis)
        register_attention_data_parallel_axis(_resolve_cache_attention_axis(self.cache_config))

        assets = build_engine_assets(
            model=model,
            processor=processor,
            loading_kwargs=self.loading_kwargs,
            runtime_config=self.runtime_config,
            parsing_config=self.parsing_config,
            drafter_config=self.drafter_config,
            drafter=drafter,
            data_parallelism_axis=self.data_parallelism_axis,
            dtype=dtype,
            decoding_engine=self.decoding_engine,
        )
        model = assets.model
        if self.decoding_engine is not None:
            model = select_decoding_engine(model, self.decoding_engine)
        self.processor = assets.processor
        self.tokenizer = assets.tokenizer
        self._apply_data_parallel_axis_to_model(model)
        self._warn_if_data_parallel_axis_shards_the_model(model)

        # Vision-language model support
        self._multimodal_manager: MultiModalManager | None = None
        if self.processor is not None:
            self._multimodal_manager = MultiModalManager(
                processor=self.processor,
                model=model,
                resolution_buckets=self.vision_config.resolution_buckets,
                cache_capacity_mb=self.vision_config.vision_cache_capacity_mb,
                enable_cache=True,
            )

        self._monitoring = MonitoringStack(
            info=self._info,
            model_name=self.runtime_config.esurge_name or assets.model_name,
        )
        self._engine_loop: EngineLoop | None = None
        self._scheduler_running = False
        self._kv_cache_valid = True
        self._paused = False
        # Monotonic policy version of the installed weights; every emitted token is tagged with it.
        self._weight_version = 0

        self._failed_detokenizer_resets: set[str] = set()
        self._detokenizer_cleanup_threshold = 100  # Clean up after this many failures

        # Idle reset watchdog (config lives on self.worker_config)
        self._idle_monitor = IdleMonitor(
            on_idle_reset=self._perform_idle_reset,
            idle_reset_seconds=self.worker_config.idle_reset_seconds,
            min_interval=self.worker_config.idle_reset_min_interval,
            is_running=lambda: self._scheduler_running,
            is_busy=self._has_active_work,
            info=self._info,
        )

        tokenizer_endpoint = self.worker_config.tokenizer_endpoint or flags.get_str(flags.EASYDEL_TOKENIZER_ENDPOINT)
        self._configured_tokenizer_endpoint = tokenizer_endpoint

        self._worker_manager = WorkerManager(
            assets.tokenizer_source, startup_timeout=self.worker_config.worker_startup_timeout
        )
        self._tokenizer_client, self._detokenizer_client = self._worker_manager.start(
            detokenizer_max_states=self.worker_config.detokenizer_max_states,
            tokenizer_endpoint=tokenizer_endpoint,
        )
        self._tokenizer_endpoint = self._worker_manager.tokenizer_endpoint

        self.tool_parser = assets.tool_parser_name
        self.reasoning_parser_name = assets.reasoning_parser_name
        self._tool_parser_class = assets.tool_parser_class
        self._reasoning_parser_class = assets.reasoning_parser_class

        drafter = assets.drafter
        self.drafter = drafter
        runner_async_scheduling = bool(self.runtime_config.async_scheduling)
        if drafter is not None and runner_async_scheduling and not callable(getattr(drafter, "spec_step", None)):
            # Async speculation needs the drafter's fused spec_step program, which resolves acceptance and the next
            # step's inputs on device. Greedy output under async speculation can differ from synchronous greedy in
            # the last tokens of a request (29 of 32 identical on a tiny model).
            logger.warning("Disabling async scheduling: this drafter has no spec_step program.")
            runner_async_scheduling = False

        max_num_batched_tokens = self.runtime_config.max_num_batched_tokens
        if max_num_batched_tokens is NOT_GIVEN and jax.default_backend() == "gpu":
            max_num_batched_tokens = min(max(2048, self.runtime_config.max_num_seqs), self.runtime_config.max_model_len)
            logger.info(
                f"GPU backend detected and `max_num_batched_tokens` was not provided; defaulting to {max_num_batched_tokens} tokens/step. "
                "Pass an explicit int to override, or pass `None` to disable this auto-default "
                "(falls back to `max_model_len`)."
            )
        elif max_num_batched_tokens is NOT_GIVEN and jax.default_backend() == "tpu":
            max_num_batched_tokens = min(max(8192, self.runtime_config.max_num_seqs), self.runtime_config.max_model_len)
            logger.info(
                f"TPU backend detected and `max_num_batched_tokens` was not provided; defaulting to {max_num_batched_tokens} tokens/step. "
                "Pass an explicit int to override, or pass `None` to disable this auto-default "
                "(falls back to `max_model_len`)."
            )
        elif max_num_batched_tokens is NOT_GIVEN:
            max_num_batched_tokens = None

        self._profiling_active = False
        self._profiling_steps_remaining = 0
        self._profiling_output_dir: str | None = None
        self._profiling_host_level: int | None = None
        self._profiling_python_level: int | None = None
        self._possible_name = assets.model_name

        self.runtime_config.async_scheduling = bool(self.runtime_config.async_scheduling)

        self.runner = eSurgeRunner(
            model=model.esurge_compatible_model,
            hbm_utilization=self.cache_config.hbm_utilization,
            page_size=self.cache_config.page_size,
            max_cache_tokens=self.cache_config.max_cache_tokens,
            cache_capacity_margin=self.cache_config.cache_capacity_margin,
            kernel_tile_policy=self.runtime_config.kernel_tile_policy,
            max_model_len=self.runtime_config.max_model_len,
            max_num_batched_tokens=max_num_batched_tokens,
            enable_window_aware_runtime_cap=self.runtime_config.enable_window_aware_runtime_cap,
            min_input_pad=self.runtime_config.min_input_pad,
            max_num_seqs=self.runtime_config.max_num_seqs,
            max_num_seq_buckets=self.runtime_config.max_num_seq_buckets,
            async_scheduling=runner_async_scheduling,
            min_token_pad=self.runtime_config.min_token_pad,
            use_aot_forward=self.runtime_config.use_aot_forward,
            verbose=self.runtime_config.runner_verbose,
            enable_overlap_execution=self.runtime_config.overlap_execution,
            enable_sampler_metrics=self.runtime_config.sampler_metrics,
            mpmd_scheduler=self.runtime_config.mpmd_scheduler,
            pp_microbatch_count=self.runtime_config.pp_microbatch_count,
            pp_microbatch_size=self.runtime_config.pp_microbatch_size,
            compile_vision_encoder=self.vision_config.compile_vision_encoder,
            vision_patch_buckets=self.vision_config.vision_patch_buckets,
            vision_cache=self._multimodal_manager.cache if self._multimodal_manager is not None else None,
            drafter=drafter,
            spec_debug_max_traces=self.spec_debug_max_traces,
            spec_adaptive_conf_threshold=self.spec_adaptive_conf_threshold,
            recurrent_prefix_snapshots=self.cache_config.recurrent_prefix_snapshots,
        )
        self._install_side_input_tokenizer_state()

        if self.runtime_config.compile_runner:
            # Limit compilation to the scheduler's per-step token budget when provided.
            # This avoids compiling long-context token buckets (e.g. 32K/64K) when
            # the scheduler will only ever emit smaller batches (e.g. 512/2048).
            self.runner.compile(max_num_batched_tokens=max_num_batched_tokens)

        long_prefill_token_threshold = self.runtime_config.long_prefill_token_threshold
        if long_prefill_token_threshold is None and self.runner.pipeline_plan.is_enabled:
            long_prefill_token_threshold = int(self.runtime_config.min_input_pad)
            logger.debug(
                "PP inference enabled; defaulting long_prefill_token_threshold to min_input_pad=%d.",
                long_prefill_token_threshold,
            )

        # Remembered so a weight hot-swap rebuilds the engine core with the same settings.
        self._runner_async_scheduling = runner_async_scheduling
        self._long_prefill_token_threshold = long_prefill_token_threshold
        self._scheduler_max_num_batched_tokens = max_num_batched_tokens
        self.core = self._build_core()

        # Request-scoped state lives in the registry; the attribute names
        # below alias its containers/locks for the engine-resident methods
        # (generate/stream/abort) that mutate request state directly.
        self._registry = RequestRegistry(max_outputs=self.worker_config.max_request_outputs)
        self._active_requests = self._registry.records
        self._request_outputs = self._registry.outputs
        self._request_events = self._registry.events
        self._max_request_outputs = self._registry.max_outputs
        self._finished_request_ids = self._registry.finished_ids
        self._request_lock = self._registry.request_lock
        self._output_lock = self._registry.output_lock
        self._output_event = self._registry.output_event  # kept for generate()
        self._parser_stop_queue: queue.SimpleQueue[dict[str, str]] = queue.SimpleQueue()

        self.extra_eos_token_ids = self.parsing_config.extra_eos_token_ids or []
        self.extra_stops = normalize_stop_sequences(self.parsing_config.extra_stops)
        self._scheduler_lock = threading.RLock()

        # Scheduler thread crash state
        self._scheduler_exception: BaseException | None = None
        self._scheduler_exception_tb: str | None = None

        self._generation_config_dict = assets.generation_config_dict
        self._generation_config_eos_token_ids = assets.generation_config_eos_ids
        self.__eos_ids = list(assets.eos_token_ids)
        self.__eos_set = set(assets.eos_token_ids)
        self._primary_eos_token_id = self.__eos_ids[0] if self.__eos_ids else None
        # Publicly-named aliases for helpers to avoid class-name mangling.
        self._eos_ids = self.__eos_ids
        self._eos_set = self.__eos_set

        # Output pipeline: detokenize/parse off the scheduler thread.
        self._output_pipeline = OutputPipeline(
            registry=self._registry,
            detokenizer_client=self._detokenizer_client,
            eos_token_ids=self.__eos_ids,
            decode_interval_tokens=DEFAULT_DECODE_INTERVAL_TOKENS,
            decode_interval_secs=DEFAULT_DECODE_INTERVAL_SECS,
            on_stop_strings=self._enqueue_parser_stop_requests,
            on_activity=self._touch_activity,
            on_fatal=self._on_output_worker_fatal,
            prefix_cache_page_size=(int(self.cache_config.page_size) if self.cache_config.enable_prefix_caching else 0),
            flush_first_token=True,
        )

        # Request admission: prompt -> admission records for the engine core.
        self._admission = RequestAdmission(
            registry=self._registry,
            scheduler_submit=self._submit_scheduler_requests,
            tokenizer_client=self._tokenizer_client,
            tokenizer=self.tokenizer,
            context_config=self.context_config,
            reserve_tokens=self.reserve_tokens,
            max_model_len=int(self.runner.max_model_len),
            tool_parser_class=self._tool_parser_class,
            reasoning_parser_class=self._reasoning_parser_class,
            sampling_params_callback=lambda: self._sampling_params_callback,
            generation_config_dict=self._generation_config_dict,
            primary_eos_token_id=self._primary_eos_token_id,
            eos_token_ids=self.__eos_ids,
            extra_stops=self.extra_stops,
            ignore_stop_strings_in_reasoning=bool(self.parsing_config.ignore_stop_strings_in_reasoning),
            on_activity=self._touch_activity,
            info=self._info,
            callback_engine=self,
            model_name=self.esurge_name,
        )

        needs_fingerprint = str(self.distributed_config.coordination or "replicated") == "zmq" and (
            jax.process_count() > 1
        )
        if needs_fingerprint:
            distributed_config = {
                "max_model_len": self.runtime_config.max_model_len,
                "max_num_seqs": self.runtime_config.max_num_seqs,
                "page_size": self.cache_config.page_size,
                # The page count derives from free HBM. Hosts that disagree compile differently shaped step
                # programs, which hang or halt the first collective instead of failing; fail the handshake.
                "num_pages": int(getattr(getattr(self.runner, "metadata", None), "num_pages", 0) or 0),
                "decoding_engine": self.decoding_engine,
                "data_parallelism_axis": self.data_parallelism_axis,
                "max_num_batched_tokens": int(self.core.max_num_scheduled_tokens),
                "enable_window_aware_runtime_cap": self.runtime_config.enable_window_aware_runtime_cap,
                "chunked_prefill_enabled": self.runtime_config.chunked_prefill_enabled,
                "token_safety_margin": self.runtime_config.token_safety_margin,
                "dp_admission_hold": self.runtime_config.dp_admission_hold,
                "recurrent_prefix_snapshots": int(getattr(self.cache_config, "recurrent_prefix_snapshots", 16)),
                "decode_prefix_snapshots": bool(getattr(self.cache_config, "decode_prefix_snapshots", False)),
                "snapshot_aware_routing": bool(getattr(self.cache_config, "snapshot_aware_routing", False)),
                "include_finished_set": self._effective_include_finished_set(self.runtime_config),
                "spec_debug_max_traces": self.spec_debug_max_traces,
                "spec_adaptive_conf_threshold": self.spec_adaptive_conf_threshold,
                "scheduler_policy": str(self.core.policy),
            }
            self._distributed_config_fingerprint = make_config_fingerprint(distributed_config)
        else:
            self._distributed_config_fingerprint = None

        self._worker_stop_event = threading.Event()
        self._worker_replay_thread: threading.Thread | None = None
        self._step_coordinator = create_step_coordinator(
            self.runner,
            distributed_config=self.distributed_config,
            config_fingerprint=self._distributed_config_fingerprint,
            engine_spec=EngineSpec(
                esurge_name=str(self.esurge_name or ""),
                max_model_len=int(self.runner.max_model_len),
                max_num_seqs=int(self.runtime_config.max_num_seqs),
                reserve_tokens=int(self.reserve_tokens),
                eos_token_ids=[int(tid) for tid in self._eos_ids],
                # Must be a loadable tokenizer id/path — remote clients
                # bootstrap their own tokenizer from it. The display name
                # (_possible_name) is only a fallback.
                tokenizer_source=str(getattr(assets, "tokenizer_source", None) or self._possible_name or ""),
                page_size=int(self.cache_config.page_size),
            ),
        )
        if hasattr(self._step_coordinator, "set_stats_provider"):
            # Queue-load snapshots piggyback on client heartbeats so DP
            # routers can join-shortest-queue without polling.
            self._step_coordinator.set_stats_provider(self._queue_stats_snapshot)
        # Unified request plane: ingress on any rank. The owner (leader)
        # schedules; origin ranks forward admissions upstream and render the
        # returned token deltas through their own output pipeline.
        self._request_plane = create_request_plane(
            self._step_coordinator,
            submit_outputs=self._output_pipeline.submit,
            scheduler_submit=self._schedule_requests_direct,
            abort_request=self.abort_request,
            apply_stop_strings=self._enqueue_parser_stop_requests,
            next_arrival_stamp=self._admission.next_arrival_stamp,
            alive=lambda: self._generation_alive,
            admit_timeout_s=float(self.distributed_config.distributed_admit_timeout_s),
            info=self._info,
        )
        self.distributed_role = "leader" if self._step_coordinator.is_leader else "worker"
        self.distributed_rank = int(self._step_coordinator.rank)
        self.distributed_world_size = int(self._step_coordinator.world_size)
        # Only this coordinator's replicated step stream grants the exemption.
        # LocalCoordinator deliberately reports world_size=1 even with multiple
        # JAX processes: independent replicated drivers still need broadcasts.
        # Set the runner policy after coordinator construction (which follows
        # runner warmup), but before either leader or worker starts stepping.
        # Assign False too, so sequential/concurrent engines remain isolated.
        self.runner.host_payloads_replicated = self.distributed_world_size > 1

        self.initiate()

    def _freeze_startup_heap(self) -> None:
        """Run one full collection and freeze the survivors (``freeze_startup_heap``), once per serving start.

        After loading and compiling a large model a process tracks millions of long-lived objects, and a full
        collection walks all of them; it comes rarely, at a moment the allocator picks, and holds the GIL for
        seconds while every other host of a multi-host mesh waits at the next collective. Frozen objects are skipped
        by every later collection. The freeze is process-wide: this engine holds it while its scheduler loop (or
        worker replay loop) runs, and :meth:`terminate` releases it.
        """
        if not bool(getattr(getattr(self, "runtime_config", None), "freeze_startup_heap", False)):
            return
        if getattr(self, "_holds_heap_freeze", False):
            return
        frozen, took = _freeze_heap()
        self._holds_heap_freeze = True
        self._info(f"Froze {frozen:,} objects after a full garbage collection of {took:.2f}s")

    def _drop_heap_freeze(self) -> None:
        """Release this engine's hold of the startup-heap freeze, if it has one."""
        if getattr(self, "_holds_heap_freeze", False):
            self._holds_heap_freeze = False
            _release_heap_freeze()

    @property
    def _scheduler_running(self) -> bool:
        """Whether the background scheduler loop is running.

        Backed by the current :class:`EngineLoop`'s running flag; before a
        loop exists (or on ZMQ worker ranks, which never spawn one) a plain
        boolean fallback attribute is used.
        """
        loop = getattr(self, "_engine_loop", None)
        if loop is not None:
            return bool(loop.running)
        return bool(getattr(self, "_scheduler_running_fallback", False))

    @_scheduler_running.setter
    def _scheduler_running(self, value: bool) -> None:
        loop = getattr(self, "_engine_loop", None)
        if loop is not None:
            loop.running = bool(value)
        else:
            self._scheduler_running_fallback = bool(value)

    def _queue_stats_snapshot(self):
        """Best-effort scheduler-load snapshot for request-plane clients.

        Runs on the coordinator IO thread WITHOUT the scheduler lock —
        routing tolerates slightly stale or torn reads, and taking the lock
        here could stall the step stream behind a heartbeat.
        """
        from .distributed.wire import QueueStats

        try:
            running, waiting, _free, pending = (int(x) for x in self.core.counts()[:4])
            return QueueStats(num_waiting=waiting, num_running=running, pending_prefill_tokens=pending)
        except Exception:
            return QueueStats()

    @property
    def alive(self) -> bool:
        """Whether this engine can currently make progress on admitted requests."""
        return self._generation_alive

    @property
    def is_coordination_leader(self) -> bool:
        """Whether this rank owns scheduling and may serve requests.

        True on a single host and on rank 0 of a ZMQ-coordinated multi-host world; False on worker ranks,
        which only replay the leader's step stream (see :meth:`wait_for_shutdown`).
        """
        coordinator = getattr(self, "_step_coordinator", None)
        return coordinator is None or bool(getattr(coordinator, "is_leader", True))

    def wait_for_shutdown(self, timeout: float | None = None) -> bool:
        """Block a coordination worker rank until the leader shuts the world down.

        Worker ranks have no scheduler or HTTP server; their only job is replaying the leader's steps. This
        returns when the replay loop ends: the leader broadcast Shutdown, or :meth:`close` was called.

        Args:
            timeout: Seconds to wait; ``None`` waits indefinitely.

        Returns:
            ``True`` when the replay loop ended cleanly, ``False`` when ``timeout`` expired first.

        Raises:
            RuntimeError: On the leader rank, when the replay loop was never started, or when it failed
                (the original exception is chained).
        """
        if self.is_coordination_leader:
            raise RuntimeError("wait_for_shutdown() is for coordination worker ranks; the leader serves requests.")
        thread = getattr(self, "_worker_replay_thread", None)
        if thread is None:
            raise RuntimeError("The worker replay loop is not running; call initiate() first.")
        thread.join(timeout)
        if thread.is_alive():
            return False
        failure = getattr(self, "_scheduler_exception", None)
        if failure is not None:
            raise RuntimeError("The worker replay loop failed.") from failure
        return True

    @property
    def _generation_alive(self) -> bool:
        """Whether requests can make progress on this rank.

        True when the local scheduler loop runs (owner / single host), or
        when this is a worker rank whose replay thread is serving the
        owner's step stream — requests admitted here are forwarded through
        the request plane and rendered locally, so generate/stream waiters
        are live even though no local scheduler thread exists.
        """
        if self._scheduler_running:
            return True
        thread = getattr(self, "_worker_replay_thread", None)
        return thread is not None and thread.is_alive()

    @cached_property
    def esurge_name(self) -> str:
        """Get the engine's display name.

        Returns:
            Custom name if provided during initialization, otherwise an
            auto-generated name based on model type and size.
        """
        return self.runtime_config.esurge_name or self._possible_name

    @property
    def max_model_len(self) -> int:
        """Maximum sequence length (prompt + generation) supported per request."""
        return self.runtime_config.max_model_len

    @property
    def max_num_seqs(self) -> int:
        """Maximum number of concurrently running requests."""
        return self.runtime_config.max_num_seqs

    @property
    def silent_mode(self) -> bool:
        """Whether info-level engine logging is suppressed."""
        return bool(self.parsing_config.silent_mode)

    @property
    def ignore_stop_strings_in_reasoning(self) -> bool:
        """Whether stop strings are suppressed inside reasoning blocks."""
        return bool(self.parsing_config.ignore_stop_strings_in_reasoning)

    @property
    def distributed_mode(self) -> bool:
        """Whether the multi-host step-coordination plane is active."""
        return int(getattr(self._step_coordinator, "world_size", 1) or 1) > 1

    def set_sampling_params_callback(
        self,
        callback: typing.Callable[[SamplingParams, dict[str, typing.Any]], SamplingParams | None] | None,
    ) -> None:
        """Register or clear the sampling-params callback.

        Args:
            callback: Callable receiving a cloned SamplingParams and metadata
                dict (``request_id``, ``prompt``, ``engine``). Return a new
                SamplingParams, mutate the provided one, or return None to
                keep the original values. Pass None to disable the callback.
        """

        self._sampling_params_callback = callback

    def _install_side_input_tokenizer_state(self) -> None:
        """Install optional tokenizer-derived state of a model that declares per-token side inputs."""
        from .multimodal.side_inputs import model_has_side_inputs

        model = getattr(self.runner, "model", None)
        if model is None or not model_has_side_inputs(model):
            return
        prepare = getattr(type(model), "esurge_prepare_tokenizer", None)
        if prepare is None:
            return
        state = prepare(model, getattr(self, "tokenizer", None))
        if state is not None:
            self.runner.set_side_input_tokenizer_state(state)

    def _apply_data_parallel_axis_to_model(self, model: EasyDeLBaseModule) -> None:
        """Keep model partition axes unchanged.

        Request-level DP is represented in scheduler, cache, and batch-preparer
        metadata. It must not be folded into the model's tensor/MLP/vocab axes;
        those remain the normal TP/FSDP/SP sharding policy.

        Args:
            model (EasyDeLBaseModule): Loaded model whose partition axes are
                intentionally left untouched. Argument is dropped after the
                no-op to keep the call site uniform with subclass overrides.
        """
        del model

    def _warn_if_data_parallel_axis_shards_the_model(self, model: EasyDeLBaseModule) -> None:
        """Warn when the request/KV DP axis is also a model-sharding axis.

        In EasyDeL's ``("pp","dp","fsdp","ep","tp","sp")`` convention only ``dp``
        is a pure data axis; the others carry weight, sequence, expert, or stage
        sharding. Pointing the KV-page/request DP axis at one of those makes
        attention split its requests across the very axis the weights are
        already split on, so activations reshard between attention and the model
        body on every layer. :meth:`_apply_data_parallel_axis_to_model` is
        deliberately a no-op, so nothing else surfaces the clash and it shows up
        only as a slower forward pass.

        Measured on v5p-8 with Qwen/Qwen3.5-4B (1024-token prompts, 256-token
        completions, concurrency 8, identical 1,024-page KV pool): pointing the
        axis at a 4-way ``fsdp`` costs 47.1 ms per decode step against 12.2 ms
        with a size-1 DP axis (134 vs 340 output tok/s), and the whole gap is
        device forward time, not scheduler overhead.

        Args:
            model: Loaded model whose mesh supplies the axis sizes.
        """
        axis = self.data_parallelism_axis
        mesh = getattr(getattr(model, "config", None), "mesh", None)
        axis_sizes = dict(getattr(mesh, "shape", {}) or {})
        if not data_parallel_axis_shards_model(axis, axis_sizes):
            return
        axis_size = int(axis_sizes.get(axis, 1) or 1)
        logger.warning(
            "eSurge `data_parallelism_axis=%r` is a model-sharding axis of size %d, not a pure data axis. "
            "Attention will shard requests over the same mesh axis the weights are split on, which reshards "
            "activations between attention and the model body on every layer and slows the forward pass "
            "(measured ~3.9x higher decode-step latency on a 4-way fsdp axis vs a size-1 dp axis). "
            "Prefer `data_parallelism_axis=%r`; it keeps one scheduler and leaves weight sharding to %r. "
            "Only choose %r when the pre-cap KV page ceiling is the binding constraint, since scaling that "
            "ceiling by the axis size is the sole benefit.",
            axis,
            axis_size,
            PURE_DATA_MESH_AXIS,
            axis,
            axis,
        )

    def _instantiate_reasoning_parser_for_metadata(self):
        """Build a short-lived reasoning parser instance for token metadata lookups.

        Returns:
            A reasoning-parser instance, or ``None`` if no parser class is
            registered, the tokenizer is missing, or instantiation raises.
        """
        if self._reasoning_parser_class is None or self.tokenizer is None:
            return None
        try:
            return self._reasoning_parser_class(self.tokenizer)
        except Exception:
            return None

    def _resolve_reasoning_boundary_token(self, attr_name: str) -> str | None:
        """Resolve a reasoning boundary token from parser metadata when available.

        Args:
            attr_name (str): Attribute name on the parser to read (e.g.
                ``"start_token"`` or ``"end_token"``).

        Returns:
            The token string if present and non-empty, otherwise ``None``.
        """
        parser = self._instantiate_reasoning_parser_for_metadata()
        return self._find_str_attr(parser, attr_name)

    def _find_str_attr(self, parser, attr_name: str) -> str | None:
        """Search parser, its delegate, and the parser class for a non-empty string attribute.

        Args:
            parser: Reasoning-parser instance to inspect first. May be ``None``.
            attr_name (str): Attribute name to look up on each candidate.

        Returns:
            The first non-empty string found, or ``None``.
        """
        candidates = (parser, getattr(parser, "_delegate", None), self._reasoning_parser_class)
        for candidate in candidates:
            token = getattr(candidate, attr_name, None)
            if isinstance(token, str) and token:
                return token
        return None

    def _resolve_reasoning_boundary_token_id(self, attr_name: str, token_attr_name: str) -> int | None:
        """Resolve a reasoning boundary token ID from parser metadata or tokenizer vocab.

        Args:
            attr_name (str): Attribute name holding a token id on the parser
                (e.g. ``"_start_token_id"``).
            token_attr_name (str): Attribute name holding the corresponding
                string token (e.g. ``"start_token"``); used as a fallback to
                look up the id via the tokenizer's vocabulary.

        Returns:
            The token id as ``int``, or ``None`` if it cannot be resolved.
        """
        parser = self._instantiate_reasoning_parser_for_metadata()
        candidates = (parser, getattr(parser, "_delegate", None))
        for candidate in candidates:
            token_id = getattr(candidate, attr_name, None)
            if isinstance(token_id, int):
                return token_id
        # Reuse the already-instantiated parser instead of creating a second one.
        token = self._find_str_attr(parser, token_attr_name)
        if token is None or self.tokenizer is None:
            return None
        try:
            vocab = self.tokenizer.get_vocab()
        except Exception:
            vocab = None
        if isinstance(vocab, dict):
            token_id = vocab.get(token)
            if isinstance(token_id, int):
                return token_id
        return None

    @property
    def think_start_token(self) -> str | None:
        """Reasoning-start token for the active reasoning parser, if any."""
        return self._resolve_reasoning_boundary_token("start_token")

    @property
    def think_end_token(self) -> str | None:
        """Reasoning-end token for the active reasoning parser, if any."""
        return self._resolve_reasoning_boundary_token("end_token")

    @property
    def think_start_token_id(self) -> int | None:
        """Tokenizer ID for :attr:`think_start_token`, if resolvable."""
        return self._resolve_reasoning_boundary_token_id("_start_token_id", "start_token")

    @property
    def think_end_token_id(self) -> int | None:
        """Tokenizer ID for :attr:`think_end_token`, if resolvable."""
        return self._resolve_reasoning_boundary_token_id("_end_token_id", "end_token")

    def close(self) -> None:
        """Release every resource the engine holds; the engine cannot be used afterwards.

        Unlike :meth:`terminate` (which stops the scheduler or replay loop, monitoring, and pipeline workers,
        and can be undone with :meth:`initiate`), this also shuts down the engine core, releases the runner
        (KV pages, model weights, and compiled executables), multimodal caches, drafter target references,
        request registry entries, and cyclic engine back-references so closed engines are collectable even
        while ``gc.freeze()`` is held by another engine. Works on leader and worker ranks and on partially
        constructed engines. Idempotent; each step is attempted even if an earlier one fails.
        """
        if getattr(self, "_closed", False):
            return
        self._closed = True
        self._close_step("restore signal diagnostics", self._uninstall_signal_diagnostics)
        if getattr(self, "_scheduler_running", False) or getattr(self, "_worker_replay_thread", None) is not None:
            self._close_step("terminate", self.terminate)
        idle_monitor = getattr(self, "_idle_monitor", None)
        if idle_monitor is not None:
            if hasattr(idle_monitor, "close"):
                self._close_step("idle monitor close", idle_monitor.close)
            elif hasattr(idle_monitor, "stop"):
                self._close_step("idle monitor stop", idle_monitor.stop)
        output_pipeline = getattr(self, "_output_pipeline", None)
        if output_pipeline is not None:
            if hasattr(output_pipeline, "close"):
                self._close_step("output pipeline close", output_pipeline.close)
            elif hasattr(output_pipeline, "stop"):
                self._close_step("output pipeline stop", output_pipeline.stop)
        request_plane = getattr(self, "_request_plane", None)
        if request_plane is not None:
            if getattr(request_plane, "owns_scheduling", False) and hasattr(request_plane, "shutdown"):
                self._close_step("request plane shutdown", request_plane.shutdown)
            elif hasattr(request_plane, "fail_pending"):
                self._close_step("request plane fail_pending", lambda: request_plane.fail_pending("engine closed"))
        monitoring = getattr(self, "_monitoring", None)
        if monitoring is not None:
            if getattr(monitoring, "monitoring_active", False) or getattr(monitoring, "has_active_resources", False):
                self._close_step("stop monitoring", self.stop_monitoring)
            if hasattr(monitoring, "close"):
                self._close_step("monitoring close", monitoring.close)
        if getattr(self, "_profiling_active", False):
            self._close_step("stop profiling", self.stop_profiling)
        registry = getattr(self, "_registry", None)
        if registry is not None:

            def _clear_registry_and_metrics() -> None:
                metrics_collector = get_metrics_collector()
                if metrics_collector is not None:
                    with registry.output_lock:
                        unfinished_ids = [
                            rid for rid, ro in registry.outputs.items() if not getattr(ro, "finished", False)
                        ]
                    for rid in unfinished_ids:
                        metrics_collector.complete_request(rid, finish_reason="abort")
                if hasattr(registry, "clear_all"):
                    registry.clear_all()

            self._close_step("registry clear", _clear_registry_and_metrics)
        core = getattr(self, "core", None)
        if core is not None and hasattr(core, "shutdown"):
            self._close_step("core shutdown", core.shutdown)
        worker_manager = getattr(self, "_worker_manager", None)
        if worker_manager is not None and hasattr(worker_manager, "shutdown"):
            self._close_step("worker shutdown", worker_manager.shutdown)
        coordinator = getattr(self, "_step_coordinator", None)
        if coordinator is not None:
            if hasattr(coordinator, "shutdown"):
                self._close_step("coordinator shutdown", lambda: coordinator.shutdown("engine closed"))
            if hasattr(coordinator, "set_stats_provider"):
                self._close_step("coordinator clear stats provider", lambda: coordinator.set_stats_provider(None))
            if hasattr(coordinator, "set_plane_handler"):
                self._close_step("coordinator clear plane handler", lambda: coordinator.set_plane_handler(None))
            if hasattr(coordinator, "set_client_evict_handler"):
                self._close_step(
                    "coordinator clear client evict handler", lambda: coordinator.set_client_evict_handler(None)
                )
        runner = getattr(self, "runner", None)
        if runner is not None:
            if callable(getattr(runner, "reset_state", None)):
                self._close_step("runner reset_state", runner.reset_state)
            if callable(getattr(runner, "destroy_kv_cache", None)):

                def _destroy_kv() -> None:
                    runner.destroy_kv_cache()
                    self._kv_cache_valid = False

                self._close_step("runner destroy_kv_cache", _destroy_kv)
            if callable(getattr(runner, "release_model_state", None)):
                self._close_step(
                    "runner release_model_state",
                    lambda: runner.release_model_state(clear_compiled_cache=True),
                )
            if hasattr(runner, "shutdown"):
                self._close_step("runner shutdown", runner.shutdown)
            if callable(getattr(runner, "close", None)):
                self._close_step("runner close", runner.close)
            self.runner = None
        drafter = getattr(self, "drafter", None)
        if drafter is not None:
            if callable(getattr(drafter, "release_target_model", None)):
                self._close_step("drafter release_target_model", drafter.release_target_model)
            self.drafter = None
        mm_manager = getattr(self, "_multimodal_manager", None)
        if mm_manager is not None:

            def _close_mm() -> None:
                if callable(getattr(mm_manager, "close", None)):
                    mm_manager.close()
                else:
                    if callable(getattr(mm_manager, "set_model", None)):
                        mm_manager.set_model(None)
                    elif hasattr(mm_manager, "model"):
                        mm_manager.model = None
                    if callable(getattr(mm_manager, "clear_cache", None)):
                        mm_manager.clear_cache()
                    elif getattr(mm_manager, "cache", None) is not None:
                        mm_manager.cache.clear()

            self._close_step("multimodal close", _close_mm)
            self._multimodal_manager = None

        # Break all cyclic engine back-references so closed engines are reclaimed by
        # refcounting even when another live engine holds gc.freeze().
        engine_loop = getattr(self, "_engine_loop", None)
        if engine_loop is not None and callable(getattr(engine_loop, "close", None)):
            self._close_step("engine loop close", engine_loop.close)
        if hasattr(self, "_engine_loop"):
            self._engine_loop = None
        admission = getattr(self, "_admission", None)
        if admission is not None:
            if callable(getattr(admission, "close", None)):
                self._close_step("admission close", admission.close)
            elif hasattr(admission, "_callback_engine"):
                admission._callback_engine = None
            self._admission = None
        if hasattr(self, "_idle_monitor"):
            self._idle_monitor = None
        if hasattr(self, "_output_pipeline"):
            self._output_pipeline = None
        if hasattr(self, "_request_plane"):
            self._request_plane = None
        if hasattr(self, "_monitoring"):
            self._monitoring = None
        if hasattr(self, "_step_coordinator"):
            self._step_coordinator = None
        if hasattr(self, "_sampling_params_callback"):
            self._sampling_params_callback = None
        self._close_step("heap unfreeze", self._drop_heap_freeze)

    @staticmethod
    def _close_step(name: str, step: typing.Callable[[], typing.Any]) -> None:
        """Run one :meth:`close` step, logging instead of raising so later steps still run."""
        try:
            step()
        except Exception:
            logger.debug("eSurge close: %s failed", name, exc_info=True)

    def __del__(self):
        """Release resources through :meth:`close` when the engine is garbage-collected."""
        self.close()

    def __repr__(self):
        """Return a detailed string representation of the engine.

        Returns:
            Multi-line string with all key configuration parameters.
        """
        attrs = [
            f"name={self.esurge_name!r}",
            f"max_model_len={self.runtime_config.max_model_len}",
            f"max_num_seqs={self.runtime_config.max_num_seqs}",
            f"page_size={self.cache_config.page_size}",
            f"enable_window_aware_runtime_cap={self.runtime_config.enable_window_aware_runtime_cap}",
            f"data_parallelism_axis={self.data_parallelism_axis!r}",
            f"reserve_tokens={self.reserve_tokens}",
            f"auto_truncate_prompt={self.context_config.auto_truncate_prompt}",
            f"auto_cap_new_tokens={self.context_config.auto_cap_new_tokens}",
            f"strict_context={self.context_config.strict_context}",
            f"truncate_mode={self.context_config.truncate_mode!r}",
            f"prefer_preserve_prompt={self.context_config.prefer_preserve_prompt}",
            f"decode_truncated_prompt={self.context_config.decode_truncated_prompt}",
            f"extra_eos_token_ids={self.extra_eos_token_ids}",
            f"extra_stops={self.extra_stops!r}",
            f"coordination={self.distributed_config.coordination!r}",
            f"distributed_role={self.distributed_role!r}",
            f"distributed_rank={self.distributed_rank}",
            f"distributed_world_size={self.distributed_world_size}",
            f"scheduler_running={self._scheduler_running}",
        ]
        return "eSurge(\n  " + ",\n  ".join(attrs) + "\n)"

    def _format_chat_prompt(
        self,
        messages: list[dict[str, str]],
        add_generation_prompt: bool = True,
        chat_template: str | None = None,
        tools: list[dict] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> str:
        """Render chat messages through :func:`format_chat_prompt` with this engine's tokenizer.

        Args:
            messages: List of message dictionaries with 'role' and 'content' keys.
            add_generation_prompt: Whether to append the generation prompt marker.
            chat_template: Optional custom Jinja2 template overriding the
                tokenizer's default.
            tools: Optional tool/function definitions.
            chat_template_kwargs: Extra keyword arguments forwarded to
                ``tokenizer.apply_chat_template``.

        Returns:
            Formatted prompt string ready for tokenization and generation.
        """
        return format_chat_prompt(
            self.tokenizer,
            messages,
            add_generation_prompt=add_generation_prompt,
            chat_template=chat_template,
            tools=tools,
            chat_template_kwargs=chat_template_kwargs,
        )

    def _tokenize_prompt(self, request_id: str, prompt: str) -> list[int]:
        """Tokenize a prompt string using the worker pipeline.

        Args:
            request_id: Request ID for tracking in the tokenizer worker.
            prompt: Text prompt to tokenize.

        Returns:
            List of token IDs.
        """
        return self._tokenizer_client.tokenize(request_id, prompt)

    def _tokenize_prompts(self, request_ids: list[str], prompts: list[str]) -> list[list[int]]:
        """Tokenize a batch of prompts, in order, through the worker pipeline.

        One prompt goes through :meth:`_tokenize_prompt`. Several go to the worker as batched requests, so a
        ``generate`` call of many long prompts pays a few round trips and one parallel encode instead of one serial
        round trip per prompt; each prompt's ids equal those of its own :meth:`_tokenize_prompt` call.

        Args:
            request_ids: Request IDs, aligned with ``prompts``.
            prompts: Text prompts.

        Returns:
            One token-id list per prompt.
        """
        if len(prompts) == 1:
            return [self._tokenize_prompt(request_ids[0], prompts[0])]
        return self._tokenizer_client.tokenize_batch(list(prompts))

    @staticmethod
    def _compute_snapshot_delta_text(current_text: str, previous_text: str, fallback_delta: str) -> str:
        """Compute a safe streaming delta from accumulated text snapshots.

        Prefer exact prefix-diff semantics and avoid replaying stale fallback
        chunks when text has not advanced. If prefix alignment is lost, attempt
        suffix-prefix overlap recovery before falling back.

        Args:
            current_text: New accumulated text snapshot.
            previous_text: Accumulated text snapshot recorded at the
                previous yield.
            fallback_delta: Delta to surface when prefix alignment cannot
                be re-established between the two snapshots.

        Returns:
            Delta string safe to emit to the streaming consumer
            (guaranteed monotonic with respect to ``previous_text``).
        """
        return compute_stream_delta_text(current_text, previous_text, fallback_delta)

    def _has_active_work(self) -> bool:
        """Whether any request is running, pending, or still tracked."""
        return self.num_running_requests != 0 or self.num_pending_requests != 0 or bool(self._active_requests)

    def _perform_idle_reset(self) -> None:
        """Idle-watchdog reset action: drain via :meth:`pause` then :meth:`resume`."""
        if self.distributed_mode:
            logger.debug("Skipping autonomous IdleMonitor reset in multi-host ZMQ mode.")
            return
        self.pause()
        self.resume()

    def _touch_activity(self) -> None:
        """Mark the engine as active so the idle-reset watchdog re-arms."""
        self._idle_monitor.touch()

    def _start_idle_monitor(self) -> None:
        """Start the idle-reset watchdog (no-op when disabled / already running)."""
        self._idle_monitor.start()

    def _stop_idle_monitor(self) -> None:
        """Stop the idle-reset watchdog thread."""
        self._idle_monitor.stop()

    @property
    def decode_interval_tokens(self) -> int:
        """Streaming decode cadence: decode every N tokens."""
        return self._output_pipeline.decode_interval_tokens

    @decode_interval_tokens.setter
    def decode_interval_tokens(self, value: int) -> None:
        self._output_pipeline.decode_interval_tokens = int(value)

    @property
    def decode_interval_secs(self) -> float:
        """Streaming decode cadence: or decode every N seconds."""
        return self._output_pipeline.decode_interval_secs

    @decode_interval_secs.setter
    def decode_interval_secs(self, value: float) -> None:
        self._output_pipeline.decode_interval_secs = float(value)

    def _schedule_requests_direct(self, scheduler_requests: list[AdmissionRecord]) -> None:
        """Admit requests into the local engine core under the scheduler lock (``n>1`` siblings in one call).

        The raw scheduling primitive: no plane routing, no coalescing. The
        request plane's owner half injects this as its ``scheduler_submit``
        so plane-managed admissions cannot re-enter the plane.

        Args:
            scheduler_requests: Fully-formed :class:`AdmissionRecord` objects.
        """
        with self._scheduler_lock:
            if getattr(self, "_updating_weights", False):
                raise RuntimeError("Cannot admit requests while model weights are being updated")
            self.core.add_requests(list(scheduler_requests))

    def _submit_scheduler_requests(self, scheduler_requests: list[AdmissionRecord]) -> None:
        """Route admission-built requests to whichever scheduler owns this rank.

        Ranks that do not own scheduling (request-plane origins) forward the
        batch to the owner over the plane, blocking on its acknowledgement
        with no engine locks held; local registry state was already
        registered by admission, so the origin renders the returned deltas
        itself. The owner routes its own admissions through the plane's
        coalescing table (identical lockstep admissions from other ranks
        attach to one scheduled request). Single-host ranks enqueue on the
        local scheduler directly.

        Args:
            scheduler_requests: Requests produced by
                :meth:`RequestAdmission.add_request`.
        """
        plane = getattr(self, "_request_plane", None)
        if plane is None:
            self._schedule_requests_direct(scheduler_requests)
        elif plane.owns_scheduling:
            plane.admit_local(scheduler_requests)
        else:
            plane.submit_remote(scheduler_requests)

    def _add_request(
        self,
        request_id: str,
        prompt: str,
        sampling_params: SamplingParams,
        prompt_token_ids: list[int] | None = None,
        tool_parser_request: Any | None = None,
        defer_scheduler_enqueue: bool = False,
        # Vision-language model data (optional)
        pixel_values: Any | None = None,
        image_grid_thw: Any | None = None,
        pixel_values_videos: Any | None = None,
        video_grid_thw: Any | None = None,
        mm_features: list | None = None,
        *,
        track_tool_call_delta_history: bool = True,
        defer_detokenize_until_finish: bool = False,
    ) -> list[AdmissionRecord] | None:
        """Admit a request via :meth:`RequestAdmission.add_request` (see there for details)."""
        if self._registry.output_is_retained(request_id):
            raise ValueError(f"Request {request_id!r} already has an active consumer")
        self._registry.retain_output(request_id)
        try:
            return self._admission.add_request(
                request_id,
                prompt,
                sampling_params,
                prompt_token_ids=prompt_token_ids,
                tool_parser_request=tool_parser_request,
                defer_scheduler_enqueue=defer_scheduler_enqueue,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                mm_features=mm_features,
                track_tool_call_delta_history=track_tool_call_delta_history,
                defer_detokenize_until_finish=defer_detokenize_until_finish,
            )
        except BaseException:
            self._registry.release_output(request_id)
            raise

    def _generate_request_id(self) -> str:
        """Allocate a fresh request id (see :meth:`RequestAdmission.generate_request_id`)."""
        return self._admission.generate_request_id()

    def _prepare_sampling_params_for_request(
        self,
        template: SamplingParams,
        *,
        request_id: str,
        prompt: str,
    ) -> SamplingParams:
        """Clone + finalize sampling params (see :meth:`RequestAdmission.prepare_sampling_params_for_request`)."""
        return self._admission.prepare_sampling_params_for_request(template, request_id=request_id, prompt=prompt)

    # Tool-protocol special tokens are delimiter-wrapped (``<|tool_call>``, ``<tool_response|>``,
    # ``[TOOL_CALLS]``); ordinary vocabulary pieces such as "tool" or "stool" must stay sampleable.
    _TOOL_PROTOCOL_TOKEN_RE = re.compile(
        r"^(?:<[/|｜]*tool(?:[_▁](?:calls?|responses?|results?|outputs?|section|argument|sep|begin|start|end))*[|｜]*>"
        r"|\[/?tool(?:_calls?|_responses?)?\])$",
        re.IGNORECASE,
    )

    def _resolve_tool_protocol_token_ids(self) -> tuple[int, ...]:
        """Return the ids of tool-protocol special tokens in the tokenizer vocabulary.

        The vocabulary scan is O(V), so the result is cached per tokenizer instance.

        Returns:
            Sorted token ids whose text is a delimiter-wrapped tool-protocol token;
            empty when the tokenizer exposes no vocabulary.
        """
        tokenizer = getattr(self, "tokenizer", None)
        if tokenizer is None or not hasattr(tokenizer, "get_vocab"):
            return ()
        cached = getattr(self, "_tool_protocol_token_cache", None)
        if cached is not None and cached[0] is tokenizer:
            return cached[1]
        try:
            vocab = tokenizer.get_vocab()
        except Exception:
            return ()
        pattern = self._TOOL_PROTOCOL_TOKEN_RE
        ids = tuple(
            sorted(int(token_id) for token_text, token_id in vocab.items() if pattern.match(str(token_text)) is not None)
        )
        self._tool_protocol_token_cache = (tokenizer, ids)
        return ids

    def _reasoning_parser_requires_special_tokens(self) -> bool:
        """Whether the active reasoning parser depends on tokenizer special-token delimiters."""
        parser_cls = getattr(self, "_reasoning_parser_class", None)
        tokenizer = getattr(self, "tokenizer", None)
        if parser_cls is None or tokenizer is None:
            return False

        cached = getattr(self, "_reasoning_special_tokens_cache", None)
        if cached is not None and cached[0] is parser_cls and cached[1] is tokenizer:
            return cached[2]

        parser = self._instantiate_reasoning_parser_for_metadata()
        requires = False
        if parser is not None and hasattr(parser, "adjust_request"):
            probe = SimpleNamespace(skip_special_tokens=True)
            try:
                parser.adjust_request(probe)
                if probe.skip_special_tokens is False:
                    requires = True
            except Exception:
                pass

        if not requires:
            delimiters: set[str] = set()
            for candidate in (parser, getattr(parser, "_delegate", None), parser_cls):
                if candidate is None:
                    continue
                for attr in ("start_token", "end_token", "CHANNEL_START", "CHANNEL_END"):
                    val = getattr(candidate, attr, None)
                    if isinstance(val, str) and val:
                        delimiters.add(val)
                for seq_attr in ("reasoning_start_tokens", "reasoning_end_tokens"):
                    vals = getattr(candidate, seq_attr, None)
                    if isinstance(vals, (tuple, list, set, frozenset)):
                        for val in vals:
                            if isinstance(val, str) and val:
                                delimiters.add(val)

            if delimiters:
                special_tokens: set[str] = set()
                all_special = getattr(tokenizer, "all_special_tokens", None)
                if isinstance(all_special, (list, tuple, set, frozenset)):
                    special_tokens.update(str(t) for t in all_special if t)
                added_decoder = getattr(tokenizer, "added_tokens_decoder", None)
                if isinstance(added_decoder, dict):
                    for added_tok in added_decoder.values():
                        if getattr(added_tok, "special", False):
                            content = getattr(added_tok, "content", None)
                            if isinstance(content, str) and content:
                                special_tokens.add(content)
                for delim in delimiters:
                    if delim in special_tokens or any(st and st in delim for st in special_tokens):
                        requires = True
                        break

        self._reasoning_special_tokens_cache = (parser_cls, tokenizer, requires)
        return requires

    def _prepare_chat_sampling_params(
        self,
        sampling_params: SamplingParams | None,
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
    ) -> SamplingParams:
        """Prepare sampling params with tool-token and reasoning-delimiter awareness.

        When no tools are active, tool-related special tokens are suppressed
        via ``logit_bias`` and ``skip_special_tokens`` is enabled unless the
        active reasoning parser relies on special-token delimiters. When tools
        are present, the protocol tokens are left untouched so the model can
        emit tool calls.

        Args:
            sampling_params: Caller-supplied sampling params; ``None``
                produces a fresh :class:`SamplingParams` with engine defaults.
            tools: Tool definitions for the current chat call; presence
                gates whether tool-token suppression is applied.
            tool_choice: Optional ``"auto"`` / ``"none"`` / ``"required"``
                directive (reserved for downstream parsers).

        Returns:
            A fresh :class:`SamplingParams` clone configured for the
            chat-with-tools (or chat-without-tools) regime.
        """
        if sampling_params is None:
            sampling_params = SamplingParams()
        else:
            sampling_params = clone_sampling_params(sampling_params)

        if tools:
            sampling_params.skip_special_tokens = False
            return sampling_params

        tool_token_ids = self._resolve_tool_protocol_token_ids()

        if tool_token_ids:
            merged_logit_bias = dict(sampling_params.logit_bias or {})
            for tid in tool_token_ids:
                merged_logit_bias[tid] = min(float(merged_logit_bias.get(tid, 0.0)), -100.0)
            sampling_params.logit_bias = merged_logit_bias
        sampling_params.skip_special_tokens = not self._reasoning_parser_requires_special_tokens()
        return sampling_params

    @staticmethod
    def _to_python_scalar(value: Any) -> Any:
        """Convert a value to a Python scalar if possible.

        Args:
            value: Value to convert (may be a JAX/numpy array).

        Returns:
            Python scalar if conversion possible, original value otherwise.
        """
        if hasattr(value, "item"):
            try:
                return value.item()
            except Exception:
                pass
        return value

    def _sanitize_metrics_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Sanitize a metrics payload by converting arrays to scalars.

        Args:
            payload: Dictionary of metric values.

        Returns:
            Dictionary with all values converted to Python scalars.
        """
        return {k: self._to_python_scalar(v) for k, v in payload.items()}

    def _kv_cache_metadata(self) -> dict[str, Any]:
        """Get current KV cache configuration metadata.

        Returns:
            Dictionary with cache configuration including max_model_len,
            max_num_seqs, page_size, and executor-specific attributes.
        """
        metadata = getattr(getattr(self.runner, "executor_manager", None), "metadata", None)
        details: dict[str, Any] = {
            "max_model_len": self.runtime_config.max_model_len,
            "max_num_seqs": self.runtime_config.max_num_seqs,
            "page_size": self.cache_config.page_size,
        }
        if metadata is not None:
            for attr in ("num_pages", "page_size", "max_model_length", "hbm_utilization"):
                value = getattr(metadata, attr, None)
                if value is not None:
                    details[attr] = self._to_python_scalar(value)
        return details

    def _record_cache_event(self, event: str, payload: dict[str, Any]) -> None:
        """Record a cache event to the metrics collector.

        Args:
            event: Event name (e.g., "kv_cache_destroyed", "kv_cache_reinitialized").
            payload: Event details dictionary.
        """
        metrics_collector = get_metrics_collector()
        if metrics_collector:
            metrics_collector.record_cache_event(event, payload)

    def _log_cache_event(self, event: str, extra: dict[str, Any] | None = None) -> None:
        """Log a KV cache event with metadata.

        Args:
            event: Event name for logging.
            extra: Additional event details to include.
        """
        payload = self._kv_cache_metadata()
        if extra:
            payload.update(extra)
        sanitized = self._sanitize_metrics_payload(payload)
        self._info("KV cache %s: %s", event, sanitized)
        self._record_cache_event(event, sanitized)

    def _drain_pipeline_workers(self, reason: str) -> None:
        """Drain tokenizer/detokenizer workers with retry logic.

        Args:
            reason: Reason for draining (for logging).
        """
        manager = getattr(self, "_worker_manager", None)
        if not manager:
            return

        max_retries = WORKER_DRAIN_MAX_RETRIES
        retry_delay = WORKER_DRAIN_INITIAL_DELAY

        for attempt in range(max_retries):
            try:
                manager.drain_workers()
                self._info("Drained tokenizer/detokenizer workers (%s)", reason)
                return
            except Exception as e:
                if attempt < max_retries - 1:
                    logger.warning(
                        "Failed to drain workers (attempt %d/%d): %s. Retrying in %.2fs...",
                        attempt + 1,
                        max_retries,
                        e,
                        retry_delay,
                    )
                    time.sleep(retry_delay)
                    retry_delay *= 2  # Exponential backoff
                else:
                    logger.error(
                        "Failed to drain tokenizer/detokenizer workers after %d attempts during %s",
                        max_retries,
                        reason,
                        exc_info=True,
                    )

    def abort_request(self, request_id: str) -> None:
        """Cancel a request and release every resource it holds.

        Atomic abort under all three engine locks (scheduler, request,
        output) so no other thread can observe a half-aborted state. The
        method:

        1. Resolves whether ``request_id`` is the parent or one of the
           ``n>1`` sample children, and gathers the full set of scheduler-
           side ids that must be terminated.
        2. Calls :meth:`EngineCoreDriver.finish_requests` with
           ``FINISHED_ABORTED`` to evict the request rows and free their
           pages.
        3. Marks the parent ``RequestOutput`` (and the appropriate sample
           slot for child aborts) as finished with ``finish_reason="abort"``.
        4. Resets the streaming detokenizer state for each terminated id;
           failures here are absorbed and re-tried later by
           :meth:`_cleanup_detokenizer_state`.
        5. Wakes any thread blocked in :meth:`generate` / :meth:`stream`
           / :meth:`_wait_for_request` so it can observe the new finished
           state.

        Args:
            request_id: Identifier of the request to abort. May be the
                parent id (terminates all sample children) or a child id
                of the form ``"{parent}-{sample_idx}"`` (terminates only
                that sample, marking the parent finished once every sample
                has terminated).

        State on exit: the request is no longer in ``_active_requests``,
        the scheduler has released its row and pages, and the output reflects
        the abort. An active consumer retains its parent wake event and
        terminal output until acknowledgement; otherwise retention applies
        immediately. A best-effort log line records the queue counts.
        """
        # A finished output may still have live scheduler rows or remote
        # subscribers; always run cleanup before deciding which output fields
        # must be preserved.
        plane = getattr(self, "_request_plane", None)
        if plane is not None:
            if plane.owns_scheduling:
                # Detach this caller from any coalesced group it subscribes
                # to; when the group was scheduled under a neutral id and
                # this was its last subscriber, the plane aborts those rows.
                plane.notify_local_abort(request_id)
            else:
                # Origin rank: the scheduled rows live on the owner; tell it
                # to free them, then run the local registry/output cleanup
                # below (the scheduler-side steps no-op — the ids are not
                # scheduled here) so waiters observe the abort immediately.
                plane.notify_abort(request_id)
        detokenizer_reset_ids: set[str] = set()
        parent_request_id = request_id
        sample_index = 0
        metrics_collector = get_metrics_collector()
        before_running = 0
        before_waiting = 0
        after_running = 0
        after_waiting = 0
        abort_ids: set[str] = set()
        rd_present = False
        ro_present = False

        # Acquire all locks atomically to prevent race conditions
        with self._scheduler_lock, self._request_lock, self._output_lock:
            before_running = self.core.num_running
            before_waiting = self.core.num_waiting
            rd = self._active_requests.get(request_id)
            rd_present = rd is not None
            if rd is not None:
                parent_request_id = rd.parent_request_id or request_id
                sample_index = int(rd.sample_index or 0)

            # Resolve scheduler-side IDs to abort (n=1: request_id; n>1: children of parent)
            live_request = self.core.record_of(request_id)
            if live_request is not None:
                abort_ids.add(request_id)
                parent_request_id = live_request.parent_request_id or parent_request_id
                if rd is None:
                    # A finished n>1 child loses its active record before its row is freed; take the
                    # sample slot from the live scheduler row instead of defaulting to sibling 0.
                    sample_index = int(getattr(live_request, "sample_index", 0) or 0)
            abort_ids.update(self.core.children_of(request_id))

            # Terminal output state is independent of scheduler cleanup: a
            # stop-string can finish the output before its row is released.
            current_output = self._request_outputs.get(parent_request_id)
            output_finished = current_output is not None and current_output.finished
            sample_finished = (
                current_output is not None
                and request_id != parent_request_id
                and 0 <= sample_index < len(current_output.outputs)
                and current_output.outputs[sample_index].finish_reason is not None
            )

            if abort_ids:
                self.core.finish_requests(sorted(abort_ids), FINISH_ABORT)
                detokenizer_reset_ids |= abort_ids

            # Registry-side ids to clean up. On request-plane origin ranks the
            # children were scheduled on the owner, so the scheduler yields no
            # ids here — the local registry is the authority for cleanup.
            cleanup_ids = set(abort_ids)
            cleanup_ids.update(
                rid
                for rid, record in self._active_requests.items()
                if getattr(record, "parent_request_id", None) == request_id
            )
            detokenizer_reset_ids |= cleanup_ids

            # Clean up active request tracking (output retention honors max_request_outputs).
            for rid in cleanup_ids:
                self._active_requests.pop(rid, None)
            self._active_requests.pop(parent_request_id, None)
            for rid in cleanup_ids:
                if rid != parent_request_id:
                    self._request_events.pop(rid, None)

            ro = self._request_outputs.get(parent_request_id)
            ro_present = ro is not None
            n_samples = len(ro.outputs) if ro is not None else 0
            if output_finished or sample_finished:
                logger.debug("Preserving finished output for aborted request %s", request_id)
            elif ro is not None:
                if request_id == parent_request_id:
                    ro.finished = True
                    for output in ro.outputs:
                        if output.finish_reason is None:
                            output.finish_reason = "abort"
                    if metrics_collector:
                        metrics_collector.complete_request(parent_request_id, finish_reason="abort")
                else:
                    if 0 <= sample_index < len(ro.outputs):
                        ro.outputs[sample_index].finish_reason = "abort"
                    ro.finished = all(output.finish_reason is not None for output in ro.outputs)
                    if ro.finished and metrics_collector:
                        metrics_collector.complete_request(parent_request_id, finish_reason="abort")
                ro.update_seq += 1
            elif ro is None and rd_present and metrics_collector:
                metrics_collector.complete_request(parent_request_id, finish_reason="abort")

            # Get event while still holding lock (streaming uses parent event)
            ev = self._request_events.get(parent_request_id)
            after_running = self.core.num_running
            after_waiting = self.core.num_waiting

            if not detokenizer_reset_ids and not (output_finished or sample_finished):
                detokenizer_reset_ids.add(request_id)

        # Reset detokenizer state (outside locks to avoid blocking)
        for rid in detokenizer_reset_ids:
            try:
                self._detokenizer_client.reset(rid)
                self._failed_detokenizer_resets.discard(rid)
            except Exception:
                logger.debug("Failed to reset detokenizer state for %s", rid, exc_info=True)
                self._failed_detokenizer_resets.add(rid)

        if len(self._failed_detokenizer_resets) >= self._detokenizer_cleanup_threshold:
            self._cleanup_detokenizer_state()

        registry_for_notify = getattr(self, "_registry", None)
        if registry_for_notify is not None and hasattr(registry_for_notify, "notify_requests_many"):
            registry_for_notify.notify_requests_many((parent_request_id,))
        elif ev:
            ev.set()
        if (
            ro is not None
            and ro.finished
            and registry_for_notify is not None
            and hasattr(registry_for_notify, "mark_finished")
        ):
            registry_for_notify.mark_finished(parent_request_id)
        if registry_for_notify is not None and hasattr(registry_for_notify, "notify_output_change"):
            registry_for_notify.notify_output_change()
        else:
            self._output_event.set()
        if abort_ids:
            logger.warning(
                "Aborted request %s: matched_scheduler_ids=%s parent_request_id=%s "
                "scheduler_before(run=%s,wait=%s) scheduler_after(run=%s,wait=%s)",
                request_id,
                len(abort_ids),
                parent_request_id,
                before_running,
                before_waiting,
                after_running,
                after_waiting,
            )
        elif output_finished or sample_finished:
            # Repeat/late abort of an already finished request (e.g. an abandoned stream's retry).
            logger.debug("Abort for already finished request %s; nothing left to cancel", request_id)
        else:
            logger.warning(
                "Abort requested for %s but no live scheduler requests matched. "
                "parent_request_id=%s active_request_present=%s output_present=%s "
                "scheduler_before(run=%s,wait=%s) scheduler_after(run=%s,wait=%s)",
                request_id,
                parent_request_id,
                rd_present,
                ro_present,
                before_running,
                before_waiting,
                after_running,
                after_waiting,
            )
        log_metrics_summary()
        registry = getattr(self, "_registry", None)
        if ro is not None and ro.finished and (registry is None or not registry.output_is_retained(parent_request_id)):
            with self._output_lock:
                history = getattr(ro, "tool_call_delta_history", None)
                if isinstance(history, list):
                    history.clear()
            with self._request_lock:
                self._request_events.pop(parent_request_id, None)
                if registry is not None and hasattr(registry, "async_waiters"):
                    registry.async_waiters.pop(parent_request_id, None)
                if registry is not None and hasattr(registry, "finish_events"):
                    registry.finish_events.pop(parent_request_id, None)
                if n_samples > 1:
                    for sample_idx in range(n_samples):
                        self._request_events.pop(f"{parent_request_id}-{sample_idx}", None)
            if self._max_request_outputs is not None:
                with self._output_lock:
                    self._track_finished_output(parent_request_id)

    def _cleanup_detokenizer_state(self) -> None:
        """Attempt to clean up failed detokenizer states.

        Retries resetting detokenizer state for all tracked failed requests.
        Clears successfully reset requests from the tracking set.
        """
        if not self._failed_detokenizer_resets:
            return

        self._info(
            "Attempting to clean up %d failed detokenizer states",
            len(self._failed_detokenizer_resets),
        )

        successfully_reset = set()
        for request_id in list(self._failed_detokenizer_resets):
            try:
                self._detokenizer_client.reset(request_id)
                successfully_reset.add(request_id)
            except Exception:
                # Still failing, keep in set
                pass

        self._failed_detokenizer_resets -= successfully_reset

        if successfully_reset:
            self._info("Successfully cleaned up %d detokenizer states", len(successfully_reset))
        if self._failed_detokenizer_resets:
            logger.warning(
                "%d detokenizer states still failed to reset",
                len(self._failed_detokenizer_resets),
            )

    @property
    def num_pending_requests(self) -> int:
        """Number of requests admitted to the scheduler but not yet running.

        Acquires the scheduler lock to take a consistent snapshot of
        the engine core's waiting queues. Surfaced for monitoring dashboards and the
        idle-reset watchdog (which only frees state when both pending and
        running counts are zero).

        Returns:
            Length of the scheduler's waiting queue at this instant.
        """
        with self._scheduler_lock:
            return self.core.num_waiting

    @property
    def num_running_requests(self) -> int:
        """Number of requests currently holding KV pages and being decoded.

        Mirrors :attr:`num_pending_requests` but reads
        the engine core's running requests. The two together represent the engine's
        in-flight workload — both must drop to zero before
        :meth:`update_model_weights` or :meth:`release_model_state` will
        proceed.

        Returns:
            Length of the scheduler's running queue at this instant.
        """
        with self._scheduler_lock:
            return self.core.num_running

    def prefix_snapshot_stats(self) -> dict[str, int] | None:
        """Recurrent prefix-snapshot counters summed over data-parallel ranks (see
        :meth:`EngineCoreDriver.snapshot_stats`); ``None`` when the engine keeps no snapshots.
        """
        with self._scheduler_lock:
            return self.core.snapshot_stats()

    @staticmethod
    def _is_nonrecoverable_scheduler_error(exc: BaseException) -> bool:
        """Decide whether a scheduler exception should bypass the retry budget.

        Most exceptions are absorbed up to ``MAX_CONSECUTIVE_SCHEDULER_ERRORS``
        retries, since a transient failure (rate-limited HBM allocator, a
        flaky tokenizer worker, etc.) often clears on the next iteration.
        Some failures, however, leave the engine in an inconsistent state
        that the next iteration will only worsen — for instance a DP-local
        page-table invariant violation indicates the scheduler and runner
        disagree on which DP shard owns a request, and retrying drives
        further pages onto the wrong shard. Those flavours are matched here
        and force an immediate abort via
        :meth:`_abort_scheduler_due_to_error`.

        Args:
            exc: Exception raised by the scheduler loop body.

        Returns:
            ``True`` for failures that should *not* be retried (currently:
            ``ValueError`` whose message contains
            ``"Non-DP-local page IDs detected"`` or ``"Distributed step
            synchronization failure"``); ``False`` otherwise.
        """
        from .distributed.coordinator import StepCoordinationError

        if isinstance(exc, StepCoordinationError):
            return True
        if type(exc).__name__ == "InvariantError" and type(exc).__module__.startswith("surgecore"):
            return True
        msg = str(exc)
        return isinstance(exc, ValueError) and (
            "Non-DP-local page IDs detected" in msg or "Distributed step synchronization failure" in msg
        )

    @staticmethod
    def _model_overrides_esurge_graphdef(model: EasyDeLBaseModule) -> bool:
        """Whether the model class supplies its own ``esurge_graphdef`` override.

        Some wrapper models (e.g. embedding-augmented LMs) cannot be
        rebuilt by eSurge's default ``_esurge_graphdef_from_graphdef``
        because their construction depends on runtime state that no longer
        exists at hot-swap time. They opt out by exposing a class-level
        ``esurge_graphdef`` attribute / property; weight-update logic
        consults this flag to decide whether to delegate eSurge graph
        construction to the underlying compatible model instead.

        Args:
            model: Loaded EasyDeL module to inspect.

        Returns:
            ``True`` iff the model's *class* (not the instance) has an
            ``esurge_graphdef`` entry in its dict — checking the class is
            important because most concrete models inherit a default that
            should not register as an override.
        """
        from easydel.infra.mixins.generation import EasyGenerationMixin

        cls = type(model)
        for attr in ("esurge_graphdef", "esurge_compatible_model", "get_esurge_compatible_model"):
            resolved = getattr(cls, attr, None)
            if resolved is not None and resolved is not getattr(EasyGenerationMixin, attr, None):
                return True
        return False

    @classmethod
    def _split_graph_components_for_weight_update(cls, model: EasyDeLBaseModule):
        """Run :meth:`split_module` on the right model for an eSurge hot-swap.

        Engines that wrap their model in a non-eSurge-compatible class need
        their ``esurge_compatible_model`` (the inner LM that actually carries
        the executable graph) split, not the wrapper. This helper resolves
        the correct module, calls ``split_module()`` on it, and returns the
        full split tuple along with the resolved module so callers don't
        have to repeat the wrapper-detection logic.

        Args:
            model: Wrapped or bare module supplied to :meth:`update_model_weights`.

        Returns:
            Tuple ``(split_model, graphdef, graphstate, graphother)`` where
            ``split_model`` is either ``model.esurge_compatible_model``
            (when the wrapper opts out via :meth:`_model_overrides_esurge_graphdef`)
            or ``model`` itself, and the remaining three are the components
            produced by :meth:`split_module` on that module.
        """
        split_model = model
        if cls._model_overrides_esurge_graphdef(model):
            try:
                split_model = model.esurge_compatible_model
            except Exception:
                split_model = model
        split_graphdef, split_graphstate, split_graphother = split_model.split_module()
        return split_model, split_graphdef, split_graphstate, split_graphother

    def _apply_parser_stop_requests_locked(self, stop_string_finishes: dict[str, str]) -> None:
        """Apply parser-detected stop strings while the scheduler lock is held.

        Text parsing runs on the output worker, not on the generation thread.
        When that worker discovers a stop string it must still tell the
        scheduler to free the request, but it should never grab
        ``_scheduler_lock`` itself. The worker enqueues a tiny stop-signal
        packet and the generation loop drains it at scheduler-safe points.

        Args:
            stop_string_finishes: Mapping from request id to matched stop
                string. The caller must hold ``_scheduler_lock``.
        """
        if not stop_string_finishes:
            return
        for rid, stop_reason in stop_string_finishes.items():
            record = self.core.record_of(rid)
            if record is not None:
                record.stop_reason = stop_reason
        self.core.finish_requests(list(stop_string_finishes), FINISH_STOP)

    def _enqueue_parser_stop_requests(self, stop_string_finishes: dict[str, str]) -> None:
        """Queue parser-detected stop strings for the generation thread.

        This is intentionally non-blocking with respect to ``_scheduler_lock``.
        It keeps reasoning/tool/stop-string parsing from contending with the
        scheduler loop. Lightweight tests that do not define
        ``_parser_stop_queue`` fall back to the old inline behaviour.

        Args:
            stop_string_finishes: Mapping from request id to the matched
                stop string; routed either onto ``_parser_stop_queue``
                (when present) or applied inline under ``_scheduler_lock``.
        """
        if not stop_string_finishes:
            return
        plane = getattr(self, "_request_plane", None)
        if plane is not None:
            if plane.owns_scheduling:
                # Coalesced groups scheduled under neutral ids (remote-first
                # attach) need their local sample ids mapped back onto the
                # scheduler's ids; everything else passes through unchanged.
                stop_string_finishes = plane.translate_local_stop_hits(stop_string_finishes)
            else:
                # Origin rank: the request is scheduled on the owner; forward
                # the stop hit so the owner frees the rows. Any locally-owned
                # rest (none today on origin ranks) falls through below.
                stop_string_finishes = plane.forward_stop_hits(stop_string_finishes)
                if not stop_string_finishes:
                    return
        stop_queue = getattr(self, "_parser_stop_queue", None)
        if stop_queue is None:
            with self._scheduler_lock:
                self._apply_parser_stop_requests_locked(dict(stop_string_finishes))
            return
        stop_queue.put(dict(stop_string_finishes))

    def _drain_parser_stop_requests_locked(self) -> None:
        """Drain queued parser stop signals on the generation thread.

        Called immediately before ``core.schedule()`` while
        ``_scheduler_lock`` is already held. Merging all currently queued
        packets keeps the scheduler transition tiny and deterministic.
        """
        stop_queue = getattr(self, "_parser_stop_queue", None)
        if stop_queue is None:
            return
        merged: dict[str, str] = {}
        while True:
            try:
                merged.update(stop_queue.get_nowait())
            except queue.Empty:
                break
        self._apply_parser_stop_requests_locked(merged)

    @classmethod
    def _resolve_graphdef_for_weight_update(cls, model: EasyDeLBaseModule, split_graphdef=None):
        """Resolve the graphdef to use for a model-weight refresh.

        Some wrapper types override ``esurge_graphdef`` to delegate eSurge graph
        construction to an underlying base LM because the wrapper itself cannot
        be lazily rebuilt from config. Respect that override instead of forcing
        ``_esurge_graphdef_from_graphdef(...)`` on the wrapper graphdef.
        """
        if cls._model_overrides_esurge_graphdef(model):
            try:
                compatible_model = model.esurge_compatible_model
            except Exception:
                compatible_model = None
            if compatible_model is not None:
                return split_graphdef if split_graphdef is not None else compatible_model.graphdef
            return model.esurge_graphdef

        base_graphdef = split_graphdef if split_graphdef is not None else model.graphdef
        return model._esurge_graphdef_from_graphdef(base_graphdef)

    def _abort_scheduler_due_to_error(self, exc: BaseException) -> None:
        """Record a fatal scheduler error and wake all waiting callers.

        Args:
            exc: The exception that caused the scheduler failure.

        Note:
            This method records the exception and traceback, stops the scheduler,
            and signals all waiting events so that blocking calls (generate/stream/chat)
            can raise the error immediately.
        """
        # Record the failure so waiting callers can raise immediately.
        with self._request_lock:
            self._scheduler_exception = exc
            self._scheduler_exception_tb = traceback.format_exc()

        # Stop the scheduler and wake up any waiters (generate/stream/chat).
        self._scheduler_running = False
        registry = getattr(self, "_registry", None)
        if registry is not None and hasattr(registry, "signal_all"):
            registry.signal_all()
        else:
            self._output_event.set()
            with self._request_lock:
                events = list(self._request_events.values())
            for ev in events:
                ev.set()

    def _raise_if_scheduler_failed(self) -> None:
        """Check for scheduler failure and raise if one occurred.

        Raises:
            RuntimeError: If the scheduler encountered a fatal error, with
                the original exception and traceback included.
        """
        exc = self._scheduler_exception
        if exc is None:
            # No crash, but check for heartbeat staleness (possible hang).
            self._check_scheduler_heartbeat()
            return
        tb = self._scheduler_exception_tb
        if tb:
            raise RuntimeError(f"eSurge scheduler crashed: {exc}\n{tb}") from exc
        raise RuntimeError(f"eSurge scheduler crashed: {exc}") from exc

    def _install_signal_diagnostics(self) -> None:
        """Install signal handlers that log engine state before exit.

        Registers handlers for SIGTERM to dump scheduler/request state before
        the process is killed without acquiring locks or retaining a strong
        reference to ``self``.
        """
        engine_ref = weakref.ref(self)

        def _dump_state(signum, frame):
            """Async-signal-safe diagnostic dump that never blocks on locks."""
            del frame
            sig_name = signal.Signals(signum).name if hasattr(signal, "Signals") else str(signum)
            engine = engine_ref()
            if engine is None:
                msg = f"eSurge received signal {sig_name} (engine already finalized)\n"
            else:
                try:
                    running: Any = "<locked>"
                    pending: Any = "<locked>"
                    lock = getattr(engine, "_scheduler_lock", None)
                    core = getattr(engine, "core", None)
                    if lock is not None and core is not None and lock.acquire(blocking=False):
                        try:
                            counts = core.counts()
                            running = int(counts[0])
                            pending = int(counts[1])
                        except Exception:
                            running = "?"
                            pending = "?"
                        finally:
                            lock.release()
                    sched_alive = getattr(engine, "_scheduler_running", "?")
                    heartbeat = getattr(engine, "_scheduler_heartbeat", None)
                    hb_age = f"{time.monotonic() - heartbeat:.1f}s ago" if heartbeat else "never"
                    msg = (
                        f"CRITICAL: eSurge received signal {sig_name} — dumping state before exit: "
                        f"scheduler_running={sched_alive} running_reqs={running} pending_reqs={pending} "
                        f"last_heartbeat={hb_age}\n"
                    )
                except Exception:
                    msg = f"CRITICAL: eSurge received signal {sig_name} (state dump failed)\n"
            try:
                os.write(2, msg.encode("utf-8", errors="replace"))
            except OSError:
                pass
            # Re-raise with default handler so the process actually terminates.
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)

        installed = getattr(self, "_installed_signal_handlers", None)
        if installed is None:
            installed = {}
            self._installed_signal_handlers = installed

        for sig in (signal.SIGTERM,):
            try:
                prev = signal.getsignal(sig)
                # Only install if the current handler is the default.
                if prev in (signal.SIG_DFL, None):
                    signal.signal(sig, _dump_state)
                    installed[sig] = _dump_state
            except (OSError, ValueError):
                pass  # Not main thread or signal not available

    def _uninstall_signal_diagnostics(self) -> None:
        """Restore SIG_DFL for any diagnostic signal handlers owned by this engine."""
        installed = getattr(self, "_installed_signal_handlers", None)
        if not installed:
            return
        for sig, handler in list(installed.items()):
            try:
                if signal.getsignal(sig) is handler:
                    signal.signal(sig, signal.SIG_DFL)
            except (OSError, ValueError):
                pass
            installed.pop(sig, None)

    def _update_scheduler_heartbeat(self) -> None:
        """Stamp the scheduler-loop progress watermark with the current monotonic time.

        Called twice per iteration of the scheduler loop (once after
        ``schedule()`` lands, once after ``commit()`` lands)
        so :meth:`_check_scheduler_heartbeat` can distinguish a hung loop
        from one that is busy on a long step.
        """
        self._scheduler_heartbeat = time.monotonic()

    def _check_scheduler_heartbeat(self) -> None:
        """Emit a WARNING when the scheduler heartbeat is staler than the threshold.

        Polled from :meth:`_raise_if_scheduler_failed` (which is invoked
        on every poll of :meth:`generate` / :meth:`stream`). Compares the
        last heartbeat against
        :data:`_SCHEDULER_HEARTBEAT_WARN_S`; when stale, logs at WARNING
        with the age and rate-limits subsequent warnings to one per
        :data:`_SCHEDULER_HEARTBEAT_WARN_INTERVAL_S` so a hang doesn't
        flood the logs. No-op when the scheduler isn't running or no
        heartbeat has been recorded yet.
        """
        if not getattr(self, "_scheduler_running", False):
            return
        heartbeat = getattr(self, "_scheduler_heartbeat", None)
        if heartbeat is None:
            return
        now = time.monotonic()
        age = now - heartbeat
        if age > _SCHEDULER_HEARTBEAT_WARN_S:
            last_warn = getattr(self, "_scheduler_heartbeat_last_warn", 0.0)
            if now - last_warn < _SCHEDULER_HEARTBEAT_WARN_INTERVAL_S:
                return
            self._scheduler_heartbeat_last_warn = now
            logger.warning(
                "Scheduler heartbeat stale: last update %.1fs ago (threshold=%.0fs). Possible hang or deadlock.",
                age,
                _SCHEDULER_HEARTBEAT_WARN_S,
            )

    def _release_output_consumer(self, request_id: str) -> None:
        """Acknowledge a result, or cancel it if its consumer exits early."""
        registry = getattr(self, "_registry", None)
        if registry is None or not registry.output_is_retained(request_id):
            return
        registry.release_output(request_id)
        with self._output_lock:
            output = registry.outputs.get(request_id)
            if output is None:
                return
            history = getattr(output, "tool_call_delta_history", None)
            if isinstance(history, list):
                history.clear()
            finished = bool(output.finished)
            n_outputs = len(output.outputs)
        if not finished:
            self.abort_request(request_id)
            return
        with self._request_lock:
            self._request_events.pop(request_id, None)
            if hasattr(registry, "async_waiters"):
                registry.async_waiters.pop(request_id, None)
            if hasattr(registry, "finish_events"):
                registry.finish_events.pop(request_id, None)
            for index in range(n_outputs):
                self._request_events.pop(f"{request_id}-{index}", None)
        registry.track_finished(request_id)

    def _track_finished_output(self, request_id: str) -> None:
        """Track and evict completed RequestOutput objects to cap memory usage.

        Manages the finished request history using a FIFO eviction policy.
        When the number of retained outputs exceeds max_request_outputs,
        the oldest outputs are removed to free memory.

        Args:
            request_id: ID of the request that just finished.
        """
        with self._output_lock:
            output = self._registry.outputs.get(request_id)
            if output is not None:
                history = getattr(output, "tool_call_delta_history", None)
                if isinstance(history, list):
                    history.clear()
        self._registry.release_output(request_id)
        self._registry.track_finished(request_id)

    def _on_output_worker_fatal(self, exc: BaseException, tb: str) -> None:
        """Record an output-worker failure and wake every blocked caller.

        Runs on the output-worker thread. Records the exception on
        ``self._scheduler_exception``, flips ``_scheduler_running`` off, and
        wakes every blocked request event plus the global output event so
        generate/stream callers exit their wait loops with the captured
        traceback rather than hanging.

        Args:
            exc: The exception raised inside output processing.
            tb: Its formatted traceback.
        """
        self._scheduler_exception = exc
        self._scheduler_exception_tb = tb
        self._scheduler_running = False
        self._registry.signal_all()

    def _run_worker_replay_loop(self) -> None:
        """Body of the ZMQ worker replay thread.

        Replays the leader's step stream until Shutdown/stop; any failure is
        recorded on the engine's crash-state fields and wakes every blocked
        caller so the process dies loudly instead of desyncing silently.
        """
        try:
            self._step_coordinator.run_worker_loop(self._worker_stop_event)
        except Exception as exc:
            traceback.print_exc()
            logger.critical("Worker replay loop failed: %s", exc)
            self._scheduler_exception = exc
            self._scheduler_exception_tb = traceback.format_exc()
            self._registry.signal_all()

    def _stop_worker_replay_loop(self) -> bool:
        """Cooperatively stop the ZMQ worker replay thread, if running.

        Returns:
            ``True`` if a worker replay thread was present (running or exited),
            else ``False``.
        """
        stop_event = getattr(self, "_worker_stop_event", None)
        thread = getattr(self, "_worker_replay_thread", None)
        if stop_event is None or thread is None:
            return False
        plane = getattr(self, "_request_plane", None)
        if plane is not None and not plane.owns_scheduling:
            # The replay thread is the origin's receive path; admissions
            # blocked on owner acks can never complete once it stops.
            plane.fail_pending("worker replay loop stopped")
        stop_event.set()
        if thread.is_alive():
            thread.join(timeout=5.0)
            if thread.is_alive():
                logger.warning("Worker replay thread did not stop gracefully")
                return True
        if getattr(self, "_worker_replay_thread", None) is thread:
            self._worker_replay_thread = None
        return True

    def _reset_or_reconcile_core_for_kv_cache(self, *, reason: str) -> None:
        """Invalidate EngineCore prefix cache and rebuild ``self.core`` if ``num_pages`` changed.

        Called whenever KV cache buffers are destroyed or re-allocated (e.g.
        ``pause()``, ``resume()``, ``initiate()``) so subsequent requests never
        get phantom prefix-cache hits against zeroed KV pages / dropped
        recurrent snapshots, and so PP HBM-OOM ``num_pages`` shrinks never
        desync ``self.core``'s page pool from the runner.
        """
        core = getattr(self, "core", None)
        if core is None:
            return
        with self._scheduler_lock:
            runner_metadata = getattr(getattr(self, "runner", None), "metadata", None)
            runner_num_pages = getattr(runner_metadata, "num_pages", None)
            core_num_pages = getattr(core, "num_pages", None)
            if (
                runner_num_pages is not None
                and core_num_pages is not None
                and int(runner_num_pages) != int(core_num_pages)
            ):
                logger.info(
                    "Rebuilding EngineCoreDriver (%s): runner num_pages changed (%s -> %s).",
                    reason,
                    core_num_pages,
                    runner_num_pages,
                )
                if hasattr(core, "shutdown"):
                    try:
                        core.shutdown()
                    except Exception:
                        logger.debug("EngineCoreDriver shutdown failed during %s rebuild", reason, exc_info=True)
                self.core = self._build_core()
                return
            if hasattr(core, "reset_prefix_cache"):
                core.reset_prefix_cache()

    def _start_engine_output_worker(self) -> None:
        """Start the background parser/output worker.

        The scheduler loop is the hot generation path. It should apply model
        tokens to scheduler state and immediately return to launching work.
        Detokenization, reasoning/tool parsing, stream-delta assembly, and
        request-event wakeups are handled by the :class:`OutputPipeline`
        worker so output processing overlaps the next device step while
        preserving per-token ordering.
        """
        self._output_pipeline.start()

    def _enqueue_engine_outputs(self, engine_outputs) -> None:
        """Queue engine outputs for asynchronous parsing, or process inline.

        When this rank owns scheduling for remote origins, the bundle is
        also teed to the request plane (one bool read plus one queue put on
        the hot path) so origins receive their raw token deltas.

        Args:
            engine_outputs: Engine-core output bundle from
                ``EngineCoreDriver.commit``.
        """
        plane = getattr(self, "_request_plane", None)
        if plane is not None and plane.owns_scheduling and plane.needs_tee:
            plane.tee_outputs(engine_outputs)
        # Propagate any pre-token preemptions (freed KV) ahead of the step's outputs so
        # OutputPipeline clears stale pre-token oldest_kv_weight_version before new tokens land.
        core = getattr(self, "core", None)
        drain_preempted = getattr(core, "drain_preempted_kv_requests", None)
        if callable(drain_preempted):
            preempted_kv = drain_preempted()
            if preempted_kv:
                clear_kv = getattr(self._output_pipeline, "clear_kv_versions", None)
                if callable(clear_kv):
                    clear_kv(preempted_kv)
        # Every weight install happens while no step is in flight (the loop is stopped, or the swap runs between
        # steps on the loop thread after draining), so the version read here is the one whose weights ran the
        # forward that produced these tokens, including steps harvested one iteration late under overlap.
        self._output_pipeline.submit(engine_outputs, weight_version=int(getattr(self, "_weight_version", 0)))

    def _stop_engine_output_worker(self) -> None:
        """Drain and stop the asynchronous parser/output worker."""
        self._output_pipeline.stop()

    def initiate(self) -> None:
        """Start (or wake) the background scheduler so requests can flow.

        Two flavours of behaviour, decided by the step coordinator:

        * **Worker rank** (``coordination="zmq"``) — connects to the leader,
          ensures KV pages are allocated, and spawns the replay thread that
          executes the leader's step stream; no scheduler thread is spawned
          because the leader owns scheduling.
        * **Leader rank or single-host** — re-allocates KV pages if they
          were previously destroyed, clears any prior crash state,
          installs SIGTERM diagnostics, and constructs + starts an
          :class:`EngineLoop` that runs the main control loop on a daemon
          thread.

        The scheduler-loop body itself comes in two shapes depending on
        ``runtime_config.overlap_execution`` — see
        :meth:`EngineLoop._run_sync` and :meth:`EngineLoop._run_overlap`.

        State on exit: ``_scheduler_running=True``, idle monitor armed,
        ``_paused=False``. No-op if the loop is already running.
        """
        if getattr(self, "_closed", False):
            raise RuntimeError("Cannot initiate a closed eSurge engine.")
        # Before any loop starts and outside the scheduler lock (the collection may run finalizers).
        self._freeze_startup_heap()
        with self._scheduler_lock:
            step_coordinator = getattr(self, "_step_coordinator", None)
            if step_coordinator is not None and not step_coordinator.is_leader:
                # ZMQ worker rank: no scheduler thread; a dedicated replay
                # thread executes the leader's step stream so device dispatch
                # order matches the leader's call order exactly.
                if self.runner.executor_manager.kv_pages is None:
                    self.runner.initialize_kv_cache()
                    self._kv_cache_valid = True
                    self._reset_or_reconcile_core_for_kv_cache(reason="initiate")
                replay_thread = getattr(self, "_worker_replay_thread", None)
                if replay_thread is not None and replay_thread.is_alive():
                    self._info("Worker replay loop is already running")
                    return
                self._ensure_pipeline_workers_started()
                step_coordinator.start()
                self._scheduler_exception = None
                self._scheduler_exception_tb = None
                self._scheduler_running = False
                # Worker ranks render remotely-admitted request outputs
                # locally (request plane), so they need the output worker too.
                self._start_engine_output_worker()
                self._worker_stop_event.clear()
                self._worker_replay_thread = threading.Thread(
                    target=self._run_worker_replay_loop,
                    name="eSurgeWorkerReplay",
                    daemon=True,
                )
                self._worker_replay_thread.start()
                self._touch_activity()
                self._start_idle_monitor()
                self._paused = False
                self._info("Distributed worker replay loop is running (scheduler loop disabled).")
                return

            if self._scheduler_running:
                self._info("Scheduler loop is already running")
                return

            self._ensure_pipeline_workers_started()

            if self.runner.executor_manager.kv_pages is None:
                self.runner.initialize_kv_cache()
                self._kv_cache_valid = True
                self._reset_or_reconcile_core_for_kv_cache(reason="initiate")

            if step_coordinator is not None:
                # Leader (or single host, where this is a no-op): block until
                # every worker rank has connected and finished initializing.
                # If a caller explicitly kept the coordinator alive across a
                # pause (shutdown_coordinator=False), fail fast on any worker
                # loss instead of resetting mid-handshake.
                step_coordinator.start()
                if hasattr(step_coordinator, "check_health"):
                    step_coordinator.check_health()

            request_plane = getattr(self, "_request_plane", None)
            if request_plane is not None and request_plane.owns_scheduling:
                request_plane.ensure_started()

            self._start_engine_output_worker()

            self._scheduler_exception = None
            self._scheduler_exception_tb = None
            self._scheduler_heartbeat = None

            # Install signal diagnostics (best-effort, main thread only).
            try:
                self._install_signal_diagnostics()
            except Exception:
                pass

            self._engine_loop = EngineLoop(
                core=self.core,
                runner=self.runner,
                coordinator=step_coordinator,
                scheduler_lock=self._scheduler_lock,
                emit_outputs=self._enqueue_engine_outputs,
                drain_parser_stops=self._drain_parser_stop_requests_locked,
                on_fatal=self._abort_scheduler_due_to_error,
                on_stopped=self._registry.signal_all,
                heartbeat=self._update_scheduler_heartbeat,
                handle_profiling_step=self._handle_profiling_step,
                is_nonrecoverable=self._is_nonrecoverable_scheduler_error,
                overlap_execution=bool(self.runtime_config.overlap_execution),
                async_scheduling=bool(self.runtime_config.async_scheduling),
                runner_verbose=bool(getattr(self.runtime_config, "runner_verbose", False)),
                info=self._info,
            )
            self._engine_loop.start()
            self._info("Background scheduler initiated")
            self._touch_activity()
            self._start_idle_monitor()
            self._paused = False

    def _stop_monitoring_best_effort(self) -> None:
        """Stop active monitoring resources without failing engine teardown."""
        monitoring = getattr(self, "_monitoring", None)
        if monitoring is not None and (
            getattr(monitoring, "monitoring_active", False) or getattr(monitoring, "has_active_resources", False)
        ):
            try:
                self.stop_monitoring()
            except Exception:
                logger.debug("Monitoring stop encountered an error", exc_info=True)

    def _stop_pipeline_workers_best_effort(self) -> None:
        """Stop owned tokenizer/detokenizer workers without failing engine teardown."""
        worker_manager = getattr(self, "_worker_manager", None)
        if worker_manager is not None and hasattr(worker_manager, "shutdown"):
            try:
                worker_manager.shutdown()
            except Exception:
                logger.debug("Worker manager shutdown encountered an error", exc_info=True)
            if hasattr(self, "_tokenizer_endpoint"):
                self._tokenizer_endpoint = getattr(worker_manager, "tokenizer_endpoint", None)

    def _ensure_pipeline_workers_started(self) -> None:
        """Restart tokenizer/detokenizer workers if a prior :meth:`terminate` shut them down."""
        worker_manager = getattr(self, "_worker_manager", None)
        if worker_manager is None or not callable(getattr(worker_manager, "start", None)):
            return
        if getattr(worker_manager, "is_running", True):
            return
        worker_config = getattr(self, "worker_config", None)
        detokenizer_max_states = (
            int(worker_config.detokenizer_max_states)
            if worker_config is not None and getattr(worker_config, "detokenizer_max_states", None) is not None
            else 1024
        )
        tokenizer_endpoint = getattr(self, "_configured_tokenizer_endpoint", None)
        tokenizer_client, detokenizer_client = worker_manager.start(
            detokenizer_max_states=detokenizer_max_states,
            tokenizer_endpoint=tokenizer_endpoint,
        )
        self._tokenizer_client = tokenizer_client
        self._detokenizer_client = detokenizer_client
        self._tokenizer_endpoint = worker_manager.tokenizer_endpoint
        admission = getattr(self, "_admission", None)
        if admission is not None:
            admission._tokenizer_client = tokenizer_client
        output_pipeline = getattr(self, "_output_pipeline", None)
        if output_pipeline is not None:
            output_pipeline._detokenizer_client = detokenizer_client

    def terminate(
        self,
        *,
        shutdown_coordinator: bool = True,
        stop_monitoring: bool = True,
        stop_workers: bool = True,
    ) -> None:
        """Tear down the scheduler loop (or worker replay loop) and release subordinate resources.

        Engine-stop path. Steps:

        1. Stop the idle-reset watchdog so it cannot fire mid-shutdown.
        2. Stop any ZMQ worker replay thread, and ask the :class:`EngineLoop`
           to stop under ``_scheduler_lock``, then release the lock before
           joining its thread. The release is important because the scheduler
           may need the same lock to apply the final runner output before it
           can exit.
        3. If a profiler trace is active, stop it via
           :meth:`stop_profiling` (best-effort; failures are demoted to
           DEBUG). When ``stop_monitoring`` is ``True``, also stop and flush
           active monitoring resources (including Eyvan tracking).
        4. Forward to :meth:`eSurgeRunner.shutdown` so resident PP-stage
           worker threads inside the :class:`ModelStepExecutor` are
           joined.
        5. Optionally shut down the step coordinator (skipped during leader
           ``pause()`` so worker ranks stay alive across pause/resume).
        6. Clear runner buffers via :meth:`_reset_runner_state_if_idle`
           when the engine is genuinely idle, so a subsequent
           :meth:`initiate` starts from a clean slate.
        7. When ``stop_workers`` is ``True``, shut down ``_worker_manager``
           so the owned tokenizer subprocess is terminated and reaped (with
           zero leaked child PIDs) and native detokenizer state is released;
           a subsequent :meth:`initiate` transparently restarts them.

        Args:
            shutdown_coordinator: When ``True`` (default), shut down the step
                coordinator and request plane. Pass ``False`` during leader
                ``pause()`` so ZMQ workers are not killed by a ``Shutdown``
                broadcast.
            stop_monitoring: When ``True`` (default), stop and flush active
                monitoring services (Prometheus/Grafana/Eyvan/console).
                :meth:`pause` passes ``False`` so monitoring survives
                pause/resume cycles.
            stop_workers: When ``True`` (default), shut down the tokenizer
                worker subprocess and native detokenizer so terminating an
                engine leaves no orphaned child processes. :meth:`pause` and
                :meth:`update_model_weights` pass ``False`` so pipeline
                workers stay warm across pause/resume and weight updates.

        State on exit: the scheduler / replay thread is gone, the runner has
        no in-flight state, no background timers are active, and (when
        ``stop_workers`` is ``True``) no owned tokenizer subprocess remains.
        Idempotent — calling it on an already-terminated engine logs an info
        line and returns.
        """
        self._stop_idle_monitor()
        worker_was_running = self._stop_worker_replay_loop()
        self._drop_heap_freeze()
        engine_loop: EngineLoop | None = None
        early_return = False
        with self._scheduler_lock:
            scheduler_was_running = bool(self._scheduler_running)
            if not scheduler_was_running:
                self._stop_engine_output_worker()
                if not worker_was_running:
                    early_return = True
            else:
                self._info("Stopping background scheduler loop...")
                engine_loop = self._engine_loop
                self._scheduler_running = False

        if early_return:
            if stop_monitoring:
                self._stop_monitoring_best_effort()
            if stop_workers:
                self._stop_pipeline_workers_best_effort()
            self._info("Scheduler loop is not running")
            return

        if engine_loop is not None:
            engine_loop.join(timeout=5.0)
            loop_thread = engine_loop.thread
            if loop_thread is not None and loop_thread.is_alive():
                logger.warning("Scheduler thread did not stop gracefully")

        self._stop_engine_output_worker()
        self._info("Background scheduler terminated")
        try:
            if getattr(self, "_profiling_active", False):
                try:
                    self.stop_profiling()
                except Exception:
                    logger.debug("Profiler stop encountered an error", exc_info=True)
            if stop_monitoring:
                self._stop_monitoring_best_effort()
            if hasattr(self.runner, "shutdown"):
                try:
                    self.runner.shutdown()
                except Exception:
                    logger.debug("Runner shutdown encountered an error", exc_info=True)
            step_coordinator = getattr(self, "_step_coordinator", None)
            if shutdown_coordinator and step_coordinator is not None:
                try:
                    step_coordinator.shutdown("engine terminate")
                except Exception:
                    logger.debug("Step coordinator shutdown encountered an error", exc_info=True)
            request_plane = getattr(self, "_request_plane", None)
            if shutdown_coordinator and request_plane is not None:
                try:
                    if request_plane.owns_scheduling:
                        request_plane.shutdown()
                    else:
                        request_plane.fail_pending("engine terminated")
                except Exception:
                    logger.debug("Request plane shutdown encountered an error", exc_info=True)
            # Clear runner buffers if idle to avoid stale state on next start.
            self._reset_runner_state_if_idle("terminate")
        finally:
            if stop_workers:
                self._stop_pipeline_workers_best_effort()

    def pause(self, *, shutdown_coordinator: bool | None = None) -> None:
        """Stop the scheduler (or worker replay) loop while preserving request bookkeeping.

        Suspended state is intentionally non-destructive for requests:
        the waiting and running queues survive, and active streaming
        clients merely stop receiving updates until :meth:`resume`.
        Internally this stops the scheduler or worker replay thread, tears
        down the step coordinator symmetrically across leader and worker
        ranks by default (so lockstep ``pause()`` → ``resume()`` never trips
        leader heartbeat timeouts or skips the ``Ready`` barrier), drains
        the resident PP worker pool, and — when
        ``cache_config.destroy_pages_on_pause`` is set — frees the KV pages
        to reclaim HBM and resets the prefix cache so resumed requests never
        attend over zero-filled KV/recurrent pages.

        Args:
            shutdown_coordinator: Controls whether to shut down the step
                coordinator and request plane. Defaults to ``True`` for
                symmetric lockstep teardown on both leader and worker ranks;
                callers performing an explicit leader-only pause without
                pausing workers may pass ``False``.

        Sets ``_paused=True``. Idempotent — pausing an already-paused
        engine logs an info line and returns.
        """
        step_coordinator = getattr(self, "_step_coordinator", None)
        is_worker_rank = step_coordinator is not None and not step_coordinator.is_leader
        should_shutdown_coordinator = True if shutdown_coordinator is None else bool(shutdown_coordinator)
        was_alive = self._generation_alive
        worker_has_replay_handle = is_worker_rank and getattr(self, "_worker_replay_thread", None) is not None

        if not was_alive and not worker_has_replay_handle:
            if (
                should_shutdown_coordinator
                and is_worker_rank
                and step_coordinator is not None
                and getattr(step_coordinator, "_sock", None) is not None
            ):
                try:
                    step_coordinator.shutdown("engine pause")
                except Exception:
                    logger.debug("Step coordinator shutdown encountered an error during pause", exc_info=True)
            # Even if already paused / worker replay not started, ensure KV pages are
            # destroyed if destroy_pages_on_pause is set and pages are still allocated.
            if self.cache_config.destroy_pages_on_pause and getattr(self, "_kv_cache_valid", False):
                if is_worker_rank or (self.num_running_requests == 0 and self.num_pending_requests == 0):
                    self._drain_pipeline_workers("pause")
                    self.runner.destroy_kv_cache()
                    self._kv_cache_valid = False
                    self._reset_or_reconcile_core_for_kv_cache(reason="pause")
                    self._log_cache_event("kv_cache_destroyed", {"reason": "pause"})
                    self._reset_runner_state_if_idle("pause")
            self._info("Scheduler loop already paused or not running")
            self._paused = True
            return

        self._info("Pausing eSurge scheduler loop...")
        self.terminate(shutdown_coordinator=should_shutdown_coordinator, stop_monitoring=False, stop_workers=False)
        self._paused = True
        self._drain_pipeline_workers("pause")
        if self.cache_config.destroy_pages_on_pause:
            if not is_worker_rank and (self.num_running_requests > 0 or self.num_pending_requests > 0):
                logger.warning(
                    f"Active or pending requests detected; skipping KV cache destruction (num running requests "
                    f"{self.num_running_requests} | num pending requests {self.num_pending_requests})."
                )
            else:
                self.runner.destroy_kv_cache()
                self._kv_cache_valid = False
                self._reset_or_reconcile_core_for_kv_cache(reason="pause")
                self._log_cache_event("kv_cache_destroyed", {"reason": "pause"})
        # Always try to clear runner buffers when idle to avoid stale state.
        self._reset_runner_state_if_idle("pause")

    def resume(self) -> None:
        """Reopen the engine for inference after a :meth:`pause`.

        Drains any leftover PP-worker state, reinitializes the KV cache
        when ``destroy_pages_on_pause`` had freed it (or ``kv_pages`` is
        ``None``), reconciles ``self.core`` if ``num_pages`` shrank on OOM
        retry and resets the prefix cache, and delegates to :meth:`initiate`
        to spin a fresh scheduler or worker replay thread. Idempotent for
        already-running engines.
        """
        if self._generation_alive:
            self._info("Scheduler loop already running")
            return
        self._info("Resuming eSurge scheduler loop...")
        self._drain_pipeline_workers("resume")
        kv_missing = getattr(getattr(self.runner, "executor_manager", None), "kv_pages", None) is None
        if kv_missing or (self.cache_config.destroy_pages_on_pause and not self._kv_cache_valid):
            self.runner.initialize_kv_cache()
            self._kv_cache_valid = True
            self._reset_or_reconcile_core_for_kv_cache(reason="resume")
            self._log_cache_event("kv_cache_reinitialized", {"reason": "resume"})
        self.initiate()

    def release_model_state(self, *, clear_compiled_cache: bool = False) -> None:
        """Release runner-held model weights/state references to reduce memory.

        The engine remains reusable. Call `update_model_weights(...)` before
        serving again. Works cleanly on both leader and ZMQ worker ranks:
        quiesces any running scheduler or worker replay thread and destroys
        KV pages (when ``destroy_pages_on_pause`` is enabled) before dropping
        model state.

        Args:
            clear_compiled_cache: Whether to clear compiled model/sampler caches.
        """
        step_coordinator = getattr(self, "_step_coordinator", None)
        is_worker_rank = step_coordinator is not None and not step_coordinator.is_leader
        if not is_worker_rank and (self.num_running_requests > 0 or self.num_pending_requests > 0):
            logger.warning(
                "Skipping model-state release because requests are active or pending (running=%d, pending=%d).",
                self.num_running_requests,
                self.num_pending_requests,
            )
            return

        worker_has_replay_handle = is_worker_rank and getattr(self, "_worker_replay_thread", None) is not None
        if self._generation_alive or worker_has_replay_handle:
            self.pause()
        else:
            self._stop_worker_replay_loop()
            self._drain_pipeline_workers("release_model_state")
            if self.cache_config.destroy_pages_on_pause and getattr(self, "_kv_cache_valid", False):
                self.runner.destroy_kv_cache()
                self._kv_cache_valid = False
                self._reset_or_reconcile_core_for_kv_cache(reason="release_model_state")
                self._log_cache_event("kv_cache_destroyed", {"reason": "release_model_state"})

        # In multi-host ZMQ RL loops, releasing model state transitions into a
        # potentially long training phase where workers are paused; shut down
        # the coordinator so heartbeat sweeps don't trip while training runs.
        if step_coordinator is not None and self.distributed_mode:
            try:
                step_coordinator.shutdown("release_model_state")
            except Exception:
                logger.debug("Step coordinator shutdown encountered an error during release_model_state", exc_info=True)

        self.runner.release_model_state(clear_compiled_cache=clear_compiled_cache)
        mm_manager = getattr(self, "_multimodal_manager", None)
        if mm_manager is not None:
            if callable(getattr(mm_manager, "set_model", None)):
                mm_manager.set_model(None)
            elif hasattr(mm_manager, "model"):
                mm_manager.model = None
            if callable(getattr(mm_manager, "clear_cache", None)):
                mm_manager.clear_cache()
            elif getattr(mm_manager, "cache", None) is not None:
                mm_manager.cache.clear()
        self._paused = True

    def _effective_include_finished_set(self, runtime: eSurgeRuntimeConfig | None = None) -> bool:
        """Return whether ``EngineCoreDriver`` must emit ``finished_requests`` every step.

        Always enabled when ZMQ coordination is active so ``OwnerRequestPlane`` observes
        every terminal request (including stop-string finishes and local coalesced aborts),
        while keeping the distributed config fingerprint identical across leader and workers.
        """
        cfg = eSurgeRuntimeConfig.coerce_config(
            runtime if runtime is not None else getattr(self, "runtime_config", None)
        )
        dist = eSurgeDistributedConfig.coerce_config(getattr(self, "distributed_config", None))
        coordination = str(getattr(dist, "coordination", "replicated") or "replicated")
        return bool(cfg.include_finished_set or coordination == "zmq")

    def _build_core(self) -> EngineCoreDriver:
        """Construct the engine core from the runner and the engine's resolved settings.

        Single construction path shared by ``__init__`` and :meth:`update_model_weights`, so a hot swap keeps async
        scheduling, the (possibly PP-defaulted) long-prefill threshold and the speculative lookahead
        (``runner.num_draft_tokens``) the engine was built with. A fresh core also drops every prefix-cache entry
        computed with the old weights.

        Returns:
            A fresh :class:`EngineCoreDriver` bound to ``self.runner``'s cache layout.
        """
        runtime = eSurgeRuntimeConfig.coerce_config(getattr(self, "runtime_config", None))
        return EngineCoreDriver.from_runner(
            self.runner,
            max_num_batched_tokens=self._scheduler_max_num_batched_tokens,
            enable_prefix_caching=self.cache_config.enable_prefix_caching,
            async_scheduling=self._runner_async_scheduling,
            long_prefill_token_threshold=self._long_prefill_token_threshold,
            num_draft_tokens=self.runner.num_draft_tokens,
            chunked_prefill_enabled=runtime.chunked_prefill_enabled,
            token_safety_margin=runtime.token_safety_margin,
            include_finished_set=self._effective_include_finished_set(runtime),
            dp_admission_hold=runtime.dp_admission_hold,
            decode_snapshots=bool(getattr(self.cache_config, "decode_prefix_snapshots", False)),
            snapshot_routing=bool(getattr(self.cache_config, "snapshot_aware_routing", False)),
        )

    def update_model_weights(
        self,
        model: EasyDeLBaseModule | None = None,
        *,
        graphdef=None,
        graphstate=None,
        graphother=None,
        restart_scheduler: bool = True,
        version: int | None = None,
        keep_requests: bool = False,
    ) -> int:
        """Hot-swap the underlying model weights/graphs and advance the engine weight version.

        By default the engine must be idle (no pending or running requests): this method never drains or aborts
        requests, it raises instead. It stops the scheduler loop, refreshes runner state, rebuilds the engine core
        (which drops every prefix-cache entry computed with the old weights) and optionally restarts serving.

        With ``keep_requests=True`` the swap runs on the scheduler thread between two model steps and nothing else is
        reset: in-flight and queued requests continue, and the tokens they sample after the swap carry the new
        version in ``CompletionOutput.weight_version_segments``. Their KV entries computed before the swap are kept
        (not recomputed); every request holding computed KV at the swap records the outgoing version in
        ``CompletionOutput.oldest_kv_weight_version`` (a request already carrying an older one keeps it), so a
        request prefilled, fully or partly, under the old weights and sampled under the new ones reports the old
        version there, and :meth:`abort_requests_before_version` aborts it. Requests not yet scheduled, or preempted
        (their KV freed) and not resumed, record nothing: all their KV will be computed with the new weights.
        Because a live prefix cache cannot be flushed while requests hold its pages, this mode requires
        ``enable_prefix_caching=False``; it is also limited to single-host engines and to a graph whose compiled
        programs the runner already holds (same structure and shapes).

        Concurrent calls are serialised: version validation and installation happen under one per-engine lock, so
        the installed version never decreases and two updates never share a version.

        Args:
            model: Optional EasyDeLBaseModule carrying the new weights.
            graphdef: Optional graphdef override.
            graphstate: Optional graphstate override.
            graphother: Optional graphother override.
            restart_scheduler: Restart the scheduler thread if it was previously
                running (default: True). Ignored with ``keep_requests``.
            version: Weight version to install; must exceed the current one. ``None`` installs current + 1.
            keep_requests: Swap between steps without stopping the loop or touching requests.

        Returns:
            The installed weight version.

        Raises:
            RuntimeError: If requests are active or pending and ``keep_requests`` is false.
            ValueError: If no model/graph data is provided, partial graph components cannot be resolved from
                existing runner state, ``version`` does not increase, or ``keep_requests`` is requested on an
                engine with prefix caching or multi-host coordination.
        """
        # One update at a time per engine: the version is validated and installed inside the same critical
        # section, so concurrent callers can never install a duplicate or a lower version.
        update_lock = self.__dict__.setdefault("_weight_update_lock", threading.Lock())
        with update_lock:
            return self._update_model_weights_locked(
                model, graphdef, graphstate, graphother, restart_scheduler, version, keep_requests
            )

    def _update_model_weights_locked(
        self, model, graphdef, graphstate, graphother, restart_scheduler, version, keep_requests
    ) -> int:
        """Body of :meth:`update_model_weights`; the caller holds the engine's weight-update lock."""
        if getattr(self, "_closed", False) or getattr(self, "runner", None) is None:
            raise RuntimeError("Cannot update model weights on a closed eSurge engine")
        new_version = self._next_weight_version(version)
        if model is None and graphdef is None and graphstate is None and graphother is None:
            raise ValueError("No new model or graph components provided for update")
        if keep_requests:
            return self._install_weights_between_steps(model, graphdef, graphstate, graphother, new_version)

        step_coordinator = getattr(self, "_step_coordinator", None)
        is_worker_rank = step_coordinator is not None and not step_coordinator.is_leader
        scheduler_lock = getattr(self, "_scheduler_lock", None)
        lock_ctx = scheduler_lock if scheduler_lock is not None else contextlib.nullcontext()

        def _has_inflight_requests() -> bool:
            if is_worker_rank:
                return False
            core = getattr(self, "core", None)
            if core is not None and hasattr(core, "num_running") and hasattr(core, "num_waiting"):
                return bool(core.num_running > 0 or core.num_waiting > 0)
            return bool(self.num_running_requests > 0 or self.num_pending_requests > 0)

        # Atomically verify idle and fence off new admissions under _scheduler_lock
        # before releasing the lock to join the running loop thread.
        with lock_ctx:
            if _has_inflight_requests():
                raise RuntimeError("Cannot update model weights while requests are active or pending")
            self._updating_weights = True
            was_running = self._generation_alive

        try:
            if was_running:
                self.terminate(stop_monitoring=False, stop_workers=False)

            self._drain_pipeline_workers("update_model_weights")

            with lock_ctx:
                if _has_inflight_requests():
                    raise RuntimeError("Cannot update model weights while requests are active or pending")

                graphdef, graphstate, graphother = self._resolve_weight_update_components(
                    model, graphdef, graphstate, graphother
                )

                self.runner.update_model_weights(
                    graphdef=graphdef,
                    graphstate=graphstate,
                    graphother=graphother,
                    reset_state=True,
                )
                mm_manager = getattr(self, "_multimodal_manager", None)
                if mm_manager is not None:
                    refreshed_model = getattr(self.runner, "model", None) or model
                    if (
                        refreshed_model is None
                        and graphdef is not None
                        and graphstate is not None
                        and graphother is not None
                    ):
                        refreshed_model = spx.bind(graphdef, graphstate.overlay(graphother))
                    if callable(getattr(mm_manager, "set_model", None)):
                        mm_manager.set_model(refreshed_model)
                    elif hasattr(mm_manager, "model"):
                        mm_manager.model = refreshed_model
                    if callable(getattr(mm_manager, "clear_cache", None)):
                        mm_manager.clear_cache()
                    elif getattr(mm_manager, "cache", None) is not None:
                        mm_manager.cache.clear()
                if not self.runner.executor_manager.has_compiled_variants():
                    # Compilation uses the current KV pages as a template for sharding/shape.
                    # Ensure pages exist when coming back from a released model state.
                    if self.runner.executor_manager.kv_pages is None:
                        self.runner.initialize_kv_cache()
                    self.runner.compile(max_num_batched_tokens=self._scheduler_max_num_batched_tokens)
                self._kv_cache_valid = self.runner.executor_manager.kv_pages is not None
                cache_event = "kv_cache_reinitialized" if self._kv_cache_valid else "kv_cache_destroyed"
                self._log_cache_event(cache_event, {"reason": "update_model_weights"})

                registry = getattr(self, "_registry", None)
                if registry is not None and hasattr(registry, "clear_all"):
                    registry.clear_all()
                else:
                    with self._request_lock, self._output_lock:
                        self._active_requests.clear()
                        self._request_outputs.clear()
                        self._finished_request_ids.clear()
                        self._request_events.clear()
                        if registry is not None and hasattr(registry, "_output_leases"):
                            registry._output_leases.clear()

                request_plane = getattr(self, "_request_plane", None)
                if request_plane is not None and request_plane.owns_scheduling:
                    request_plane.reset()

                self.core.shutdown()
                self.core = self._build_core()
                # The fresh core holds no prefix-cache entries, so no KV computed under the old weights can seed a request.
                self._weight_version = new_version
        finally:
            with lock_ctx:
                self._updating_weights = False

        if restart_scheduler and was_running:
            self.initiate()
        return new_version

    @property
    def weight_version(self) -> int:
        """Monotonic version of the installed weights (0 at construction, advanced by :meth:`update_model_weights`)."""
        return int(getattr(self, "_weight_version", 0))

    def _next_weight_version(self, version: int | None) -> int:
        """Validate a requested weight version, or derive current + 1.

        Raises:
            ValueError: If ``version`` does not exceed the current weight version.
        """
        current = int(getattr(self, "_weight_version", 0))
        if version is None:
            return current + 1
        if int(version) <= current:
            raise ValueError(f"Weight version must increase: got {int(version)}, current is {current}")
        return int(version)

    def _resolve_weight_update_components(self, model, graphdef, graphstate, graphother):
        """Resolve ``(graphdef, graphstate, graphother)`` for a weight update from a model and/or explicit parts."""
        split_graphdef = None
        split_graphstate = None
        split_graphother = None
        if model is not None and (graphdef is None or graphstate is None or graphother is None):
            _split_model, split_graphdef, split_graphstate, split_graphother = (
                self._split_graph_components_for_weight_update(model)
            )

        if model is None:
            em = getattr(self.runner, "executor_manager", None)
            existing_model = getattr(self.runner, "model", None)
            if graphdef is None:
                graphdef = getattr(em, "graphdef", None)
            if graphstate is None:
                graphstate = getattr(em, "graphstate", None)
            if graphother is None:
                graphother = getattr(em, "graphother", None)
            if (graphdef is None or graphstate is None or graphother is None) and existing_model is not None:
                try:
                    _, ex_gd, ex_gs, ex_go = self._split_graph_components_for_weight_update(existing_model)
                    if graphdef is None:
                        graphdef = ex_gd
                    if graphstate is None:
                        graphstate = ex_gs
                    if graphother is None:
                        graphother = ex_go
                except Exception:
                    pass
            missing = [
                name
                for name, val in (
                    ("graphdef", graphdef),
                    ("graphstate", graphstate),
                    ("graphother", graphother),
                )
                if val is None
            ]
            if missing:
                raise ValueError(
                    f"Cannot update model weights with model=None: missing {', '.join(missing)} "
                    "and could not resolve them from existing runner state."
                )
            model = spx.bind(graphdef, graphstate.overlay(graphother))
        if graphstate is None:
            graphstate = split_graphstate
        if graphother is None:
            graphother = split_graphother
        if graphdef is None:
            graphdef = self._resolve_graphdef_for_weight_update(model, split_graphdef)
        if getattr(self, "decoding_engine", None) is not None:
            # Graph-component callers must honor the same explicit selection as
            # model callers, including refreshes with a training attention graph.
            replacement = spx.bind(graphdef, graphstate.overlay(graphother))
            replacement = select_decoding_engine(replacement, self.decoding_engine)
            graphdef = replacement.graphdef
        return graphdef, graphstate, graphother

    def _install_weights_between_steps(self, model, graphdef, graphstate, graphother, new_version: int) -> int:
        """Swap weights between two model steps, keeping every request scheduled (``keep_requests=True``).

        Raises:
            ValueError: With prefix caching enabled, multi-host coordination, or no compiled programs to reuse.
        """
        if self.cache_config.enable_prefix_caching:
            raise ValueError(
                "update_model_weights(keep_requests=True) requires enable_prefix_caching=False: published prefix pages "
                "computed under the old weights cannot be flushed while live requests hold them."
            )
        if self.distributed_mode or getattr(self, "_request_plane", None) is not None:
            raise ValueError("update_model_weights(keep_requests=True) is supported on single-host engines only.")
        if not self.runner.executor_manager.has_compiled_variants():
            raise ValueError("update_model_weights(keep_requests=True) needs an engine with compiled programs.")

        graphdef, graphstate, graphother = self._resolve_weight_update_components(
            model, graphdef, graphstate, graphother
        )

        def _swap() -> None:
            with self._scheduler_lock:
                if getattr(self, "_closed", False) or getattr(self, "runner", None) is None:
                    raise RuntimeError("Cannot update model weights on a closed eSurge engine")
                # No step is in flight: every KV entry held now was computed with the outgoing weights. The pipeline
                # update is queued behind the tokens already emitted, so it lands before any new-weight token.
                marked = self.core.mark_kv_weight_version(int(getattr(self, "_weight_version", 0)))
                self._output_pipeline.submit_kv_versions(marked)
                # reset_state=False keeps the runner's sequence buffer and page tables for the live requests.
                self.runner.update_model_weights(
                    graphdef=graphdef,
                    graphstate=graphstate,
                    graphother=graphother,
                    reset_state=False,
                )
                mm_manager = getattr(self, "_multimodal_manager", None)
                if mm_manager is not None:
                    refreshed_model = getattr(self.runner, "model", None) or model
                    if (
                        refreshed_model is None
                        and graphdef is not None
                        and graphstate is not None
                        and graphother is not None
                    ):
                        refreshed_model = spx.bind(graphdef, graphstate.overlay(graphother))
                    if callable(getattr(mm_manager, "set_model", None)):
                        mm_manager.set_model(refreshed_model)
                    elif hasattr(mm_manager, "model"):
                        mm_manager.model = refreshed_model
                    if callable(getattr(mm_manager, "clear_cache", None)):
                        mm_manager.clear_cache()
                    elif getattr(mm_manager, "cache", None) is not None:
                        mm_manager.cache.clear()
                self._weight_version = new_version

        # Always route through the engine loop whenever one exists, even if terminate() has already
        # cleared _scheduler_running while the final step is still in flight; run_between_steps()
        # falls back inline only once the loop thread is no longer alive.
        engine_loop = self._engine_loop
        if engine_loop is not None:
            engine_loop.run_between_steps(_swap)
        else:
            _swap()
        self._info("Installed weight version %d between steps (requests kept)", new_version)
        return new_version

    def abort_requests_before_version(self, min_version: int) -> list[str]:
        """Abort unfinished requests that sampled a token, or hold KV, from weights older than ``min_version``.

        Two filters, unioned: a request that emitted a token whose ``weight_version_segments`` version is below
        ``min_version``, and a live request whose currently held KV (prompt prefill or decode, fully or partly) was
        computed with a version below ``min_version``, as tracked across ``update_model_weights(keep_requests=True)``
        swaps. Kept requests therefore sample and attend only to weights ``>= min_version`` from here on. Requests
        holding no KV (never scheduled, or preempted and not resumed: their KV was freed and will be recomputed) are
        kept. Finished requests are untouched.

        Args:
            min_version: Oldest weight version a kept request may contain.

        Returns:
            Parent request ids that were aborted, in admission order.
        """
        # Drain queued output bundles and KV-version updates before reading RequestOutputs or aborting, so:
        # (a) _KVVersionUpdate items from an earlier swap land before abort_request() clears _active_requests, and
        # (b) tokens already emitted before a preemption are visible on output.oldest_weight_version.
        pipeline = getattr(self, "_output_pipeline", None)
        flush = getattr(pipeline, "flush", None)
        if callable(flush):
            flush()
        stale: list[str] = []
        stale_seen: set[str] = set()
        min_v = int(min_version)
        with self._scheduler_lock, self._output_lock:
            for request_id, output in self._request_outputs.items():
                if output.finished:
                    continue
                oldest = output.oldest_weight_version
                if oldest is not None and oldest < min_v and request_id not in stale_seen:
                    stale_seen.add(request_id)
                    stale.append(request_id)
            stale_kv = self.core.stale_kv_parent_ids(min_v, int(getattr(self, "_weight_version", 0)))
            for request_id in stale_kv:
                if request_id not in stale_seen:
                    stale_seen.add(request_id)
                    stale.append(request_id)
        for request_id in stale:
            self.abort_request(request_id)
        return stale

    def _reset_runner_state_if_idle(self, reason: str) -> None:
        """Reset runner buffers when there are no active/pending requests.

        Args:
            reason: Reason for the reset (for logging).
        """
        if not hasattr(self.runner, "reset_state"):
            return
        if self.num_running_requests > 0 or self.num_pending_requests > 0:
            logger.warning(
                "Skipping runner state reset during %s because there are active or pending requests "
                "(running=%d, pending=%d)",
                reason,
                self.num_running_requests,
                self.num_pending_requests,
            )
            return
        try:
            self.runner.reset_state()
            self._info("Runner state reset (%s)", reason)
        except Exception:
            logger.debug("Runner state reset encountered an error during %s", reason, exc_info=True)

    def start_profiling(
        self,
        output_dir: str,
        num_batches: int = 10,
        host_tracer_level: int | None = None,
        python_tracer_level: int | None = None,
    ) -> None:
        """Start a JAX profiler trace for the next num_batches scheduler updates.

        Enables JAX profiling to capture performance traces that can be visualized
        in TensorBoard or the Chrome trace viewer.

        Args:
            output_dir: Directory to write profiler output files.
            num_batches: Number of scheduler batches to trace before auto-stopping.
            host_tracer_level: Optional host tracer level (1-4). Higher levels
                capture more detail but add overhead.
            python_tracer_level: Optional Python tracer level for function-level
                profiling.

        Raises:
            RuntimeError: If a profiling session is already active.
            ValueError: If num_batches is not positive.
        """
        if self._profiling_active:
            raise RuntimeError("A profiling session is already active")
        if num_batches <= 0:
            raise ValueError("num_batches must be positive")

        profiler_options = jax.profiler.ProfileOptions()
        if host_tracer_level is not None:
            profiler_options.host_tracer_level = host_tracer_level
        if python_tracer_level is not None:
            profiler_options.python_tracer_level = python_tracer_level

        jax.profiler.start_trace(output_dir, profiler_options=profiler_options)
        self._profiling_active = True
        self._profiling_steps_remaining = num_batches
        self._profiling_output_dir = output_dir
        self._profiling_host_level = host_tracer_level
        self._profiling_python_level = python_tracer_level
        self._info(
            "Started profiler trace -> %s (batches=%d, host_tracer_level=%s, python_tracer_level=%s)",
            output_dir,
            num_batches,
            host_tracer_level,
            python_tracer_level,
        )

    def stop_profiling(self) -> None:
        """Stop the active JAX profiler trace, if any.

        Safe to call even if profiling is not active - will no-op.
        Resets all profiling state.
        """
        if not self._profiling_active:
            return
        try:
            jax.profiler.stop_trace()
            self._info("Stopped profiler trace -> %s", self._profiling_output_dir)
        finally:
            self._profiling_active = False
            self._profiling_steps_remaining = 0
            self._profiling_output_dir = None
            self._profiling_host_level = None
            self._profiling_python_level = None

    def _handle_profiling_step(self) -> None:
        """Tick down the profiler step budget and auto-stop the trace at zero.

        Called from both scheduler-loop paths (sync and overlap) after
        each scheduler iteration completes. When a profiler trace is not
        active, returns immediately. Otherwise decrements
        ``_profiling_steps_remaining`` and, if it reaches zero, finalizes
        the trace via :meth:`stop_profiling` so users get a self-bounded
        profile without having to remember to stop it manually.
        """
        if not self._profiling_active:
            return
        if self._profiling_steps_remaining > 0:
            self._profiling_steps_remaining -= 1
        if self._profiling_steps_remaining <= 0:
            self.stop_profiling()

    def _ensure_scheduler_running(self, *, context: str) -> None:
        """Fail fast when the scheduler is not actually running.

        Streaming/blocking entry points spin in a wait loop on
        ``self._output_event``; if the scheduler was stopped quietly
        (manual :meth:`pause` / :meth:`terminate`) the loop would hang
        forever waiting for output that will never come. This helper
        runs once at the start of those entry points: when the scheduler
        is alive it returns immediately, when a recorded crash exists
        :meth:`_raise_if_scheduler_failed` re-raises that exception with
        the original traceback, and otherwise it raises a fresh
        :class:`RuntimeError` mentioning the calling ``context`` so logs
        say which API path discovered the dead scheduler.

        Args:
            context: Short label (``"generate-start"``,
                ``"stream-start"``, …) embedded into the error message
                so log scrapers can identify the originating call.
        """
        if self._generation_alive:
            return
        self._raise_if_scheduler_failed()
        raise RuntimeError(f"Background scheduler is not running ({context}).")

    def _recover_orphaned_request(self, request_id: str) -> bool:
        """Force-abort a request whose child samples vanished without a final output.

        ``n>1`` parallel sampling registers one scheduler-side child per
        sample. When a fatal scheduler error or out-of-order finish event
        leaves a child request gone from both the engine core and
        ``self._active_requests`` *and* the parent's
        :class:`RequestOutput` still has unresolved samples (no
        ``finish_reason`` set), generate/stream loops would otherwise
        wait forever. This helper detects that state under careful
        triple-locking — releasing each lock between checks so a real
        completion can race in and avoid the abort — and only fires
        :meth:`abort_request` when every cross-check still confirms the
        orphan condition. Logs a WARNING when an abort is forced.

        Args:
            request_id: Parent request id that the calling generate/
                stream loop is currently waiting on.

        Returns:
            ``True`` when an abort was issued (caller should restart its
            poll loop), ``False`` when the request appears healthy.
        """
        with self._output_lock:
            ro = self._request_outputs.get(request_id)
            if ro is None or ro.finished:
                return False
            n_samples = len(ro.outputs)
            unresolved_child_ids: list[str] = []
            if n_samples <= 1:
                if ro.outputs and ro.outputs[0].finish_reason is None:
                    unresolved_child_ids.append(request_id)
            else:
                for sample_idx, comp in enumerate(ro.outputs):
                    if comp.finish_reason is None:
                        unresolved_child_ids.append(f"{request_id}-{sample_idx}")

        if not unresolved_child_ids:
            return False

        with self._scheduler_lock:
            if any(self.core.is_live(child_id) for child_id in unresolved_child_ids):
                return False

        with self._request_lock:
            if any(child_id in self._active_requests for child_id in unresolved_child_ids):
                return False

        # Re-check under output lock to avoid aborting if completion just arrived.
        with self._output_lock:
            ro_now = self._request_outputs.get(request_id)
            if ro_now is None or ro_now.finished:
                return False
            if len(ro_now.outputs) != n_samples:
                return False
            if n_samples <= 1:
                still_pending = bool(ro_now.outputs and ro_now.outputs[0].finish_reason is None)
            else:
                still_pending = any(comp.finish_reason is None for comp in ro_now.outputs)
            if not still_pending:
                return False

        logger.warning(
            "Recovering orphaned request %s: unresolved child samples are missing from scheduler/active state. "
            "Forcing abort to avoid an indefinite wait.",
            request_id,
        )
        self.abort_request(request_id)
        return True

    @staticmethod
    def _build_tool_parser_request(
        *,
        prompt: str,
        tools: list[dict] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ):
        """Synthesize a stripped-down :class:`ChatCompletionRequest` for tool parsers.

        Some tool parsers consult the request's tool schema and
        ``tool_choice`` selector to disambiguate model output (e.g.
        forced-function calls vs free-form). Internal entry points like
        :meth:`generate` and :meth:`stream` only have a flat prompt
        string, so this helper assembles a synthetic
        :class:`ChatCompletionRequest` carrying a single user message
        plus the engine-normalized tool list / choice. Returns ``None``
        when no tools and no choice were supplied — the parser will then
        fall back to its tool-free behaviour. Each tool dict is
        converted into the OpenAI ``{"type": "function", "function":
        {...}}`` wrapper shape the parsers expect, regardless of
        whether the caller passed the wrapped or unwrapped form.

        Args:
            prompt: Already-formatted prompt string used as the synthetic
                user message content.
            tools: Optional list of tool definitions; pydantic models
                are accepted and ``model_dump``-ed.
            tool_choice: Optional ``"auto"`` / ``"none"`` / ``"required"``
                literal or full ``{"type": "function", ...}`` selector.

        Returns:
            A validated :class:`ChatCompletionRequest`, or ``None`` when
            both inputs were ``None``.
        """
        if tools is None and tool_choice is None:
            return None

        from easydel.inference.openai_api_modules import ChatCompletionRequest

        normalized_tools: list[dict[str, Any]] | None = None
        if tools is not None:
            normalized_tools = []
            for tool in tools:
                if hasattr(tool, "model_dump"):
                    raw_tool = tool.model_dump(exclude_none=True)
                elif isinstance(tool, dict):
                    raw_tool = dict(tool)
                else:
                    continue

                function_payload = raw_tool.get("function")
                if isinstance(function_payload, dict):
                    normalized_tools.append(
                        {
                            "type": str(raw_tool.get("type") or "function"),
                            "function": function_payload,
                        }
                    )
                    continue

                if isinstance(raw_tool.get("name"), str):
                    normalized_tools.append(
                        {
                            "type": "function",
                            "function": raw_tool,
                        }
                    )

        return ChatCompletionRequest.model_validate(
            {
                "model": "dummy",
                "messages": [{"role": "user", "content": prompt}],
                "tools": normalized_tools,
                "tool_choice": tool_choice,
            }
        )

    def generate(
        self,
        prompts: str | list[str],
        sampling_params: SamplingParams | None = None,
        request_id: str | list[str] | None = None,
        use_tqdm: bool = True,
        tool_parser_request: Any | None = None,
        prompt_token_ids: list[list[int]] | None = None,
    ) -> list[RequestOutput]:
        """Generate completions for one or more prompts (blocking).

        Synchronous batch generation that waits for all completions to finish
        before returning. Suitable for batch processing scenarios where you need
        all results at once.

        Args:
            prompts: Single prompt string or list of prompts to generate from.
            sampling_params: Generation parameters controlling temperature, top_p,
                max_tokens, etc. Defaults to SamplingParams(max_tokens=128) if None.
            request_id: Optional request ID(s) for tracking. Auto-generated if None.
                Can be a single string (for single prompt) or list of strings.
            use_tqdm: Show progress bar for batch generation. Useful for tracking
                progress with multiple prompts.
            prompt_token_ids: Optional token ids, one list per prompt. When given,
                tokenization is skipped and each request is admitted with exactly these
                ids (truncated only when they exceed the context budget); each prompt
                string stays the request's text for the output parsers and
                ``RequestOutput.prompt``.

        Returns:
            List of RequestOutput objects containing:
                - Generated text in the `text` field
                - Token IDs in the `token_ids` field
                - Performance metrics (tokens/sec, latency, etc.)
                - Finish reason ('stop', 'length', 'eos_token')

        Raises:
            RuntimeError: If background scheduler is not running. Call initiate() first.
            ValueError: If prompts and request_ids, or prompts and prompt_token_ids,
                have mismatched lengths.

        Example:
            >>> # Single prompt generation
            >>> outputs = engine.generate(
            ...     "What is AI?",
            ...     SamplingParams(max_tokens=100, temperature=0.7)
            ... )
            >>> print(outputs[0].get_text())
            >>>
            >>> # Batch generation with progress bar
            >>> prompts = ["Question 1?", "Question 2?", "Question 3?"]
            >>> outputs = engine.generate(prompts, use_tqdm=True)
            >>> for i, output in enumerate(outputs):
            ...     print(f"Prompt {i}: {output.get_text()[:50]}...")
        """
        if isinstance(prompts, str):
            prompts = [prompts]
        elif len(prompts) == 0:
            raise ValueError("Empty prompt list provided")

        if request_id is None:
            request_ids = [self._generate_request_id() for _ in prompts]
        elif isinstance(request_id, str):
            if len(prompts) != 1:
                raise ValueError("request_id must be a list when providing multiple prompts.")
            request_ids = [request_id]
        else:
            request_ids = list(request_id)
            if len(request_ids) != len(prompts):
                raise ValueError("Length of request_id list must match number of prompts.")

        if prompt_token_ids is not None:
            prompt_token_ids = [[int(token) for token in ids] for ids in prompt_token_ids]
            if len(prompt_token_ids) != len(prompts):
                raise ValueError("prompt_token_ids must hold one list of token ids per prompt.")

        registry = getattr(self, "_registry", None)
        if len(set(request_ids)) != len(request_ids) or (
            registry is not None and any(registry.output_is_retained(rid) for rid in request_ids)
        ):
            raise ValueError("Request ids must be unique and cannot have an active consumer")
        try:
            return self._generate_batch(
                prompts, sampling_params, request_ids, use_tqdm, tool_parser_request, prompt_token_ids
            )
        finally:
            req_lock = getattr(self, "_request_lock", None)
            req_events = getattr(self, "_request_events", None)
            if req_lock is not None:
                with req_lock:
                    for rid in request_ids:
                        if req_events is not None:
                            req_events.pop(rid, None)
                        if registry is not None and hasattr(registry, "finish_events"):
                            registry.finish_events.pop(rid, None)
            for rid in request_ids:
                self._release_output_consumer(rid)

    def _generate_batch(
        self, prompts, sampling_params, request_ids, use_tqdm, tool_parser_request, prompt_token_ids=None
    ):
        """Admit and collect a batch while the public caller owns its output leases.

        ``prompt_token_ids`` (one id list per prompt), when given, replaces tokenization of the prompts.
        """
        base_sampling_params = sampling_params or SamplingParams(max_tokens=128)

        defer_batch_enqueue = len(prompts) > 1
        deferred_scheduler_requests: list[AdmissionRecord] = []
        admitted_deferred_parents: list[tuple[str, list[str]]] = []
        if prompt_token_ids is None:
            prompt_token_ids = self._tokenize_prompts(request_ids, prompts)
        try:
            for index, (prompt, req_id) in enumerate(zip(prompts, request_ids, strict=True)):
                prompt_tokens = prompt_token_ids[index]
                effective_params = self._prepare_sampling_params_for_request(
                    base_sampling_params,
                    request_id=req_id,
                    prompt=prompt,
                )
                add_kwargs: dict[str, Any] = {
                    "prompt_token_ids": prompt_tokens,
                    "tool_parser_request": tool_parser_request,
                    "defer_scheduler_enqueue": defer_batch_enqueue,
                }
                if getattr(self._add_request, "__func__", None) is eSurge._add_request:
                    add_kwargs["track_tool_call_delta_history"] = False
                    add_kwargs["defer_detokenize_until_finish"] = True
                maybe_scheduler_requests = self._add_request(
                    req_id,
                    prompt,
                    effective_params,
                    **add_kwargs,
                )
                if getattr(self._add_request, "__func__", None) is not eSurge._add_request:
                    output_lock = getattr(self, "_output_lock", None)
                    request_outputs = getattr(self, "_request_outputs", None)
                    if output_lock is not None and request_outputs is not None:
                        with output_lock:
                            ro = request_outputs.get(req_id)
                            if ro is not None:
                                ro.tool_call_delta_history = None
                if maybe_scheduler_requests:
                    deferred_scheduler_requests.extend(maybe_scheduler_requests)
                    child_ids = [rec.request_id for rec in maybe_scheduler_requests if rec.request_id != req_id]
                    admitted_deferred_parents.append((req_id, child_ids))

            if deferred_scheduler_requests:
                self._submit_scheduler_requests(deferred_scheduler_requests)
                logger.info(
                    "Queued generate batch: parent_requests=%d scheduler_requests=%d",
                    len(prompts),
                    len(deferred_scheduler_requests),
                )
        except BaseException:
            if defer_batch_enqueue and admitted_deferred_parents:
                for parent_id, child_ids in admitted_deferred_parents:
                    self._admission.rollback_request(parent_id, child_ids)
            raise

        outputs_by_id: dict[str, RequestOutput] = {}
        pbar = None
        if use_tqdm:
            from tqdm import tqdm

            pbar = tqdm(total=len(prompts), desc="Generating")

        completed = set()

        self._ensure_scheduler_running(context="generate-start")

        registry = getattr(self, "_registry", None)
        single_req_id = request_ids[0] if len(request_ids) == 1 else None
        single_finish_event = (
            registry.get_finish_event(single_req_id)
            if single_req_id is not None and registry is not None and hasattr(registry, "get_finish_event")
            else None
        )
        use_finish_wait = (
            single_finish_event is None and registry is not None and hasattr(registry, "wait_for_finish_change")
        )
        use_versioned_wait = (
            single_finish_event is None
            and not use_finish_wait
            and registry is not None
            and hasattr(registry, "wait_for_output_change")
        )
        seen_finish_version = registry.finish_version() if use_finish_wait else 0
        seen_version = registry.output_version() if use_versioned_wait else 0
        check_orphans = False

        while len(completed) < len(prompts):
            self._raise_if_scheduler_failed()
            if not self._generation_alive:
                pending_ids = [rid for rid in request_ids if rid not in completed]
                for rid in pending_ids:
                    self.abort_request(rid)
                raise RuntimeError("Background scheduler stopped while waiting for generation outputs.")
            if check_orphans:
                for req_id in request_ids:
                    if req_id not in completed:
                        self._recover_orphaned_request(req_id)
                check_orphans = False
            with self._output_lock:
                if use_finish_wait:
                    seen_finish_version = registry.finish_version()
                elif use_versioned_wait:
                    seen_version = registry.output_version()
                for req_id in request_ids:
                    if req_id not in completed and req_id not in self._request_outputs:
                        raise RuntimeError(f"Output for admitted request {req_id!r} disappeared")
                    if req_id not in completed:
                        output = self._request_outputs[req_id]
                        if output.finished:
                            completed.add(req_id)
                            outputs_by_id[req_id] = output
                            if pbar:
                                pbar.update(1)
                if single_finish_event is not None and len(completed) < len(prompts) and single_finish_event.is_set():
                    if getattr(self, "_scheduler_exception", None) is None and self._generation_alive:
                        single_finish_event.clear()
                    else:
                        continue
            if len(completed) >= len(prompts):
                break
            if single_finish_event is not None:
                woke = single_finish_event.wait(timeout=1.0)
                if not woke:
                    check_orphans = True
            elif use_finish_wait:
                woke, seen_finish_version = registry.wait_for_finish_change(seen_finish_version, 1.0)
                if not woke:
                    check_orphans = True
            elif use_versioned_wait:
                woke, seen_version = registry.wait_for_output_change(seen_version, 0.1)
                if not woke:
                    check_orphans = True
            else:
                woke = self._output_event.wait(timeout=0.1)
                self._output_event.clear()
                if not woke:
                    check_orphans = True

        if pbar:
            pbar.close()

        # On multi-host SPMD meshes (no ZMQ leader/worker), drain any trailing zero-token
        # cleanup step (e.g. clear_recurrent_slots on hybrid/SSM models) before returning so
        # the background scheduler thread cannot launch a global TPU program concurrently with
        # the caller's next multi-host collective (e.g. broadcast_one_to_all in RL rollouts).
        if jax.process_count() > 1 and not getattr(self, "_distributed_mode", False):
            engine_loop = getattr(self, "_engine_loop", None)
            if engine_loop is not None and callable(getattr(engine_loop, "wait_until_idle", None)):
                engine_loop.wait_until_idle(timeout=30.0)
                self._raise_if_scheduler_failed()

        # Return outputs in prompt/request_ids order rather than completion
        # order: requests may finish out of order, but positional callers
        # (enumerate over prompts, benchmarks, RLHF rollouts) rely on the i-th
        # output corresponding to the i-th prompt.
        outputs = [outputs_by_id[rid] for rid in request_ids]

        # Cleanup per-request events (outputs retained per max_request_outputs).
        with self._request_lock:
            for output in outputs:
                rid = output.request_id
                self._request_events.pop(rid, None)
                if registry is not None and hasattr(registry, "finish_events"):
                    registry.finish_events.pop(rid, None)
                n_samples = len(output.outputs)
                if n_samples > 1:
                    for sample_idx in range(n_samples):
                        self._request_events.pop(f"{rid}-{sample_idx}", None)
        if self._max_request_outputs is not None:
            with self._output_lock:
                for output in outputs:
                    self._track_finished_output(output.request_id)
        return outputs

    def _admit_stream_request(
        self,
        prompts: str | list[str],
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        tool_parser_request: Any | None = None,
    ) -> str:
        """Validate, tokenize, and admit a single streaming request, returning its id."""
        if isinstance(prompts, list):
            if len(prompts) == 0:
                raise ValueError("Empty prompt list provided")
            prompt = prompts[0]
        else:
            prompt = prompts

        if request_id is None:
            request_id = self._generate_request_id()

        base_sampling_params = sampling_params or SamplingParams(max_tokens=128)

        prompt_tokens = self._tokenize_prompt(request_id, prompt)
        effective_params = self._prepare_sampling_params_for_request(
            base_sampling_params,
            request_id=request_id,
            prompt=prompt,
        )
        self._add_request(
            request_id,
            prompt,
            effective_params,
            prompt_token_ids=prompt_tokens,
            tool_parser_request=tool_parser_request,
        )
        return request_id

    def stream(
        self,
        prompts: str | list[str],
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        tool_parser_request: Any | None = None,
    ) -> Iterator[RequestOutput]:
        """Stream generation output as tokens are produced.

        Yields RequestOutput objects incrementally as new tokens are generated,
        enabling real-time streaming of generated text. Perfect for interactive
        applications and chat interfaces.

        Args:
            prompts: Single prompt string or list with one prompt. For multiple
                prompts, use generate() instead.
            sampling_params: Generation parameters controlling temperature, top_p,
                max_tokens, etc. Defaults to SamplingParams(max_tokens=128).
            request_id: Optional request ID for tracking. Auto-generated if None.

        Yields:
            RequestOutput objects with incremental updates:
                - delta_text: Only the newly generated text since last yield
                - accumulated_text: Full text generated so far
                - finished: True when generation is complete
                - tokens_per_second: Current generation throughput
                - num_generated_tokens: Total tokens generated so far

        Raises:
            ValueError: If empty prompt list provided.
            RuntimeError: If scheduler not running or request setup fails.

        Example:
            >>> # Basic streaming
            >>> for output in engine.stream("Tell me a story"):
            ...     if output.delta_text:
            ...         print(output.delta_text, end="", flush=True)
            ...     if output.finished:
            ...         break
            >>>
            >>> # Monitor generation speed
            >>> for output in engine.stream("Long prompt here..."):
            ...     if output.delta_text:
            ...         print(output.delta_text, end="")
            ...     if output.num_generated_tokens % 10 == 0:
            ...         print(f"\n[{output.tokens_per_second:.1f} tok/s]", end="")
        """
        admitted_id = self._admit_stream_request(
            prompts,
            sampling_params=sampling_params,
            request_id=request_id,
            tool_parser_request=tool_parser_request,
        )

        try:
            self._ensure_scheduler_running(context="stream-start")
            yield from self._iter_request_snapshots(
                admitted_id,
                stopped_message="Background scheduler stopped while streaming request.",
            )
        finally:
            self._release_output_consumer(admitted_id)

    async def _admit_stream_request_async(
        self,
        prompts: str | list[str],
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        tool_parser_request: Any | None = None,
    ) -> str:
        """Non-blocking, coalesced async admission for :meth:`astream`.

        Offloads ZMQ tokenization off the asyncio event loop and batches concurrent
        arrivals arriving within the same event-loop tick into a single parallel
        :meth:`_tokenize_prompts` call and one atomic
        :meth:`_submit_scheduler_requests` enqueue. Eliminates event-loop blocking
        and arrival-step fragmentation under concurrent HTTP/async load while
        keeping single-request overhead negligible (~10 us).
        """
        if (
            "_admit_stream_request" in self.__dict__
            or type(self)._admit_stream_request is not eSurge._admit_stream_request
            or getattr(self, "_tokenizer_client", None) is None
        ):
            return self._admit_stream_request(
                prompts,
                sampling_params=sampling_params,
                request_id=request_id,
                tool_parser_request=tool_parser_request,
            )

        if isinstance(prompts, list):
            if len(prompts) == 0:
                raise ValueError("Empty prompt list provided")
            prompt = prompts[0]
        else:
            prompt = prompts

        if request_id is None:
            request_id = self._generate_request_id()

        base_sampling_params = sampling_params or SamplingParams(max_tokens=128)

        loop = asyncio.get_running_loop()
        batches = getattr(self, "_async_admission_batches", None)
        if batches is None:
            batches = weakref.WeakKeyDictionary()
            self._async_admission_batches = batches
        state = batches.get(loop)
        if state is None:
            state = {"pending": [], "task": None}
            batches[loop] = state

        future: asyncio.Future[str] = loop.create_future()
        state["pending"].append((request_id, prompt, base_sampling_params, tool_parser_request, future))

        if state["task"] is None or state["task"].done():
            state["task"] = loop.create_task(self._flush_async_stream_admissions(loop, state))

        try:
            return await future
        except BaseException:
            if future.done() and not future.cancelled() and future.exception() is None:
                admitted_id = future.result()
                try:
                    self.abort_request(admitted_id)
                except Exception:
                    pass
                try:
                    self._release_output_consumer(admitted_id)
                except Exception:
                    pass
            elif not future.done():
                future.cancel()
            raise

    async def _flush_async_stream_admissions(
        self,
        loop: asyncio.AbstractEventLoop,
        state: dict[str, Any],
    ) -> None:
        """Drain and admit coalesced :meth:`astream` arrivals on ``loop``."""
        in_flight_batch: list[tuple[Any, ...]] = []
        admitted: list[tuple[str, asyncio.Future[str], list[str]]] = []
        submitted = False
        exit_exc: BaseException | None = None
        try:
            while state["pending"]:
                # Yield one event-loop tick so concurrent sockets already ready
                # in the selector coalesce into a single parallel tokenize_batch
                # and atomic scheduler submission.
                await asyncio.sleep(0)
                raw_batch = state["pending"]
                state["pending"] = []
                batch = [item for item in raw_batch if not item[4].cancelled()]
                if not batch:
                    continue
                in_flight_batch = batch
                admitted = []
                submitted = False

                req_ids = [item[0] for item in batch]
                prompts_list = [item[1] for item in batch]
                token_results: list[tuple[list[int] | None, Exception | None]] = []
                if all(isinstance(p, str) for p in prompts_list):
                    try:
                        encoded = await loop.run_in_executor(None, self._tokenize_prompts, req_ids, prompts_list)
                        token_results = [(toks, None) for toks in encoded]
                    except Exception:
                        # Isolate per-prompt failures so one malformed item never
                        # fails healthy sibling requests in the same batch.
                        for rid, prompt in zip(req_ids, prompts_list, strict=True):
                            try:
                                toks = await loop.run_in_executor(None, self._tokenize_prompt, rid, prompt)
                                token_results.append((toks, None))
                            except Exception as exc:
                                token_results.append((None, exc))
                else:
                    for rid, prompt in zip(req_ids, prompts_list, strict=True):
                        try:
                            toks = await loop.run_in_executor(None, self._tokenize_prompt, rid, prompt)
                            token_results.append((toks, None))
                        except Exception as exc:
                            token_results.append((None, exc))

                all_records: list[AdmissionRecord] = []
                for (rid, prompt, base_sp, tool_req, fut), (toks, tok_err) in zip(batch, token_results, strict=True):
                    if fut.cancelled():
                        continue
                    if tok_err is not None:
                        if not fut.done():
                            fut.set_exception(tok_err)
                        continue
                    try:
                        effective_params = self._prepare_sampling_params_for_request(
                            base_sp,
                            request_id=rid,
                            prompt=prompt,
                        )
                        records = self._add_request(
                            rid,
                            prompt,
                            effective_params,
                            prompt_token_ids=toks,
                            tool_parser_request=tool_req,
                            defer_scheduler_enqueue=True,
                        )
                    except Exception as exc:
                        if not fut.done():
                            fut.set_exception(exc)
                        continue
                    if records:
                        all_records.extend(records)
                    child_ids = [rec.request_id for rec in (records or ()) if rec.request_id != rid]
                    admitted.append((rid, fut, child_ids))

                if all_records:
                    try:
                        self._submit_scheduler_requests(all_records)
                        submitted = True
                    except Exception as exc:
                        for rid, fut, child_ids in admitted:
                            try:
                                self._admission.rollback_request(rid, child_ids)
                            except Exception:
                                pass
                            try:
                                self._release_output_consumer(rid)
                            except Exception:
                                pass
                            if not fut.done():
                                fut.set_exception(exc)
                        admitted = []
                        in_flight_batch = []
                        continue
                else:
                    submitted = True

                for rid, fut, _child_ids in admitted:
                    if fut.cancelled():
                        try:
                            self.abort_request(rid)
                        except Exception:
                            pass
                        try:
                            self._release_output_consumer(rid)
                        except Exception:
                            pass
                    elif not fut.done():
                        fut.set_result(rid)
                admitted = []
                in_flight_batch = []
        except BaseException as exc:
            exit_exc = exc
            raise
        finally:
            if admitted:
                for rid, fut, child_ids in admitted:
                    if submitted:
                        if not fut.done() or fut.cancelled():
                            try:
                                self.abort_request(rid)
                            except Exception:
                                pass
                            try:
                                self._release_output_consumer(rid)
                            except Exception:
                                pass
                    else:
                        try:
                            self._admission.rollback_request(rid, child_ids)
                        except Exception:
                            pass
                        try:
                            self._release_output_consumer(rid)
                        except Exception:
                            pass
            for _rid, _prompt, _base_sp, _tool_req, fut in in_flight_batch:
                if not fut.done():
                    if isinstance(exit_exc, Exception) and not isinstance(exit_exc, StopIteration):
                        fut.set_exception(exit_exc)
                    else:
                        fut.cancel()
            current_task = asyncio.current_task()
            if state["task"] is current_task:
                state["task"] = None
            if state["pending"]:
                if (exit_exc is None or isinstance(exit_exc, Exception)) and not loop.is_closed():
                    try:
                        if state["task"] is None or state["task"].done():
                            state["task"] = loop.create_task(self._flush_async_stream_admissions(loop, state))
                    except RuntimeError:
                        remaining = state["pending"]
                        state["pending"] = []
                        for _rid, _prompt, _base_sp, _tool_req, fut in remaining:
                            if not fut.done():
                                if isinstance(exit_exc, Exception) and not isinstance(exit_exc, StopIteration):
                                    fut.set_exception(exit_exc)
                                else:
                                    fut.cancel()
                else:
                    remaining = state["pending"]
                    state["pending"] = []
                    for _rid, _prompt, _base_sp, _tool_req, fut in remaining:
                        if not fut.done():
                            fut.cancel()

    async def astream(
        self,
        prompts: str | list[str],
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        tool_parser_request: Any | None = None,
    ) -> AsyncIterator[RequestOutput]:
        """Asynchronously stream generation output without per-request OS threads.

        Awaits an ``asyncio.Event`` signaled directly from the output worker via
        a batched ``loop.call_soon_threadsafe`` per step, eliminating thread-pool
        overhead and GIL contention under high streaming concurrency.

        Args:
            prompts: Single prompt string or list with one prompt.
            sampling_params: Generation parameters controlling temperature, top_p,
                max_tokens, etc. Defaults to SamplingParams(max_tokens=128).
            request_id: Optional request ID for tracking. Auto-generated if None.
            tool_parser_request: Optional parsed tool-call request metadata.

        Yields:
            Incremental :class:`RequestOutput` snapshots matching :meth:`stream`.
        """
        admitted_id = await self._admit_stream_request_async(
            prompts,
            sampling_params=sampling_params,
            request_id=request_id,
            tool_parser_request=tool_parser_request,
        )

        try:
            self._ensure_scheduler_running(context="astream-start")
            async for snapshot in self._aiter_request_snapshots(
                admitted_id,
                stopped_message="Background scheduler stopped while streaming request.",
            ):
                yield snapshot
        finally:
            self._release_output_consumer(admitted_id)

    @overload
    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        *,
        stream: Literal[False] = ...,
        chat_template: str | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> RequestOutput:
        """Overload: blocking chat call returning a single :class:`RequestOutput`."""
        ...

    @overload
    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        *,
        stream: Literal[True],
        chat_template: str | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> Iterator[RequestOutput]:
        """Overload: streaming chat call yielding incremental :class:`RequestOutput`s."""
        ...

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        stream: bool = False,
        chat_template: str | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> RequestOutput | Iterator[RequestOutput]:
        """High-level chat interface compatible with OpenAI APIs.

        Provides a convenient chat-based interface for conversational AI applications.
        Automatically formats messages using the model's chat template and handles
        both streaming and non-streaming responses. Supports multimodal content
        (images and videos) for vision-language models.

        Args:
            messages: List of message dictionaries representing the conversation history.
                Each message must have 'role' and 'content' keys. Content can be:
                - A string for text-only messages
                - A list of content items for multimodal messages (OpenAI format)

                Text-only example:
                    [{"role": "user", "content": "Hello!"}]

                Multimodal example:
                    [{"role": "user", "content": [
                        {"type": "image", "image": pil_image},
                        {"type": "text", "text": "Describe this image"}
                    ]}]

            tools: Optional list of tool/function definitions for function calling.
                Format should match the model's expected tool schema.
            sampling_params: Generation parameters controlling temperature, top_p,
                max_tokens, etc. Defaults to SamplingParams(max_tokens=128) if None.
            request_id: Optional unique identifier for tracking this request.
                Auto-generated if None.
            stream: If True, returns an iterator yielding incremental RequestOutput
                objects with delta_text for real-time streaming. If False, returns
                a single RequestOutput with the complete response.
            chat_template: Optional custom Jinja2 template to override the tokenizer's
                default chat template. Useful for models with non-standard formats.

        Returns:
            - If stream=False: Single RequestOutput object containing the complete
              assistant response with all metrics and generated text.
            - If stream=True: Iterator[RequestOutput] yielding incremental updates
              with delta_text containing newly generated text chunks.

        Raises:
            ValueError: If messages format is invalid or empty, or if multimodal
                content is provided but no processor is configured.
            RuntimeError: If scheduler is not running or tokenizer lacks chat template.

        Example:
            >>> # Text-only chat
            >>> messages = [
            ...     {"role": "system", "content": "You are a helpful assistant."},
            ...     {"role": "user", "content": "Explain quantum computing"}
            ... ]
            >>> response = engine.chat(messages)
            >>> print(response.get_text())
            >>>
            >>> # Multimodal chat with images (requires processor)
            >>> from PIL import Image
            >>> image = Image.open("photo.jpg")
            >>> messages = [
            ...     {"role": "user", "content": [
            ...         {"type": "image", "image": image},
            ...         {"type": "text", "text": "What's in this image?"}
            ...     ]}
            ... ]
            >>> response = engine.chat(messages)
            >>> print(response.get_text())
            >>>
            >>> # Streaming multimodal chat
            >>> for chunk in engine.chat(messages, stream=True):
            ...     print(chunk.delta_text, end="", flush=True)

        Note:
            For multimodal support, you must configure the engine with a processor
            in the model loading config:
            eSurge(model="model-id", processor=AutoProcessor.from_pretrained(...))
        """
        has_multimodal = self._messages_have_multimodal_content(messages)

        if has_multimodal:
            return self._chat_multimodal(
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                sampling_params=sampling_params,
                request_id=request_id,
                stream=stream,
                chat_template=chat_template,
                chat_template_kwargs=chat_template_kwargs,
            )
        else:
            base_sampling_params = self._prepare_chat_sampling_params(
                sampling_params or SamplingParams(max_tokens=128),
                tools=tools,
                tool_choice=tool_choice if isinstance(tool_choice, str) else None,
            )
            prompt = self._format_chat_prompt(
                messages,
                tools=tools,
                add_generation_prompt=True,
                chat_template=chat_template,
                chat_template_kwargs=chat_template_kwargs,
            )
            tool_parser_request = self._build_tool_parser_request(
                prompt=prompt,
                tools=tools,
                tool_choice=tool_choice,
            )

            if stream:
                return self.stream(
                    prompt,
                    sampling_params=base_sampling_params,
                    request_id=request_id,
                    tool_parser_request=tool_parser_request,
                )
            else:
                outs = self.generate(
                    prompt,
                    sampling_params=base_sampling_params,
                    request_id=request_id,
                    use_tqdm=False,
                    tool_parser_request=tool_parser_request,
                )
                return outs[0]

    def iter_chat_completion_stream(
        self,
        *,
        model: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        chat_template: str | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        usage_callback: typing.Callable[[int, int], None] | None = None,
    ) -> Iterator[ChatCompletionStreamResponse]:
        """Bridge :meth:`chat` snapshots into OpenAI ``ChatCompletionStreamResponse`` frames.

        Drives :meth:`chat` in streaming mode and pipes its
        :class:`RequestOutput` snapshots through
        :func:`iter_chat_completion_stream_responses`, which translates
        each delta (text, tool calls, reasoning) into the OpenAI Chat
        Completions stream chunk shape (``chat.completion.chunk``).
        Callers can plug the resulting iterator straight into an SSE
        endpoint without further translation.

        Args:
            model: Model id echoed back into every stream frame's
                ``model`` field.
            messages: Conversation messages forwarded to :meth:`chat`.
            tools, tool_choice, sampling_params, request_id,
                chat_template, chat_template_kwargs: Same semantics as
                :meth:`chat`.
            usage_callback: Optional observer receiving cumulative prompt and
                completion token counts for each consumed engine snapshot,
                before its protocol chunks are emitted (including snapshots
                with no visible delta). Does not change wire usage fields.

        Yields:
            ``ChatCompletionStreamResponse`` frames, one per snapshot,
            terminating with the final frame carrying ``finish_reason``.
        """

        outputs = self.chat(
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            sampling_params=sampling_params,
            request_id=request_id,
            stream=True,
            chat_template=chat_template,
            chat_template_kwargs=chat_template_kwargs,
        )
        yield from iter_chat_completion_stream_responses(
            typing.cast(Iterator[RequestOutputLike], outputs),
            model=model,
            usage_callback=usage_callback,
        )

    def iter_responses_stream(
        self,
        *,
        response_id: str,
        model: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        include_reasoning_summary: bool = False,
        final_response_overrides: ResponsesFinalizationOptions | None = None,
        created_at: int | None = None,
        chat_template: str | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        usage_callback: typing.Callable[[int, int], None] | None = None,
    ) -> Iterator[StreamEventFrame]:
        """Bridge :meth:`chat` snapshots into OpenAI Responses-API stream frames.

        Sister to :meth:`iter_chat_completion_stream`, but emits the
        richer Responses-API event protocol
        (``response.created``, ``response.output_item.delta``,
        ``response.output_item.reasoning_summary.delta``, …). Wraps
        :meth:`chat` in streaming mode and pipes its snapshots through
        :func:`iter_responses_stream_frames`, which keeps track of
        response/output ids and emits both the per-event frames and the
        terminal ``response.completed`` envelope.

        Args:
            response_id: Stable response id echoed in every emitted frame.
            model: Model id echoed in the response envelope.
            include_reasoning_summary: When ``True``, also emits
                ``reasoning_summary`` items derived from the model's
                reasoning content.
            final_response_overrides: Optional finalization tweaks
                applied to the terminating frame (status,
                ``incomplete_details``, etc.).
            created_at: Optional fixed ``created_at`` epoch; ``None``
                uses the iteration's current time.
            messages, tools, tool_choice, sampling_params, request_id,
                chat_template, chat_template_kwargs: Same semantics as
                :meth:`chat`.
            usage_callback: Optional observer receiving cumulative prompt and
                completion token counts for each consumed engine snapshot,
                before its protocol chunks are emitted (including snapshots
                with no visible delta). Does not change wire usage fields.

        Yields:
            :class:`StreamEventFrame` events compatible with the OpenAI
            Responses-API SSE protocol.
        """

        outputs = self.chat(
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            sampling_params=sampling_params,
            request_id=request_id,
            stream=True,
            chat_template=chat_template,
            chat_template_kwargs=chat_template_kwargs,
        )
        yield from iter_responses_stream_frames(
            typing.cast(Iterator[RequestOutputLike], outputs),
            response_id=response_id,
            model=model,
            include_reasoning_summary=include_reasoning_summary,
            final_response_overrides=final_response_overrides,
            created_at=created_at,
            usage_callback=usage_callback,
        )

    def _messages_have_multimodal_content(self, messages: list[dict]) -> bool:
        """Detect whether any chat turn carries image or video content.

        Walks every message's ``content`` list looking for typed parts
        whose ``type`` matches the recognized media types
        (``"image"``, ``"image_url"``, ``"input_image"``, ``"video"``,
        ``"video_url"``, ``"input_video"``) or that contain bare media
        keys. Drives the routing decision in :meth:`chat` between the
        pure-text fast path and the multimodal helper
        :meth:`_chat_multimodal`.

        Args:
            messages: Chat messages exactly as the user supplied them
                (no normalization required).

        Returns:
            ``True`` if any part contains image / video content,
            ``False`` for text-only conversations.
        """
        for message in messages:
            content = message.get("content", [])
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict):
                        item_type = item.get("type", "")
                        if item_type in ("image", "image_url", "input_image", "video", "video_url", "input_video"):
                            return True
                        if any(k in item for k in ("image", "image_url", "video", "video_url")):
                            return True
        return False

    def _chat_multimodal(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        stream: bool = False,
        chat_template: str | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> RequestOutput | Iterator[RequestOutput]:
        """Handle multimodal chat with images/videos.

        Internal method that processes vision-language model requests.

        Args:
            messages: Chat messages with multimodal content.
            tools: Optional tool definitions.
            sampling_params: Generation parameters.
            request_id: Optional request ID.
            stream: Whether to stream output.
            chat_template: Optional custom chat template.

        Returns:
            RequestOutput (non-streaming) or Iterator[RequestOutput] (streaming).

        Raises:
            ValueError: If no processor is configured for multimodal content.
        """
        if self._multimodal_manager is None:
            raise ValueError(
                "Multimodal content detected but no processor configured. "
                "Initialize eSurge with: processor=<tokenizer-or-processor> (e.g. AutoProcessor/AutoTokenizer)."
            )

        if request_id is None:
            request_id = self._generate_request_id()

        base_sampling_params = self._prepare_chat_sampling_params(
            sampling_params or SamplingParams(max_tokens=128),
            tools=tools,
            tool_choice=tool_choice if isinstance(tool_choice, str) else None,
        )

        images, videos = self._multimodal_manager.extract_media_from_messages(messages)

        pixel_values, image_grid_thw = self._multimodal_manager.process_images(images)
        pixel_values_videos, video_grid_thw = self._multimodal_manager.process_videos(videos)

        mm_features = []
        if images:
            mm_features.extend(
                self._multimodal_manager.process_images_to_features(images, processed=(pixel_values, image_grid_thw))
            )
        if videos:
            mm_features.extend(
                self._multimodal_manager.process_videos_to_features(
                    videos, processed=(pixel_values_videos, video_grid_thw)
                )
            )

        prompt_token_ids = self._multimodal_manager.tokenize_multimodal(
            messages=messages,
            images=images,
            videos=videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            tools=tools,
            chat_template=chat_template,
            chat_template_kwargs=chat_template_kwargs,
        )

        prompt = self._format_chat_prompt(
            messages,
            tools=tools,
            add_generation_prompt=True,
            chat_template=chat_template,
            chat_template_kwargs=chat_template_kwargs,
        )

        effective_params = self._prepare_sampling_params_for_request(
            base_sampling_params,
            request_id=request_id,
            prompt=prompt,
        )
        tool_parser_request = self._build_tool_parser_request(
            prompt=prompt,
            tools=tools,
            tool_choice=tool_choice,
        )

        if stream:

            def _admit_and_stream() -> Iterator[RequestOutput]:
                self._add_request(
                    request_id=request_id,
                    prompt=prompt,
                    sampling_params=effective_params,
                    prompt_token_ids=prompt_token_ids,
                    tool_parser_request=tool_parser_request,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    pixel_values_videos=pixel_values_videos,
                    video_grid_thw=video_grid_thw,
                    mm_features=mm_features,
                )
                try:
                    self._ensure_scheduler_running(context="multimodal-chat-start")
                    yield from self._stream_multimodal_request(request_id)
                finally:
                    self._release_output_consumer(request_id)

            return _admit_and_stream()

        add_kwargs_mm: dict[str, Any] = {
            "request_id": request_id,
            "prompt": prompt,
            "sampling_params": effective_params,
            "prompt_token_ids": prompt_token_ids,
            "tool_parser_request": tool_parser_request,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
            "pixel_values_videos": pixel_values_videos,
            "video_grid_thw": video_grid_thw,
            "mm_features": mm_features,
        }
        if getattr(self._add_request, "__func__", None) is eSurge._add_request:
            add_kwargs_mm["track_tool_call_delta_history"] = False
        self._add_request(**add_kwargs_mm)
        if getattr(self._add_request, "__func__", None) is not eSurge._add_request:
            output_lock = getattr(self, "_output_lock", None)
            request_outputs = getattr(self, "_request_outputs", None)
            if output_lock is not None and request_outputs is not None:
                with output_lock:
                    ro = request_outputs.get(request_id)
                    if ro is not None:
                        ro.tool_call_delta_history = None

        try:
            self._ensure_scheduler_running(context="multimodal-chat-start")
            return self._wait_for_request(request_id)
        except BaseException:
            self._release_output_consumer(request_id)
            raise

    def _stream_multimodal_request(self, request_id: str) -> Iterator[RequestOutput]:
        """Stream :class:`RequestOutput` snapshots for an already-admitted multimodal request.

        Mirror of :meth:`stream` for the multimodal path: the caller has
        already submitted the request via :meth:`_chat_multimodal`, so
        this helper only owns the read loop (shared with :meth:`stream`
        through :meth:`_iter_request_snapshots`).

        Args:
            request_id: Parent request id returned by
                :meth:`_chat_multimodal`.

        Yields:
            New :class:`RequestOutput` snapshots whose ``delta_*`` fields
            describe what changed since the last yield.

        Raises:
            RuntimeError: If the per-request event is missing (indicates
                the engine never registered this id) or the scheduler
                stops mid-stream.
        """
        yield from self._iter_request_snapshots(
            request_id,
            stopped_message="Background scheduler stopped while streaming multimodal request.",
        )

    @staticmethod
    def _is_empty_intermediate_snapshot(snapshot: RequestOutput) -> bool:
        """Return whether an unfinished snapshot carries no client-visible delta."""
        return (
            not snapshot.finished
            and snapshot.num_generated_tokens == 0
            and not snapshot.delta_text
            and not snapshot.raw_delta_text
            and not snapshot.delta_reasoning_content
            and not snapshot.delta_tool_calls
        )

    def _take_stream_snapshot(self, request_id: str, cursor: dict[str, Any]) -> RequestOutput | None:
        """Snapshot the current output for ``request_id`` if ``update_seq`` advanced."""
        with self._output_lock:
            ro = self._request_outputs.get(request_id)
            if ro is None:
                raise RuntimeError(f"Output for admitted request {request_id!r} disappeared")

            if ro.update_seq == cursor["last_update_seq"]:
                return None

            finished_snapshot = bool(ro.finished)
            outputs_copy = []
            for comp in ro.outputs:
                token_ids = list(comp.token_ids) if finished_snapshot else comp.token_ids
                logprobs = [dict(lp) for lp in comp.logprobs] if finished_snapshot and comp.logprobs else comp.logprobs
                outputs_copy.append(
                    CompletionOutput(
                        index=comp.index,
                        text=comp.text,
                        token_ids=token_ids,
                        cumulative_logprob=comp.cumulative_logprob,
                        logprobs=logprobs,
                        finish_reason=comp.finish_reason,
                        tool_calls=comp.tool_calls,
                        reasoning_content=comp.reasoning_content,
                        raw_text=comp.raw_text,
                        weight_version_segments=comp.weight_version_segments,
                        oldest_kv_weight_version=comp.oldest_kv_weight_version,
                    )
                )

            snapshot_delta = self._compute_snapshot_delta_text(
                ro.accumulated_text,
                cursor["last_accumulated_text"],
                ro.delta_text,
            )
            snapshot_raw_delta = self._compute_snapshot_delta_text(
                ro.raw_accumulated_text,
                cursor["last_raw_accumulated_text"],
                ro.raw_delta_text or "",
            )
            snapshot_reasoning_delta = self._compute_snapshot_delta_text(
                ro.reasoning_content or "",
                cursor["last_accumulated_reasoning"],
                ro.delta_reasoning_content or "",
            )

            history = getattr(ro, "tool_call_delta_history", None)
            if isinstance(history, list):
                if history:
                    # Drain consumed deltas in place under _output_lock so long
                    # streams keep O(1) memory while coalescing missed steps.
                    snapshot_delta_tool_calls = list(history)
                    history.clear()
                    cursor["saw_tool_delta_history"] = True
                elif (
                    not cursor["saw_tool_delta_history"]
                    and ro.delta_tool_calls
                    and ro.delta_tool_calls is not cursor["last_fallback_delta_tool_calls"]
                ):
                    snapshot_delta_tool_calls = ro.delta_tool_calls
                    cursor["last_fallback_delta_tool_calls"] = ro.delta_tool_calls
                else:
                    snapshot_delta_tool_calls = None
            else:
                if ro.delta_tool_calls and ro.delta_tool_calls is not cursor["last_fallback_delta_tool_calls"]:
                    snapshot_delta_tool_calls = ro.delta_tool_calls
                    cursor["last_fallback_delta_tool_calls"] = ro.delta_tool_calls
                else:
                    snapshot_delta_tool_calls = None

            snapshot = RequestOutput(
                request_id=ro.request_id,
                prompt=ro.prompt,
                # Shared, not copied: the prompt ids are fixed at admission and only read downstream.
                # Copying them cost O(prompt) per stream per step (4K ints x 128 streams per decode step).
                prompt_token_ids=ro.prompt_token_ids,
                outputs=outputs_copy,
                finished=ro.finished,
                metrics=dict(ro.metrics) if ro.metrics is not None else None,
                accumulated_text=ro.accumulated_text,
                delta_text=snapshot_delta,
                raw_accumulated_text=ro.raw_accumulated_text,
                raw_delta_text=snapshot_raw_delta,
                tokens_per_second=ro.tokens_per_second,
                num_generated_tokens=ro.num_generated_tokens,
                time_spent_generating=ro.time_spent_generating,
                first_token_time=ro.first_token_time,
                processing_time=ro.processing_time,
                update_seq=ro.update_seq,
                delta_seq=ro.delta_seq,
                tool_calls=ro.tool_calls,
                delta_tool_calls=snapshot_delta_tool_calls,
                reasoning_content=ro.reasoning_content,
                delta_reasoning_content=snapshot_reasoning_delta or None,
            )
            cursor["last_update_seq"] = ro.update_seq
            cursor["last_accumulated_text"] = ro.accumulated_text
            cursor["last_raw_accumulated_text"] = ro.raw_accumulated_text
            cursor["last_accumulated_reasoning"] = ro.reasoning_content or ""
            return snapshot

    def _cleanup_stream_consumer(self, request_id: str) -> None:
        """Release output lease and clean up per-request events or abort if abandoned."""
        registry = getattr(self, "_registry", None)
        if registry is not None:
            registry.release_output(request_id)
        with self._output_lock:
            ro = self._request_outputs.get(request_id)
            if ro is not None:
                history = getattr(ro, "tool_call_delta_history", None)
                if isinstance(history, list):
                    history.clear()
            n_samples = len(ro.outputs) if ro is not None else 0
            finished = ro.finished if ro is not None else True
        if finished:
            with self._request_lock:
                self._request_events.pop(request_id, None)
                if registry is not None and hasattr(registry, "async_waiters"):
                    registry.async_waiters.pop(request_id, None)
                if registry is not None and hasattr(registry, "finish_events"):
                    registry.finish_events.pop(request_id, None)
                if n_samples > 1:
                    for sample_idx in range(n_samples):
                        self._request_events.pop(f"{request_id}-{sample_idx}", None)
            if self._max_request_outputs is not None:
                with self._output_lock:
                    self._track_finished_output(request_id)
        else:
            self.abort_request(request_id)

    def _iter_request_snapshots(self, request_id: str, *, stopped_message: str) -> Iterator[RequestOutput]:
        """Shared read loop behind :meth:`stream` and :meth:`_stream_multimodal_request`.

        On every wakeup it snapshots the live ``_request_outputs`` entry (under
        ``_output_lock``), copies the per-sample fields into a fresh
        :class:`RequestOutput`, computes monotonically-correct
        ``delta_text`` / ``raw_delta_text`` / ``delta_reasoning_content``
        against the previous snapshot, and yields the result. Exits when
        ``finished`` flips true; in the ``finally`` block, cleans up
        per-request events and either records the completed output for
        retention (``max_request_outputs``) or aborts the request when the
        consumer abandons mid-stream.

        Args:
            request_id: Parent request id of an already-admitted request.
            stopped_message: Error text raised when the scheduler stops mid-stream.

        Yields:
            New :class:`RequestOutput` snapshots whose ``delta_*`` fields
            describe what changed since the last yield.

        Raises:
            RuntimeError: If the per-request event is missing or the scheduler
                stops mid-stream.
        """
        with self._request_lock:
            req_event = self._request_events.get(request_id)
        if req_event is None:
            raise RuntimeError("Request event missing")

        cursor: dict[str, Any] = {
            "last_update_seq": -1,
            "last_accumulated_text": "",
            "last_raw_accumulated_text": "",
            "last_accumulated_reasoning": "",
            "saw_tool_delta_history": False,
            "last_fallback_delta_tool_calls": None,
        }
        try:
            while True:
                woke = req_event.wait(timeout=1.0)
                req_event.clear()
                self._raise_if_scheduler_failed()
                if not self._generation_alive:
                    self.abort_request(request_id)
                    raise RuntimeError(stopped_message)
                # An orphan never signals its event, so only a silent (timed-out) wait needs the orphan check. Running
                # it on every wakeup took the scheduler lock once per stream per step and contended with the engine
                # loop at high stream concurrency.
                if not woke and self._recover_orphaned_request(request_id):
                    continue

                snapshot = self._take_stream_snapshot(request_id, cursor)
                if snapshot is not None:
                    if self._is_empty_intermediate_snapshot(snapshot):
                        continue
                    yield snapshot
                    if snapshot.finished:
                        break
        finally:
            self._cleanup_stream_consumer(request_id)

    async def _aiter_request_snapshots(self, request_id: str, *, stopped_message: str) -> AsyncIterator[RequestOutput]:
        """Native-async read loop behind :meth:`astream`, sharing snapshot logic with :meth:`_iter_request_snapshots`."""
        registry = getattr(self, "_registry", None)
        if registry is None or not hasattr(registry, "register_async_waiter"):
            raise RuntimeError("Request registry does not support async waiters")
        with self._request_lock:
            if request_id not in self._request_events:
                raise RuntimeError("Request event missing")

        loop = asyncio.get_running_loop()
        async_event = asyncio.Event()
        registry.register_async_waiter(request_id, loop, async_event)

        cursor: dict[str, Any] = {
            "last_update_seq": -1,
            "last_accumulated_text": "",
            "last_raw_accumulated_text": "",
            "last_accumulated_reasoning": "",
            "saw_tool_delta_history": False,
            "last_fallback_delta_tool_calls": None,
        }
        try:
            while True:
                self._raise_if_scheduler_failed()
                if not self._generation_alive:
                    self.abort_request(request_id)
                    raise RuntimeError(stopped_message)

                # Clear before reading the snapshot so any notification queued from the
                # output worker after this check still wakes the event loop on await.
                async_event.clear()
                snapshot = self._take_stream_snapshot(request_id, cursor)
                if snapshot is not None:
                    if not self._is_empty_intermediate_snapshot(snapshot):
                        yield snapshot
                        if snapshot.finished:
                            break
                    continue

                try:
                    async with asyncio.timeout(1.0):
                        await async_event.wait()
                    woke = True
                except TimeoutError:
                    woke = False

                if not woke and self._recover_orphaned_request(request_id):
                    continue
        finally:
            registry.unregister_async_waiter(request_id, async_event)
            self._cleanup_stream_consumer(request_id)

    def _wait_for_request(self, request_id: str) -> RequestOutput:
        """Block until a multimodal request finishes and return the final output.

        Sibling of :meth:`_stream_multimodal_request` for non-streaming
        callers. Loops on the per-request event with a one-second
        timeout, periodically calling
        :meth:`_recover_orphaned_request` so child-sample disappearances
        cannot stall the wait, and exits as soon as the underlying
        ``RequestOutput`` is finished. On exit, removes the per-request
        events (parent and per-sample) and records the output for
        retention bookkeeping when ``max_request_outputs`` is set.

        Args:
            request_id: Parent request id returned by
                :meth:`_chat_multimodal`.

        Returns:
            The final :class:`RequestOutput` with every sample's text /
            tool calls / reasoning fully populated.

        Raises:
            RuntimeError: If the per-request event is missing or the
                scheduler stops while waiting.
        """
        registry = getattr(self, "_registry", None)
        with self._request_lock:
            req_event = (
                registry.finish_events.get(request_id)
                if registry is not None and hasattr(registry, "finish_events")
                else None
            )
            if req_event is None:
                req_event = self._request_events.get(request_id)
        if req_event is None:
            raise RuntimeError("Request event missing")

        try:
            return self._wait_for_request_output(request_id, req_event)
        finally:
            self._release_output_consumer(request_id)

    def _wait_for_request_output(self, request_id: str, req_event: threading.Event) -> RequestOutput:
        """Collect one admitted request while its consumer holds the result lease."""
        output: RequestOutput | None = None
        while True:
            woke = req_event.wait(timeout=1.0)
            req_event.clear()
            self._raise_if_scheduler_failed()
            if not self._generation_alive:
                self.abort_request(request_id)
                raise RuntimeError("Background scheduler stopped while waiting for request completion.")
            # Orphan check only after a silent wait (see _iter_request_snapshots).
            if not woke and self._recover_orphaned_request(request_id):
                continue
            with self._output_lock:
                output = self._request_outputs.get(request_id)
                if output is None:
                    raise RuntimeError(f"Output for admitted request {request_id!r} disappeared")
                if output.finished:
                    break

        # Request is finished; cleanup per-request events (retention honors max_request_outputs).
        registry = getattr(self, "_registry", None)
        n_samples = len(output.outputs) if output is not None else 0
        with self._request_lock:
            self._request_events.pop(request_id, None)
            if registry is not None and hasattr(registry, "finish_events"):
                registry.finish_events.pop(request_id, None)
            if n_samples > 1:
                for sample_idx in range(n_samples):
                    self._request_events.pop(f"{request_id}-{sample_idx}", None)

        assert output is not None
        if self._max_request_outputs is not None:
            with self._output_lock:
                self._track_finished_output(request_id)
        return output

    def start_monitoring(self, **kwargs) -> dict[str, str]:
        """Start monitoring services (Prometheus, Eyvan tracking, Grafana, console).

        Delegates to :meth:`MonitoringStack.start_monitoring`; see there for
        the full keyword-argument reference (Prometheus port, Eyvan tracking
        options, Grafana auto-start and provisioning, console monitor, metric
        logging).

        Args:
            **kwargs: Forwarded verbatim to
                :meth:`MonitoringStack.start_monitoring`.

        Returns:
            Dictionary of active monitoring endpoints/identifiers
            (``prometheus``, ``grafana``, ``eyvan_track``, ``eyvan_run_id``
            when started).
        """
        return self._monitoring.start_monitoring(**kwargs)

    def stop_monitoring(self) -> None:
        """Stop all monitoring services.

        Gracefully shuts down Prometheus server, Eyvan tracking, Grafana, and
        console monitor if they are running.
        """
        monitoring = getattr(self, "_monitoring", None)
        if monitoring is not None:
            monitoring.stop_monitoring()

    def get_metrics_summary(self) -> dict[str, Any]:
        """Get current performance metrics summary.

        Returns:
            Dictionary containing:
            - requests_per_second: Current request throughput
            - average_latency: Average request latency
            - average_ttft: Average time to first token
            - average_throughput: Average tokens/second
            - total_completed: Total completed requests
            - total_failed: Total failed requests
            - total_tokens: Total tokens generated
            - active_requests: Currently active requests
            - queue_size: Pending requests in queue
            - running_requests: Currently running requests
        """
        metrics_collector = get_metrics_collector()
        if not metrics_collector:
            return {"error": "Metrics collection not initialized"}
        system_metrics = metrics_collector.get_system_metrics()
        return {
            "requests_per_second": system_metrics.requests_per_second,
            "average_latency": system_metrics.average_latency,
            "average_ttft": system_metrics.average_ttft,
            "average_throughput": system_metrics.average_throughput,
            "total_completed": system_metrics.total_requests_completed,
            "total_failed": system_metrics.total_requests_failed,
            "total_tokens": system_metrics.total_tokens_generated,
            "active_requests": len(self._active_requests),
            "queue_size": self.num_pending_requests,
            "running_requests": self.num_running_requests,
        }

    @property
    def monitoring_active(self) -> bool:
        """Check if monitoring services are currently active.

        Returns:
            True if monitoring has been initialized and is running.
        """
        monitoring = getattr(self, "_monitoring", None)
        return bool(monitoring is not None and monitoring.monitoring_active)
