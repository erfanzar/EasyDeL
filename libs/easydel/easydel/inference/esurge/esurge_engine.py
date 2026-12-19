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

"""eSurge Engine — high-performance continuous-batching inference engine for EasyDeL."""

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
    from easydel.modules.auto.auto_modeling import PreTrainedLoading

    from ..openai_api_modules import ChatCompletionStreamResponse
    from .request import AdmissionRecord

DEFAULT_DECODE_INTERVAL_TOKENS = 4
DEFAULT_DECODE_INTERVAL_SECS = 0.02
WORKER_DRAIN_MAX_RETRIES = 3
WORKER_DRAIN_INITIAL_DELAY = 0.1
_SCHEDULER_HEARTBEAT_WARN_S = flags.get_float(flags.EASYDEL_HEARTBEAT_WARN_S)
_SCHEDULER_HEARTBEAT_WARN_INTERVAL_S = flags.get_float(flags.EASYDEL_HEARTBEAT_WARN_INTERVAL_S)
SamplingCallable = typing.Callable[[SamplingParams, dict[str, typing.Any]], SamplingParams | None] | None

PURE_DATA_MESH_AXIS = "dp"
MODEL_SHARDING_MESH_AXES = ("pp", "fsdp", "ep", "tp", "sp")

_HEAP_FREEZE = {"holders": 0}
_HEAP_FREEZE_LOCK = threading.Lock()
_BACKEND_DEFAULT_BATCHED_TOKENS = {"gpu": 2048, "tpu": 8192}
_MM_CONTENT_TYPES = frozenset(("image", "image_url", "input_image", "video", "video_url", "input_video"))
_MM_CONTENT_KEYS = ("image", "image_url", "video", "video_url")


class _DelegateProp:
    """Descriptor forwarding attribute reads (and optional writes) to a sub-component."""

    __slots__ = ("_attr", "_coerce", "_owner", "_writable")

    def __init__(self, owner: str, attr: str, *, coerce: Any = None, writable: bool = False) -> None:
        self._owner = owner
        self._attr = attr
        self._coerce = coerce
        self._writable = writable

    def __get__(self, obj: Any, objtype: type | None = None) -> Any:
        if obj is None:
            return self
        val = getattr(getattr(obj, self._owner), self._attr)
        return self._coerce(val) if self._coerce is not None else val

    def __set__(self, obj: Any, value: Any) -> None:
        if not self._writable:
            raise AttributeError(f"property '{self._attr}' of '{type(obj).__name__}' object has no setter")
        setattr(getattr(obj, self._owner), self._attr, self._coerce(value) if self._coerce is not None else value)


def _freeze_heap() -> tuple[int, float]:
    """Run one full GC and freeze survivors via ``gc.freeze``; paired with ``_release_heap_freeze``."""
    with _HEAP_FREEZE_LOCK:
        start = time.perf_counter()
        gc.collect()
        took = time.perf_counter() - start
        gc.freeze()
        _HEAP_FREEZE["holders"] += 1
        return gc.get_freeze_count(), took


def _release_heap_freeze() -> None:
    """Release one hold of ``_freeze_heap``, unfreezing when the final holder exits."""
    with _HEAP_FREEZE_LOCK:
        if _HEAP_FREEZE["holders"] <= 0:
            return
        _HEAP_FREEZE["holders"] -= 1
        if _HEAP_FREEZE["holders"] == 0:
            gc.unfreeze()


def data_parallel_axis_shards_model(axis: str, axis_sizes: typing.Mapping[str, int]) -> bool:
    """Return True when ``axis`` is a model-sharding mesh axis with size > 1."""
    if axis == PURE_DATA_MESH_AXIS or axis not in MODEL_SHARDING_MESH_AXES:
        return False
    return int(axis_sizes.get(axis, 1) or 1) > 1


def _normalize_data_parallelism_axis(axis: str) -> str:
    axis_name = str(axis).strip()
    if not axis_name:
        raise ValueError("`data_parallelism_axis` must be a non-empty string.")
    return axis_name


def _resolve_cache_attention_axis(cache_config) -> str:
    axis = cache_config.attention_data_parallel_axis
    return _normalize_data_parallelism_axis(cache_config.data_parallelism_axis if axis is None else axis)


def _clear_delta_history(output: Any) -> None:
    history = getattr(output, "tool_call_delta_history", None)
    if isinstance(history, list):
        history.clear()


def _pop_request_events(engine: Any, request_id: str, n_samples: int) -> None:
    """Remove parent and per-sample events/waiters for ``request_id`` under ``_request_lock``."""
    registry = getattr(engine, "_registry", None)
    with engine._request_lock:
        engine._request_events.pop(request_id, None)
        if registry is not None:
            if hasattr(registry, "async_waiters"):
                registry.async_waiters.pop(request_id, None)
            if hasattr(registry, "finish_events"):
                registry.finish_events.pop(request_id, None)
        if n_samples > 1:
            for sample_idx in range(n_samples):
                engine._request_events.pop(f"{request_id}-{sample_idx}", None)


def _refresh_multimodal_manager(mm_manager: Any, model: Any = None, *, close: bool = False) -> None:
    """Update model reference and clear cache (or close) on ``mm_manager``."""
    if mm_manager is None:
        return
    if close and callable(getattr(mm_manager, "close", None)):
        mm_manager.close()
        return
    if callable(getattr(mm_manager, "set_model", None)):
        mm_manager.set_model(model)
    elif hasattr(mm_manager, "model"):
        mm_manager.model = model
    if callable(getattr(mm_manager, "clear_cache", None)):
        mm_manager.clear_cache()
    elif getattr(mm_manager, "cache", None) is not None:
        mm_manager.cache.clear()


def _destroy_kv_cache_and_reconcile(engine: Any, reason: str) -> None:
    engine.runner.destroy_kv_cache()
    engine._kv_cache_valid = False
    engine._reset_or_reconcile_core_for_kv_cache(reason=reason)
    engine._log_cache_event("kv_cache_destroyed", {"reason": reason})


def _new_stream_cursor() -> dict[str, Any]:
    return {
        "last_update_seq": -1,
        "last_accumulated_text": "",
        "last_raw_accumulated_text": "",
        "last_accumulated_reasoning": "",
        "saw_tool_delta_history": False,
        "last_fallback_delta_tool_calls": None,
    }


def _best_effort_abort_and_release(engine: Any, request_id: str) -> None:
    for fn in (engine.abort_request, engine._release_output_consumer):
        try:
            fn(request_id)
        except Exception:
            pass


def _best_effort_rollback_and_release(engine: Any, request_id: str, child_ids: list[str]) -> None:
    try:
        engine._admission.rollback_request(request_id, child_ids)
    except Exception:
        pass
    try:
        engine._release_output_consumer(request_id)
    except Exception:
        pass


@dataclass
class CompletionOutput:
    """Single completion result within a ``RequestOutput``."""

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
        return min(v for _, v in self.weight_version_segments) if self.weight_version_segments else None

    @property
    def newest_weight_version(self) -> int | None:
        return max(v for _, v in self.weight_version_segments) if self.weight_version_segments else None


@dataclass
class RequestOutput:
    """Generation request output with streaming deltas, parsed tool/reasoning fields, and metrics."""

    request_id: str
    prompt: str | list[str]
    prompt_token_ids: list[list[int]] | list[int]
    outputs: list[CompletionOutput]
    finished: bool = False
    metrics: dict[str, Any] | None = None

    accumulated_text: str = ""
    delta_text: str = ""
    raw_accumulated_text: str = ""
    raw_delta_text: str = ""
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
        vs = [v for c in self.outputs if (v := c.oldest_weight_version) is not None]
        return min(vs) if vs else None

    @property
    def newest_weight_version(self) -> int | None:
        vs = [v for c in self.outputs if (v := c.newest_weight_version) is not None]
        return max(vs) if vs else None

    @property
    def oldest_kv_weight_version(self) -> int | None:
        vs = [v for c in self.outputs if (v := c.oldest_kv_weight_version) is not None]
        return min(vs) if vs else None

    def get_text(self) -> str:
        """Return accumulated text or the first completion's text."""
        return self.accumulated_text or (self.outputs[0].text if self.outputs else "")

    def get_summary(self) -> dict[str, Any]:
        """Return a summary dictionary of key completion metrics."""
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
    """High-level continuous-batching inference engine composing runner, scheduler loop, output pipeline, and plane."""

    max_model_len = _DelegateProp("runtime_config", "max_model_len")
    max_num_seqs = _DelegateProp("runtime_config", "max_num_seqs")
    silent_mode = _DelegateProp("parsing_config", "silent_mode", coerce=bool)
    ignore_stop_strings_in_reasoning = _DelegateProp("parsing_config", "ignore_stop_strings_in_reasoning", coerce=bool)
    decode_interval_tokens = _DelegateProp("_output_pipeline", "decode_interval_tokens", coerce=int, writable=True)
    decode_interval_secs = _DelegateProp("_output_pipeline", "decode_interval_secs", coerce=float, writable=True)

    _TOOL_PROTOCOL_TOKEN_RE = re.compile(
        r"^(?:<[/|｜]*tool(?:[_▁](?:calls?|responses?|results?|outputs?|section|argument|sep|begin|start|end))*[|｜]*>"
        r"|\[/?tool(?:_calls?|_responses?)?\])$",
        re.IGNORECASE,
    )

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
        """Initialize the eSurge inference engine from sectioned configs and launch its background scheduler."""
        from easydel.modules.auto.auto_modeling import PreTrainedLoading
        from easydel.utils.compilation_cache import cache_namespace, configure_compilation_cache

        self.decoding_engine = normalize_decoding_engine(decoding_engine)
        loading_data = dict(loading_kwargs or {})
        configured_model = loading_data.pop("pretrained_model_name_or_path", None)
        if configured_model is not None and configured_model != model:
            logger.warning(
                "`loading_kwargs.pretrained_model_name_or_path` is ignored; use the top-level `model` argument."
            )
        processor = (
            loading_data.pop("processor", None)
            if processor is None
            else (loading_data.pop("processor", None), processor)[1]
        )
        loading_data.pop("tokenizer", None)
        loading_data["pretrained_model_name_or_path"] = model
        loading_data["processor"] = processor
        self.loading_kwargs = PreTrainedLoading.coerce_config(loading_data)
        self.compilation_cache_dir = configure_compilation_cache(cache_namespace(model))

        if isinstance(drafter, Mapping):
            if drafter_config is not None:
                raise ValueError("Pass either `drafter` as a config mapping or `drafter_config`, not both.")
            drafter_config, drafter = drafter, None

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
            agg = eSurgeConfig.coerce_config(config)
            runtime, cache, context, workers = agg.runtime, agg.cache, agg.context, agg.workers
            parsing, vision, distributed, drafter_config = agg.parsing, agg.vision, agg.distributed, agg.drafter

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

        self._sampling_params_callback = self.parsing_config.sampling_params_callback
        dtype = self.loading_kwargs.dtype if self.loading_kwargs.dtype is not None else jnp.bfloat16
        self._info = logger.info if not self.parsing_config.silent_mode else (lambda *args, **kwargs: None)

        reserve_tokens = (
            self.runtime_config.max_num_seqs
            if self.context_config.reserve_tokens is None
            else self.context_config.reserve_tokens
        )
        self.reserve_tokens = reserve_tokens
        if self.runtime_config.max_model_len <= reserve_tokens:
            raise ValueError(
                f"Configuration error: max_model_len={self.runtime_config.max_model_len} <= reserve_tokens={reserve_tokens}"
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
        model = (
            select_decoding_engine(assets.model, self.decoding_engine)
            if self.decoding_engine is not None
            else assets.model
        )
        self.processor = assets.processor
        self.tokenizer = assets.tokenizer
        self._apply_data_parallel_axis_to_model(model)
        self._warn_if_data_parallel_axis_shards_the_model(model)

        self._multimodal_manager: MultiModalManager | None = (
            MultiModalManager(
                processor=self.processor,
                model=model,
                resolution_buckets=self.vision_config.resolution_buckets,
                cache_capacity_mb=self.vision_config.vision_cache_capacity_mb,
                enable_cache=True,
            )
            if self.processor is not None
            else None
        )
        self._monitoring = MonitoringStack(
            info=self._info, model_name=self.runtime_config.esurge_name or assets.model_name
        )
        self._engine_loop: EngineLoop | None = None
        self._scheduler_running = False
        self._kv_cache_valid = True
        self._paused = False
        self._weight_version = 0
        self._failed_detokenizer_resets: set[str] = set()
        self._detokenizer_cleanup_threshold = 100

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
            logger.warning("Disabling async scheduling: this drafter has no spec_step program.")
            runner_async_scheduling = False

        max_num_batched_tokens = self.runtime_config.max_num_batched_tokens
        if max_num_batched_tokens is NOT_GIVEN:
            backend = jax.default_backend()
            if (default_floor := _BACKEND_DEFAULT_BATCHED_TOKENS.get(backend)) is not None:
                max_num_batched_tokens = min(
                    max(default_floor, self.runtime_config.max_num_seqs), self.runtime_config.max_model_len
                )
                logger.info(
                    f"{backend.upper()} backend detected and `max_num_batched_tokens` was not provided; "
                    f"defaulting to {max_num_batched_tokens} tokens/step. "
                    "Pass an explicit int to override, or pass `None` to disable this auto-default "
                    "(falls back to `max_model_len`)."
                )
            else:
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
            self.runner.compile(max_num_batched_tokens=max_num_batched_tokens)

        long_prefill_token_threshold = self.runtime_config.long_prefill_token_threshold
        if long_prefill_token_threshold is None and self.runner.pipeline_plan.is_enabled:
            long_prefill_token_threshold = int(self.runtime_config.min_input_pad)
            logger.debug(
                "PP inference enabled; defaulting long_prefill_token_threshold to min_input_pad=%d.",
                long_prefill_token_threshold,
            )

        self._runner_async_scheduling = runner_async_scheduling
        self._long_prefill_token_threshold = long_prefill_token_threshold
        self._scheduler_max_num_batched_tokens = max_num_batched_tokens
        self.core = self._build_core()

        self._registry = RequestRegistry(max_outputs=self.worker_config.max_request_outputs)
        self._active_requests = self._registry.records
        self._request_outputs = self._registry.outputs
        self._request_events = self._registry.events
        self._max_request_outputs = self._registry.max_outputs
        self._finished_request_ids = self._registry.finished_ids
        self._request_lock = self._registry.request_lock
        self._output_lock = self._registry.output_lock
        self._output_event = self._registry.output_event
        self._parser_stop_queue: queue.SimpleQueue[dict[str, str]] = queue.SimpleQueue()

        self.extra_eos_token_ids = self.parsing_config.extra_eos_token_ids or []
        self.extra_stops = normalize_stop_sequences(self.parsing_config.extra_stops)
        self._scheduler_lock = threading.RLock()
        self._scheduler_exception: BaseException | None = None
        self._scheduler_exception_tb: str | None = None

        self._generation_config_dict = assets.generation_config_dict
        self._generation_config_eos_token_ids = assets.generation_config_eos_ids
        self.__eos_ids = list(assets.eos_token_ids)
        self.__eos_set = set(assets.eos_token_ids)
        self._primary_eos_token_id = self.__eos_ids[0] if self.__eos_ids else None
        self._eos_ids = self.__eos_ids
        self._eos_set = self.__eos_set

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

        if str(self.distributed_config.coordination or "replicated") == "zmq" and jax.process_count() > 1:
            self._distributed_config_fingerprint = make_config_fingerprint(
                {
                    "max_model_len": self.runtime_config.max_model_len,
                    "max_num_seqs": self.runtime_config.max_num_seqs,
                    "page_size": self.cache_config.page_size,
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
            )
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
                tokenizer_source=str(getattr(assets, "tokenizer_source", None) or self._possible_name or ""),
                page_size=int(self.cache_config.page_size),
            ),
        )
        if hasattr(self._step_coordinator, "set_stats_provider"):
            self._step_coordinator.set_stats_provider(self._queue_stats_snapshot)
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
        self.runner.host_payloads_replicated = self.distributed_world_size > 1

        self.initiate()

    def _freeze_startup_heap(self) -> None:
        if not bool(getattr(getattr(self, "runtime_config", None), "freeze_startup_heap", False)):
            return
        if getattr(self, "_holds_heap_freeze", False):
            return
        frozen, took = _freeze_heap()
        self._holds_heap_freeze = True
        self._info(f"Froze {frozen:,} objects after a full garbage collection of {took:.2f}s")

    def _drop_heap_freeze(self) -> None:
        if getattr(self, "_holds_heap_freeze", False):
            self._holds_heap_freeze = False
            _release_heap_freeze()

    @property
    def _scheduler_running(self) -> bool:
        loop = getattr(self, "_engine_loop", None)
        return bool(loop.running) if loop is not None else bool(getattr(self, "_scheduler_running_fallback", False))

    @_scheduler_running.setter
    def _scheduler_running(self, value: bool) -> None:
        loop = getattr(self, "_engine_loop", None)
        if loop is not None:
            loop.running = bool(value)
        else:
            self._scheduler_running_fallback = bool(value)

    def _queue_stats_snapshot(self):
        from .distributed.wire import QueueStats

        try:
            running, waiting, _free, pending = (int(x) for x in self.core.counts()[:4])
            return QueueStats(num_waiting=waiting, num_running=running, pending_prefill_tokens=pending)
        except Exception:
            return QueueStats()

    @property
    def alive(self) -> bool:
        return self._generation_alive

    @property
    def is_coordination_leader(self) -> bool:
        coord = getattr(self, "_step_coordinator", None)
        return coord is None or bool(getattr(coord, "is_leader", True))

    def wait_for_shutdown(self, timeout: float | None = None) -> bool:
        """Block a coordination worker rank until its replay thread stops."""
        if self.is_coordination_leader:
            raise RuntimeError("wait_for_shutdown() is for coordination worker ranks; the leader serves requests.")
        thread = getattr(self, "_worker_replay_thread", None)
        if thread is None:
            raise RuntimeError("The worker replay loop is not running; call initiate() first.")
        thread.join(timeout)
        if thread.is_alive():
            return False
        if (failure := getattr(self, "_scheduler_exception", None)) is not None:
            raise RuntimeError("The worker replay loop failed.") from failure
        return True

    @property
    def _generation_alive(self) -> bool:
        if self._scheduler_running:
            return True
        thread = getattr(self, "_worker_replay_thread", None)
        return thread is not None and thread.is_alive()

    @cached_property
    def esurge_name(self) -> str:
        return self.runtime_config.esurge_name or self._possible_name

    @property
    def distributed_mode(self) -> bool:
        return int(getattr(self._step_coordinator, "world_size", 1) or 1) > 1

    def set_sampling_params_callback(
        self, callback: typing.Callable[[SamplingParams, dict[str, typing.Any]], SamplingParams | None] | None
    ) -> None:
        self._sampling_params_callback = callback

    def _install_side_input_tokenizer_state(self) -> None:
        from .multimodal.side_inputs import model_has_side_inputs

        model = getattr(self.runner, "model", None)
        if model is None or not model_has_side_inputs(model):
            return
        prepare = getattr(type(model), "esurge_prepare_tokenizer", None)
        if prepare is not None and (state := prepare(model, getattr(self, "tokenizer", None))) is not None:
            self.runner.set_side_input_tokenizer_state(state)

    def _apply_data_parallel_axis_to_model(self, model: EasyDeLBaseModule) -> None:
        del model

    def _warn_if_data_parallel_axis_shards_the_model(self, model: EasyDeLBaseModule) -> None:
        axis = self.data_parallelism_axis
        mesh = getattr(getattr(model, "config", None), "mesh", None)
        axis_sizes = dict(getattr(mesh, "shape", {}) or {})
        if not data_parallel_axis_shards_model(axis, axis_sizes):
            return
        logger.warning(
            "eSurge `data_parallelism_axis=%r` is a model-sharding axis of size %d, not a pure data axis. "
            "Attention will shard requests over the same mesh axis the weights are split on, which reshards "
            "activations between attention and the model body on every layer and slows the forward pass "
            "(measured ~3.9x higher decode-step latency on a 4-way fsdp axis vs a size-1 dp axis). "
            "Prefer `data_parallelism_axis=%r`; it keeps one scheduler and leaves weight sharding to %r. "
            "Only choose %r when the pre-cap KV page ceiling is the binding constraint, since scaling that "
            "ceiling by the axis size is the sole benefit.",
            axis,
            int(axis_sizes.get(axis, 1) or 1),
            PURE_DATA_MESH_AXIS,
            axis,
            axis,
        )

    def _instantiate_reasoning_parser_for_metadata(self):
        if self._reasoning_parser_class is None or self.tokenizer is None:
            return None
        try:
            return self._reasoning_parser_class(self.tokenizer)
        except Exception:
            return None

    def _find_str_attr(self, parser, attr_name: str) -> str | None:
        for candidate in (parser, getattr(parser, "_delegate", None), self._reasoning_parser_class):
            if isinstance(token := getattr(candidate, attr_name, None), str) and token:
                return token
        return None

    def _resolve_reasoning_boundary_token(self, attr_name: str) -> str | None:
        return self._find_str_attr(self._instantiate_reasoning_parser_for_metadata(), attr_name)

    def _resolve_reasoning_boundary_token_id(self, attr_name: str, token_attr_name: str) -> int | None:
        parser = self._instantiate_reasoning_parser_for_metadata()
        for candidate in (parser, getattr(parser, "_delegate", None)):
            if isinstance(token_id := getattr(candidate, attr_name, None), int):
                return token_id
        token = self._find_str_attr(parser, token_attr_name)
        if token is None or self.tokenizer is None:
            return None
        try:
            vocab = self.tokenizer.get_vocab()
        except Exception:
            vocab = None
        if isinstance(vocab, dict) and isinstance(tid := vocab.get(token), int):
            return tid
        return None

    @property
    def think_start_token(self) -> str | None:
        return self._resolve_reasoning_boundary_token("start_token")

    @property
    def think_end_token(self) -> str | None:
        return self._resolve_reasoning_boundary_token("end_token")

    @property
    def think_start_token_id(self) -> int | None:
        return self._resolve_reasoning_boundary_token_id("_start_token_id", "start_token")

    @property
    def think_end_token_id(self) -> int | None:
        return self._resolve_reasoning_boundary_token_id("_end_token_id", "end_token")

    def close(self) -> None:
        """Idempotently release every engine resource and break cyclic back-references."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        self._close_step("restore signal diagnostics", self._uninstall_signal_diagnostics)
        if getattr(self, "_scheduler_running", False) or getattr(self, "_worker_replay_thread", None) is not None:
            self._close_step("terminate", self.terminate)

        for label, attr in (("idle monitor", "_idle_monitor"), ("output pipeline", "_output_pipeline")):
            obj = getattr(self, attr, None)
            if obj is not None:
                for method in ("close", "stop"):
                    if hasattr(obj, method):
                        self._close_step(f"{label} {method}", getattr(obj, method))
                        break

        if (plane := getattr(self, "_request_plane", None)) is not None:
            if getattr(plane, "owns_scheduling", False) and hasattr(plane, "shutdown"):
                self._close_step("request plane shutdown", plane.shutdown)
            elif hasattr(plane, "fail_pending"):
                self._close_step("request plane fail_pending", lambda: plane.fail_pending("engine closed"))

        if (monitoring := getattr(self, "_monitoring", None)) is not None:
            if getattr(monitoring, "monitoring_active", False) or getattr(monitoring, "has_active_resources", False):
                self._close_step("stop monitoring", self.stop_monitoring)
            if hasattr(monitoring, "close"):
                self._close_step("monitoring close", monitoring.close)

        if getattr(self, "_profiling_active", False):
            self._close_step("stop profiling", self.stop_profiling)

        if (registry := getattr(self, "_registry", None)) is not None:

            def _clear_registry_and_metrics() -> None:
                if (mc := get_metrics_collector()) is not None:
                    with registry.output_lock:
                        unfinished = [rid for rid, ro in registry.outputs.items() if not getattr(ro, "finished", False)]
                    for rid in unfinished:
                        mc.complete_request(rid, finish_reason="abort")
                if hasattr(registry, "clear_all"):
                    registry.clear_all()

            self._close_step("registry clear", _clear_registry_and_metrics)

        for label, attr in (("core shutdown", "core"), ("worker shutdown", "_worker_manager")):
            obj = getattr(self, attr, None)
            if obj is not None and hasattr(obj, "shutdown"):
                self._close_step(label, obj.shutdown)

        if (coord := getattr(self, "_step_coordinator", None)) is not None:
            if hasattr(coord, "shutdown"):
                self._close_step("coordinator shutdown", lambda: coord.shutdown("engine closed"))
            for name, method in (
                ("stats provider", "set_stats_provider"),
                ("plane handler", "set_plane_handler"),
                ("client evict handler", "set_client_evict_handler"),
            ):
                if hasattr(coord, method):
                    self._close_step(f"coordinator clear {name}", lambda m=getattr(coord, method): m(None))

        if (runner := getattr(self, "runner", None)) is not None:
            if callable(getattr(runner, "reset_state", None)):
                self._close_step("runner reset_state", runner.reset_state)
            if callable(getattr(runner, "destroy_kv_cache", None)):

                def _destroy_kv() -> None:
                    runner.destroy_kv_cache()
                    self._kv_cache_valid = False

                self._close_step("runner destroy_kv_cache", _destroy_kv)
            if callable(getattr(runner, "release_model_state", None)):
                self._close_step(
                    "runner release_model_state", lambda: runner.release_model_state(clear_compiled_cache=True)
                )
            if hasattr(runner, "shutdown"):
                self._close_step("runner shutdown", runner.shutdown)
            if callable(getattr(runner, "close", None)):
                self._close_step("runner close", runner.close)
            self.runner = None

        if (drafter := getattr(self, "drafter", None)) is not None:
            if callable(getattr(drafter, "release_target_model", None)):
                self._close_step("drafter release_target_model", drafter.release_target_model)
            self.drafter = None

        if (mm := getattr(self, "_multimodal_manager", None)) is not None:
            self._close_step("multimodal close", lambda: _refresh_multimodal_manager(mm, None, close=True))
            self._multimodal_manager = None

        if (loop := getattr(self, "_engine_loop", None)) is not None and callable(getattr(loop, "close", None)):
            self._close_step("engine loop close", loop.close)
        if (admission := getattr(self, "_admission", None)) is not None:
            if callable(getattr(admission, "close", None)):
                self._close_step("admission close", admission.close)
            elif hasattr(admission, "_callback_engine"):
                admission._callback_engine = None
            self._admission = None

        for attr in (
            "_engine_loop",
            "_idle_monitor",
            "_output_pipeline",
            "_request_plane",
            "_monitoring",
            "_step_coordinator",
            "_sampling_params_callback",
        ):
            if hasattr(self, attr):
                setattr(self, attr, None)
        self._close_step("heap unfreeze", self._drop_heap_freeze)

    @staticmethod
    def _close_step(name: str, step: typing.Callable[[], typing.Any]) -> None:
        try:
            step()
        except Exception:
            logger.debug("eSurge close: %s failed", name, exc_info=True)

    def __del__(self):
        self.close()

    def __repr__(self):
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
        return format_chat_prompt(
            self.tokenizer,
            messages,
            add_generation_prompt=add_generation_prompt,
            chat_template=chat_template,
            tools=tools,
            chat_template_kwargs=chat_template_kwargs,
        )

    def _tokenize_prompt(self, request_id: str, prompt: str) -> list[int]:
        return self._tokenizer_client.tokenize(request_id, prompt)

    def _tokenize_prompts(self, request_ids: list[str], prompts: list[str]) -> list[list[int]]:
        if len(prompts) == 1:
            return [self._tokenize_prompt(request_ids[0], prompts[0])]
        return self._tokenizer_client.tokenize_batch(list(prompts))

    @staticmethod
    def _compute_snapshot_delta_text(current_text: str, previous_text: str, fallback_delta: str) -> str:
        return compute_stream_delta_text(current_text, previous_text, fallback_delta)

    def _has_active_work(self) -> bool:
        return self.num_running_requests != 0 or self.num_pending_requests != 0 or bool(self._active_requests)

    def _perform_idle_reset(self) -> None:
        if self.distributed_mode:
            logger.debug("Skipping autonomous IdleMonitor reset in multi-host ZMQ mode.")
            return
        self.pause()
        self.resume()

    def _touch_activity(self) -> None:
        self._idle_monitor.touch()

    def _start_idle_monitor(self) -> None:
        self._idle_monitor.start()

    def _stop_idle_monitor(self) -> None:
        self._idle_monitor.stop()

    def _schedule_requests_direct(self, scheduler_requests: list[AdmissionRecord]) -> None:
        with self._scheduler_lock:
            if getattr(self, "_updating_weights", False):
                raise RuntimeError("Cannot admit requests while model weights are being updated")
            self.core.add_requests(list(scheduler_requests))

    def _submit_scheduler_requests(self, scheduler_requests: list[AdmissionRecord]) -> None:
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
        pixel_values: Any | None = None,
        image_grid_thw: Any | None = None,
        pixel_values_videos: Any | None = None,
        video_grid_thw: Any | None = None,
        mm_features: list | None = None,
        *,
        track_tool_call_delta_history: bool = True,
        defer_detokenize_until_finish: bool = False,
    ) -> list[AdmissionRecord] | None:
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
        return self._admission.generate_request_id()

    def _prepare_sampling_params_for_request(
        self, template: SamplingParams, *, request_id: str, prompt: str
    ) -> SamplingParams:
        return self._admission.prepare_sampling_params_for_request(template, request_id=request_id, prompt=prompt)

    def _resolve_tool_protocol_token_ids(self) -> tuple[int, ...]:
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
        pat = self._TOOL_PROTOCOL_TOKEN_RE
        ids = tuple(sorted(int(tid) for txt, tid in vocab.items() if pat.match(str(txt)) is not None))
        self._tool_protocol_token_cache = (tokenizer, ids)
        return ids

    def _reasoning_parser_requires_special_tokens(self) -> bool:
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
                requires = probe.skip_special_tokens is False
            except Exception:
                pass

        if not requires:
            delimiters: set[str] = set()
            for cand in (parser, getattr(parser, "_delegate", None), parser_cls):
                if cand is None:
                    continue
                for attr in ("start_token", "end_token", "CHANNEL_START", "CHANNEL_END"):
                    if isinstance(v := getattr(cand, attr, None), str) and v:
                        delimiters.add(v)
                for attr in ("reasoning_start_tokens", "reasoning_end_tokens"):
                    if isinstance(vs := getattr(cand, attr, None), (tuple, list, set, frozenset)):
                        delimiters.update(v for v in vs if isinstance(v, str) and v)
            if delimiters:
                specials: set[str] = set()
                if isinstance(all_sp := getattr(tokenizer, "all_special_tokens", None), (list, tuple, set, frozenset)):
                    specials.update(str(t) for t in all_sp if t)
                if isinstance(added := getattr(tokenizer, "added_tokens_decoder", None), dict):
                    specials.update(
                        c
                        for tok in added.values()
                        if getattr(tok, "special", False) and isinstance(c := getattr(tok, "content", None), str) and c
                    )
                requires = any(d in specials or any(st and st in d for st in specials) for d in delimiters)

        self._reasoning_special_tokens_cache = (parser_cls, tokenizer, requires)
        return requires

    def _prepare_chat_sampling_params(
        self,
        sampling_params: SamplingParams | None,
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
    ) -> SamplingParams:
        del tool_choice
        params = SamplingParams() if sampling_params is None else clone_sampling_params(sampling_params)
        if tools:
            params.skip_special_tokens = False
            return params
        if tool_ids := self._resolve_tool_protocol_token_ids():
            bias = dict(params.logit_bias or {})
            for tid in tool_ids:
                bias[tid] = min(float(bias.get(tid, 0.0)), -100.0)
            params.logit_bias = bias
        params.skip_special_tokens = not self._reasoning_parser_requires_special_tokens()
        return params

    @staticmethod
    def _to_python_scalar(value: Any) -> Any:
        if hasattr(value, "item"):
            try:
                return value.item()
            except Exception:
                pass
        return value

    def _sanitize_metrics_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {k: self._to_python_scalar(v) for k, v in payload.items()}

    def _kv_cache_metadata(self) -> dict[str, Any]:
        meta = getattr(getattr(self.runner, "executor_manager", None), "metadata", None)
        details: dict[str, Any] = {
            "max_model_len": self.runtime_config.max_model_len,
            "max_num_seqs": self.runtime_config.max_num_seqs,
            "page_size": self.cache_config.page_size,
        }
        if meta is not None:
            for attr in ("num_pages", "page_size", "max_model_length", "hbm_utilization"):
                if (val := getattr(meta, attr, None)) is not None:
                    details[attr] = self._to_python_scalar(val)
        return details

    def _record_cache_event(self, event: str, payload: dict[str, Any]) -> None:
        if mc := get_metrics_collector():
            mc.record_cache_event(event, payload)

    def _log_cache_event(self, event: str, extra: dict[str, Any] | None = None) -> None:
        payload = self._kv_cache_metadata()
        if extra:
            payload.update(extra)
        sanitized = self._sanitize_metrics_payload(payload)
        self._info("KV cache %s: %s", event, sanitized)
        self._record_cache_event(event, sanitized)

    def _drain_pipeline_workers(self, reason: str) -> None:
        manager = getattr(self, "_worker_manager", None)
        if not manager:
            return
        retry_delay = WORKER_DRAIN_INITIAL_DELAY
        for attempt in range(WORKER_DRAIN_MAX_RETRIES):
            try:
                manager.drain_workers()
                self._info("Drained tokenizer/detokenizer workers (%s)", reason)
                return
            except Exception as e:
                if attempt < WORKER_DRAIN_MAX_RETRIES - 1:
                    logger.warning(
                        "Failed to drain workers (attempt %d/%d): %s. Retrying in %.2fs...",
                        attempt + 1,
                        WORKER_DRAIN_MAX_RETRIES,
                        e,
                        retry_delay,
                    )
                    time.sleep(retry_delay)
                    retry_delay *= 2
                else:
                    logger.error(
                        "Failed to drain tokenizer/detokenizer workers after %d attempts during %s",
                        WORKER_DRAIN_MAX_RETRIES,
                        reason,
                        exc_info=True,
                    )

    def abort_request(self, request_id: str) -> None:
        """Atomically abort a parent or child request, freeing KV pages and waking waiters."""
        if (plane := getattr(self, "_request_plane", None)) is not None:
            (plane.notify_local_abort if plane.owns_scheduling else plane.notify_abort)(request_id)

        detok_reset_ids: set[str] = set()
        parent_id, sample_idx = request_id, 0
        mc = get_metrics_collector()
        abort_ids: set[str] = set()

        with self._scheduler_lock, self._request_lock, self._output_lock:
            before_run, before_wait = self.core.num_running, self.core.num_waiting
            rd = self._active_requests.get(request_id)
            rd_present = rd is not None
            if rd is not None:
                parent_id = rd.parent_request_id or request_id
                sample_idx = int(rd.sample_index or 0)

            live = self.core.record_of(request_id)
            if live is not None:
                abort_ids.add(request_id)
                parent_id = live.parent_request_id or parent_id
                if rd is None:
                    sample_idx = int(getattr(live, "sample_index", 0) or 0)
            abort_ids.update(self.core.children_of(request_id))

            cur_out = self._request_outputs.get(parent_id)
            output_finished = cur_out is not None and cur_out.finished
            sample_finished = (
                cur_out is not None
                and request_id != parent_id
                and 0 <= sample_idx < len(cur_out.outputs)
                and cur_out.outputs[sample_idx].finish_reason is not None
            )

            if abort_ids:
                self.core.finish_requests(sorted(abort_ids), FINISH_ABORT)
                detok_reset_ids |= abort_ids

            cleanup_ids = set(abort_ids) | {
                rid
                for rid, rec in self._active_requests.items()
                if getattr(rec, "parent_request_id", None) == request_id
            }
            detok_reset_ids |= cleanup_ids

            for rid in cleanup_ids:
                self._active_requests.pop(rid, None)
                if rid != parent_id:
                    self._request_events.pop(rid, None)
            self._active_requests.pop(parent_id, None)

            ro = self._request_outputs.get(parent_id)
            ro_present = ro is not None
            n_samples = len(ro.outputs) if ro is not None else 0
            if output_finished or sample_finished:
                logger.debug("Preserving finished output for aborted request %s", request_id)
            elif ro is not None:
                if request_id == parent_id:
                    ro.finished = True
                    for out in ro.outputs:
                        if out.finish_reason is None:
                            out.finish_reason = "abort"
                    if mc:
                        mc.complete_request(parent_id, finish_reason="abort")
                else:
                    if 0 <= sample_idx < len(ro.outputs):
                        ro.outputs[sample_idx].finish_reason = "abort"
                    ro.finished = all(out.finish_reason is not None for out in ro.outputs)
                    if ro.finished and mc:
                        mc.complete_request(parent_id, finish_reason="abort")
                ro.update_seq += 1
            elif rd_present and mc:
                mc.complete_request(parent_id, finish_reason="abort")

            ev = self._request_events.get(parent_id)
            after_run, after_wait = self.core.num_running, self.core.num_waiting
            if not detok_reset_ids and not (output_finished or sample_finished):
                detok_reset_ids.add(request_id)

        for rid in detok_reset_ids:
            try:
                self._detokenizer_client.reset(rid)
                self._failed_detokenizer_resets.discard(rid)
            except Exception:
                logger.debug("Failed to reset detokenizer state for %s", rid, exc_info=True)
                self._failed_detokenizer_resets.add(rid)

        if len(self._failed_detokenizer_resets) >= self._detokenizer_cleanup_threshold:
            self._cleanup_detokenizer_state()

        registry = getattr(self, "_registry", None)
        if registry is not None and hasattr(registry, "notify_requests_many"):
            registry.notify_requests_many((parent_id,))
        elif ev:
            ev.set()
        if ro is not None and ro.finished and registry is not None and hasattr(registry, "mark_finished"):
            registry.mark_finished(parent_id)
        if registry is not None and hasattr(registry, "notify_output_change"):
            registry.notify_output_change()
        else:
            self._output_event.set()

        if abort_ids:
            logger.warning(
                "Aborted request %s: matched_scheduler_ids=%s parent_request_id=%s "
                "scheduler_before(run=%s,wait=%s) scheduler_after(run=%s,wait=%s)",
                request_id,
                len(abort_ids),
                parent_id,
                before_run,
                before_wait,
                after_run,
                after_wait,
            )
        elif output_finished or sample_finished:
            logger.debug("Abort for already finished request %s; nothing left to cancel", request_id)
        else:
            logger.warning(
                "Abort requested for %s but no live scheduler requests matched. "
                "parent_request_id=%s active_request_present=%s output_present=%s "
                "scheduler_before(run=%s,wait=%s) scheduler_after(run=%s,wait=%s)",
                request_id,
                parent_id,
                rd_present,
                ro_present,
                before_run,
                before_wait,
                after_run,
                after_wait,
            )
        log_metrics_summary()

        if ro is not None and ro.finished and (registry is None or not registry.output_is_retained(parent_id)):
            with self._output_lock:
                _clear_delta_history(ro)
            _pop_request_events(self, parent_id, n_samples)
            if self._max_request_outputs is not None:
                with self._output_lock:
                    self._track_finished_output(parent_id)

    def _cleanup_detokenizer_state(self) -> None:
        if not self._failed_detokenizer_resets:
            return
        self._info("Attempting to clean up %d failed detokenizer states", len(self._failed_detokenizer_resets))
        cleared = set()
        for rid in list(self._failed_detokenizer_resets):
            try:
                self._detokenizer_client.reset(rid)
                cleared.add(rid)
            except Exception:
                pass
        self._failed_detokenizer_resets -= cleared
        if cleared:
            self._info("Successfully cleaned up %d detokenizer states", len(cleared))
        if self._failed_detokenizer_resets:
            logger.warning("%d detokenizer states still failed to reset", len(self._failed_detokenizer_resets))

    @property
    def num_pending_requests(self) -> int:
        with self._scheduler_lock:
            return self.core.num_waiting

    @property
    def num_running_requests(self) -> int:
        with self._scheduler_lock:
            return self.core.num_running

    def prefix_snapshot_stats(self) -> dict[str, int] | None:
        with self._scheduler_lock:
            return self.core.snapshot_stats()

    @staticmethod
    def _is_nonrecoverable_scheduler_error(exc: BaseException) -> bool:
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
        from easydel.infra.mixins.generation import EasyGenerationMixin

        cls = type(model)
        return any(
            (resolved := getattr(cls, attr, None)) is not None
            and resolved is not getattr(EasyGenerationMixin, attr, None)
            for attr in ("esurge_graphdef", "esurge_compatible_model", "get_esurge_compatible_model")
        )

    @classmethod
    def _split_graph_components_for_weight_update(cls, model: EasyDeLBaseModule):
        split_model = model
        if cls._model_overrides_esurge_graphdef(model):
            try:
                split_model = model.esurge_compatible_model
            except Exception:
                split_model = model
        gd, gs, go = split_model.split_module()
        return split_model, gd, gs, go

    def _apply_parser_stop_requests_locked(self, stop_string_finishes: dict[str, str]) -> None:
        if not stop_string_finishes:
            return
        for rid, stop_reason in stop_string_finishes.items():
            if (record := self.core.record_of(rid)) is not None:
                record.stop_reason = stop_reason
        self.core.finish_requests(list(stop_string_finishes), FINISH_STOP)

    def _enqueue_parser_stop_requests(self, stop_string_finishes: dict[str, str]) -> None:
        if not stop_string_finishes:
            return
        if (plane := getattr(self, "_request_plane", None)) is not None:
            if plane.owns_scheduling:
                stop_string_finishes = plane.translate_local_stop_hits(stop_string_finishes)
            else:
                stop_string_finishes = plane.forward_stop_hits(stop_string_finishes)
                if not stop_string_finishes:
                    return
        if (stop_queue := getattr(self, "_parser_stop_queue", None)) is None:
            with self._scheduler_lock:
                self._apply_parser_stop_requests_locked(dict(stop_string_finishes))
            return
        stop_queue.put(dict(stop_string_finishes))

    def _drain_parser_stop_requests_locked(self) -> None:
        if (stop_queue := getattr(self, "_parser_stop_queue", None)) is None:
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
        if cls._model_overrides_esurge_graphdef(model):
            try:
                compat = model.esurge_compatible_model
            except Exception:
                compat = None
            if compat is not None:
                return split_graphdef if split_graphdef is not None else compat.graphdef
            return model.esurge_graphdef
        return model._esurge_graphdef_from_graphdef(split_graphdef if split_graphdef is not None else model.graphdef)

    def _abort_scheduler_due_to_error(self, exc: BaseException) -> None:
        with self._request_lock:
            self._scheduler_exception = exc
            self._scheduler_exception_tb = traceback.format_exc()
        self._scheduler_running = False
        if (registry := getattr(self, "_registry", None)) is not None and hasattr(registry, "signal_all"):
            registry.signal_all()
        else:
            self._output_event.set()
            with self._request_lock:
                events = list(self._request_events.values())
            for ev in events:
                ev.set()

    def _raise_if_scheduler_failed(self) -> None:
        exc = self._scheduler_exception
        if exc is None:
            self._check_scheduler_heartbeat()
            return
        tb = self._scheduler_exception_tb
        raise RuntimeError(
            f"eSurge scheduler crashed: {exc}\n{tb}" if tb else f"eSurge scheduler crashed: {exc}"
        ) from exc

    def _install_signal_diagnostics(self) -> None:
        engine_ref = weakref.ref(self)

        def _dump_state(signum, frame):
            del frame
            sig_name = signal.Signals(signum).name if hasattr(signal, "Signals") else str(signum)
            engine = engine_ref()
            if engine is None:
                msg = f"eSurge received signal {sig_name} (engine already finalized)\n"
            else:
                try:
                    running: Any = "<locked>"
                    pending: Any = "<locked>"
                    lock, core = getattr(engine, "_scheduler_lock", None), getattr(engine, "core", None)
                    if lock is not None and core is not None and lock.acquire(blocking=False):
                        try:
                            counts = core.counts()
                            running, pending = int(counts[0]), int(counts[1])
                        except Exception:
                            running = pending = "?"
                        finally:
                            lock.release()
                    hb = getattr(engine, "_scheduler_heartbeat", None)
                    hb_age = f"{time.monotonic() - hb:.1f}s ago" if hb else "never"
                    msg = (
                        f"CRITICAL: eSurge received signal {sig_name} — dumping state before exit: "
                        f"scheduler_running={getattr(engine, '_scheduler_running', '?')} "
                        f"running_reqs={running} pending_reqs={pending} last_heartbeat={hb_age}\n"
                    )
                except Exception:
                    msg = f"CRITICAL: eSurge received signal {sig_name} (state dump failed)\n"
            try:
                os.write(2, msg.encode("utf-8", errors="replace"))
            except OSError:
                pass
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)

        installed = self.__dict__.setdefault("_installed_signal_handlers", {})
        for sig in (signal.SIGTERM,):
            try:
                if signal.getsignal(sig) in (signal.SIG_DFL, None):
                    signal.signal(sig, _dump_state)
                    installed[sig] = _dump_state
            except (OSError, ValueError):
                pass

    def _uninstall_signal_diagnostics(self) -> None:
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
        self._scheduler_heartbeat = time.monotonic()

    def _check_scheduler_heartbeat(self) -> None:
        if not getattr(self, "_scheduler_running", False):
            return
        if (heartbeat := getattr(self, "_scheduler_heartbeat", None)) is None:
            return
        now = time.monotonic()
        age = now - heartbeat
        if (
            age > _SCHEDULER_HEARTBEAT_WARN_S
            and now - getattr(self, "_scheduler_heartbeat_last_warn", 0.0) >= _SCHEDULER_HEARTBEAT_WARN_INTERVAL_S
        ):
            self._scheduler_heartbeat_last_warn = now
            logger.warning(
                "Scheduler heartbeat stale: last update %.1fs ago (threshold=%.0fs). Possible hang or deadlock.",
                age,
                _SCHEDULER_HEARTBEAT_WARN_S,
            )

    def _release_output_consumer(self, request_id: str) -> None:
        registry = getattr(self, "_registry", None)
        if registry is None or not registry.output_is_retained(request_id):
            return
        registry.release_output(request_id)
        with self._output_lock:
            output = registry.outputs.get(request_id)
            if output is None:
                return
            _clear_delta_history(output)
            finished, n_outputs = bool(output.finished), len(output.outputs)
        if not finished:
            self.abort_request(request_id)
            return
        _pop_request_events(self, request_id, n_outputs)
        registry.track_finished(request_id)

    def _track_finished_output(self, request_id: str) -> None:
        with self._output_lock:
            if (output := self._registry.outputs.get(request_id)) is not None:
                _clear_delta_history(output)
        self._registry.release_output(request_id)
        self._registry.track_finished(request_id)

    def _on_output_worker_fatal(self, exc: BaseException, tb: str) -> None:
        self._scheduler_exception = exc
        self._scheduler_exception_tb = tb
        self._scheduler_running = False
        self._registry.signal_all()

    def _run_worker_replay_loop(self) -> None:
        try:
            self._step_coordinator.run_worker_loop(self._worker_stop_event)
        except Exception as exc:
            traceback.print_exc()
            logger.critical("Worker replay loop failed: %s", exc)
            self._scheduler_exception = exc
            self._scheduler_exception_tb = traceback.format_exc()
            self._registry.signal_all()

    def _stop_worker_replay_loop(self) -> bool:
        stop_event = getattr(self, "_worker_stop_event", None)
        thread = getattr(self, "_worker_replay_thread", None)
        if stop_event is None or thread is None:
            return False
        if (plane := getattr(self, "_request_plane", None)) is not None and not plane.owns_scheduling:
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
        core = getattr(self, "core", None)
        if core is None:
            return
        with self._scheduler_lock:
            runner_pages = getattr(getattr(getattr(self, "runner", None), "metadata", None), "num_pages", None)
            core_pages = getattr(core, "num_pages", None)
            if runner_pages is not None and core_pages is not None and int(runner_pages) != int(core_pages):
                logger.info(
                    "Rebuilding EngineCoreDriver (%s): runner num_pages changed (%s -> %s).",
                    reason,
                    core_pages,
                    runner_pages,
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
        self._output_pipeline.start()

    def _enqueue_engine_outputs(self, engine_outputs) -> None:
        if (plane := getattr(self, "_request_plane", None)) is not None and plane.owns_scheduling and plane.needs_tee:
            plane.tee_outputs(engine_outputs)
        drain_preempted = getattr(getattr(self, "core", None), "drain_preempted_kv_requests", None)
        if callable(drain_preempted) and (preempted_kv := drain_preempted()):
            if callable(clear_kv := getattr(self._output_pipeline, "clear_kv_versions", None)):
                clear_kv(preempted_kv)
        self._output_pipeline.submit(engine_outputs, weight_version=int(getattr(self, "_weight_version", 0)))

    def _stop_engine_output_worker(self) -> None:
        self._output_pipeline.stop()

    def initiate(self) -> None:
        """Start (or resume) the scheduler thread (leader/single-host) or ZMQ worker replay thread."""
        if getattr(self, "_closed", False):
            raise RuntimeError("Cannot initiate a closed eSurge engine.")
        self._freeze_startup_heap()
        with self._scheduler_lock:
            coord = getattr(self, "_step_coordinator", None)
            if coord is not None and not coord.is_leader:
                if self.runner.executor_manager.kv_pages is None:
                    self.runner.initialize_kv_cache()
                    self._kv_cache_valid = True
                    self._reset_or_reconcile_core_for_kv_cache(reason="initiate")
                if (t := getattr(self, "_worker_replay_thread", None)) is not None and t.is_alive():
                    self._info("Worker replay loop is already running")
                    return
                self._ensure_pipeline_workers_started()
                coord.start()
                self._scheduler_exception = self._scheduler_exception_tb = None
                self._scheduler_running = False
                self._start_engine_output_worker()
                self._worker_stop_event.clear()
                self._worker_replay_thread = threading.Thread(
                    target=self._run_worker_replay_loop, name="eSurgeWorkerReplay", daemon=True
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
            if coord is not None:
                coord.start()
                if hasattr(coord, "check_health"):
                    coord.check_health()
            if (plane := getattr(self, "_request_plane", None)) is not None and plane.owns_scheduling:
                plane.ensure_started()

            self._start_engine_output_worker()
            self._scheduler_exception = self._scheduler_exception_tb = self._scheduler_heartbeat = None
            try:
                self._install_signal_diagnostics()
            except Exception:
                pass

            self._engine_loop = EngineLoop(
                core=self.core,
                runner=self.runner,
                coordinator=coord,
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
        m = getattr(self, "_monitoring", None)
        if m is not None and (getattr(m, "monitoring_active", False) or getattr(m, "has_active_resources", False)):
            try:
                self.stop_monitoring()
            except Exception:
                logger.debug("Monitoring stop encountered an error", exc_info=True)

    def _stop_pipeline_workers_best_effort(self) -> None:
        wm = getattr(self, "_worker_manager", None)
        if wm is not None and hasattr(wm, "shutdown"):
            try:
                wm.shutdown()
            except Exception:
                logger.debug("Worker manager shutdown encountered an error", exc_info=True)
            if hasattr(self, "_tokenizer_endpoint"):
                self._tokenizer_endpoint = getattr(wm, "tokenizer_endpoint", None)

    def _ensure_pipeline_workers_started(self) -> None:
        wm = getattr(self, "_worker_manager", None)
        if wm is None or not callable(getattr(wm, "start", None)) or getattr(wm, "is_running", True):
            return
        wc = getattr(self, "worker_config", None)
        max_states = (
            int(wc.detokenizer_max_states)
            if wc is not None and getattr(wc, "detokenizer_max_states", None) is not None
            else 1024
        )
        tok_client, detok_client = wm.start(
            detokenizer_max_states=max_states,
            tokenizer_endpoint=getattr(self, "_configured_tokenizer_endpoint", None),
        )
        self._tokenizer_client, self._detokenizer_client = tok_client, detok_client
        self._tokenizer_endpoint = wm.tokenizer_endpoint
        if (admission := getattr(self, "_admission", None)) is not None:
            admission._tokenizer_client = tok_client
        if (pipeline := getattr(self, "_output_pipeline", None)) is not None:
            pipeline._detokenizer_client = detok_client

    def terminate(
        self,
        *,
        shutdown_coordinator: bool = True,
        stop_monitoring: bool = True,
        stop_workers: bool = True,
    ) -> None:
        """Stop the scheduler / worker replay loop and optionally tear down coordinator, monitoring, and workers."""
        self._stop_idle_monitor()
        worker_was_running = self._stop_worker_replay_loop()
        self._drop_heap_freeze()
        engine_loop: EngineLoop | None = None
        early_return = False
        with self._scheduler_lock:
            if not self._scheduler_running:
                self._stop_engine_output_worker()
                early_return = not worker_was_running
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
            if engine_loop.thread is not None and engine_loop.thread.is_alive():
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
            if shutdown_coordinator and (coord := getattr(self, "_step_coordinator", None)) is not None:
                try:
                    coord.shutdown("engine terminate")
                except Exception:
                    logger.debug("Step coordinator shutdown encountered an error", exc_info=True)
            if shutdown_coordinator and (plane := getattr(self, "_request_plane", None)) is not None:
                try:
                    plane.shutdown() if plane.owns_scheduling else plane.fail_pending("engine terminated")
                except Exception:
                    logger.debug("Request plane shutdown encountered an error", exc_info=True)
            self._reset_runner_state_if_idle("terminate")
        finally:
            if stop_workers:
                self._stop_pipeline_workers_best_effort()

    def pause(self, *, shutdown_coordinator: bool | None = None) -> None:
        """Pause the scheduler / replay loop without dropping request bookkeeping; optionally frees KV pages."""
        coord = getattr(self, "_step_coordinator", None)
        is_worker = coord is not None and not coord.is_leader
        should_shutdown_coord = True if shutdown_coordinator is None else bool(shutdown_coordinator)
        worker_has_replay = is_worker and getattr(self, "_worker_replay_thread", None) is not None

        if not self._generation_alive and not worker_has_replay:
            if should_shutdown_coord and is_worker and coord is not None and getattr(coord, "_sock", None) is not None:
                try:
                    coord.shutdown("engine pause")
                except Exception:
                    logger.debug("Step coordinator shutdown encountered an error during pause", exc_info=True)
            if self.cache_config.destroy_pages_on_pause and getattr(self, "_kv_cache_valid", False):
                if is_worker or (self.num_running_requests == 0 and self.num_pending_requests == 0):
                    self._drain_pipeline_workers("pause")
                    _destroy_kv_cache_and_reconcile(self, "pause")
                    self._reset_runner_state_if_idle("pause")
            self._info("Scheduler loop already paused or not running")
            self._paused = True
            return

        self._info("Pausing eSurge scheduler loop...")
        self.terminate(shutdown_coordinator=should_shutdown_coord, stop_monitoring=False, stop_workers=False)
        self._paused = True
        self._drain_pipeline_workers("pause")
        if self.cache_config.destroy_pages_on_pause:
            if not is_worker and (self.num_running_requests > 0 or self.num_pending_requests > 0):
                logger.warning(
                    f"Active or pending requests detected; skipping KV cache destruction (num running requests "
                    f"{self.num_running_requests} | num pending requests {self.num_pending_requests})."
                )
            else:
                _destroy_kv_cache_and_reconcile(self, "pause")
        self._reset_runner_state_if_idle("pause")

    def resume(self) -> None:
        """Resume a paused engine, reinitializing KV cache if needed."""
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
        """Release runner-held model weights/state references while keeping the engine reusable."""
        coord = getattr(self, "_step_coordinator", None)
        is_worker = coord is not None and not coord.is_leader
        if not is_worker and (self.num_running_requests > 0 or self.num_pending_requests > 0):
            logger.warning(
                "Skipping model-state release because requests are active or pending (running=%d, pending=%d).",
                self.num_running_requests,
                self.num_pending_requests,
            )
            return

        if self._generation_alive or (is_worker and getattr(self, "_worker_replay_thread", None) is not None):
            self.pause()
        else:
            self._stop_worker_replay_loop()
            self._drain_pipeline_workers("release_model_state")
            if self.cache_config.destroy_pages_on_pause and getattr(self, "_kv_cache_valid", False):
                _destroy_kv_cache_and_reconcile(self, "release_model_state")

        if coord is not None and self.distributed_mode:
            try:
                coord.shutdown("release_model_state")
            except Exception:
                logger.debug("Step coordinator shutdown encountered an error during release_model_state", exc_info=True)

        self.runner.release_model_state(clear_compiled_cache=clear_compiled_cache)
        _refresh_multimodal_manager(getattr(self, "_multimodal_manager", None), None)
        self._paused = True

    def _effective_include_finished_set(self, runtime: eSurgeRuntimeConfig | None = None) -> bool:
        cfg = eSurgeRuntimeConfig.coerce_config(
            runtime if runtime is not None else getattr(self, "runtime_config", None)
        )
        dist = eSurgeDistributedConfig.coerce_config(getattr(self, "distributed_config", None))
        return bool(
            cfg.include_finished_set or str(getattr(dist, "coordination", "replicated") or "replicated") == "zmq"
        )

    def _build_core(self) -> EngineCoreDriver:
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
        """Hot-swap model weights/graph components and advance ``weight_version``."""
        with self.__dict__.setdefault("_weight_update_lock", threading.Lock()):
            return self._update_model_weights_locked(
                model, graphdef, graphstate, graphother, restart_scheduler, version, keep_requests
            )

    def _update_model_weights_locked(
        self, model, graphdef, graphstate, graphother, restart_scheduler, version, keep_requests
    ) -> int:
        if getattr(self, "_closed", False) or getattr(self, "runner", None) is None:
            raise RuntimeError("Cannot update model weights on a closed eSurge engine")
        new_version = self._next_weight_version(version)
        if model is None and graphdef is None and graphstate is None and graphother is None:
            raise ValueError("No new model or graph components provided for update")
        if keep_requests:
            return self._install_weights_between_steps(model, graphdef, graphstate, graphother, new_version)

        coord = getattr(self, "_step_coordinator", None)
        is_worker = coord is not None and not coord.is_leader
        lock_ctx = getattr(self, "_scheduler_lock", None) or contextlib.nullcontext()

        def _has_inflight() -> bool:
            if is_worker:
                return False
            core = getattr(self, "core", None)
            if core is not None and hasattr(core, "num_running") and hasattr(core, "num_waiting"):
                return bool(core.num_running > 0 or core.num_waiting > 0)
            return bool(self.num_running_requests > 0 or self.num_pending_requests > 0)

        with lock_ctx:
            if _has_inflight():
                raise RuntimeError("Cannot update model weights while requests are active or pending")
            self._updating_weights = True
            was_running = self._generation_alive

        try:
            if was_running:
                self.terminate(stop_monitoring=False, stop_workers=False)
            self._drain_pipeline_workers("update_model_weights")

            with lock_ctx:
                if _has_inflight():
                    raise RuntimeError("Cannot update model weights while requests are active or pending")
                graphdef, graphstate, graphother = self._resolve_weight_update_components(
                    model, graphdef, graphstate, graphother
                )
                self.runner.update_model_weights(
                    graphdef=graphdef, graphstate=graphstate, graphother=graphother, reset_state=True
                )
                if (mm := getattr(self, "_multimodal_manager", None)) is not None:
                    refreshed = getattr(self.runner, "model", None) or model
                    if refreshed is None and graphdef is not None and graphstate is not None and graphother is not None:
                        refreshed = spx.bind(graphdef, graphstate.overlay(graphother))
                    _refresh_multimodal_manager(mm, refreshed)

                if not self.runner.executor_manager.has_compiled_variants():
                    if self.runner.executor_manager.kv_pages is None:
                        self.runner.initialize_kv_cache()
                    self.runner.compile(max_num_batched_tokens=self._scheduler_max_num_batched_tokens)

                self._kv_cache_valid = self.runner.executor_manager.kv_pages is not None
                self._log_cache_event(
                    "kv_cache_reinitialized" if self._kv_cache_valid else "kv_cache_destroyed",
                    {"reason": "update_model_weights"},
                )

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

                if (plane := getattr(self, "_request_plane", None)) is not None and plane.owns_scheduling:
                    plane.reset()

                self.core.shutdown()
                self.core = self._build_core()
                self._weight_version = new_version
        finally:
            with lock_ctx:
                self._updating_weights = False

        if restart_scheduler and was_running:
            self.initiate()
        return new_version

    @property
    def weight_version(self) -> int:
        return int(getattr(self, "_weight_version", 0))

    def _next_weight_version(self, version: int | None) -> int:
        current = int(getattr(self, "_weight_version", 0))
        if version is None:
            return current + 1
        if int(version) <= current:
            raise ValueError(f"Weight version must increase: got {int(version)}, current is {current}")
        return int(version)

    def _resolve_weight_update_components(self, model, graphdef, graphstate, graphother):
        split_gd = split_gs = split_go = None
        if model is not None and (graphdef is None or graphstate is None or graphother is None):
            _, split_gd, split_gs, split_go = self._split_graph_components_for_weight_update(model)

        if model is None:
            em = getattr(self.runner, "executor_manager", None)
            existing = getattr(self.runner, "model", None)
            graphdef = graphdef if graphdef is not None else getattr(em, "graphdef", None)
            graphstate = graphstate if graphstate is not None else getattr(em, "graphstate", None)
            graphother = graphother if graphother is not None else getattr(em, "graphother", None)
            if (graphdef is None or graphstate is None or graphother is None) and existing is not None:
                try:
                    _, ex_gd, ex_gs, ex_go = self._split_graph_components_for_weight_update(existing)
                    graphdef = ex_gd if graphdef is None else graphdef
                    graphstate = ex_gs if graphstate is None else graphstate
                    graphother = ex_go if graphother is None else graphother
                except Exception:
                    pass
            missing = [
                n
                for n, v in (("graphdef", graphdef), ("graphstate", graphstate), ("graphother", graphother))
                if v is None
            ]
            if missing:
                raise ValueError(
                    f"Cannot update model weights with model=None: missing {', '.join(missing)} "
                    "and could not resolve them from existing runner state."
                )
            model = spx.bind(graphdef, graphstate.overlay(graphother))

        graphstate = split_gs if graphstate is None else graphstate
        graphother = split_go if graphother is None else graphother
        graphdef = self._resolve_graphdef_for_weight_update(model, split_gd) if graphdef is None else graphdef
        if getattr(self, "decoding_engine", None) is not None:
            replacement = select_decoding_engine(
                spx.bind(graphdef, graphstate.overlay(graphother)), self.decoding_engine
            )
            graphdef = replacement.graphdef
        return graphdef, graphstate, graphother

    def _install_weights_between_steps(self, model, graphdef, graphstate, graphother, new_version: int) -> int:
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
                marked = self.core.mark_kv_weight_version(int(getattr(self, "_weight_version", 0)))
                self._output_pipeline.submit_kv_versions(marked)
                self.runner.update_model_weights(
                    graphdef=graphdef, graphstate=graphstate, graphother=graphother, reset_state=False
                )
                if (mm := getattr(self, "_multimodal_manager", None)) is not None:
                    refreshed = getattr(self.runner, "model", None) or model
                    if refreshed is None and graphdef is not None and graphstate is not None and graphother is not None:
                        refreshed = spx.bind(graphdef, graphstate.overlay(graphother))
                    _refresh_multimodal_manager(mm, refreshed)
                self._weight_version = new_version

        if self._engine_loop is not None:
            self._engine_loop.run_between_steps(_swap)
        else:
            _swap()
        self._info("Installed weight version %d between steps (requests kept)", new_version)
        return new_version

    def abort_requests_before_version(self, min_version: int) -> list[str]:
        """Abort unfinished requests holding tokens or KV computed with weights older than ``min_version``."""
        if callable(flush := getattr(getattr(self, "_output_pipeline", None), "flush", None)):
            flush()
        stale: list[str] = []
        seen: set[str] = set()
        min_v = int(min_version)
        with self._scheduler_lock, self._output_lock:
            for rid, output in self._request_outputs.items():
                if (
                    not output.finished
                    and (oldest := output.oldest_weight_version) is not None
                    and oldest < min_v
                    and rid not in seen
                ):
                    seen.add(rid)
                    stale.append(rid)
            for rid in self.core.stale_kv_parent_ids(min_v, int(getattr(self, "_weight_version", 0))):
                if rid not in seen:
                    seen.add(rid)
                    stale.append(rid)
        for rid in stale:
            self.abort_request(rid)
        return stale

    def _reset_runner_state_if_idle(self, reason: str) -> None:
        if not hasattr(self.runner, "reset_state"):
            return
        if self.num_running_requests > 0 or self.num_pending_requests > 0:
            logger.warning(
                "Skipping runner state reset during %s because there are active or pending requests (running=%d, pending=%d)",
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
        """Start a JAX profiler trace for the next ``num_batches`` scheduler steps."""
        if self._profiling_active:
            raise RuntimeError("A profiling session is already active")
        if num_batches <= 0:
            raise ValueError("num_batches must be positive")
        opts = jax.profiler.ProfileOptions()
        if host_tracer_level is not None:
            opts.host_tracer_level = host_tracer_level
        if python_tracer_level is not None:
            opts.python_tracer_level = python_tracer_level
        jax.profiler.start_trace(output_dir, profiler_options=opts)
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
        """Stop the active JAX profiler trace if running."""
        if not self._profiling_active:
            return
        try:
            jax.profiler.stop_trace()
            self._info("Stopped profiler trace -> %s", self._profiling_output_dir)
        finally:
            self._profiling_active = False
            self._profiling_steps_remaining = 0
            self._profiling_output_dir = self._profiling_host_level = self._profiling_python_level = None

    def _handle_profiling_step(self) -> None:
        if not self._profiling_active:
            return
        if self._profiling_steps_remaining > 0:
            self._profiling_steps_remaining -= 1
        if self._profiling_steps_remaining <= 0:
            self.stop_profiling()

    def _ensure_scheduler_running(self, *, context: str) -> None:
        if self._generation_alive:
            return
        self._raise_if_scheduler_failed()
        raise RuntimeError(f"Background scheduler is not running ({context}).")

    def _recover_orphaned_request(self, request_id: str) -> bool:
        with self._output_lock:
            ro = self._request_outputs.get(request_id)
            if ro is None or ro.finished:
                return False
            n_samples = len(ro.outputs)
            unresolved = (
                [request_id]
                if (n_samples <= 1 and ro.outputs and ro.outputs[0].finish_reason is None)
                else [f"{request_id}-{i}" for i, c in enumerate(ro.outputs) if c.finish_reason is None]
                if n_samples > 1
                else []
            )
        if not unresolved:
            return False
        with self._scheduler_lock:
            if any(self.core.is_live(cid) for cid in unresolved):
                return False
        with self._request_lock:
            if any(cid in self._active_requests for cid in unresolved):
                return False
        with self._output_lock:
            ro_now = self._request_outputs.get(request_id)
            if ro_now is None or ro_now.finished or len(ro_now.outputs) != n_samples:
                return False
            still_pending = (
                bool(ro_now.outputs and ro_now.outputs[0].finish_reason is None)
                if n_samples <= 1
                else any(c.finish_reason is None for c in ro_now.outputs)
            )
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
        *, prompt: str, tools: list[dict] | None = None, tool_choice: str | dict[str, Any] | None = None
    ):
        if tools is None and tool_choice is None:
            return None
        from easydel.inference.openai_api_modules import ChatCompletionRequest

        normalized_tools: list[dict[str, Any]] | None = None
        if tools is not None:
            normalized_tools = []
            for tool in tools:
                raw = (
                    tool.model_dump(exclude_none=True)
                    if hasattr(tool, "model_dump")
                    else (dict(tool) if isinstance(tool, dict) else None)
                )
                if raw is None:
                    continue
                if isinstance(fn_payload := raw.get("function"), dict):
                    normalized_tools.append({"type": str(raw.get("type") or "function"), "function": fn_payload})
                elif isinstance(raw.get("name"), str):
                    normalized_tools.append({"type": "function", "function": raw})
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
        """Synchronously generate completions for one or more prompts."""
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
            prompt_token_ids = [[int(t) for t in ids] for ids in prompt_token_ids]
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
            if (req_lock := getattr(self, "_request_lock", None)) is not None:
                req_events = getattr(self, "_request_events", None)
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
        base_sp = sampling_params or SamplingParams(max_tokens=128)
        defer_enqueue = len(prompts) > 1
        deferred_records: list[AdmissionRecord] = []
        admitted_parents: list[tuple[str, list[str]]] = []
        if prompt_token_ids is None:
            prompt_token_ids = self._tokenize_prompts(request_ids, prompts)
        native_add = getattr(self._add_request, "__func__", None) is eSurge._add_request

        try:
            for index, (prompt, req_id) in enumerate(zip(prompts, request_ids, strict=True)):
                eff_sp = self._prepare_sampling_params_for_request(base_sp, request_id=req_id, prompt=prompt)
                add_kw: dict[str, Any] = {
                    "prompt_token_ids": prompt_token_ids[index],
                    "tool_parser_request": tool_parser_request,
                    "defer_scheduler_enqueue": defer_enqueue,
                }
                if native_add:
                    add_kw["track_tool_call_delta_history"] = False
                    add_kw["defer_detokenize_until_finish"] = True
                records = self._add_request(req_id, prompt, eff_sp, **add_kw)
                if (
                    not native_add
                    and (ol := getattr(self, "_output_lock", None)) is not None
                    and (ros := getattr(self, "_request_outputs", None)) is not None
                ):
                    with ol:
                        if (ro := ros.get(req_id)) is not None:
                            ro.tool_call_delta_history = None
                if records:
                    deferred_records.extend(records)
                    admitted_parents.append((req_id, [r.request_id for r in records if r.request_id != req_id]))
            if deferred_records:
                self._submit_scheduler_requests(deferred_records)
                logger.info(
                    "Queued generate batch: parent_requests=%d scheduler_requests=%d",
                    len(prompts),
                    len(deferred_records),
                )
        except BaseException:
            if defer_enqueue and admitted_parents:
                for parent_id, child_ids in admitted_parents:
                    self._admission.rollback_request(parent_id, child_ids)
            raise

        outputs_by_id: dict[str, RequestOutput] = {}
        pbar = None
        if use_tqdm:
            from tqdm import tqdm

            pbar = tqdm(total=len(prompts), desc="Generating")

        completed: set[str] = set()
        self._ensure_scheduler_running(context="generate-start")

        registry = getattr(self, "_registry", None)
        single_ev = (
            registry.get_finish_event(request_ids[0])
            if len(request_ids) == 1 and registry is not None and hasattr(registry, "get_finish_event")
            else None
        )
        use_finish_wait = single_ev is None and registry is not None and hasattr(registry, "wait_for_finish_change")
        use_version_wait = (
            single_ev is None
            and not use_finish_wait
            and registry is not None
            and hasattr(registry, "wait_for_output_change")
        )
        seen_finish_ver = registry.finish_version() if use_finish_wait else 0
        seen_ver = registry.output_version() if use_version_wait else 0
        check_orphans = False

        while len(completed) < len(prompts):
            self._raise_if_scheduler_failed()
            if not self._generation_alive:
                for rid in request_ids:
                    if rid not in completed:
                        self.abort_request(rid)
                raise RuntimeError("Background scheduler stopped while waiting for generation outputs.")
            if check_orphans:
                for rid in request_ids:
                    if rid not in completed:
                        self._recover_orphaned_request(rid)
                check_orphans = False
            with self._output_lock:
                if use_finish_wait:
                    seen_finish_ver = registry.finish_version()
                elif use_version_wait:
                    seen_ver = registry.output_version()
                for rid in request_ids:
                    if rid in completed:
                        continue
                    if rid not in self._request_outputs:
                        raise RuntimeError(f"Output for admitted request {rid!r} disappeared")
                    if (out := self._request_outputs[rid]).finished:
                        completed.add(rid)
                        outputs_by_id[rid] = out
                        if pbar:
                            pbar.update(1)
                if single_ev is not None and len(completed) < len(prompts) and single_ev.is_set():
                    if getattr(self, "_scheduler_exception", None) is None and self._generation_alive:
                        single_ev.clear()
                    else:
                        continue
            if len(completed) >= len(prompts):
                break
            if single_ev is not None:
                woke = single_ev.wait(timeout=1.0)
            elif use_finish_wait:
                woke, seen_finish_ver = registry.wait_for_finish_change(seen_finish_ver, 1.0)
            elif use_version_wait:
                woke, seen_ver = registry.wait_for_output_change(seen_ver, 0.1)
            else:
                woke = self._output_event.wait(timeout=0.1)
                self._output_event.clear()
            if not woke:
                check_orphans = True

        if pbar:
            pbar.close()

        if jax.process_count() > 1 and not getattr(self, "_distributed_mode", False):
            if (loop := getattr(self, "_engine_loop", None)) is not None and callable(
                getattr(loop, "wait_until_idle", None)
            ):
                loop.wait_until_idle(timeout=30.0)
                self._raise_if_scheduler_failed()

        outputs = [outputs_by_id[rid] for rid in request_ids]
        with self._request_lock:
            for out in outputs:
                rid = out.request_id
                self._request_events.pop(rid, None)
                if registry is not None and hasattr(registry, "finish_events"):
                    registry.finish_events.pop(rid, None)
                if len(out.outputs) > 1:
                    for i in range(len(out.outputs)):
                        self._request_events.pop(f"{rid}-{i}", None)
        if self._max_request_outputs is not None:
            with self._output_lock:
                for out in outputs:
                    self._track_finished_output(out.request_id)
        return outputs

    def _admit_stream_request(
        self,
        prompts: str | list[str],
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        tool_parser_request: Any | None = None,
    ) -> str:
        if isinstance(prompts, list):
            if not prompts:
                raise ValueError("Empty prompt list provided")
            prompt = prompts[0]
        else:
            prompt = prompts
        request_id = self._generate_request_id() if request_id is None else request_id
        prompt_tokens = self._tokenize_prompt(request_id, prompt)
        eff_sp = self._prepare_sampling_params_for_request(
            sampling_params or SamplingParams(max_tokens=128), request_id=request_id, prompt=prompt
        )
        self._add_request(
            request_id, prompt, eff_sp, prompt_token_ids=prompt_tokens, tool_parser_request=tool_parser_request
        )
        return request_id

    def stream(
        self,
        prompts: str | list[str],
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        tool_parser_request: Any | None = None,
    ) -> Iterator[RequestOutput]:
        """Yield incremental ``RequestOutput`` snapshots as tokens are generated."""
        admitted_id = self._admit_stream_request(
            prompts, sampling_params=sampling_params, request_id=request_id, tool_parser_request=tool_parser_request
        )
        try:
            self._ensure_scheduler_running(context="stream-start")
            yield from self._iter_request_snapshots(
                admitted_id, stopped_message="Background scheduler stopped while streaming request."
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
        if (
            "_admit_stream_request" in self.__dict__
            or type(self)._admit_stream_request is not eSurge._admit_stream_request
            or getattr(self, "_tokenizer_client", None) is None
        ):
            return self._admit_stream_request(
                prompts, sampling_params=sampling_params, request_id=request_id, tool_parser_request=tool_parser_request
            )
        if isinstance(prompts, list):
            if not prompts:
                raise ValueError("Empty prompt list provided")
            prompt = prompts[0]
        else:
            prompt = prompts
        request_id = self._generate_request_id() if request_id is None else request_id
        base_sp = sampling_params or SamplingParams(max_tokens=128)

        loop = asyncio.get_running_loop()
        batches = self.__dict__.setdefault("_async_admission_batches", weakref.WeakKeyDictionary())
        state = batches.setdefault(loop, {"pending": [], "task": None})
        future: asyncio.Future[str] = loop.create_future()
        state["pending"].append((request_id, prompt, base_sp, tool_parser_request, future))
        if state["task"] is None or state["task"].done():
            state["task"] = loop.create_task(self._flush_async_stream_admissions(loop, state))

        try:
            return await future
        except BaseException:
            if future.done() and not future.cancelled() and future.exception() is None:
                _best_effort_abort_and_release(self, future.result())
            elif not future.done():
                future.cancel()
            raise

    async def _flush_async_stream_admissions(self, loop: asyncio.AbstractEventLoop, state: dict[str, Any]) -> None:
        in_flight: list[tuple[Any, ...]] = []
        admitted: list[tuple[str, asyncio.Future[str], list[str]]] = []
        submitted = False
        exit_exc: BaseException | None = None

        def _fail_futures(items: list[tuple[Any, ...]], exc: BaseException | None) -> None:
            for item in items:
                fut = item[4]
                if not fut.done():
                    if isinstance(exc, Exception) and not isinstance(exc, StopIteration):
                        fut.set_exception(exc)
                    else:
                        fut.cancel()

        try:
            while state["pending"]:
                await asyncio.sleep(0)
                raw_batch, state["pending"] = state["pending"], []
                batch = [item for item in raw_batch if not item[4].cancelled()]
                if not batch:
                    continue
                in_flight, admitted, submitted = batch, [], False
                req_ids, prompts_list = [x[0] for x in batch], [x[1] for x in batch]

                token_results: list[tuple[list[int] | None, Exception | None]] = []
                batch_ok = False
                if all(isinstance(p, str) for p in prompts_list):
                    try:
                        encoded = await loop.run_in_executor(None, self._tokenize_prompts, req_ids, prompts_list)
                        token_results = [(toks, None) for toks in encoded]
                        batch_ok = True
                    except Exception:
                        pass
                if not batch_ok:
                    for rid, prompt in zip(req_ids, prompts_list, strict=True):
                        try:
                            token_results.append(
                                (await loop.run_in_executor(None, self._tokenize_prompt, rid, prompt), None)
                            )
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
                        eff_sp = self._prepare_sampling_params_for_request(base_sp, request_id=rid, prompt=prompt)
                        records = self._add_request(
                            rid,
                            prompt,
                            eff_sp,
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
                    admitted.append((rid, fut, [r.request_id for r in (records or ()) if r.request_id != rid]))

                if all_records:
                    try:
                        self._submit_scheduler_requests(all_records)
                        submitted = True
                    except Exception as exc:
                        for rid, fut, child_ids in admitted:
                            _best_effort_rollback_and_release(self, rid, child_ids)
                            if not fut.done():
                                fut.set_exception(exc)
                        admitted, in_flight = [], []
                        continue
                else:
                    submitted = True

                for rid, fut, _ in admitted:
                    if fut.cancelled():
                        _best_effort_abort_and_release(self, rid)
                    elif not fut.done():
                        fut.set_result(rid)
                admitted, in_flight = [], []
        except BaseException as exc:
            exit_exc = exc
            raise
        finally:
            for rid, fut, child_ids in admitted:
                if submitted:
                    if not fut.done() or fut.cancelled():
                        _best_effort_abort_and_release(self, rid)
                else:
                    _best_effort_rollback_and_release(self, rid, child_ids)
            _fail_futures(in_flight, exit_exc)
            if state["task"] is asyncio.current_task():
                state["task"] = None
            if state["pending"]:
                if (exit_exc is None or isinstance(exit_exc, Exception)) and not loop.is_closed():
                    try:
                        if state["task"] is None or state["task"].done():
                            state["task"] = loop.create_task(self._flush_async_stream_admissions(loop, state))
                    except RuntimeError:
                        rem, state["pending"] = state["pending"], []
                        _fail_futures(rem, exit_exc)
                else:
                    rem, state["pending"] = state["pending"], []
                    _fail_futures(rem, None)

    async def astream(
        self,
        prompts: str | list[str],
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        tool_parser_request: Any | None = None,
    ) -> AsyncIterator[RequestOutput]:
        """Asynchronously stream ``RequestOutput`` snapshots without per-request OS threads."""
        admitted_id = await self._admit_stream_request_async(
            prompts, sampling_params=sampling_params, request_id=request_id, tool_parser_request=tool_parser_request
        )
        try:
            self._ensure_scheduler_running(context="astream-start")
            async for snapshot in self._aiter_request_snapshots(
                admitted_id, stopped_message="Background scheduler stopped while streaming request."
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
    ) -> RequestOutput: ...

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
    ) -> Iterator[RequestOutput]: ...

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
        """OpenAI-compatible chat interface supporting text, tools, reasoning, multimodal, and streaming."""
        if self._messages_have_multimodal_content(messages):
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
        base_sp = self._prepare_chat_sampling_params(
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
        tool_req = self._build_tool_parser_request(prompt=prompt, tools=tools, tool_choice=tool_choice)
        if stream:
            return self.stream(prompt, sampling_params=base_sp, request_id=request_id, tool_parser_request=tool_req)
        return self.generate(
            prompt, sampling_params=base_sp, request_id=request_id, use_tqdm=False, tool_parser_request=tool_req
        )[0]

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
        """Bridge streaming ``chat()`` snapshots into OpenAI ``ChatCompletionStreamResponse`` frames."""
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
            typing.cast(Iterator[RequestOutputLike], outputs), model=model, usage_callback=usage_callback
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
        """Bridge streaming ``chat()`` snapshots into OpenAI Responses-API ``StreamEventFrame`` events."""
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
        return any(
            isinstance(item, dict)
            and (item.get("type", "") in _MM_CONTENT_TYPES or any(k in item for k in _MM_CONTENT_KEYS))
            for message in messages
            if isinstance(content := message.get("content", []), list)
            for item in content
        )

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
        if self._multimodal_manager is None:
            raise ValueError(
                "Multimodal content detected but no processor configured. "
                "Initialize eSurge with: processor=<tokenizer-or-processor> (e.g. AutoProcessor/AutoTokenizer)."
            )
        request_id = self._generate_request_id() if request_id is None else request_id
        base_sp = self._prepare_chat_sampling_params(
            sampling_params or SamplingParams(max_tokens=128),
            tools=tools,
            tool_choice=tool_choice if isinstance(tool_choice, str) else None,
        )
        mm = self._multimodal_manager
        images, videos = mm.extract_media_from_messages(messages)
        pixel_values, image_grid_thw = mm.process_images(images)
        pixel_values_videos, video_grid_thw = mm.process_videos(videos)
        mm_features = []
        if images:
            mm_features.extend(mm.process_images_to_features(images, processed=(pixel_values, image_grid_thw)))
        if videos:
            mm_features.extend(mm.process_videos_to_features(videos, processed=(pixel_values_videos, video_grid_thw)))

        prompt_token_ids = mm.tokenize_multimodal(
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
        eff_sp = self._prepare_sampling_params_for_request(base_sp, request_id=request_id, prompt=prompt)
        tool_req = self._build_tool_parser_request(prompt=prompt, tools=tools, tool_choice=tool_choice)
        add_kw: dict[str, Any] = {
            "request_id": request_id,
            "prompt": prompt,
            "sampling_params": eff_sp,
            "prompt_token_ids": prompt_token_ids,
            "tool_parser_request": tool_req,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
            "pixel_values_videos": pixel_values_videos,
            "video_grid_thw": video_grid_thw,
            "mm_features": mm_features,
        }

        if stream:

            def _admit_and_stream() -> Iterator[RequestOutput]:
                self._add_request(**add_kw)
                try:
                    self._ensure_scheduler_running(context="multimodal-chat-start")
                    yield from self._stream_multimodal_request(request_id)
                finally:
                    self._release_output_consumer(request_id)

            return _admit_and_stream()

        native_add = getattr(self._add_request, "__func__", None) is eSurge._add_request
        if native_add:
            add_kw["track_tool_call_delta_history"] = False
        self._add_request(**add_kw)
        if (
            not native_add
            and (ol := getattr(self, "_output_lock", None)) is not None
            and (ros := getattr(self, "_request_outputs", None)) is not None
        ):
            with ol:
                if (ro := ros.get(request_id)) is not None:
                    ro.tool_call_delta_history = None
        try:
            self._ensure_scheduler_running(context="multimodal-chat-start")
            return self._wait_for_request(request_id)
        except BaseException:
            self._release_output_consumer(request_id)
            raise

    def _stream_multimodal_request(self, request_id: str) -> Iterator[RequestOutput]:
        yield from self._iter_request_snapshots(
            request_id, stopped_message="Background scheduler stopped while streaming multimodal request."
        )

    @staticmethod
    def _is_empty_intermediate_snapshot(snapshot: RequestOutput) -> bool:
        return (
            not snapshot.finished
            and snapshot.num_generated_tokens == 0
            and not snapshot.delta_text
            and not snapshot.raw_delta_text
            and not snapshot.delta_reasoning_content
            and not snapshot.delta_tool_calls
        )

    def _take_stream_snapshot(self, request_id: str, cursor: dict[str, Any]) -> RequestOutput | None:
        with self._output_lock:
            ro = self._request_outputs.get(request_id)
            if ro is None:
                raise RuntimeError(f"Output for admitted request {request_id!r} disappeared")
            if ro.update_seq == cursor["last_update_seq"]:
                return None

            finished = bool(ro.finished)
            outputs_copy = [
                CompletionOutput(
                    index=c.index,
                    text=c.text,
                    token_ids=list(c.token_ids) if finished else c.token_ids,
                    cumulative_logprob=c.cumulative_logprob,
                    logprobs=[dict(lp) for lp in c.logprobs] if finished and c.logprobs else c.logprobs,
                    finish_reason=c.finish_reason,
                    tool_calls=c.tool_calls,
                    reasoning_content=c.reasoning_content,
                    raw_text=c.raw_text,
                    weight_version_segments=c.weight_version_segments,
                    oldest_kv_weight_version=c.oldest_kv_weight_version,
                )
                for c in ro.outputs
            ]
            snap_delta = self._compute_snapshot_delta_text(
                ro.accumulated_text, cursor["last_accumulated_text"], ro.delta_text
            )
            snap_raw = self._compute_snapshot_delta_text(
                ro.raw_accumulated_text, cursor["last_raw_accumulated_text"], ro.raw_delta_text or ""
            )
            snap_reason = self._compute_snapshot_delta_text(
                ro.reasoning_content or "", cursor["last_accumulated_reasoning"], ro.delta_reasoning_content or ""
            )

            history = getattr(ro, "tool_call_delta_history", None)
            if isinstance(history, list) and history:
                snap_tools = list(history)
                history.clear()
                cursor["saw_tool_delta_history"] = True
            elif (
                (not isinstance(history, list) or not cursor["saw_tool_delta_history"])
                and ro.delta_tool_calls
                and ro.delta_tool_calls is not cursor["last_fallback_delta_tool_calls"]
            ):
                snap_tools = ro.delta_tool_calls
                cursor["last_fallback_delta_tool_calls"] = ro.delta_tool_calls
            else:
                snap_tools = None

            snapshot = RequestOutput(
                request_id=ro.request_id,
                prompt=ro.prompt,
                prompt_token_ids=ro.prompt_token_ids,
                outputs=outputs_copy,
                finished=ro.finished,
                metrics=dict(ro.metrics) if ro.metrics is not None else None,
                accumulated_text=ro.accumulated_text,
                delta_text=snap_delta,
                raw_accumulated_text=ro.raw_accumulated_text,
                raw_delta_text=snap_raw,
                tokens_per_second=ro.tokens_per_second,
                num_generated_tokens=ro.num_generated_tokens,
                time_spent_generating=ro.time_spent_generating,
                first_token_time=ro.first_token_time,
                processing_time=ro.processing_time,
                update_seq=ro.update_seq,
                delta_seq=ro.delta_seq,
                tool_calls=ro.tool_calls,
                delta_tool_calls=snap_tools,
                reasoning_content=ro.reasoning_content,
                delta_reasoning_content=snap_reason or None,
            )
            cursor["last_update_seq"] = ro.update_seq
            cursor["last_accumulated_text"] = ro.accumulated_text
            cursor["last_raw_accumulated_text"] = ro.raw_accumulated_text
            cursor["last_accumulated_reasoning"] = ro.reasoning_content or ""
            return snapshot

    def _cleanup_stream_consumer(self, request_id: str) -> None:
        if (registry := getattr(self, "_registry", None)) is not None:
            registry.release_output(request_id)
        with self._output_lock:
            ro = self._request_outputs.get(request_id)
            if ro is not None:
                _clear_delta_history(ro)
            n_samples = len(ro.outputs) if ro is not None else 0
            finished = ro.finished if ro is not None else True
        if finished:
            _pop_request_events(self, request_id, n_samples)
            if self._max_request_outputs is not None:
                with self._output_lock:
                    self._track_finished_output(request_id)
        else:
            self.abort_request(request_id)

    def _iter_request_snapshots(self, request_id: str, *, stopped_message: str) -> Iterator[RequestOutput]:
        with self._request_lock:
            req_event = self._request_events.get(request_id)
        if req_event is None:
            raise RuntimeError("Request event missing")
        cursor = _new_stream_cursor()
        try:
            while True:
                woke = req_event.wait(timeout=1.0)
                req_event.clear()
                self._raise_if_scheduler_failed()
                if not self._generation_alive:
                    self.abort_request(request_id)
                    raise RuntimeError(stopped_message)
                if not woke and self._recover_orphaned_request(request_id):
                    continue
                if (snapshot := self._take_stream_snapshot(request_id, cursor)) is not None:
                    if self._is_empty_intermediate_snapshot(snapshot):
                        continue
                    yield snapshot
                    if snapshot.finished:
                        break
        finally:
            self._cleanup_stream_consumer(request_id)

    async def _aiter_request_snapshots(self, request_id: str, *, stopped_message: str) -> AsyncIterator[RequestOutput]:
        registry = getattr(self, "_registry", None)
        if registry is None or not hasattr(registry, "register_async_waiter"):
            raise RuntimeError("Request registry does not support async waiters")
        with self._request_lock:
            if request_id not in self._request_events:
                raise RuntimeError("Request event missing")
        async_event = asyncio.Event()
        registry.register_async_waiter(request_id, asyncio.get_running_loop(), async_event)
        cursor = _new_stream_cursor()
        try:
            while True:
                self._raise_if_scheduler_failed()
                if not self._generation_alive:
                    self.abort_request(request_id)
                    raise RuntimeError(stopped_message)
                async_event.clear()
                if (snapshot := self._take_stream_snapshot(request_id, cursor)) is not None:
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
        registry = getattr(self, "_registry", None)
        with self._request_lock:
            req_event = (
                registry.finish_events.get(request_id)
                if registry is not None and hasattr(registry, "finish_events")
                else None
            ) or self._request_events.get(request_id)
        if req_event is None:
            raise RuntimeError("Request event missing")
        try:
            return self._wait_for_request_output(request_id, req_event)
        finally:
            self._release_output_consumer(request_id)

    def _wait_for_request_output(self, request_id: str, req_event: threading.Event) -> RequestOutput:
        output: RequestOutput | None = None
        while True:
            woke = req_event.wait(timeout=1.0)
            req_event.clear()
            self._raise_if_scheduler_failed()
            if not self._generation_alive:
                self.abort_request(request_id)
                raise RuntimeError("Background scheduler stopped while waiting for request completion.")
            if not woke and self._recover_orphaned_request(request_id):
                continue
            with self._output_lock:
                output = self._request_outputs.get(request_id)
                if output is None:
                    raise RuntimeError(f"Output for admitted request {request_id!r} disappeared")
                if output.finished:
                    break
        assert output is not None
        _pop_request_events(self, request_id, len(output.outputs))
        if self._max_request_outputs is not None:
            with self._output_lock:
                self._track_finished_output(request_id)
        return output

    def start_monitoring(self, **kwargs) -> dict[str, str]:
        return self._monitoring.start_monitoring(**kwargs)

    def stop_monitoring(self) -> None:
        if (m := getattr(self, "_monitoring", None)) is not None:
            m.stop_monitoring()

    def get_metrics_summary(self) -> dict[str, Any]:
        """Return a summary of live system and queue metrics."""
        if not (mc := get_metrics_collector()):
            return {"error": "Metrics collection not initialized"}
        sm = mc.get_system_metrics()
        return {
            "requests_per_second": sm.requests_per_second,
            "average_latency": sm.average_latency,
            "average_ttft": sm.average_ttft,
            "average_throughput": sm.average_throughput,
            "total_completed": sm.total_requests_completed,
            "total_failed": sm.total_requests_failed,
            "total_tokens": sm.total_tokens_generated,
            "active_requests": len(self._active_requests),
            "queue_size": self.num_pending_requests,
            "running_requests": self.num_running_requests,
        }

    @property
    def monitoring_active(self) -> bool:
        m = getattr(self, "_monitoring", None)
        return bool(m is not None and m.monitoring_active)
