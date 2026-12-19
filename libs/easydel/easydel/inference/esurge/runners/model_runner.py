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

"""eSurge Model Runner — compiled bucketed inference execution and speculative decoding."""

from __future__ import annotations

import time
import typing
import weakref
from collections import Counter
from concurrent.futures import Future
from dataclasses import dataclass, field
from functools import partial
from math import gcd

import jax
import numpy as np
import spectrax as spx
from eformer.loggings import get_logger
from ejkernel.modules.operations import set_gdn_kernel_tile_policy
from jax import numpy as jnp
from jax.experimental import multihost_utils

from easydel.inference.esurge.config import (
    KernelTilePolicy,
    normalize_draft_schedule,
    normalize_token_bucket_minimum,
    resolve_num_draft_tokens,
    token_bucket_floor,
)
from easydel.inference.sampling_processors import (
    SamplingConstraints,
    compact_sampling_constraints,
)
from easydel.inference.speculative import DrafterProtocol
from easydel.infra.sharding import replicated_named_sharding
from easydel.infra.side_inputs import SideInputWindow
from easydel.layers.quantization import TurboQuantConfig
from easydel.utils import flags

from ..core.dp_sharding import dp_shard_page_bounds, pages_per_dp_shard
from ..core.interface import create_kv_cache_specs_from_config, estimate_runtime_page_budget
from ..metrics import get_metrics_collector, split_phase_tokens
from ..multimodal.cache import VisionEncoderCache
from ..multimodal.side_inputs import (
    TOKEN_TYPES,
    build_side_input_provider,
    model_has_side_inputs,
    model_side_input_specs,
)
from ..outputs import LogprobsLists, ModelRunnerOutput
from ..scheduler import SchedulerOutput
from ..utils import model_uses_mrope
from .async_types import (
    AsyncPreResults,
    AsyncWindowResult,
    DeviceInputTokenHandoff,
    DeviceSpecWindowHandoff,
    SpecWindowCarry,
)
from .execution_types import CacheGroupInputs
from .executors.sampler_executor import gather_handoff_tokens
from .host_sync import host_payload_broadcast_needed, put_host_payload
from .perf import RunnerPerfTracker, StepPerfAccumulator
from .pipeline_execution_manager import PipelineExecutionManager
from .pipeline_execution_manager import RunnerExecutionManager as ExecutionManager
from .pipeline_plan import build_pipeline_inference_plan, cap_metadata_pages
from .sequence_buffer import SequenceBuffer
from .slot_contract import resolve_recurrent_slot_contract, uses_pooled_recurrent_slots
from .slot_pool import RecurrentSlotPool
from .spec.interface import NullSpeculation, SpeculativeStrategy
from .spec.rejection import spec_rejection_sample
from .spec.sampling import (
    build_sharded_score_sampled_tokens,
    score_sampled_tokens,
    summarize_logprobs,
)
from .spec.strategy import (
    DrafterSpeculation,
    _restore_recurrent_state,
    fixed_width_ids,
    pool_seed_hidden,
    snapshot_recurrent_state,
    take_hidden_rows,
    window_hidden_index,
    window_hidden_row,
)
from .spec.verify import pack_pooled_drafts, widen_spec_out
from .state_sync import SequenceStateSync
from .states import CachedRequestState
from .vlm_prefill import VlmPrefillHelper, pack_vlm_window_buffers
from .window_planner import WindowPlanner

_DEFAULT_SCORE_SAMPLED_TOKENS = score_sampled_tokens

if typing.TYPE_CHECKING:
    from easydel.infra import EasyDeLBaseModule
    from easydel.infra.etils import MpMdSchedulers

logger = get_logger("eSurge")
MLA_RAGGED_ATTN_MECHANISM = "multi_latent_ragged_page_attention_v2"

_WINDOW_AWARE_CAP_ATTRS: tuple[str, ...] = (
    "window_aware_max_num_seqs",
    "window_aware_pages_per_request",
    "window_aware_max_num_batched_tokens",
)
_WINDOW_SAMPLING_SPECS: tuple[tuple[str, str, float | int], ...] = (
    ("_window_temperature_cpu", "temperature", 0),
    ("_window_top_p_cpu", "top_p", 1.0),
    ("_window_top_k_cpu", "top_k", 0),
    ("_window_min_p_cpu", "min_p", 0),
    ("_window_frequency_penalties_cpu", "frequency_penalties", 0.0),
    ("_window_presence_penalties_cpu", "presence_penalties", 0.0),
    ("_window_repetition_penalties_cpu", "repetition_penalties", 1.0),
)
_RECURRENT_LAYER_TYPES = frozenset(
    {"linear_attention", "kda_linear_attention", "parallel_hybrid", "hybrid", "hybrid_sliding"}
)


def _delegate_property(
    owner: str,
    attr: str,
    *,
    coerce: typing.Callable[[typing.Any], typing.Any] | None = None,
    readonly: bool = False,
    doc: str | None = None,
) -> property:
    """Create a property forwarding reads (and optionally writes) to ``getattr(self, owner).<attr>``."""

    def _get(self):
        value = getattr(getattr(self, owner), attr)
        return coerce(value) if coerce is not None else value

    if readonly:
        return property(_get, doc=doc)

    def _set(self, value) -> None:
        setattr(getattr(self, owner), attr, coerce(value) if coerce is not None else value)

    return property(_get, _set, doc=doc)


def _reset_executor_recurrent_state(executor_manager: typing.Any, *, zero_base_fallback: bool = False) -> None:
    """Drop cached recurrent snapshots and reset recurrent base indices on ``executor_manager``."""
    drop_snaps = getattr(executor_manager, "drop_recurrent_snapshots", None)
    if callable(drop_snaps):
        drop_snaps()
    reset_bases = getattr(executor_manager, "reset_recurrent_bases", None)
    if callable(reset_bases):
        reset_bases()
    elif zero_base_fallback and hasattr(executor_manager, "_recurrent_base_by_slot"):
        executor_manager._recurrent_base_by_slot.fill(0)


def _safe_close_step(label: str, fn: typing.Callable[[], typing.Any]) -> None:
    """Run one terminal teardown step, logging any exception at debug level."""
    try:
        fn()
    except Exception:
        logger.debug("eSurgeRunner close: %s failed", label, exc_info=True)


def _align_logits_and_tokens_sharding(logits: typing.Any, sampled_tokens: typing.Any):
    """Ensure ``sampled_tokens`` resides on ``logits``'s device set when sharding spans a sub-mesh (e.g. PP)."""
    logits_sharding = getattr(logits, "sharding", None)
    tokens_sharding = getattr(sampled_tokens, "sharding", None)
    logits_replicated = (
        jax.sharding.NamedSharding(logits_sharding.mesh, jax.sharding.PartitionSpec())
        if isinstance(logits_sharding, jax.sharding.NamedSharding)
        else None
    )
    if (
        logits_replicated is not None
        and tokens_sharding is not None
        and tokens_sharding.device_set != logits_sharding.device_set
    ):
        sampled_tokens = jax.device_put(sampled_tokens, logits_replicated)
    return sampled_tokens, logits_sharding, logits_replicated


def _lru_cache_get_or_put(
    owner: typing.Any,
    cache_attr: str,
    key: typing.Any,
    factory: typing.Callable[[], typing.Any],
    *,
    maxsize: int = 32,
) -> typing.Any:
    """Fetch ``key`` from a bounded dict cache on ``owner``, computing via ``factory`` on miss."""
    if key is None:
        return factory()
    cache = getattr(owner, cache_attr, None)
    if cache is None:
        cache = {}
        setattr(owner, cache_attr, cache)
    value = cache.get(key)
    if value is None:
        value = factory()
        if len(cache) >= maxsize:
            cache.clear()
        cache[key] = value
    return value


def _count_greedy_accepted(argmaxes: typing.Sequence[int], draft_tokens: typing.Sequence[int]) -> tuple[int, int]:
    """Count consecutive greedy matches against ``draft_tokens`` and return ``(accepted, corrected_token)``."""
    accepted = 0
    for draft_idx, draft_tok in enumerate(draft_tokens):
        if int(argmaxes[draft_idx]) != int(draft_tok):
            break
        accepted += 1
    return accepted, int(argmaxes[accepted])


class _BatchedVerifyRow(typing.NamedTuple):
    """Precomputed batched greedy verify result for one speculative request."""

    verify_meta: typing.Any
    offset: int
    count: int
    argmaxes: list[int]
    gathered_hidden: jax.Array
    batched_logits: jax.Array
    emitted: list[int] | None = None
    accepted: int | None = None
    known_len: int | None = None


@dataclass(slots=True)
class _SpecWindowCtx:
    """Shared per-window state threaded across speculative verify, emit, and draft helpers."""

    hidden: typing.Any
    hidden_layout: str | None
    has_token_hidden: bool
    hidden_len: int
    token_offsets: np.ndarray
    total_scheduled: int
    padded_num_reqs: int
    num_computed: np.ndarray
    token_ids: np.ndarray
    scheduled_list: list[int]
    scheduled_spec: dict[str, list[int]]
    window_entries: list[tuple[int, str, CachedRequestState | None, int | None, int | None, bool]]
    single_ok: bool
    step_allows_batch: bool
    first_window_pool_ok: bool
    whole_block_batch_ok: bool
    spec_token_ids_all: list[list[int]] | None
    early_draft_batches: list[tuple[dict, dict]]
    fused_draft_batches: list[tuple[dict[str, list[int]], dict]]
    hidden_states_by_req: dict[str, typing.Any] | None
    accepted_spec_tokens_by_req: dict[str, int] | None
    step_perf: StepPerfAccumulator
    sampled_token_at: typing.Callable[[int], int]
    replay_prefix_sample: typing.Callable[..., tuple[int, jax.Array]]
    replay_prefix_sequential: typing.Callable[..., tuple[int, jax.Array]]
    batched_verify_by_row: dict[int, _BatchedVerifyRow] = field(default_factory=dict)
    verify_meta_by_row: dict[int, typing.Any] = field(default_factory=dict)
    early_draft_by_rid: dict[str, tuple[int, int]] = field(default_factory=dict)
    pending_whole_block_drafts: list[tuple[str, int, int, int, CachedRequestState, int, int]] = field(
        default_factory=list
    )
    first_window_seeds: list[tuple[str, int, int, int, int]] = field(default_factory=list)
    first_window_by_rid: dict[str, tuple[int, int, int]] = field(default_factory=dict)


def derive_spec_token_buckets(
    *,
    seq_buckets: typing.Sequence[int],
    num_draft_tokens: int,
    draft_schedule: list[tuple[int, int, int]] | None,
    min_token_pad: int,
    max_bucket: int,
) -> set[int]:
    """Return exact ``reqs * (k + 1)`` verify token buckets within ``[min_token_pad, max_bucket]``."""
    buckets: set[int] = set()
    static_k = max(0, int(num_draft_tokens))
    if static_k <= 0:
        return buckets
    prev_bucket = 0
    for reqs in sorted(int(b) for b in seq_buckets):
        if draft_schedule is None:
            k_candidates = {static_k}
        else:
            probes = {prev_bucket + 1, reqs}
            for start, end, _k in draft_schedule:
                for boundary in (start, end, end + 1):
                    if prev_bucket < boundary <= reqs:
                        probes.add(boundary)
            k_candidates = {
                resolve_num_draft_tokens(draft_schedule, batch_size=probe, num_draft_tokens=static_k) for probe in probes
            }
        for k in k_candidates:
            if k > 0 and int(min_token_pad) <= (spec_bucket := reqs * (k + 1)) <= int(max_bucket):
                buckets.add(spec_bucket)
        prev_bucket = reqs
    return buckets


class _BatchedLogprobRow(typing.NamedTuple):
    """Reference to one request's row inside a window-batched logprob summary."""

    batch_arrays: tuple[typing.Any, typing.Any, typing.Any]
    row_pos: int
    num_logprobs: int


def _materialize_logprobs(
    req_ids: list[str],
    sampled_token_ids: list[list[int]],
    payloads: dict[str, tuple[typing.Any, typing.Any, typing.Any] | _BatchedLogprobRow],
    requested: set[str],
) -> LogprobsLists | None:
    """Flatten per-request device logprob summaries in emitted-position order."""
    if not requested:
        return None
    ids_out, scores_out, ranks_out = [], [], []
    resolved_batches: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for req_id, emitted in zip(req_ids, sampled_token_ids, strict=True):
        if req_id not in requested:
            ids_out.extend([] for _ in emitted)
            scores_out.extend([] for _ in emitted)
            ranks_out.extend(0 for _ in emitted)
            continue
        if not emitted:
            continue
        if req_id not in payloads:
            raise RuntimeError(f"Missing requested sampling probabilities for {req_id!r}.")
        entry = payloads[req_id]
        if isinstance(entry, _BatchedLogprobRow):
            key = id(entry.batch_arrays)
            cached = resolved_batches.get(key)
            if cached is None:
                cached = tuple(np.asarray(array) for array in entry.batch_arrays)  # type: ignore[assignment]
                resolved_batches[key] = cached
            b_ids, b_scores, b_ranks = cached
            cols = min(1 + int(entry.num_logprobs), int(b_ids.shape[-1]))
            r = int(entry.row_pos)
            ids, scores, ranks = b_ids[r : r + 1, :cols], b_scores[r : r + 1, :cols], b_ranks[r : r + 1]
        else:
            ids, scores, ranks = (np.asarray(array) for array in entry)
        if ids.shape[0] != len(emitted):
            raise RuntimeError(f"Sampling probability positions do not match emitted tokens for {req_id!r}.")
        for token, token_ids, values, rank in zip(emitted, ids, scores, ranks, strict=True):
            if int(token_ids[0]) != int(token):
                raise RuntimeError(f"Sampling probability token does not match output for {req_id!r}.")
            unique = dict(zip(token_ids.astype(int).tolist(), values.astype(float).tolist(), strict=True))
            ids_out.append(list(unique))
            scores_out.append(list(unique.values()))
            ranks_out.append(int(rank))
    return LogprobsLists(ids_out, scores_out, ranks_out)


def _host_packed_rows(rows: typing.Any) -> np.ndarray | None:
    """Materialize a packed speculative view onto host NumPy across all processes."""
    if rows is None or isinstance(rows, np.ndarray):
        return rows
    if isinstance(rows, jax.Array) and not rows.is_fully_addressable and not rows.is_fully_replicated:
        return np.asarray(multihost_utils.process_allgather(rows, tiled=True))
    return np.asarray(jax.device_get(rows))


class _AsyncExecutionHandle:
    """Deferred host-materialized model output for same-thread overlap execution."""

    def __init__(
        self,
        model_runner_output: ModelRunnerOutput,
        windows: list[AsyncWindowResult],
        finalize: typing.Callable[[list[list[int]]], None] | None = None,
        resolve_logprobs: typing.Callable[[list[list[int]]], LogprobsLists | None] | None = None,
        host_rows: dict[int, list[int]] | None = None,
        host_token_logprobs: dict[str, float] | None = None,
    ) -> None:
        self._model_runner_output = model_runner_output
        self._windows = windows
        self._host_rows = dict(host_rows or {})
        self._host_token_logprobs = dict(host_token_logprobs or {})
        self._finalize = finalize
        self._resolve_logprobs = resolve_logprobs
        self._resolved_output: ModelRunnerOutput | None = None

    def get_output(self) -> ModelRunnerOutput:
        """Block on host copies, run finalizers once, and return the populated :class:`ModelRunnerOutput`."""
        if self._resolved_output is not None:
            return self._resolved_output

        sampled_token_ids: list[list[int]] = []
        token_logprobs: dict[str, float] = {}
        for window in self._windows:
            tokens_cpu = np.asarray(window.sampled_token_ids)
            logprobs_cpu = np.asarray(window.token_logprobs) if window.token_logprobs is not None else None
            for row_pos, req_id, is_valid in zip(window.row_positions, window.req_ids, window.valid_mask, strict=False):
                if not is_valid:
                    sampled_token_ids.append([])
                    continue
                sampled_token_ids.append([int(tokens_cpu[row_pos])])
                if logprobs_cpu is not None and row_pos < logprobs_cpu.shape[0]:
                    try:
                        token_logprobs[req_id] = float(logprobs_cpu[row_pos])
                    except Exception:
                        pass

        for out_idx, tokens in self._host_rows.items():
            if 0 <= out_idx < len(sampled_token_ids):
                sampled_token_ids[out_idx] = list(tokens)
        if self._host_token_logprobs:
            token_logprobs.update(self._host_token_logprobs)

        if self._finalize is not None:
            self._finalize(sampled_token_ids)
            self._finalize = None

        output = self._model_runner_output
        output.spec_emitted = _host_packed_rows(output.spec_emitted)
        output.spec_drafts = _host_packed_rows(output.spec_drafts)
        output.sampled_token_ids = sampled_token_ids
        output.token_logprobs = token_logprobs or None
        if self._resolve_logprobs is not None:
            output.logprobs = self._resolve_logprobs(sampled_token_ids)
            self._resolve_logprobs = None
        self._resolved_output = output
        return output


class eSurgeRunner:
    """High-performance batched inference runner managing paged KV caches, buckets, VLM prefill, and speculation."""

    # Perf-tracker passthrough properties (historical external benchmark interface).
    _perf_iteration = _delegate_property("perf", "iteration")
    _perf_tps_ema = _delegate_property("perf", "tps_ema")
    _perf_alpha = _delegate_property("perf", "alpha")
    _perf_last_agg_tps = _delegate_property("perf", "last_agg_tps")
    _perf_last_req_tps = _delegate_property("perf", "last_req_tps")
    _perf_last_total_time = _delegate_property("perf", "last_total_time")
    _perf_last_total_tokens = _delegate_property("perf", "last_total_tokens")
    _perf_history = _delegate_property("perf", "history", readonly=True)
    _perf_phase_history = _delegate_property("perf", "phase_history", readonly=True)

    # Speculative-decoding passthrough properties.
    spec_decode_num_drafts_generated = _delegate_property("spec", "num_drafts_generated", coerce=int)
    spec_decode_num_drafts_accepted = _delegate_property("spec", "num_drafts_accepted", coerce=int)
    spec_decode_num_verify_steps = _delegate_property("spec", "num_verify_steps", coerce=int)
    spec_decode_reject_backoff_steps = _delegate_property("spec", "reject_backoff_steps", coerce=int)
    spec_decode_debug_traces = _delegate_property("spec", "debug_traces", readonly=True)
    spec_decode_debug_max_traces = _delegate_property("spec", "debug_max_traces", coerce=int)

    # VLM prefill passthrough properties.
    compile_vision_encoder = _delegate_property("vlm", "compile_vision_encoder", readonly=True)
    vision_patch_buckets = _delegate_property("vlm", "vision_patch_buckets", readonly=True)
    _vlm_cpu_buffers = _delegate_property("vlm", "cpu_buffers", readonly=True)

    def __init__(
        self,
        model: EasyDeLBaseModule,
        hbm_utilization: float = 0.5,
        page_size: int = 128,
        max_cache_tokens: int | None = None,
        cache_capacity_margin: float = 0.92,
        kernel_tile_policy: KernelTilePolicy = "auto",
        max_model_len: int = 2**13,
        max_num_batched_tokens: int | None = None,
        compile_vision_encoder: bool = True,
        vision_patch_buckets: list[int] | None = None,
        min_input_pad: int = 256,
        min_token_pad: int | None = None,
        max_num_seqs: int = 16,
        max_num_seq_buckets: list[int] | None = None,
        async_scheduling: bool = True,
        use_aot_forward: bool = True,
        verbose: bool = False,
        enable_overlap_execution: bool = True,
        enable_sampler_metrics: bool = False,
        enable_window_aware_runtime_cap: bool = False,
        mpmd_scheduler: MpMdSchedulers | None = None,
        pp_microbatch_count: int | str | None = "auto",
        pp_microbatch_size: int | str | None = "auto",
        drafter: DrafterProtocol | None = None,
        spec_debug_max_traces: int = 0,
        spec_adaptive_conf_threshold: float = 0.0,
        vision_cache: VisionEncoderCache | None = None,
        host_payloads_replicated: bool = False,
        recurrent_prefix_snapshots: int = 16,
    ):
        """Initialize the model runner, cache metadata, execution manager, VLM helper, and speculative strategy."""
        self.host_payloads_replicated = host_payloads_replicated
        self.model = model.esurge_compatible_model
        self._slot_indexed_state = getattr(self.model, "esurge_cache_family", None) == "compressed_window"
        self._side_input_tokenizer_state: typing.Any = None
        self._side_input_provider: typing.Any | None = None
        if (
            self._slot_indexed_state
            and drafter is not None
            and not bool(getattr(drafter, "supports_compressed_window_cache", False))
        ):
            raise ValueError(
                "Speculative decoding is not supported for compressed-window cache models: "
                "per-slot ring/compressor state advances on every consumed token and cannot "
                "roll back rejected draft tokens (only drafters that set `supports_compressed_window_cache`, "
                "i.e. DSpark, snapshot the cache and replay the accepted prefix)."
            )

        self.drafter = drafter
        if self.drafter is not None and hasattr(self.drafter, "set_max_length"):
            self.drafter.set_max_length(int(max_model_len))
        if self.drafter is not None and callable(getattr(self.drafter, "ensure_batch_size", None)):
            self.drafter.ensure_batch_size(
                int(WindowPlanner.init_seq_buckets(max_num_seq_buckets, max_num_seqs, min_input_pad)[-1])
            )
        self.num_draft_tokens = int(getattr(drafter, "num_draft_tokens", 1) if drafter is not None else 0)
        raw_draft_schedule = getattr(drafter, "num_draft_tokens_per_batch_size", None) if drafter is not None else None
        if raw_draft_schedule is not None and flags.get_bool(flags.EASYDEL_DISABLE_DYNAMIC_SPEC):
            logger.info(
                "EASYDEL_DISABLE_DYNAMIC_SPEC is set: ignoring the drafter's "
                "num_draft_tokens_per_batch_size schedule (static num_draft_tokens=%d).",
                self.num_draft_tokens,
            )
            raw_draft_schedule = None
        self.draft_schedule = (
            normalize_draft_schedule(raw_draft_schedule, max_num_draft_tokens=self.num_draft_tokens)
            if raw_draft_schedule is not None
            else None
        )
        if self.draft_schedule is not None:
            logger.info("Dynamic speculative-token schedule active: %s", self.draft_schedule)
        self.spec: SpeculativeStrategy = (
            DrafterSpeculation(
                runner=self,
                drafter=self.drafter,
                num_draft_tokens=self.num_draft_tokens,
                draft_schedule=self.draft_schedule,
                debug_max_traces=spec_debug_max_traces,
                adaptive_conf_threshold=spec_adaptive_conf_threshold,
            )
            if self.drafter is not None
            else NullSpeculation()
        )
        self._spec_suffix_time_acc = 0.0
        self._spec_replay_time_acc = 0.0
        logger.debug(f"Initializing eSurgeRunner with {max_model_len=}, {max_num_seqs=}")
        logger.debug(f"Configuration: {hbm_utilization=}, {page_size=}")
        self.pipeline_plan = build_pipeline_inference_plan(
            model=self.model,
            max_cache_tokens=max_cache_tokens,
            cache_capacity_margin=cache_capacity_margin,
            kernel_tile_policy=kernel_tile_policy,
        )
        set_gdn_kernel_tile_policy(self.pipeline_plan.kernel_tile_policy)

        backend = jax.default_backend()
        text_config = self.model.config.get_text_config()
        attn_mechanism = getattr(text_config, "attn_mechanism", None)
        self._warn_backend_attention_mismatch(backend, attn_mechanism)

        self.max_num_seq_buckets = self._init_seq_buckets(max_num_seq_buckets, max_num_seqs, min_input_pad)
        self.max_num_seqs = max_num_seqs
        self.max_num_reqs = self.max_num_seq_buckets[-1]
        spec_active = drafter is not None and int(self.num_draft_tokens) > 0
        recurrent_slot_mult = int(self.num_draft_tokens) + 1 if spec_active else 1
        estimate_non_paged_fn = getattr(self.model, "estimate_non_paged_cache_bytes_per_device", None)
        reserved_non_paged_bytes = (
            int(estimate_non_paged_fn(batch_size=int(self.max_num_reqs) * recurrent_slot_mult, serving=True))
            if callable(estimate_non_paged_fn)
            else 0
        )
        cache_cfg_kwargs: dict[str, typing.Any] = {
            "hbm_utilization": hbm_utilization,
            "page_size": page_size,
            "max_length": max_model_len,
            "max_cache_tokens": max_cache_tokens,
        }
        if reserved_non_paged_bytes > 0:
            cache_cfg_kwargs["reserved_bytes_per_device"] = reserved_non_paged_bytes
        if attn_mechanism in ("unified_attention", "paged_flash_attention"):
            self.metadata = self.model.create_unified_attention_cache_config(**cache_cfg_kwargs)
        else:
            self.metadata = self.model.create_ragged_page_cache_config(**cache_cfg_kwargs)
        cap_metadata_pages(self.metadata, self.pipeline_plan)

        self.max_num_batched_tokens = (
            int(max_model_len) if max_num_batched_tokens is None else max(1, int(max_num_batched_tokens))
        )
        self.enable_window_aware_runtime_cap = bool(enable_window_aware_runtime_cap)
        self.max_model_len = max_model_len
        self.kv_cache_groups = self._collapse_shared_pool_kv_cache_groups(self._build_kv_cache_groups())
        self.window_aware_runtime_estimate = self._apply_window_aware_runtime_cap(self.max_num_batched_tokens)
        if self._uses_spmd_dp():
            self._validate_spmd_dp_support(attn_mechanism=attn_mechanism)
        self.async_scheduling = bool(async_scheduling)
        self.min_input_pad = max(min_input_pad, self.max_num_seq_buckets[0])
        self.page_size = int(self.metadata.page_size)
        self.max_pages_per_req = int(self.metadata.max_num_pages_per_req)

        dp_size = max(1, int(getattr(self.metadata, "data_parallel_size", 1) or 1))
        token_floor = token_bucket_floor(max_num_seqs)
        min_token_pad_i = normalize_token_bucket_minimum(
            max(token_floor if min_token_pad is None else int(min_token_pad), token_floor),
            self.max_model_len,
        )
        self.num_tokens_paddings = self._get_token_paddings(
            min_token_size=min_token_pad_i,
            max_token_size=max(int(self.max_model_len), int(self.max_num_batched_tokens) * dp_size),
            padding_gap=0,
        )
        if spec_active:
            spec_buckets = derive_spec_token_buckets(
                seq_buckets=self.max_num_seq_buckets,
                num_draft_tokens=self.num_draft_tokens,
                draft_schedule=self.draft_schedule,
                min_token_pad=min_token_pad_i,
                max_bucket=max(int(self.max_model_len), int(self.max_num_batched_tokens)),
            )
            self.num_tokens_paddings = sorted(set(self.num_tokens_paddings) | spec_buckets)
        self.num_tokens_paddings = WindowPlanner.add_request_token_buckets(
            self.num_tokens_paddings, self.max_num_seq_buckets
        )
        if self._uses_spmd_dp():
            self.num_tokens_paddings = [int(b) for b in self.num_tokens_paddings if int(b) % dp_size == 0]
            if not self.num_tokens_paddings:
                raise ValueError(
                    f"Rank-major SPMD DP requires at least one token bucket divisible by DP size {dp_size}."
                )
        self.max_num_tokens = self.num_tokens_paddings[-1]
        self.window_planner = WindowPlanner(
            num_tokens_paddings=self.num_tokens_paddings,
            max_num_seq_buckets=self.max_num_seq_buckets,
        )
        runner_ref = weakref.ref(self)
        self.vlm = VlmPrefillHelper(
            model_getter=lambda _ref=runner_ref: getattr(_ref(), "model", None),
            metadata=self.metadata,
            compile_vision_encoder=compile_vision_encoder,
            vision_patch_buckets=vision_patch_buckets,
            max_num_batched_tokens=self.max_num_batched_tokens,
            max_num_tokens=self.max_num_tokens,
            vision_cache=vision_cache,
        )
        spec_full_hidden_max_tokens = 0
        if drafter is not None:
            spec_window_tokens = max(1, int(self.num_draft_tokens) + 1)
            if bool(getattr(drafter, "supports_prefix_draft", False)):
                spec_window_tokens = max(spec_window_tokens, int(self.max_num_batched_tokens))
            spec_full_hidden_max_tokens = int(
                self.window_planner.get_token_bucket(spec_window_tokens, active_buckets=self.num_tokens_paddings)
            )

        num_recurrent_layers = self._count_recurrent_layers(text_config)
        self._has_recurrent_layers = num_recurrent_layers > 0
        self.spec_decode_recurrent_candidates = bool(spec_active and self._has_recurrent_layers)
        self.spec_decode_recurrent_replay = flags.get_bool(flags.EASYDEL_SPEC_RECURRENT_REPLAY)
        self.recurrent_slot_contract = resolve_recurrent_slot_contract(
            self.model, num_recurrent_layers=num_recurrent_layers
        )
        self.recurrent_slot_group_size = 1
        if spec_active and self.recurrent_slot_contract == "verify":
            if self._uses_spmd_dp():
                raise ValueError("Speculative decoding of recurrent verify-contract layers does not support SPMD DP.")
            self.recurrent_slot_group_size = int(self.num_draft_tokens) + 1
            self.spec_decode_recurrent_candidates = False
        self._recurrent_slots_pooled = uses_pooled_recurrent_slots(
            family=str(getattr(text_config, "model_type", None) or type(self.model).__name__),
            contract=self.recurrent_slot_contract,
            has_recurrent_layers=self._has_recurrent_layers,
            slot_indexed_cache=self._slot_indexed_state,
            rank_major_dp=self._uses_spmd_dp(),
            speculative_candidate_rows=self.spec_decode_recurrent_candidates,
            rows_per_forward=min(int(self.metadata.get_max_num_seqs()), int(self.max_num_reqs)),
            max_num_reqs=int(self.max_num_reqs),
            sparse_row_packing=(dp_size <= 1 and not self.async_scheduling),
            group_size=self.recurrent_slot_group_size,
        )
        self._recurrent_rows_pinned_to_window = bool(
            self._has_recurrent_layers and not (self._recurrent_slots_pooled or self._uses_spmd_dp())
        )

        self.cache_group_configs, self.layer_to_cache_group = self._build_execution_cache_group_layout()
        logger.debug("Creating ExecutionManager and initializing pages cache")
        manager_cls = PipelineExecutionManager if self.pipeline_plan.is_enabled else ExecutionManager
        self.executor_manager = manager_cls(
            model=self.model,
            use_aot_forward=use_aot_forward,
            min_input_pad=self.min_input_pad,
            max_model_len=max_model_len,
            max_num_reqs=self.max_num_reqs,
            max_num_tokens=self.max_num_tokens,
            metadata=self.metadata,
            cache_group_configs=self.cache_group_configs,
            layer_to_cache_group=self.layer_to_cache_group,
            host_payloads_replicated=self.host_payloads_replicated,
            verbose=verbose,
            mpmd_scheduler=mpmd_scheduler,
            pipeline_plan=self.pipeline_plan,
            pp_microbatch_count=pp_microbatch_count,
            pp_microbatch_size=pp_microbatch_size,
            full_hidden_state_max_tokens=spec_full_hidden_max_tokens,
            return_hidden_states=bool(drafter is not None or spec_full_hidden_max_tokens > 0),
            speculative_recurrent_state_tokens=(
                int(self.num_draft_tokens) + 1 if self.spec_decode_recurrent_candidates else 0
            ),
            speculative_trace_tokens=(
                int(self.num_draft_tokens) + 1
                if drafter is not None and bool(getattr(drafter, "rolls_back_cache", False))
                else 0
            ),
            recurrent_slots_pooled=self._recurrent_slots_pooled,
            recurrent_slot_group_size=self.recurrent_slot_group_size,
        )
        if drafter is not None and bool(getattr(drafter, "needs_main_hidden", False)):
            if self.pipeline_plan.is_enabled:
                raise ValueError("DSpark speculative decoding does not support MPMD/PP execution.")
            self.executor_manager.set_main_hidden_enabled(True)
        self.log_it = logger.info if verbose else logger.debug
        self._setup_variables()
        snapshots_supported = self._has_recurrent_layers and not self._slot_indexed_state and drafter is None
        self.recurrent_prefix_snapshot_slots = int(recurrent_prefix_snapshots) if snapshots_supported else 0
        self.executor_manager.recurrent_snapshot_slots = self.recurrent_prefix_snapshot_slots * dp_size
        self.enable_overlap_execution = enable_overlap_execution
        self.enable_sampler_metrics = enable_sampler_metrics
        self.perf = RunnerPerfTracker(history_maxlen=max(32768, int(max_model_len) * 4), alpha=0.2)
        self._pre_async_results: AsyncPreResults | None = None
        self._executor: typing.Any = None
        self._handoff_positions_cache: dict[int, jax.Array] = {}
        self._handoff_scalar_cache: dict[int, jax.Array] = {}
        self._spec_carry: SpecWindowCarry | None = None
        self._spec_recorded_this_step = False
        logger.debug("eSurgeRunner initialization complete")
        self._log_startup_summary()

    @staticmethod
    def _warn_backend_attention_mismatch(backend: str, attn_mechanism: str | None) -> None:
        """Log a warning when ``attn_mechanism`` is suboptimal or unsupported for ``backend``."""
        rules = (
            (
                backend == "gpu" and attn_mechanism in ("ragged_page_attention_v2", "ragged_page_attention_v3"),
                f"GPU backend detected: `unified_attention` is preferred for eSurge inference; "
                f"got attn_mechanism={attn_mechanism!r}.",
            ),
            (
                backend != "gpu" and attn_mechanism == "paged_flash_attention",
                f"Paged flash attention is CUDA-only; falling back to non-CUDA backends may fail. "
                f"got backend={backend!r}.",
            ),
            (
                backend == "tpu" and attn_mechanism in ("unified_attention", "ragged_page_attention_v2"),
                f"TPU backend detected: `ragged_page_attention_v3` is preferred for eSurge inference; "
                f"got attn_mechanism={attn_mechanism!r}.",
            ),
        )
        for cond, msg in rules:
            if cond:
                logger.warning(msg)
                return

    @staticmethod
    def _count_recurrent_layers(text_config: typing.Any) -> int:
        """Count physical recurrent/hybrid layers declared by ``text_config``."""
        layer_types = getattr(text_config, "layer_types", ()) or ()
        base_num_layers = int(getattr(text_config, "num_hidden_layers", len(layer_types)) or len(layer_types))
        core_num_layers = (
            int(getattr(text_config, "loop_core_num_layers", 0) or 0)
            if (
                bool(getattr(text_config, "is_looped", False))
                and str(getattr(text_config, "loop_mode", "shared") or "shared") == "expanded"
            )
            else 0
        )
        physical_layer_types: list[str] = []
        if hasattr(text_config, "physical_layer_type"):
            for i in range(base_num_layers + core_num_layers):
                lt = text_config.physical_layer_type(i)
                if lt is not None:
                    physical_layer_types.append(lt)
        if not physical_layer_types:
            physical_layer_types = [str(lt) for lt in layer_types]
        return sum(1 for lt in physical_layer_types if str(lt).lower() in _RECURRENT_LAYER_TYPES)

    @property
    def host_payloads_replicated(self) -> bool:
        """Return this runner's explicit, instance-local coordination guarantee."""
        return getattr(self, "_host_payloads_replicated", False)

    @host_payloads_replicated.setter
    def host_payloads_replicated(self, enabled: bool) -> None:
        self._host_payloads_replicated = bool(enabled)
        manager = getattr(self, "executor_manager", None)
        if manager is not None:
            manager.host_payloads_replicated = self._host_payloads_replicated

    def _validate_spmd_dp_support(self, *, attn_mechanism: str | None) -> None:
        """Fail early for features not wired into rank-major DP execution yet."""
        dp_size = max(1, int(getattr(self.metadata, "data_parallel_size", 1) or 1))
        if jax.default_backend() != "tpu":
            raise ValueError("Rank-major SPMD DP is currently TPU-only.")
        if dp_size <= 1:
            raise ValueError("Rank-major SPMD DP requires a data-parallel cache axis with size > 1.")
        if self.pipeline_plan.is_enabled:
            raise ValueError("Rank-major SPMD DP does not support MPMD/PP execution yet.")
        if self.drafter is not None:
            raise ValueError("Rank-major SPMD DP does not support speculative decoding yet.")
        if attn_mechanism not in (
            "ragged_page_attention_v3",
            MLA_RAGGED_ATTN_MECHANISM,
            "relative_bias_ragged_page_attention",
        ):
            raise ValueError(
                "Rank-major SPMD DP currently supports "
                f"ragged TPU attention only, got attn_mechanism={attn_mechanism!r}."
            )
        if int(self.max_num_reqs) % dp_size != 0:
            raise ValueError(
                "Rank-major SPMD DP requires max_num_reqs divisible by DP size: "
                f"max_num_reqs={self.max_num_reqs}, dp_size={dp_size}."
            )
        runtime_rows = min(int(self.metadata.get_max_num_seqs()), int(self.max_num_reqs))
        if runtime_rows != int(self.max_num_reqs):
            raise ValueError(
                "Rank-major SPMD DP currently requires the cache runtime request cap "
                f"to cover all request rows: runtime_rows={runtime_rows}, max_num_reqs={self.max_num_reqs}."
            )

    def _uses_spmd_dp(self) -> bool:
        """Return whether the runner is using rank-major data-parallel execution."""
        return int(getattr(self.metadata, "data_parallel_size", 1) or 1) > 1

    def _spmd_dp_rank_layout(
        self,
        num_tokens_static: int,
        *,
        error_msg: str | None = None,
    ) -> tuple[int, int, int] | None:
        """Return ``(dp_size, rows_per_rank, tokens_per_rank)`` when divisible, else raise or return ``None``."""
        dp_size = max(1, int(getattr(self.metadata, "data_parallel_size", 1) or 1))
        rows_per_rank, extra_rows = divmod(int(self.num_reqs_max_model_len), dp_size)
        tokens_per_rank, extra_tokens = divmod(int(num_tokens_static), dp_size)
        if extra_rows or extra_tokens or rows_per_rank <= 0:
            if error_msg is not None:
                raise ValueError(error_msg)
            return None
        return dp_size, rows_per_rank, tokens_per_rank

    def _plain_recurrent_row_sync_enabled(self) -> bool:
        """Return whether device recurrent rows track physical ``SequenceBuffer`` row moves."""
        return bool(getattr(self, "_has_recurrent_layers", False)) and not self.slot_pool.is_enabled()

    def _sync_recurrent_rows(
        self,
        prev_row_owner: list[str | None] | None,
        removed_req_ids: typing.Collection[str] = (),
    ) -> None:
        """Permute device recurrent rows to follow ``SequenceBuffer`` moves and zero freed rows."""
        if prev_row_owner is None:
            return
        n = int(self.max_num_reqs)
        removed = {str(rid) for rid in removed_req_ids}
        new_ids = self.sequence_buffer.req_ids
        prev_index: dict[str, int] = {}
        freed_rows: list[int] = []
        for f, rid in enumerate(prev_row_owner):
            if rid is None or f >= n:
                continue
            if str(rid) in removed:
                freed_rows.append(f)
            else:
                prev_index[str(rid)] = f
        perm = np.full((n,), -1, dtype=np.int32)
        moved = False
        for t in range(n):
            rid = new_ids[t] if t < len(new_ids) else None
            if rid is None or (f := prev_index.get(str(rid))) is None:
                continue
            perm[t] = f
            moved = moved or f != t
        if moved:
            self.executor_manager.permute_recurrent_slots(perm)
        elif freed_rows:
            self.executor_manager.clear_recurrent_slots(freed_rows)

    def _snapshot_rows(self, by_req: dict[str, int]) -> tuple[list[int], list[int]]:
        """Map ``request id -> snapshot slot`` to aligned ``(state row, slot)`` lists for live requests."""
        rows: list[int] = []
        slots: list[int] = []
        for req_id, slot in by_req.items():
            if self.slot_pool.is_enabled():
                if self.sequence_buffer.req_id_to_index.get(req_id) is None:
                    continue
                row = self.slot_pool.slot_by_req.get(str(req_id))
                if row is None:
                    row = self.slot_pool.assign_slot(str(req_id), self.slot_pool.dp_rank_by_req.get(str(req_id)))
            else:
                row = self.sequence_buffer.req_id_to_index.get(req_id)
            if row is not None:
                rows.append(int(row))
                slots.append(int(slot))
        return rows, slots

    def _apply_recurrent_snapshot_restores(self, scheduler_output: SchedulerOutput) -> None:
        """Load the recurrent state of prefix-cache hits before their first forward."""
        restores = getattr(scheduler_output, "recurrent_snapshot_restores", None)
        if not restores:
            return
        if not self.recurrent_prefix_snapshot_slots:
            raise RuntimeError("Scheduler issued recurrent snapshot restores but this runner has no snapshot store.")
        rows, slots = self._snapshot_rows(restores)
        self.executor_manager.restore_recurrent_snapshots(rows, slots)

    def _apply_recurrent_snapshot_saves(self, scheduler_output: SchedulerOutput) -> None:
        """Store the recurrent state of rows whose prefill chunk ended on their snapshot boundary."""
        saves = getattr(scheduler_output, "recurrent_snapshot_saves", None)
        if not saves or not self.recurrent_prefix_snapshot_slots:
            return
        rows, slots = self._snapshot_rows(saves)
        self.executor_manager.save_recurrent_snapshots(rows, slots)

    def _build_kv_cache_groups(self):
        """Build per-attention-type ``CacheGroupSpec`` objects (empty list for MLA models)."""
        text_config = self.model.config.get_text_config()
        if "multi_latent" in str(getattr(text_config, "attn_mechanism", "") or "").lower():
            return []

        metadata = self.metadata
        num_kv_heads = getattr(text_config, "num_kv_heads", None)
        if isinstance(num_kv_heads, (list, tuple)):
            num_kv_heads = int(num_kv_heads[0]) if num_kv_heads else None
        for attr in ("num_key_value_heads", "num_attention_heads"):
            if num_kv_heads is None:
                num_kv_heads = getattr(text_config, attr, None)
        if num_kv_heads is None or int(num_kv_heads) <= 0:
            num_kv_heads = getattr(metadata, "num_kv_heads", 1)

        head_size = getattr(text_config, "head_dim", None)
        if head_size is None or int(head_size) <= 0:
            hidden_size = getattr(text_config, "hidden_size", None)
            num_attention_heads = getattr(text_config, "num_attention_heads", None)
            if hidden_size and num_attention_heads:
                head_size = int(hidden_size) // int(num_attention_heads)
        if head_size is None or int(head_size) <= 0:
            head_size = getattr(metadata, "k_headdim", None) or getattr(metadata, "head_dim", None) or 1

        return create_kv_cache_specs_from_config(
            config=text_config,
            page_size=int(metadata.page_size),
            num_kv_heads=int(num_kv_heads),
            head_size=int(head_size),
            dtype=metadata.kvdtype,
            use_mla=False,
        )

    @staticmethod
    def _collapse_shared_pool_kv_cache_groups(groups):
        """Unify full + sliding/chunked specs under one shared page pool when a full group exists."""
        if not groups or len(groups) <= 1:
            return groups
        from ..core.interface import (
            CacheGroupSpec,
            ChunkedLocalAttentionSpec,
            FullAttentionSpec,
            SlidingWindowSpec,
        )

        full_group = next((g for g in groups if isinstance(g.kv_cache_spec, FullAttentionSpec)), None)
        if full_group is None:
            return groups
        page_size = int(full_group.kv_cache_spec.page_size)
        for group in groups:
            spec = group.kv_cache_spec
            if (
                not isinstance(spec, (FullAttentionSpec, SlidingWindowSpec, ChunkedLocalAttentionSpec))
                or bool(getattr(spec, "use_mla", False))
                or int(spec.page_size) != page_size
            ):
                return groups
        merged_layers = [name for group in groups for name in (group.layer_names or ())]
        return [CacheGroupSpec(kv_cache_spec=full_group.kv_cache_spec, layer_names=merged_layers or None)]

    def _build_execution_cache_group_layout(self) -> tuple[tuple[typing.Any, ...], tuple[int, ...]]:
        """Resolve static per-pool configurations and model-layer dispatch before compilation."""
        from ..core.interface import FullAttentionSpec

        groups = self.kv_cache_groups
        if not groups or (len(groups) == 1 and isinstance(groups[0].kv_cache_spec, FullAttentionSpec)):
            return (), ()
        layer_groups: dict[int, int] = {}
        configs = []
        per_layer = getattr(self.metadata, "_mixed_layer_configs", None) or {}
        for group_index, group in enumerate(groups):
            if not group.layer_names:
                raise ValueError("Independent KV pools require explicit model-layer ownership")
            layer_indices = [int(name.rsplit(".", 1)[-1]) for name in group.layer_names]
            for layer_index in layer_indices:
                if layer_index < 0 or layer_index in layer_groups:
                    raise ValueError("Each model layer must belong to exactly one KV pool")
                layer_groups[layer_index] = group_index
            config = per_layer.get(layer_indices[0], self.metadata)
            for name in _WINDOW_AWARE_CAP_ATTRS:
                if hasattr(config, name) and hasattr(self.metadata, name):
                    setattr(config, name, getattr(self.metadata, name))
            configs.append(config)
        text_cfg = self.model.config.get_text_config()
        layer_count = int(
            getattr(text_cfg, "num_cache_layers", None) or getattr(text_cfg, "num_hidden_layers", len(layer_groups))
        )
        if set(layer_groups) != set(range(layer_count)):
            raise ValueError("KV pool ownership must cover every model layer")
        return tuple(configs), tuple(layer_groups[index] for index in range(layer_count))

    def cache_group_inputs_for_execute(
        self,
        *,
        window_row_indices_cpu: np.ndarray,
        num_computed_tokens_cpu: np.ndarray,
    ) -> tuple[CacheGroupInputs, ...]:
        """Build independent KV pool inputs (with sliding/chunked page rebasing) for one window call."""
        if not getattr(self, "cache_group_configs", ()):
            return ()
        from ..core.interface import FullAttentionSpec

        computed = np.asarray(num_computed_tokens_cpu, dtype=np.int32)
        rows = np.asarray(window_row_indices_cpu[: len(computed)], dtype=np.int32)
        if len(rows) != len(computed):
            raise ValueError("Cache group rows and computed progress must align")
        payloads = []
        for index, group in enumerate(self.kv_cache_groups):
            table = self.sequence_buffer.page_table[index]
            pages = np.asarray(table.get_cpu_tensor()[rows])
            local_computed = None
            offsets = np.zeros(len(rows), dtype=np.int32)
            if not isinstance(group.kv_cache_spec, FullAttentionSpec) and pages.shape[1]:
                page_size = int(group.kv_cache_spec.page_size)
                first_live = np.argmax(pages != 0, axis=1)
                offsets = np.minimum(first_live, np.maximum(computed, 0) // page_size)
                chunk_size = getattr(group.kv_cache_spec, "attention_chunk_size", None)
                if chunk_size is not None:
                    pages_per_chunk_lattice = int(chunk_size) // gcd(int(chunk_size), page_size)
                    offsets = (offsets // pages_per_chunk_lattice) * pages_per_chunk_lattice
                if np.any(offsets):
                    rebased = np.zeros_like(pages)
                    for row, offset in enumerate(offsets):
                        count = pages.shape[1] - int(offset)
                        rebased[row, :count] = pages[row, int(offset) :]
                    pages = rebased
                local_computed = computed - offsets * page_size
            identity = tuple(
                int(row) * (pages.shape[1] + 1) + int(offset) for row, offset in zip(rows, offsets, strict=True)
            )
            payloads.append(
                CacheGroupInputs(
                    page_table_cpu=pages,
                    page_table_version=getattr(table, "cpu_version", None),
                    window_identity=identity,
                    num_computed_tokens_cpu=local_computed,
                )
            )
        return tuple(payloads)

    def _get_full_attention_page_table_index(self) -> int:
        """Return the page-table group index for the first full-attention cache group (or 0)."""
        from ..core.interface import FullAttentionSpec

        for i, group in enumerate(self.kv_cache_groups):
            if isinstance(group.kv_cache_spec, FullAttentionSpec):
                return i
        return 0

    def _clear_window_aware_runtime_cap_metadata(self) -> None:
        """Reset derived window-aware runtime-cap fields on ``self.metadata`` to ``-1``."""
        for attr_name in _WINDOW_AWARE_CAP_ATTRS:
            if hasattr(self.metadata, attr_name):
                setattr(self.metadata, attr_name, -1)

    def _apply_window_aware_runtime_cap(self, max_num_batched_tokens: int):
        """Attach a hybrid full/sliding runtime-cap estimate to cache metadata when enabled."""
        self._clear_window_aware_runtime_cap_metadata()
        if not self.enable_window_aware_runtime_cap:
            logger.debug("Window-aware runtime-cap estimation disabled; using heuristic request caps.")
            return None
        if not self.kv_cache_groups:
            return None
        try:
            estimate = estimate_runtime_page_budget(
                num_pages=int(getattr(self.metadata, "num_pages", 0) or 0),
                kv_cache_groups=list(self.kv_cache_groups),
                max_model_len=int(self.max_model_len),
                max_num_batched_tokens=int(max_num_batched_tokens),
                data_parallel_size=int(getattr(self.metadata, "data_parallel_size", 1) or 1),
            )
        except Exception as exc:
            logger.debug("Window-aware runtime-cap estimation skipped: %s", exc, exc_info=True)
            return None
        self.metadata.window_aware_max_num_seqs = int(estimate.max_num_seqs)
        self.metadata.window_aware_pages_per_request = int(estimate.pages_per_request)
        self.metadata.window_aware_max_num_batched_tokens = int(max_num_batched_tokens)
        return estimate

    def _log_startup_summary(self) -> None:
        """Emit a consolidated multi-line INFO summary of model architecture, algorithms, and cache."""
        try:
            tc = self.model.config.get_text_config()
            model_type, attn_mech = getattr(tc, "model_type", "unknown"), getattr(tc, "attn_mechanism", "unknown")
            num_layers = getattr(tc, "num_cache_layers", None) or getattr(tc, "num_hidden_layers", 0)
            layer_types = getattr(tc, "effective_layer_types", None) or getattr(tc, "layer_types", None)
            try:
                cache_info = self.model.get_operations_cache_info()
            except Exception:
                cache_info = None

            rec_ops = (
                {layer.operation_name for layer in cache_info.layers if layer.is_recurrent_layer}
                if (cache_info is not None and cache_info.layers)
                else set()
            )
            cache_type = (
                cache_info.get_recommended_cache_type() if (cache_info is not None and cache_info.layers) else "paged"
            )

            if layer_types is not None:
                counts = Counter(layer_types)
                n_attn = sum(v for k, v in counts.items() if "full" in k or "sliding" in k)
                n_linear, n_parallel = (
                    sum(v for k, v in counts.items() if "linear" in k),
                    counts.get("parallel_hybrid", 0),
                )
                n_other = num_layers - n_attn - n_linear - n_parallel
                parts = [
                    desc
                    for count, desc in (
                        (n_parallel, f"{n_parallel} parallel attn+ssm"),
                        (n_linear, f"{n_linear} linear"),
                        (n_attn, f"{n_attn} full-attention"),
                        (n_other, f"{n_other} other"),
                    )
                    if count
                ]
                has_rec, has_attn = (n_linear > 0 or n_parallel > 0), (n_attn > 0 or n_parallel > 0)
                kind = (
                    "parallel_hybrid"
                    if (n_parallel and not n_attn and not n_linear)
                    else ("hybrid" if (has_rec and has_attn) else ("recurrent" if has_rec else None))
                )
                arch_desc = (
                    f"{kind} ({' + '.join(parts)} / {num_layers} layers)" if kind else f"attention ({num_layers} layers)"
                )
            else:
                arch_desc = f"attention ({num_layers} layers)" if num_layers > 0 else "unknown"

            algos = [f"attention={attn_mech}", *([f"linear={', '.join(sorted(rec_ops))}"] if rec_ops else [])]
            cache_parts = [f"type={cache_type}"]
            if hasattr(self.metadata, "num_pages") and hasattr(self.metadata, "page_size"):
                n_pages, p_size = int(self.metadata.num_pages), int(self.metadata.page_size)
                cache_parts += [
                    f"pages={n_pages:,} ({p_size} tok/page)",
                    f"sequence_capacity={int((n_pages * p_size) / 1000):,}K",
                ]
            if self.pipeline_plan.is_enabled:
                cache_parts += [
                    f"pp_stages={self.pipeline_plan.mpmd_dim}",
                    f"pp_cache_layers/stage={self.pipeline_plan.max_stage_cache_layers}",
                ]
            if (window_pages := int(getattr(self.metadata, "window_aware_pages_per_request", -1) or -1)) > 0:
                cache_parts.append(f"pages/request={window_pages}")
            if hasattr(self.metadata, "get_max_num_seqs"):
                try:
                    cache_parts.append(
                        f"max_len_concurrency={min(int(self.metadata.get_max_num_seqs()), int(self.max_num_reqs)):,} reqs"
                    )
                except Exception:
                    logger.debug("Could not compute runtime concurrency summary", exc_info=True)
            logger.info(
                f"Model : {model_type}\nArchitecture : {arch_desc}\n"
                f"Algorithms : {' | '.join(algos)}\nCache : {' | '.join(cache_parts)}"
            )
        except Exception as e:
            logger.debug(f"Could not generate startup summary: {e}")

    @property
    def mesh(self):
        """Return the active model's sharding mesh."""
        return self.model.mesh

    @property
    def _empty_sharding(self):
        """Return a fully replicated ``NamedSharding`` over ``self.mesh``."""
        return replicated_named_sharding(self.mesh)

    @staticmethod
    def _get_token_paddings(min_token_size: int, max_token_size: int, padding_gap: int) -> list[int]:
        """Delegate to :meth:`WindowPlanner.get_token_paddings`."""
        return WindowPlanner.get_token_paddings(min_token_size, max_token_size, padding_gap)

    def _init_seq_buckets(
        self,
        user_buckets: list[int] | None,
        max_num_seqs: int,
        min_input_pad: int,
    ) -> list[int]:
        """Delegate to :meth:`WindowPlanner.init_seq_buckets`."""
        return WindowPlanner.init_seq_buckets(user_buckets, max_num_seqs, min_input_pad)

    def _get_current_bucket(self, num_reqs: int) -> int:
        """Select the smallest active request bucket accommodating ``num_reqs``."""
        return self.window_planner.get_current_bucket(num_reqs, getattr(self, "active_num_seq_buckets", None))

    @staticmethod
    def _clamp_request_buckets_to_runtime_cap(buckets: list[int], runtime_cap: int) -> list[int]:
        """Delegate to :meth:`WindowPlanner.clamp_request_buckets_to_runtime_cap`."""
        return WindowPlanner.clamp_request_buckets_to_runtime_cap(buckets, runtime_cap)

    def _resolved_vocab_size(self) -> int:
        """Resolve the effective serving vocabulary width."""
        from .executors.model_executor import resolve_serving_vocab_size

        return resolve_serving_vocab_size(self.model)

    def _setup_variables(self) -> None:
        """Initialize sequence buffers, slot pool, and preallocated host/device scratch arrays."""
        self.num_reqs_max_model_len = min(self.metadata.get_max_num_seqs(), self.max_num_reqs)
        self.num_reqs_most_model_len = self.num_reqs_max_model_len
        self._allow_sparse_window_packing = (
            int(getattr(self.metadata, "data_parallel_size", 1) or 1) <= 1
            and not self.async_scheduling
            and not getattr(self, "_recurrent_rows_pinned_to_window", False)
        )
        self.active_num_seq_buckets = self._clamp_request_buckets_to_runtime_cap(
            self.max_num_seq_buckets, self.num_reqs_max_model_len
        )
        self.requests: dict[str, CachedRequestState] = {}
        logger.debug(f"Token padding sizes: {len(self.num_tokens_paddings)} levels, max={self.max_num_tokens}")
        logger.debug(
            "Active request buckets clamped to runtime cap: %s (configured=%s, runtime_cap=%s)",
            self.active_num_seq_buckets,
            self.max_num_seq_buckets,
            self.num_reqs_max_model_len,
        )
        logger.debug("Sparse zero-token row packing enabled: %s", self._allow_sparse_window_packing)

        num_cache_groups = max(1, len(self.kv_cache_groups))
        self.sequence_buffer = SequenceBuffer(
            max_num_reqs=self.max_num_reqs,
            max_model_len=self.max_model_len,
            max_num_batched_tokens=self.max_num_tokens,
            vocab_size=self._resolved_vocab_size(),
            page_sizes=[self.metadata.page_size] * num_cache_groups,
            sharding=self._empty_sharding,
        )
        self.executor_manager.sampler_runtime.request_seeds = self.sequence_buffer.generator_seeds
        self.slot_pool = RecurrentSlotPool(
            metadata=self.metadata,
            max_num_reqs=self.max_num_reqs,
            slot_indexed_state=bool(getattr(self, "_recurrent_slots_pooled", self._slot_indexed_state)),
            group_size=int(getattr(self, "recurrent_slot_group_size", 1)),
        )

        self.arange = jnp.arange(self.max_num_tokens, dtype=jnp.int32)
        self.arange_np = jnp.arange(self.max_num_reqs, dtype=jnp.int32)
        sharding = self._empty_sharding
        self.input_ids_buf = jnp.zeros((self.max_num_tokens,), dtype=jnp.int32, device=sharding)
        self.position_ids_buf = jnp.zeros((self.max_num_tokens,), dtype=jnp.int32, device=sharding)
        self.num_tokens_paddings_arr = jnp.array(self.num_tokens_paddings, dtype=jnp.int32, device=sharding)
        self.scheduled_full_buf = jnp.zeros((self.max_num_reqs,), dtype=jnp.int32, device=sharding)
        self.req_num_tokens_full_buf = jnp.zeros((self.max_num_reqs,), dtype=jnp.int32, device=sharding)
        self.active_mask_full_buf = jnp.zeros((self.max_num_reqs,), dtype=bool, device=sharding)

        (
            self._scheduled_full_cpu,
            self._req_num_tokens_cpu,
            self._window_row_indices_cpu,
            self._window_recurrent_slot_indices_cpu,
        ) = (np.zeros((self.max_num_reqs,), dtype=np.int32) for _ in range(4))
        self._active_mask_full_cpu = np.zeros((self.max_num_reqs,), dtype=bool)
        for win_attr, buf_attr, _default in _WINDOW_SAMPLING_SPECS:
            src = getattr(self.sequence_buffer, buf_attr)
            setattr(self, win_attr, np.full_like(src, 1.0 if buf_attr == "repetition_penalties" else 0))
        self._spec_recurrent_commit_cpu = np.zeros((2, self.max_num_reqs), dtype=np.int32)
        self._pending_spec_recurrent_commit_by_req: dict[str, int] = {}
        self.executor_manager.invalidate_sampler_penalty_state(
            self.sequence_buffer.token_ids, self.sequence_buffer.num_tokens
        )
        self.vlm.reset_cpu_buffers()
        self.state_sync = SequenceStateSync(
            sequence_buffer=self.sequence_buffer,
            requests=self.requests,
            slot_pool=self.slot_pool,
            metadata=self.metadata,
            executor_manager=self.executor_manager,
            max_model_len=self.max_model_len,
            spec_decode_recurrent_candidates=self.spec_decode_recurrent_candidates,
            spec_recurrent_commit_cpu=self._spec_recurrent_commit_cpu,
            pending_spec_recurrent_commit_by_req=self._pending_spec_recurrent_commit_by_req,
            defer_row_clears=self._plain_recurrent_row_sync_enabled(),
        )

    def _get_vlm_cpu_buffers(
        self,
        *,
        num_tokens_static: int,
        uses_mrope_model: bool,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None, list[np.ndarray] | None]:
        """Delegate to :meth:`VlmPrefillHelper.get_cpu_buffers`."""
        return self.vlm.get_cpu_buffers(num_tokens_static=num_tokens_static, uses_mrope_model=uses_mrope_model)

    def _get_window_state_views(
        self,
        *,
        start_index: int,
        row_count: int,
        page_table_cpu: np.ndarray,
        page_table_version: int | None,
        row_indices: np.ndarray | None = None,
    ) -> tuple[typing.Any, ...]:
        """Slice row-backed state for a window and populate fixed-size sampling scratch buffers."""
        row_count = max(0, int(row_count))
        start_index = max(0, int(start_index))
        packed_rows = row_indices is not None
        if packed_rows:
            sel: np.ndarray | slice = np.asarray(row_indices, dtype=np.int32)
            start_index = int(sel[0]) if sel.size else 0
        else:
            sel = slice(start_index, start_index + row_count)

        buf = self.sequence_buffer
        token_ids_window_cpu = buf.token_ids[sel]
        num_computed_tokens_window_cpu = buf.num_computed_tokens[sel]
        page_table_window_cpu = page_table_cpu[sel]

        sampling_views = []
        for win_attr, buf_attr, default in _WINDOW_SAMPLING_SPECS:
            arr = getattr(self, win_attr)
            arr.fill(default)
            if row_count > 0:
                arr[:row_count] = getattr(buf, buf_attr)[sel]
            sampling_views.append(arr)
        temp_win, top_p_win, top_k_win, min_p_win, freq_win, pres_win, rep_win = sampling_views

        if page_table_version is None or packed_rows:
            page_table_window_version = None
        elif start_index == 0:
            page_table_window_version = int(page_table_version)
        else:
            page_table_window_version = int(page_table_version) * (int(self.max_num_reqs) + 1) + start_index

        return (
            token_ids_window_cpu,
            num_computed_tokens_window_cpu,
            temp_win,
            top_p_win,
            top_k_win,
            min_p_win,
            page_table_window_cpu,
            freq_win,
            pres_win,
            rep_win,
            page_table_window_version,
        )

    def _collect_schedulable_window_rows(
        self,
        *,
        start_index: int,
        stop_index: int,
        scheduled_tokens_by_req: dict[str, int],
        allow_sparse_packing: bool,
    ) -> tuple[np.ndarray, list[str | None], list[int], int, bool]:
        """Delegate to :meth:`WindowPlanner.collect_schedulable_window_rows`."""
        return WindowPlanner.collect_schedulable_window_rows(
            req_ids=self.sequence_buffer.req_ids,
            start_index=start_index,
            stop_index=stop_index,
            scheduled_tokens_by_req=scheduled_tokens_by_req,
            allow_sparse_packing=allow_sparse_packing,
        )

    def _spec_k_values(self) -> list[int]:
        """Return sorted positive draft counts ``k`` reachable under static or dynamic scheduling."""
        k_values = {int(self.num_draft_tokens)}
        if self.draft_schedule is not None:
            k_values |= {int(k) for (_start, _end, k) in self.draft_schedule if int(k) > 0}
        return sorted(k_values)

    def _spec_hidden_geometry(self) -> tuple[int, int, jnp.dtype, jax.sharding.NamedSharding]:
        """Return ``(pool_size, hidden_size, hidden_dtype, replicated_sharding)`` for spec precompile."""
        n = max(1, int(self.max_num_reqs))
        ensure = getattr(self.drafter, "ensure_batch_size", None)
        if callable(ensure):
            ensure(n)
        hidden_size = int(self.model.config.get_text_config().hidden_size)
        hidden_dtype = getattr(self.model, "dtype", None) or jnp.float32
        return n, hidden_size, hidden_dtype, replicated_named_sharding(self.mesh)

    def _precompile_draft_schedule_variants(self) -> None:
        """Warm the batched drafter's per-``k`` compiles for every schedule ``k`` with all-idle calls."""
        if (
            self.drafter is None
            or int(self.num_draft_tokens) <= 0
            or not bool(getattr(self.drafter, "supports_batched_draft", False))
            or not callable(getattr(self.drafter, "draft_batched", None))
        ):
            return
        n, hidden_size, hidden_dtype, replicated = self._spec_hidden_geometry()
        for k in self._spec_k_values():
            try:
                z_i32 = lambda: np.zeros((n,), dtype=np.int32)  # noqa: E731
                self.drafter.draft_batched(
                    seed_tokens=z_i32(),
                    seed_hidden=jnp.zeros((n, 1, hidden_size), dtype=hidden_dtype, device=replicated),
                    seed_positions=z_i32(),
                    committed_lens=z_i32(),
                    collected_mask=np.zeros((n,), dtype=bool),
                    num_draft_tokens=int(k),
                )
                logger.debug(f"Batched drafter precompiled for k={k} (pool={n})")
            except Exception as e:
                logger.debug(f"Batched drafter precompile skip (k={k}): {e}")

    def _precompile_draft_in_verify_variants(self) -> None:
        """Warm the fused ``spec_step`` program for every ``(request_bucket, k)`` pair."""
        if self.drafter is None or int(self.num_draft_tokens) <= 0:
            return
        can_fused = getattr(self.spec, "can_draft_in_verify", None)
        if not callable(can_fused) or not can_fused():
            return
        n, hidden_size, hidden_dtype, replicated = self._spec_hidden_geometry()
        project_fn = self.spec.draft_in_verify_project_fn()
        for pnr in sorted({int(b) for b in self.active_num_seq_buckets}):
            for k in self._spec_k_values():
                try:
                    z1 = lambda: np.zeros((n,), dtype=np.int32)  # noqa: E731
                    z2 = lambda k_=k: np.zeros((n, int(k_)), dtype=np.int32)  # noqa: E731
                    self.drafter.spec_step(
                        gathered_hidden=jnp.zeros(
                            (int(pnr) * (int(k) + 1), hidden_size), dtype=hidden_dtype, device=replicated
                        ),
                        row_offsets=z1(),
                        draft_tokens=z2(),
                        draft_counts=z1(),
                        seed_pos_base=z1(),
                        committed_base=z1(),
                        fresh_mask=np.zeros((n,), dtype=bool),
                        collected_mask=np.zeros((n,), dtype=bool),
                        num_draft_tokens=int(k),
                        output_rows=np.full((n,), -1, dtype=np.int32),
                        input_ids=fixed_width_ids(self.input_ids_buf, int(self.max_num_tokens)),
                        draft_indices=z2(),
                        spec_delta=z1(),
                        project_fn=project_fn,
                    )
                    logger.debug(f"Draft-in-verify precompiled for (reqs={pnr}, k={k}, pool={n})")
                except Exception as e:
                    logger.debug(f"Draft-in-verify precompile skip (reqs={pnr}, k={k}): {e}")

    def _precompile_spec_row_gathers(self) -> None:
        """Warm ``take_hidden_rows``, ``pool_seed_hidden``, verify projections, token pads, and draft packers."""
        if (
            self.drafter is None
            or int(self.num_draft_tokens) <= 0
            or bool(getattr(self.drafter, "needs_main_hidden", False))
        ):
            return
        k_values = self._spec_k_values()
        full_max = int(getattr(self.executor_manager, "full_hidden_state_max_tokens", 0) or 0)
        request_buckets = sorted({int(b) for b in self.active_num_seq_buckets})
        verify_rows = sorted({b * (k + 1) for b in request_buckets for k in k_values})
        lengths = (
            {int(b) for b in self.num_tokens_paddings if int(b) <= full_max} | set(request_buckets) | set(verify_rows)
        )
        try:
            n, hidden_size, hidden_dtype, replicated = self._spec_hidden_geometry()
        except Exception as e:
            logger.debug(f"Speculative row-gather precompile skip: {e}")
            return
        for length in sorted(lengths):
            try:
                hidden = jnp.zeros((length, hidden_size), dtype=hidden_dtype, device=replicated)
                pool_seed_hidden(hidden, np.zeros((n,), dtype=np.int32), np.zeros((n,), dtype=bool))
                for rows in verify_rows:
                    take_hidden_rows(hidden, np.zeros((rows,), dtype=np.int32))
            except Exception as e:
                logger.debug(f"Speculative row-gather precompile skip (rows={length}): {e}")
        for rows in verify_rows:
            try:
                stripe = jnp.zeros((rows, hidden_size), dtype=hidden_dtype, device=replicated)
                jax.block_until_ready(jnp.argmax(self.executor_manager.project_hidden_rows(stripe), axis=-1))
            except Exception as e:
                logger.debug(f"Speculative verify-projection precompile skip (rows={rows}): {e}")
        for length in sorted({int(b) for b in self.num_tokens_paddings}):
            try:
                ids = jnp.zeros((length,), dtype=jnp.int32, device=self._empty_sharding)
                jax.block_until_ready(fixed_width_ids(ids, int(self.max_num_tokens)))
            except Exception as e:
                logger.debug(f"Token-id pad precompile skip (tokens={length}): {e}")
        for k in k_values:
            try:
                pack_pooled_drafts(
                    jnp.zeros((n,), dtype=jnp.int32),
                    jnp.zeros((n, int(k)), dtype=jnp.int32),
                    jnp.arange(n, dtype=jnp.int32),
                    num_rows=n,
                )
            except Exception as e:
                logger.debug(f"Pooled-draft output precompile skip (k={k}): {e}")

    def compile(self, *, max_num_batched_tokens: int | None = None) -> None:
        """Compile model, sampler, VLM vision, and speculative helper executables for active buckets."""
        logger.info("Starting eSurgeRunner compilation")
        num_tokens_paddings = list(self.num_tokens_paddings)
        if max_num_batched_tokens is not None:
            target = int(max_num_batched_tokens)
            if target <= 0:
                raise ValueError(f"max_num_batched_tokens must be positive, got {max_num_batched_tokens}")
            target *= max(1, int(getattr(self.metadata, "data_parallel_size", 1) or 1))
            cap = next((b for b in num_tokens_paddings if b >= target), num_tokens_paddings[-1])
            num_tokens_paddings = [b for b in num_tokens_paddings if b <= cap]

        logger.debug(
            f"Compiling for {len(num_tokens_paddings)} token padding sizes: {num_tokens_paddings[:5]}..."
            if len(num_tokens_paddings) > 5
            else f"Compiling for token padding sizes: {num_tokens_paddings}"
        )
        self.executor_manager.compile(
            num_tokens_paddings=num_tokens_paddings,
            num_reqs_max_model_len=self.num_reqs_max_model_len,
            max_pages_per_req=self.max_pages_per_req,
            max_num_reqs=self.max_num_reqs,
            metadata=self.metadata,
            num_reqs_paddings=self.active_num_seq_buckets,
            prune_infeasible_pairs=self._allow_sparse_window_packing,
        )
        self._precompile_vlm_vision_helpers(max_num_batched_tokens=num_tokens_paddings[-1])
        self._precompile_draft_schedule_variants()
        self._precompile_draft_in_verify_variants()
        self._precompile_spec_row_gathers()
        self._precompile_whole_block_drafter()
        self.step_time_table = self._measure_step_times(num_tokens_paddings)

    def _measure_step_times(self, num_tokens_paddings: list[int]) -> dict[int, float] | None:
        """Time each compiled token bucket (trimmed mean of 5 runs after 1 warm-up) in milliseconds."""
        if (self.drafter is None or int(self.num_draft_tokens) <= 0) and self.pipeline_plan.is_enabled:
            return None
        manager = self.executor_manager
        model_exec = getattr(manager, "_model_executor", None)
        if (
            self.pipeline_plan.is_enabled
            and model_exec is not None
            and getattr(model_exec, "pipeline_runtime", None) is None
            and not bool(getattr(model_exec, "supports_pipeline_model_step", False))
        ):
            return None
        req_buckets = sorted({int(b) for b in self.active_num_seq_buckets})
        if not req_buckets:
            return None
        table: dict[int, float] = {}
        saved = snapshot_recurrent_state(manager.kv_pages)
        failed = False
        has_compiled = getattr(model_exec, "has_compiled", None) if model_exec is not None else None
        try:
            spmd_bucket_map = getattr(manager, "_spmd_model_req_bucket_by_tokens", None)
            for num_tokens in sorted({int(t) for t in num_tokens_paddings}):
                feasible = [b for b in req_buckets if b <= num_tokens]
                if not feasible and self._allow_sparse_window_packing:
                    continue
                padded = max(feasible, default=req_buckets[0])
                if not self.pipeline_plan.is_enabled and spmd_bucket_map and int(num_tokens) in spmd_bucket_map:
                    padded = int(spmd_bucket_map[int(num_tokens)])
                if callable(has_compiled) and not has_compiled(num_tokens, padded):
                    continue
                runs: list[float] = []
                for _ in range(6):
                    inputs = manager.get_compile_configurations(
                        manager.kv_pages,
                        manager.rng_key,
                        num_tokens,
                        self.max_num_reqs,
                        padded,
                        self.metadata,
                        timing_mode=True,
                    )[3]
                    start = time.perf_counter()
                    jax.block_until_ready(manager.execute_model(num_tokens, padded, inputs, decode_only=False))
                    runs.append((time.perf_counter() - start) * 1e3)
                timed = sorted(runs[1:])[1:-1]
                table[num_tokens] = sum(timed) / len(timed)
        except Exception as exc:
            failed = True
            logger.warning(
                "Step-time table not measured (%s); prefill chunks are not bucket-aligned and speculative steps "
                "verify every draft.",
                exc,
            )
            return None
        finally:
            if failed:
                manager._reset_kv_pages_after_compile_warmup(force=True)
            else:
                manager.kv_pages = _restore_recurrent_state(manager.kv_pages, saved)
                manager._reset_kv_pages_after_compile_warmup()
        if not table:
            return None
        logger.info("Model-step time per token bucket (ms): %s", {t: round(ms, 3) for t, ms in table.items()})
        return table

    def _precompile_whole_block_drafter(self) -> None:
        """Warm a whole-block drafter's optional ``precompile`` hook."""
        if self.drafter is None or int(self.num_draft_tokens) <= 0:
            return
        precompile = getattr(self.drafter, "precompile", None)
        if not bool(getattr(self.drafter, "whole_block_draft", False)) or not callable(precompile):
            return
        try:
            precompile(
                max_num_reqs=max(1, int(self.max_num_reqs)),
                max_tokens=int(self.max_num_tokens),
                hidden_dtype=getattr(self.model, "dtype", None),
            )
            logger.debug("Whole-block drafter precompiled")
        except Exception as e:
            logger.debug(f"Whole-block drafter precompile skip: {e}")

    def update_model_weights(
        self,
        model: EasyDeLBaseModule | None = None,
        *,
        graphdef=None,
        graphstate=None,
        graphother=None,
        reset_state: bool = True,
    ) -> None:
        """Hot-swap the runner's model weights/graphs and optionally reset execution state."""
        if reset_state and self.requests:
            raise RuntimeError("Cannot update model weights while requests are active")

        if model is None:
            for name, val in (("graphdef", graphdef), ("graphstate", graphstate), ("graphother", graphother)):
                if val is None:
                    raise ValueError(f"{name} must not be None when model is None")
            model = spx.bind(graphdef, graphstate.overlay(graphother))
        elif graphdef is not None or graphstate is not None or graphother is not None:
            cur_gd, cur_gs, cur_go = model.split_module()
            model = spx.bind(
                graphdef if graphdef is not None else cur_gd,
                (graphstate if graphstate is not None else cur_gs).overlay(
                    graphother if graphother is not None else cur_go
                ),
            )

        orig_model = model
        model = model.esurge_compatible_model
        if model is not orig_model:
            graphdef, graphstate, graphother = model.split_module()
        else:
            graphdef = model.graphdef
        self.model = model
        self._side_input_provider = None
        vlm = getattr(self, "vlm", None)
        if vlm is not None:
            vlm.reset_vision_cache()
            if hasattr(vlm, "reset_vision_jits"):
                vlm.reset_vision_jits()

        self.executor_manager.update_graphs(
            model=model,
            graphdef=graphdef,
            graphstate=graphstate,
            graphother=graphother,
        )
        _reset_executor_recurrent_state(self.executor_manager)
        self._pre_async_results = None
        self._spec_carry = None
        self._spec_recorded_this_step = False
        if hasattr(self, "_pending_spec_recurrent_commit_by_req"):
            self._pending_spec_recurrent_commit_by_req.clear()
        spec = getattr(self, "spec", None)
        if spec is not None:
            update_target = getattr(spec, "update_target_model", None)
            if callable(update_target):
                update_target(model)

        if reset_state:
            if spec is not None:
                spec.on_reset()
            self._setup_variables()
        elif not self.requests and spec is not None:
            spec.on_reset()

    def release_model_state(self, *, clear_compiled_cache: bool = False) -> None:
        """Drop model/graph references to free HBM while keeping the runner reusable via ``update_model_weights``."""
        if self.requests:
            raise RuntimeError("Cannot release model state while requests are active")

        self.reset_state()
        spec = getattr(self, "spec", None)
        if spec is not None:
            release_target = getattr(spec, "release_target_model", None)
            if callable(release_target):
                release_target()

        self.executor_manager.release_model_state(clear_compiled_cache=clear_compiled_cache)
        vlm = getattr(self, "vlm", None)
        if vlm is not None:
            vlm.reset_vision_cache()
            vlm.reset_cpu_buffers()
            if hasattr(vlm, "reset_vision_jits"):
                vlm.reset_vision_jits()
        self.model = None
        self._side_input_provider = None
        for attr in ("_handoff_positions_cache", "_handoff_scalar_cache"):
            if hasattr(self, attr):
                getattr(self, attr).clear()

    def destroy_kv_cache(self) -> None:
        """Drop the executor-manager's KV-pages reference to free HBM."""
        logger.info("Destroying eSurgeRunner ragged KV cache pages")
        self._spec_carry = None
        self._spec_recorded_this_step = False
        destroy_fn = getattr(self.executor_manager, "destroy_kv_cache", None)
        if callable(destroy_fn):
            destroy_fn()
        else:
            self.executor_manager.kv_pages = None
            _reset_executor_recurrent_state(self.executor_manager)

    def initialize_kv_cache(self) -> None:
        """Idempotently allocate KV cache pages via the executor manager."""
        if self.executor_manager.kv_pages is not None:
            logger.debug("KV cache already initialized; skipping reallocation")
            return
        logger.info("Reinitializing eSurgeRunner ragged KV cache pages")
        text_config = self.model.config.get_text_config()
        kv_quant_cfg = text_config.kv_cache_quantization_config
        quantizer = self.model._quant_class(
            quantization_config=None if isinstance(kv_quant_cfg, TurboQuantConfig) else kv_quant_cfg
        )
        self.executor_manager.initialize_kv_cache(
            quantizer=quantizer,
            masking_details=getattr(text_config, "get_mask_details", lambda: None)(),
        )

    def _precompile_vlm_vision_helpers(self, *, max_num_batched_tokens: int | None) -> None:
        """Delegate to :meth:`VlmPrefillHelper.precompile_vision_helpers`."""
        self.vlm.precompile_vision_helpers(max_num_batched_tokens=max_num_batched_tokens)

    def set_side_input_tokenizer_state(self, state: typing.Any) -> None:
        """Set tokenizer-derived state for the model's side-input provider."""
        self._side_input_tokenizer_state = state
        self._side_input_provider = None

    def _get_side_input_provider(self) -> typing.Any:
        """Return (lazily creating) the served model's side-input provider."""
        if self._side_input_provider is None:
            self._side_input_provider = build_side_input_provider(self.model, self._side_input_tokenizer_state)
        return self._side_input_provider

    def _collect_and_pack_side_inputs(
        self,
        *,
        token_ids_cpu: np.ndarray,
        num_computed_tokens_cpu: np.ndarray,
        scheduled_full_cpu: typing.Sequence[int] | np.ndarray,
        window_row_indices_cpu: np.ndarray,
        num_tokens_static: int,
        req_ids_window: typing.Sequence[str | None] | None = None,
    ) -> dict[str, np.ndarray]:
        """Collect per-row :class:`SideInputWindow` descriptors and pack them in rank-major layout."""
        req_ids = self.sequence_buffer.req_ids
        windows: list[tuple[int, SideInputWindow]] = []
        limit = min(len(token_ids_cpu), len(scheduled_full_cpu))
        for pos in range(limit):
            n = int(scheduled_full_cpu[pos])
            if n <= 0:
                continue
            row = int(window_row_indices_cpu[pos])
            if req_ids_window is not None:
                rid = req_ids_window[pos]
                known = int(self.sequence_buffer.num_tokens_no_spec[row])
            else:
                rid = req_ids[row] if 0 <= row < len(req_ids) else None
                known = int(self.sequence_buffer.num_tokens_no_spec[row]) if 0 <= row < len(req_ids) else -1
            req_state = self.requests.get(rid) if rid is not None else None
            types = None if req_state is None else req_state.token_types
            start = int(num_computed_tokens_cpu[pos])
            windows.append((row, SideInputWindow(token_ids_cpu[pos], types, start, start + n, known)))
        return self._pack_side_input_windows(windows, num_tokens_static=int(num_tokens_static))

    def _build_model_side_inputs(
        self,
        *,
        req_ids_window: list[str | None],
        scheduled_list: list[int],
        window_row_indices: np.ndarray,
        num_tokens_static: int,
    ) -> dict[str, np.ndarray]:
        """Build per-token side inputs aligned with the flat token stream."""
        rows = np.asarray(window_row_indices, dtype=np.int32)
        return self._collect_and_pack_side_inputs(
            token_ids_cpu=self.sequence_buffer.token_ids[rows],
            num_computed_tokens_cpu=self.sequence_buffer.num_computed_tokens[rows],
            scheduled_full_cpu=scheduled_list,
            window_row_indices_cpu=rows,
            num_tokens_static=num_tokens_static,
            req_ids_window=req_ids_window,
        )

    def _pack_side_input_windows(
        self, windows: list[tuple[int, SideInputWindow]], *, num_tokens_static: int
    ) -> dict[str, np.ndarray]:
        """Pack side-input windows in the same rank-major layout as model token IDs."""
        provider = self._get_side_input_provider()
        if not self._uses_spmd_dp():
            return provider.build([window for _, window in windows], int(num_tokens_static))
        dp_size, rows_per_rank, tokens_per_rank = self._spmd_dp_rank_layout(
            num_tokens_static,
            error_msg="Rank-major side inputs require rows and token buckets divisible by DP size.",
        )
        rank_windows: list[list[SideInputWindow]] = [[] for _ in range(dp_size)]
        for row, window in windows:
            rank = int(row) // rows_per_rank
            if not 0 <= rank < dp_size:
                raise ValueError(f"Side-input row {row} is outside the rank-major request layout.")
            rank_windows[rank].append(window)
        payloads = []
        for rank, local_windows in enumerate(rank_windows):
            used = sum(int(w.end) - int(w.start) for w in local_windows)
            if used > tokens_per_rank:
                raise ValueError(f"DP rank {rank} side inputs exceed its token budget: {used} > {tokens_per_rank}.")
            payloads.append(provider.build(local_windows, tokens_per_rank))
        return {name: np.concatenate([p[name] for p in payloads], axis=0) for name in payloads[0]}

    def queue_speculative_recurrent_commit(self, req_id: str, prefix_len: int) -> None:
        """Queue a verified prefix length for the next model step's recurrent commit."""
        if int(prefix_len) <= 0:
            raise ValueError("A speculative recurrent commit requires a positive prefix length.")
        self._pending_spec_recurrent_commit_by_req[str(req_id)] = int(prefix_len)

    def record_speculative_execution_time(self, *, replay: float = 0.0, suffix: float = 0.0) -> None:
        """Accumulate strategy replay/suffix timing into this step's performance sample."""
        self._spec_replay_time_acc += float(replay)
        self._spec_suffix_time_acc += float(suffix)

    @property
    def scheduled_token_counts_cpu(self) -> np.ndarray:
        """Current window's host scheduled-token counts (borrowed, not copied)."""
        return self._scheduled_full_cpu

    @property
    def active_request_mask_cpu(self) -> np.ndarray:
        """Current window's host active-row mask (borrowed, not copied)."""
        return self._active_mask_full_cpu

    def side_inputs_for_execute(
        self,
        *,
        token_ids_cpu: np.ndarray,
        num_computed_tokens_cpu: np.ndarray,
        scheduled_full_cpu: np.ndarray,
        window_row_indices_cpu: np.ndarray,
        num_tokens_static: int,
    ) -> dict[str, np.ndarray] | None:
        """Build model side inputs aligned with an executor call, or ``None`` if unused."""
        if not model_has_side_inputs(self.model):
            return None
        return self._collect_and_pack_side_inputs(
            token_ids_cpu=token_ids_cpu,
            num_computed_tokens_cpu=num_computed_tokens_cpu,
            scheduled_full_cpu=scheduled_full_cpu,
            window_row_indices_cpu=window_row_indices_cpu,
            num_tokens_static=num_tokens_static,
        )

    def _precompute_vlm_prefill(self, req_state: CachedRequestState) -> None:
        """Delegate to :meth:`VlmPrefillHelper.precompute_prefill`."""
        self.vlm.precompute_prefill(req_state)

    def _phase_token_split(self, scheduler_output: SchedulerOutput) -> tuple[int, int]:
        """Return ``(prefill_tokens, decode_tokens)`` computed by this step."""
        prefill_total = decode_total = 0
        for rid, scheduled in scheduler_output.num_scheduled_tokens.items():
            req_state = self.requests.get(rid)
            if req_state is None:
                continue
            prefill, decode = split_phase_tokens(
                int(scheduled), int(req_state.num_computed_tokens), int(req_state.num_prompt_tokens)
            )
            prefill_total += prefill
            decode_total += decode
        return prefill_total, decode_total

    def _update_states(self, scheduler_output: SchedulerOutput) -> bool:
        """Delegate to :meth:`SequenceStateSync.update_states`."""
        return self.state_sync.update_states(scheduler_output)

    def _modify_prev_results(self, pre_results: AsyncPreResults | None = None) -> None:
        """Apply deferred sampled tokens from the previous async step to ``sequence_buffer``."""
        self.state_sync.modify_prev_results(self._pre_async_results if pre_results is None else pre_results)

    def _finalize_async_scheduler_runner_state(
        self,
        sampled_token_ids: list[list[int]],
        *,
        request_seq_lens: list[tuple[int, int, CachedRequestState, int]],
        expected_pre_results: AsyncPreResults | None = None,
    ) -> None:
        """Repair runner-side placeholders after async output drains and clear matching pending results."""
        SequenceStateSync.finalize_async_runner_state(
            sampled_token_ids,
            request_seq_lens=request_seq_lens,
            sequence_buffer=self.sequence_buffer,
            requests=self.requests,
            max_model_len=self.max_model_len,
        )
        if expected_pre_results is None or self._pre_async_results is expected_pre_results:
            self._pre_async_results = None

    def _model_uses_vlm_inputs(self) -> bool:
        """Return whether the loaded model has multimodal prefill side inputs."""
        cfg = getattr(self.model, "config", None)
        return getattr(self.model, "_task_type", None) == "image-text-to-text" or (
            cfg is not None
            and (getattr(cfg, "image_token_id", None) is not None or getattr(cfg, "video_token_id", None) is not None)
            and callable(getattr(self.model, "get_image_features", None))
        )

    def _has_default_sampling_penalties(self) -> bool:
        """Return whether all rows carry neutral frequency, presence, and repetition penalties."""
        buf = self.sequence_buffer
        return (
            not bool(np.any(buf.frequency_penalties != 0.0))
            and not bool(np.any(buf.presence_penalties != 0.0))
            and not bool(np.any(buf.repetition_penalties != 1.0))
        )

    def _step_requires_sync_vlm_or_side_inputs(self, scheduler_output: SchedulerOutput) -> bool:
        """Return whether this step has active vision/mRoPE or host-token side inputs forbidding async overlap."""
        side_specs = model_side_input_specs(self.model)
        if any(name != TOKEN_TYPES for name in side_specs):
            return True
        uses_vlm = self._model_uses_vlm_inputs()
        if not uses_vlm and TOKEN_TYPES not in side_specs:
            return False
        if uses_vlm and model_uses_mrope(self.model):
            return True
        new_attrs = ("pixel_values", "pixel_values_videos", "prompt_token_types")
        if any(
            any(getattr(r, a, None) is not None for a in new_attrs) or bool(getattr(r, "mm_features", None))
            for r in (scheduler_output.scheduled_new_reqs or ())
        ):
            return True
        req_attrs = ("prefill_inputs_embeds", "prefill_position_ids", "prefill_rope_deltas", "prompt_token_types")
        requests_map = getattr(self, "requests", None) or {}
        return any(
            (rs := requests_map.get(rid)) is not None
            and (getattr(rs, "has_vision", False) or any(getattr(rs, a, None) is not None for a in req_attrs))
            for rid in (scheduler_output.num_scheduled_tokens or ())
        )

    def can_dispatch_next_before_async_drain(self, scheduler_output: SchedulerOutput) -> bool:
        """Return whether the next async decode step may launch before draining the prior step."""
        if not self.async_scheduling or not scheduler_output.async_scheduling:
            return False
        if int(scheduler_output.total_num_scheduled_tokens or 0) <= 0:
            return False
        if self.drafter is not None:
            return self._can_defer_spec_step(scheduler_output)
        if bool(getattr(scheduler_output, "pending_structured_output_tokens", False)):
            return False
        if eSurgeRunner._step_requires_sync_vlm_or_side_inputs(self, scheduler_output):
            return False
        return self._has_default_sampling_penalties()

    def _can_defer_spec_step(self, scheduler_output: SchedulerOutput) -> bool:
        """Return whether a speculative step may dispatch before the previous step drains."""
        if not bool(getattr(scheduler_output, "async_safe", False)) or not callable(
            getattr(self.drafter, "spec_step", None)
        ):
            return False
        spec = getattr(self, "spec", None)
        if spec is not None:
            can_div = getattr(spec, "can_draft_in_verify", None)
            if (
                (callable(can_div) and not can_div())
                or bool(getattr(self, "spec_decode_recurrent_replay", False))
                or int(getattr(spec, "reject_backoff_steps", 0) or 0) > 0
                or int(getattr(self, "spec_decode_debug_max_traces", 0) or 0) > 0
                or flags.get_bool(flags.EASYDEL_DISABLE_BATCHED_EMIT)
            ):
                return False
        if getattr(self, "_has_recurrent_layers", False) and getattr(self, "recurrent_slot_contract", None) != "verify":
            return False
        k = int(self.num_draft_tokens)
        drafts = scheduler_output.scheduled_spec_decode_tokens or {}
        requests_map = getattr(self, "requests", None)
        for rid, n in scheduler_output.num_scheduled_tokens.items():
            row_drafts = drafts.get(rid, ())
            if int(n) != 1 + len(row_drafts) or len(row_drafts) not in (0, k):
                return False
            if row_drafts and spec is not None and requests_map is not None and rid in requests_map:
                req_state = requests_map.get(rid)
                can_batch = getattr(spec, "can_batch_draft", None)
                uses_pen = getattr(spec, "uses_history_penalties", None)
                if (callable(can_batch) and not can_batch(req_state)) or (callable(uses_pen) and uses_pen(req_state)):
                    return False
        if (
            bool(getattr(scheduler_output, "pending_structured_output_tokens", False))
            or self._uses_spmd_dp()
            or self._model_uses_vlm_inputs()
            or model_has_side_inputs(self.model)
        ):
            return False
        configs = (self.metadata, *tuple(getattr(self.executor_manager, "cache_group_configs", ()) or ()))
        if any(getattr(config, "version", None) == "v2" for config in configs):
            return False
        return self._has_default_sampling_penalties()

    def record_spec_out(self, spec_out: jax.Array, *, replace: bool = False) -> None:
        """Keep a dispatched step's packed speculative output, merging later pooled results by row."""
        k_max = int(self.num_draft_tokens)
        spec_out = widen_spec_out(spec_out, num_draft_tokens=k_max)
        if replace or not self._spec_recorded_this_step or self._spec_carry is None:
            merged = spec_out
        else:
            current = widen_spec_out(self._spec_carry.spec_out, num_draft_tokens=k_max)
            keep = jnp.any(current >= 0, axis=1)
            merged = jnp.where(keep[:, None], current, spec_out)
        self._spec_recorded_this_step = True
        self._spec_carry = SpecWindowCarry(
            spec_out=merged,
            num_draft_tokens=k_max,
            rows=dict(self.sequence_buffer.req_id_to_index),
        )

    def _record_plain_spec_out(self, windows: list[AsyncWindowResult]) -> None:
        """Pack ordinary sampler outputs when a step has no drafter output (notably prefill)."""
        if self.drafter is None or not self.async_scheduling:
            return
        merged = None
        k = int(self.num_draft_tokens)
        req_id_to_index = self.sequence_buffer.req_id_to_index
        for window in windows:
            if not window.row_positions:
                continue
            global_rows = np.asarray(
                [
                    int(req_id_to_index[rid]) if is_valid and rid in req_id_to_index else -1
                    for rid, is_valid in zip(window.req_ids, window.valid_mask, strict=False)
                ],
                dtype=np.int32,
            )
            if not bool((global_rows >= 0).any()):
                continue
            seed_tokens = window.sampled_token_ids[jnp.asarray(window.row_positions, dtype=jnp.int32)]
            part = pack_pooled_drafts(
                seed_tokens,
                jnp.full((len(global_rows), k), -1, dtype=jnp.int32),
                jnp.asarray(global_rows, dtype=jnp.int32),
                num_rows=int(self.max_num_reqs),
                num_draft_tokens=k,
            )
            merged = part if merged is None else jnp.where(jnp.any(part >= 0, axis=1)[:, None], part, merged)
        if merged is not None:
            self.record_spec_out(merged)

    def _spec_output_views(self) -> tuple[typing.Any, typing.Any]:
        """Return the current step's packed ``(emitted, next_drafts)`` views."""
        carry = getattr(self, "_spec_carry", None)
        if carry is not None and getattr(self, "_spec_recorded_this_step", False):
            k = int(self.num_draft_tokens)
            return carry.spec_out[:, : k + 1], carry.spec_out[:, k + 2 :]
        return getattr(self.spec, "last_spec_emitted", None), getattr(self.spec, "last_spec_drafts", None)

    def _spec_window_handoff_for(
        self, scheduler_output: SchedulerOutput, req_ids_window: list[str | None]
    ) -> DeviceSpecWindowHandoff | None:
        """Build the device rewrite of one window's optimistic verify inputs, or ``None`` when exact."""
        inflight = dict(getattr(scheduler_output, "inflight_drafts", None) or {})
        if not inflight:
            return None
        carry = getattr(self, "_spec_carry", None)
        if carry is None:
            if any(int(d) != 0 for d in inflight.values()):
                raise RuntimeError(
                    "A plan runs ahead of an uncommitted speculative step, but no step output was carried."
                )
            return None
        window = {rid for rid in req_ids_window if rid is not None}
        return carry.handoff_for(
            req_ids_window,
            {rid: d for rid, d in inflight.items() if rid in window},
            int(self.max_num_reqs),
            rewrite_recurrent_base=int(getattr(self, "recurrent_slot_group_size", 1) or 1) > 1,
        )

    def _can_delay_async_result_repair(
        self,
        *,
        scheduler_output: SchedulerOutput,
        return_async_output: bool,
        is_vlm_model: bool,
        frequency_penalties_cpu: np.ndarray,
        presence_penalties_cpu: np.ndarray,
        repetition_penalties_cpu: np.ndarray,
    ) -> bool:
        """Return whether previous async tokens may be patched on-device instead of repaired on host first."""
        if (
            not return_async_output
            or not scheduler_output.async_scheduling
            or int(scheduler_output.total_num_scheduled_tokens or 0) <= 0
            or (self.drafter is not None and any(int(n) != 1 for n in scheduler_output.num_scheduled_tokens.values()))
            or bool(getattr(scheduler_output, "pending_structured_output_tokens", False))
            or (
                (is_vlm_model or model_has_side_inputs(self.model))
                and eSurgeRunner._step_requires_sync_vlm_or_side_inputs(self, scheduler_output)
            )
            or bool(getattr(self.sequence_buffer, "bad_words_token_ids", None))
        ):
            return False
        return (
            not bool(np.any(frequency_penalties_cpu != 0.0))
            and not bool(np.any(presence_penalties_cpu != 0.0))
            and not bool(np.any(repetition_penalties_cpu != 1.0))
        )

    def _build_device_token_handoff(
        self,
        *,
        pre_results: AsyncPreResults,
        req_ids_window: list[str | None],
        scheduled_list: list[int],
        window_row_indices: np.ndarray,
        num_tokens_static: int,
    ) -> DeviceInputTokenHandoff | None:
        """Build a device-side patch for decode placeholders in one window, or ``None`` to fall back to CPU repair."""
        sampled_by_req: dict[str, tuple[int, jax.Array, int]] = {}
        for window_idx, window in enumerate(pre_results.windows):
            for row_pos, req_id, is_valid in zip(window.row_positions, window.req_ids, window.valid_mask, strict=False):
                if is_valid:
                    sampled_by_req[str(req_id)] = (window_idx, window.sampled_token_ids, int(row_pos))

        use_spmd_dp = self._uses_spmd_dp()
        layout = (
            self._spmd_dp_rank_layout(num_tokens_static)
            if use_spmd_dp
            else (1, int(self.num_reqs_max_model_len), int(num_tokens_static))
        )
        if layout is None:
            return None
        dp_size, rows_per_rank, tokens_per_rank = layout
        rank_used_tokens = [0] * dp_size

        patch_positions: list[int] = []
        patch_sources: list[tuple[int, int]] = []
        flat_offset = 0
        for local_row, rid in enumerate(req_ids_window):
            scheduled = int(scheduled_list[local_row])
            if scheduled <= 0:
                continue
            global_row = int(window_row_indices[local_row])
            if use_spmd_dp:
                rank = min(max(global_row, 0) // rows_per_rank, dp_size - 1)
                packed_offset = rank * tokens_per_rank + int(rank_used_tokens[rank])
                if packed_offset + scheduled > (rank + 1) * tokens_per_rank:
                    return None
                rank_used_tokens[rank] += scheduled
            else:
                packed_offset = flat_offset
            flat_offset += scheduled

            if rid is not None and (sampled := sampled_by_req.get(str(rid))) is not None:
                start_tok = int(self.sequence_buffer.num_computed_tokens[global_row])
                placeholder_pos = int(self.sequence_buffer.num_tokens_no_spec[global_row]) - 1
                if start_tok <= placeholder_pos < start_tok + scheduled:
                    if scheduled != 1 or start_tok != placeholder_pos:
                        return None
                    patch_positions.append(packed_offset)
                    patch_sources.append((sampled[0], sampled[2]))

        if not patch_sources:
            return None
        max_handoff = int(getattr(self.executor_manager, "max_num_reqs", len(patch_positions)) or len(patch_positions))
        if len(patch_positions) > max_handoff:
            return None

        count = self._get_handoff_scalar(len(patch_positions))
        offset = self._get_handoff_scalar(0)
        first_win = pre_results.windows[patch_sources[0][0]]
        first_handoff_src = (
            first_win.device_handoff_token_ids
            if first_win.device_handoff_token_ids is not None
            else first_win.sampled_token_ids
        )
        fast_dense_handoff = (
            patch_positions == list(range(len(patch_positions)))
            and patch_sources == [(patch_sources[0][0], idx) for idx in range(len(patch_sources))]
            and int(first_handoff_src.shape[0]) >= max_handoff
        )
        if fast_dense_handoff:
            input_positions = self._get_handoff_positions(max_handoff)
            token_ids = (
                first_handoff_src[:max_handoff] if int(first_handoff_src.shape[0]) > max_handoff else first_handoff_src
            )
        else:
            window_ids = sorted({window_idx for window_idx, _ in patch_sources})
            parts = [pre_results.windows[window_idx].sampled_token_ids for window_idx in window_ids]
            rows_by_window = []
            for window_idx, part in zip(window_ids, parts, strict=True):
                rows_np = np.full((max_handoff,), int(part.shape[0]), dtype=np.int32)
                for i, (source_window, row_pos) in enumerate(patch_sources):
                    if source_window == window_idx:
                        rows_np[i] = row_pos
                rows_by_window.append(rows_np)
            input_positions_np = np.zeros((max_handoff,), dtype=np.int32)
            input_positions_np[: len(patch_positions)] = patch_positions
            sharding = self.executor_manager._empty_sharding
            input_positions, *rows = put_host_payload(
                (input_positions_np, *rows_by_window),
                sharding,
                host_payloads_replicated=getattr(self, "host_payloads_replicated", None),
            )
            token_ids = gather_handoff_tokens(parts, rows, sharding)
        return DeviceInputTokenHandoff(input_positions=input_positions, token_ids=token_ids, count=count, offset=offset)

    def _cached_handoff_put(
        self, cache: dict[int, jax.Array], key: int, factory: typing.Callable[[], np.ndarray]
    ) -> jax.Array:
        """Return a cached int32 device array placed on ``executor_manager._empty_sharding``."""
        cached = cache.get(key)
        if cached is None:
            cached = put_host_payload(
                factory(),
                self.executor_manager._empty_sharding,
                host_payloads_replicated=getattr(self, "host_payloads_replicated", None),
            )
            cache[key] = cached
        return cached

    def _get_handoff_positions(self, size: int) -> jax.Array:
        """Return cached ``[0, size)`` device positions for dense token handoff."""
        return self._cached_handoff_put(self._handoff_positions_cache, size, lambda: np.arange(size, dtype=np.int32))

    def _get_handoff_scalar(self, value: int) -> jax.Array:
        """Return a cached int32 device scalar used by token handoff metadata."""
        return self._cached_handoff_put(self._handoff_scalar_cache, value, lambda: np.asarray(value, dtype=np.int32))

    def _update_placeholder(
        self,
        discard_sampled_tokens_req_indices: list[int],
        request_seq_lens: list[tuple[int, int, CachedRequestState, int]],
    ) -> dict[str, int]:
        """Record async placeholder tokens (``0``) for requests generating tokens on this step."""
        placeholder_req_id_to_index: dict[str, int] = {}
        discard_set = set(discard_sampled_tokens_req_indices)
        for out_idx, seq_row_idx, req_state, placeholder_idx in request_seq_lens:
            if out_idx in discard_set:
                continue
            end_idx = int(placeholder_idx) + 1
            if end_idx > self.max_model_len:
                raise ValueError(
                    f"Sampled token IDs exceed the max model length. "
                    f"Total number of tokens: {end_idx} > max_model_len: {self.max_model_len}"
                )
            self.sequence_buffer.num_tokens_no_spec[seq_row_idx] = end_idx
            self.sequence_buffer.num_tokens[seq_row_idx] = end_idx
            req_state.output_token_ids.extend([0])
            placeholder_req_id_to_index[req_state.req_id] = seq_row_idx
        return placeholder_req_id_to_index

    def _reorder_decode_first(self, scheduler_output: SchedulerOutput) -> None:
        """Delegate to :meth:`SequenceStateSync.reorder_decode_first`."""
        self.state_sync.reorder_decode_first(scheduler_output)

    def _reorder_decode_first_per_shard(self, scheduler_output: SchedulerOutput, dp_size: int) -> None:
        """Delegate to :meth:`SequenceStateSync.reorder_decode_first_per_shard`."""
        self.state_sync.reorder_decode_first_per_shard(scheduler_output, dp_size)

    def token_offsets_for_window(
        self, *, scheduled_list, window_row_indices, num_tokens_static: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return request token offsets and rank bases in the model's flat rank-major layout."""
        dp_size, rows_per_rank, tokens_per_rank = self._spmd_dp_rank_layout(
            num_tokens_static,
            error_msg="Rank-major token offsets require divisible row and token buckets.",
        )
        cursors = [rank * tokens_per_rank for rank in range(dp_size)]
        offsets = np.zeros((len(scheduled_list),), dtype=np.int32)
        rank_bases = np.zeros_like(offsets)
        for index, (row, count) in enumerate(zip(window_row_indices, scheduled_list, strict=True)):
            rank = int(row) // rows_per_rank if dp_size > 1 else 0
            if not 0 <= rank < dp_size or int(count) < 0 or int(row) < 0:
                raise ValueError("Invalid request row or scheduled count in token window.")
            offsets[index] = cursors[rank]
            rank_bases[index] = rank * tokens_per_rank
            cursors[rank] += int(count)
            if cursors[rank] > (rank + 1) * tokens_per_rank:
                raise ValueError("Scheduled tokens exceed their rank-local token bucket.")
        return offsets, rank_bases

    def _score_output_row(
        self,
        *,
        logits,
        sampled_tokens,
        history,
        seq_len: int,
        sampling_params,
        sampling_constraints: SamplingConstraints | None = None,
        row_pos: int = 0,
    ) -> tuple[typing.Any, typing.Any, typing.Any]:
        """Enqueue compact behavior-policy scores for a single row without host token readback."""
        p = sampling_params
        sampled_tokens, _, logits_replicated = _align_logits_and_tokens_sharding(logits, sampled_tokens)

        def _place(arr):
            return (
                arr
                if logits_replicated is None
                else put_host_payload(
                    arr, logits_replicated, host_payloads_replicated=getattr(self, "host_payloads_replicated", None)
                )
            )

        sparse_constraints = None
        if sampling_constraints is not None:
            compacted = compact_sampling_constraints(np.asarray([int(row_pos)], dtype=np.int64), sampling_constraints)
            if compacted is not None:
                sparse_constraints = tuple(_place(c) for c in compacted)

        host_args = (
            np.asarray(history, dtype=np.int32)[None, :],
            np.asarray([seq_len], dtype=np.int32),
            *(
                np.asarray([getattr(p, attr)], dtype=dtype)
                for attr, dtype in (
                    ("temperature", np.float32),
                    ("top_p", np.float32),
                    ("top_k", np.int32),
                    ("min_p", np.float32),
                    ("frequency_penalty", np.float32),
                    ("presence_penalty", np.float32),
                    ("repetition_penalty", np.float32),
                )
            ),
        )
        arrays = score_sampled_tokens(
            logits,
            sampled_tokens,
            *(_place(a) for a in host_args),
            num_logprobs=max(0, int(p.logprobs or 0)),
            apply_penalties=bool(p.frequency_penalty != 0.0 or p.presence_penalty != 0.0 or p.repetition_penalty != 1.0),
            apply_topk=bool(p.top_k > 0),
            apply_topp=bool(p.top_p < 1.0),
            apply_minp=bool(p.min_p > 0.0),
            sparse_constraints=sparse_constraints,
        )
        return tuple(jax.copy_to_host_async(array) for array in arrays)

    def _score_output_window(
        self,
        *,
        logits,
        sampled_tokens,
        token_ids_window_cpu: np.ndarray,
        window_entries: list[tuple[int, str, CachedRequestState | None, int | None, int | None, bool]],
        requested_logprobs: set[str],
        sampling_constraints: SamplingConstraints | None,
        padded_num_reqs: int,
    ) -> tuple[dict[str, _BatchedLogprobRow], typing.Any]:
        """Vectorized behavior-policy scoring across an entire window in one XLA launch."""
        scored_rows = [
            (int(row_pos), rid, req_state, int(seq_len), max(0, int(req_state.sampling_params.logprobs or 0)))
            for row_pos, rid, req_state, _req_idx, seq_len, is_valid in window_entries
            if is_valid
            and req_state is not None
            and seq_len is not None
            and (rid in requested_logprobs or self.enable_sampler_metrics)
        ]
        if not scored_rows:
            return {}, None

        n_rows = int(padded_num_reqs)
        logits_win = logits if int(logits.shape[0]) == n_rows else logits[:n_rows]
        tokens_win = sampled_tokens if int(sampled_tokens.shape[0]) == n_rows else sampled_tokens[:n_rows]
        tokens_win, logits_sharding, logits_replicated = _align_logits_and_tokens_sharding(logits_win, tokens_win)

        seq_lens_np, top_k_np = np.zeros((n_rows,), dtype=np.int32), np.zeros((n_rows,), dtype=np.int32)
        temp_np, top_p_np, rep_np = (np.ones((n_rows,), dtype=np.float32) for _ in range(3))
        min_p_np, freq_np, pres_np = (np.zeros((n_rows,), dtype=np.float32) for _ in range(3))
        scored_mask_np = np.zeros((n_rows,), dtype=np.bool_)

        max_k = 0
        has_penalties = has_topk = has_topp = has_minp = False
        for row_pos, _rid, req_state, seq_len, row_k in scored_rows:
            p = req_state.sampling_params
            seq_lens_np[row_pos], top_k_np[row_pos] = seq_len, int(p.top_k)
            temp_np[row_pos], top_p_np[row_pos], min_p_np[row_pos] = float(p.temperature), float(p.top_p), float(p.min_p)
            freq_np[row_pos], pres_np[row_pos], rep_np[row_pos] = (
                float(p.frequency_penalty),
                float(p.presence_penalty),
                float(p.repetition_penalty),
            )
            scored_mask_np[row_pos] = True
            max_k = max(max_k, row_k)
            has_penalties = (
                has_penalties or p.frequency_penalty != 0.0 or p.presence_penalty != 0.0 or p.repetition_penalty != 1.0
            )
            has_topk, has_topp, has_minp = has_topk or p.top_k > 0, has_topp or p.top_p < 1.0, has_minp or p.min_p > 0.0

        replicated = getattr(getattr(self, "executor_manager", None), "host_payloads_replicated", None)

        def _place_host_tuple(host_values: tuple[np.ndarray, ...]) -> tuple[typing.Any, ...]:
            if logits_replicated is None:
                return host_values
            placed_replicated = replicated
            if host_payload_broadcast_needed(placed_replicated):
                host_values = multihost_utils.broadcast_one_to_all(host_values)
                placed_replicated = True
            return put_host_payload(host_values, logits_replicated, host_payloads_replicated=placed_replicated)

        if not has_penalties:
            seq_lens_np.fill(0)
            hist_src = np.zeros((n_rows, 1), dtype=np.int32)
        else:
            hist_src = np.asarray(token_ids_window_cpu[:n_rows], dtype=np.int32)
            if hist_src.shape[0] < n_rows:
                pad_rows = np.zeros((n_rows - hist_src.shape[0], hist_src.shape[1]), dtype=np.int32)
                hist_src = np.concatenate([hist_src, pad_rows], axis=0)

        host_params = (hist_src, seq_lens_np, temp_np, top_p_np, top_k_np, min_p_np, freq_np, pres_np, rep_np)
        cache_key = (
            (
                n_rows,
                id(logits_sharding.mesh),
                temp_np.tobytes(),
                top_p_np.tobytes(),
                top_k_np.tobytes(),
                min_p_np.tobytes(),
            )
            if (not has_penalties and logits_replicated is not None)
            else None
        )
        placed_params = _lru_cache_get_or_put(
            self, "_score_window_param_cache", cache_key, lambda: _place_host_tuple(host_params)
        )

        sparse_constraints = None
        if sampling_constraints is not None:
            compacted = compact_sampling_constraints(np.arange(n_rows, dtype=np.int64), sampling_constraints)
            if compacted is not None:
                sparse_constraints = _place_host_tuple(tuple(compacted))

        row_sharding = getattr(
            getattr(getattr(self, "executor_manager", None), "_sampler_executor", None), "_row_sharding", None
        )
        use_sharded_scorer = (
            score_sampled_tokens is _DEFAULT_SCORE_SAMPLED_TOKENS
            and sparse_constraints is None
            and isinstance(row_sharding, jax.sharding.NamedSharding)
            and isinstance(logits_sharding, jax.sharding.NamedSharding)
            and logits_sharding.mesh == row_sharding.mesh
            and all(axis is None for axis in logits_sharding.spec)
            and int(row_sharding.mesh.size) > 1
            and n_rows % int(row_sharding.mesh.size) == 0
        )
        score_flags = dict(
            num_logprobs=max_k,
            apply_penalties=has_penalties,
            apply_topk=has_topk,
            apply_topp=has_topp,
            apply_minp=has_minp,
        )
        if use_sharded_scorer:
            arrays = build_sharded_score_sampled_tokens(row_sharding, **score_flags)(
                logits_win, tokens_win, *placed_params
            )
        else:
            arrays = score_sampled_tokens(
                logits_win, tokens_win, *placed_params, **score_flags, sparse_constraints=sparse_constraints
            )
        host_arrays = tuple(jax.copy_to_host_async(array) for array in arrays)
        window_payloads = {
            rid: _BatchedLogprobRow(batch_arrays=host_arrays, row_pos=row_pos, num_logprobs=row_k)
            for row_pos, rid, _req_state, _seq_len, row_k in scored_rows
        }
        window_metric_scores = None
        if self.enable_sampler_metrics:
            mkey = (
                (n_rows, id(logits_sharding.mesh), scored_mask_np.tobytes()) if logits_replicated is not None else None
            )
            metric_mask = _lru_cache_get_or_put(
                self, "_score_window_metric_mask_cache", mkey, lambda: _place_host_tuple((scored_mask_np,))[0]
            )
            scores_col = arrays[1][:, 0].astype(jnp.float32)
            if logits_replicated is not None and getattr(scores_col, "sharding", None) != logits_replicated:
                scores_col = jax.device_put(scores_col, logits_replicated)
            window_metric_scores = jnp.where(metric_mask, scores_col, jnp.float32(0.0))
        return window_payloads, window_metric_scores

    def _sampling_processors_for_window(
        self,
        req_ids_window: list[str | None],
        token_ids_window_cpu: np.ndarray,
        num_computed_tokens_window_cpu: np.ndarray,
        scheduled_full_cpu: np.ndarray,
    ):
        """Collect per-request logit bias, allow-lists, and active bad-word bans as sparse constraints."""
        vocab: int | None = None
        bias: list[tuple[int, int, float]] = []
        restricted: list[int] = []
        allowed: list[tuple[int, int]] = []
        banned: list[tuple[int, int]] = []
        for i, rid in enumerate(req_ids_window):
            state = self.requests.get(rid) if rid is not None else None
            if state is None:
                continue
            params = state.sampling_params
            if not (params.logit_bias or params.allowed_token_ids is not None or params.bad_words_token_ids):
                continue
            if vocab is None:
                vocab = self._resolved_vocab_size()
            if params.logit_bias:
                bias.extend(
                    (i, int(token), float(value))
                    for token, value in params.logit_bias.items()
                    if 0 <= int(token) < vocab
                )
            if params.allowed_token_ids is not None:
                restricted.append(i)
                allowed.extend((i, int(token)) for token in params.allowed_token_ids if 0 <= int(token) < vocab)
            if params.bad_words_token_ids:
                seq_len = int(num_computed_tokens_window_cpu[i]) + int(scheduled_full_cpu[i])
                history = token_ids_window_cpu[i, : max(0, seq_len)]
                for sequence in params.bad_words_token_ids:
                    if not sequence or not 0 <= int(sequence[-1]) < vocab:
                        continue
                    prefix = sequence[:-1]
                    if not prefix or (
                        len(prefix) <= len(history) and np.array_equal(history[-len(prefix) :], np.asarray(prefix))
                    ):
                        banned.append((i, int(sequence[-1])))
        return SamplingConstraints.from_entries(bias, restricted, allowed, banned)

    def _check_dp_page_table_preflight(
        self,
        *,
        dp_size: int,
        page_table_cpu: np.ndarray,
        page_table_version: int | None,
        num_reqs: int,
        req_ids_window: list[str | None],
        model_scheduled_list: list[int],
        window_row_indices: np.ndarray,
    ) -> None:
        """Log an error on the first DP-local page-table shard mismatch whenever the page table changes."""
        if dp_size <= 1 or (
            page_table_version is not None
            and page_table_version == getattr(self, "_last_checked_dp_page_table_version", None)
        ):
            return
        self._last_checked_dp_page_table_version = page_table_version
        total_pages = int(getattr(self.metadata, "num_pages", 0) or 0)
        page_size = max(1, int(getattr(self.metadata, "page_size", 1)))
        pages_per_shard_opt = pages_per_dp_shard(total_pages, dp_size)
        if pages_per_shard_opt is None or self.num_reqs_max_model_len % dp_size != 0:
            return
        rows_per_shard = self.num_reqs_max_model_len // dp_size
        pages_per_shard = int(pages_per_shard_opt)
        for local_req_idx in range(num_reqs):
            req_id_dbg = req_ids_window[local_req_idx]
            if req_id_dbg is None or int(model_scheduled_list[local_req_idx]) <= 0:
                continue
            global_row_index = int(window_row_indices[local_req_idx])
            seq_len = int(self.sequence_buffer.num_computed_tokens[global_row_index]) + int(
                model_scheduled_list[local_req_idx]
            )
            if seq_len <= 0:
                continue
            page_cnt = min((seq_len + page_size - 1) // page_size, int(page_table_cpu.shape[1]))
            row = np.asarray(page_table_cpu[global_row_index, :page_cnt], dtype=np.int32)
            row = row[row != 0]
            if row.size == 0:
                continue
            req_shard = min(global_row_index // rows_per_shard, dp_size - 1)
            page_lo, page_hi = dp_shard_page_bounds(req_shard, pages_per_shard)
            invalid = row[(row < page_lo) | (row >= page_hi)]
            if invalid.size:
                logger.error(
                    "Pre-execute DP-local mismatch: row=%s req_id=%s req_shard=%s range=[%s, %s) "
                    "sample_bad_page=%s pages_preview=%s scheduled=%s computed=%s",
                    local_req_idx,
                    req_id_dbg,
                    req_shard,
                    page_lo,
                    page_hi,
                    int(invalid[0]),
                    row[:8].tolist(),
                    int(model_scheduled_list[local_req_idx]),
                    int(self.sequence_buffer.num_computed_tokens[global_row_index]),
                )
                return

    def _should_snapshot_recurrent_for_spec(
        self,
        *,
        spec_decode_active_window: bool,
        num_tokens_static: int,
        req_ids_window: list[str | None],
        model_scheduled_list: list[int],
        scheduled_spec: dict[str, list[int]],
    ) -> bool:
        """Decide whether a speculative window needs a pre-step recurrent-state snapshot."""
        if not spec_decode_active_window or not (
            self.spec_decode_recurrent_candidates or self.spec.cache_replay_required()
        ):
            return False
        if (
            self.spec_decode_recurrent_candidates
            and not self.spec_decode_recurrent_replay
            and self.spec.recurrent_candidate_count() > 0
        ):
            full_hidden_ok = int(num_tokens_static) <= int(
                getattr(self.executor_manager, "full_hidden_state_max_tokens", 0) or 0
            )
            if not full_hidden_ok:
                return True
            for row_pos, rid in enumerate(req_ids_window):
                if rid is None:
                    continue
                specs = scheduled_spec.get(rid, [])
                if not specs or any(int(t) < 0 for t in specs):
                    continue
                if int(model_scheduled_list[row_pos]) - len(specs) != 1:
                    return True
            return False
        return True

    def _greedy_verify_argmax(
        self,
        logits_rows: jax.Array,
        entries: list[tuple[typing.Any, int, int]],
        step_perf: StepPerfAccumulator,
    ) -> np.ndarray:
        """Compute host int64 greedy argmaxes (with optional history penalties) for verify logit rows."""
        start = time.time()
        penalized = self.spec.penalized_verify_argmaxes(logits_rows, entries)
        argmax = np.asarray(penalized if penalized is not None else jnp.argmax(logits_rows, axis=-1)).astype(np.int64)
        step_perf.spec_argmax_sync_time += time.time() - start
        return argmax

    def _apply_penalized_replay(
        self,
        token: int,
        *,
        meta: typing.Any,
        req_state: CachedRequestState,
        hidden_row: jax.Array,
        draft_prefix: int,
    ) -> int:
        """Override a greedy replay token with the history-penalized token when active."""
        penalized = self.spec.penalized_replay_token(
            meta=meta, req_state=req_state, hidden_row=hidden_row, draft_prefix=int(draft_prefix)
        )
        return int(token) if penalized is None else int(penalized)

    def _write_emitted_to_buffer(
        self,
        req_idx: int | None,
        req_state: CachedRequestState | None,
        emit_start: int,
        emitted: list[int],
        known_len: int,
    ) -> None:
        """Write emitted tokens into ``sequence_buffer`` and append them to ``req_state``."""
        if req_idx is not None:
            emit_end = emit_start + len(emitted)
            if 0 <= emit_start and emit_end <= self.max_model_len:
                self.sequence_buffer.token_ids[req_idx, emit_start:emit_end] = np.asarray(emitted, dtype=np.int32)
            clamped = min(int(known_len), self.max_model_len)
            self.sequence_buffer.num_tokens_no_spec[req_idx] = clamped
            self.sequence_buffer.num_tokens[req_idx] = clamped
        if req_state is not None:
            req_state.output_token_ids.extend(emitted)

    def _write_drafts_to_buffer(self, req_idx: int, known_len: int, drafts: list[int]) -> None:
        """Write proposed draft tokens into ``sequence_buffer`` starting at ``known_len``."""
        if not drafts:
            return
        draft_start = int(known_len)
        draft_end = min(draft_start + len(drafts), self.max_model_len)
        self.sequence_buffer.token_ids[req_idx, draft_start:draft_end] = np.asarray(
            drafts[: draft_end - draft_start], dtype=np.int32
        )
        self.sequence_buffer.num_tokens[req_idx] = draft_end

    def _run_batched_verify_and_early_draft(self, ctx: _SpecWindowCtx, *, spec_decode_active: bool) -> None:
        """Populate batched greedy verify (or fused draft-in-verify) results and optional early batched drafts."""
        if not (
            spec_decode_active
            and self.drafter is not None
            and ctx.hidden is not None
            and not (self.spec_decode_recurrent_candidates and self.spec_decode_recurrent_replay)
            and not flags.get_bool(flags.EASYDEL_DISABLE_BATCHED_EMIT)
        ):
            return

        flat_indices: list[int] = []
        pending_bv: list[tuple[int, int, int, typing.Any]] = []
        for rp, rid, rs, ridx, _sl, iv in ctx.window_entries:
            if not iv or rs is None or ridx is None:
                continue
            spec_toks = ctx.scheduled_spec.get(rid, [])
            if not (spec_toks and self.spec.is_spec_request(rs)) or not self.spec.is_greedy_request(rs):
                continue
            real_count = int(ctx.scheduled_list[rp]) - len(spec_toks)
            if real_count <= 0:
                continue
            meta_start = time.time()
            meta = self.spec.build_verify_metadata(
                request_id=rid,
                row_pos=int(rp),
                req_idx=int(ridx),
                start_pos=int(ctx.num_computed[rp]),
                real_count=int(real_count),
                scheduled_draft_tokens=[int(t) for t in spec_toks],
                token_ids_window_cpu=ctx.token_ids,
                token_offset=int(ctx.token_offsets[int(rp)]),
            )
            ctx.step_perf.spec_meta_time += time.time() - meta_start
            if not ctx.has_token_hidden or ctx.hidden_len < int(meta.bonus_local_index) + 1:
                continue
            idxs = [*meta.target_local_indices, int(meta.bonus_local_index)]
            pending_bv.append((int(rp), len(flat_indices), len(idxs), meta))
            flat_indices.extend(int(x) for x in idxs)

        has_overlapped = any(any(int(t) < 0 for t in meta.scheduled_draft_tokens) for _, _, _, meta in pending_bv)
        min_batch = 1 if ctx.single_ok else 2
        if not (has_overlapped or len(pending_bv) >= min_batch):
            return

        total_rows = len(flat_indices)
        pad_window_k = int(self.num_draft_tokens)
        if self.draft_schedule is not None:
            pad_window_k = max((int(cnt) - 1 for _, _, cnt, _ in pending_bv), default=pad_window_k)
        pad_target = max(total_rows, int(ctx.padded_num_reqs) * (pad_window_k + 1))
        if total_rows < pad_target:
            flat_indices.extend([flat_indices[0]] * (pad_target - total_rows))
        project_start = time.time()
        gathered_hidden = take_hidden_rows(ctx.hidden, np.asarray(flat_indices, dtype=np.int32))
        ctx.step_perf.spec_project_time += time.time() - project_start

        fused_verify_results: dict | None = None
        if (
            (has_overlapped or (ctx.step_allows_batch and len(pending_bv) >= 2))
            and ctx.spec_token_ids_all is not None
            and not self.spec_decode_recurrent_replay
            and int(getattr(self.spec, "reject_backoff_steps", 0) or 0) <= 0
            and self.spec_decode_debug_max_traces <= 0
            and (has_overlapped or int(pad_window_k) == int(getattr(self.spec, "live_num_draft_tokens", 0)))
            and self.spec.can_draft_in_verify()
            and all(self.spec.can_batch_draft(self.requests.get(str(m.request_id))) for _, _, _, m in pending_bv)
            and not any(
                self.spec.uses_history_penalties(self.requests.get(str(m.request_id))) for _, _, _, m in pending_bv
            )
        ):
            draft_start = time.time()
            fused_handle = self.spec.begin_draft_in_verify(
                [(m, int(off), int(cnt)) for _, off, cnt, m in pending_bv],
                gathered_hidden=gathered_hidden,
                k_pad=int(pad_window_k),
            )
            ctx.step_perf.spec_draft_time += time.time() - draft_start
            if fused_handle is not None:
                sync_start = time.time()
                fused_verify_results = self.spec.finish_draft_in_verify(fused_handle)
                ctx.step_perf.spec_argmax_sync_time += time.time() - sync_start

        if fused_verify_results is not None:
            fused_drafts_by_rid: dict[str, list[int]] = {}
            for rp, off, cnt, meta in pending_bv:
                rid2 = str(meta.request_id)
                res = fused_verify_results[rid2]
                ctx.verify_meta_by_row[rp] = meta
                ctx.batched_verify_by_row[rp] = _BatchedVerifyRow(
                    verify_meta=meta,
                    offset=int(off),
                    count=int(cnt),
                    argmaxes=[int(x) for x in res["argmaxes"]],
                    gathered_hidden=gathered_hidden,
                    batched_logits=None,
                    emitted=[int(x) for x in res["emitted"]] if "emitted" in res else None,
                    accepted=int(res["accepted"]) if "accepted" in res else None,
                    known_len=int(res["known_len"]) if "known_len" in res else None,
                )
                ctx.early_draft_by_rid[rid2] = (int(meta.req_idx), int(res["known_len"]))
                fused_drafts_by_rid[rid2] = list(res["drafts"])
            ctx.fused_draft_batches.append((fused_drafts_by_rid, ctx.early_draft_by_rid))
        else:
            host_bv = [entry for entry in pending_bv if all(int(t) >= 0 for t in entry[3].scheduled_draft_tokens)]
            if len(host_bv) >= min_batch:
                project_start = time.time()
                batched_logits = self.spec.project_hidden_rows(gathered_hidden)
                ctx.step_perf.spec_project_time += time.time() - project_start
                batched_argmax = self._greedy_verify_argmax(
                    batched_logits, [(m, int(off), int(cnt)) for _, off, cnt, m in host_bv], ctx.step_perf
                )
                for rp, off, cnt, meta in host_bv:
                    ctx.verify_meta_by_row[rp] = meta
                    ctx.batched_verify_by_row[rp] = _BatchedVerifyRow(
                        verify_meta=meta,
                        offset=int(off),
                        count=int(cnt),
                        argmaxes=[int(x) for x in batched_argmax[off : off + cnt].tolist()],
                        gathered_hidden=gathered_hidden,
                        batched_logits=batched_logits,
                    )

        if (
            not ctx.early_draft_by_rid
            and ctx.batched_verify_by_row
            and ctx.step_allows_batch
            and ctx.spec_token_ids_all is not None
            and not self.spec_decode_recurrent_replay
            and int(getattr(self.spec, "reject_backoff_steps", 0) or 0) <= 0
        ):
            draft_start = time.time()
            early_seeds: list[tuple[str, int, int, int, int]] = []
            for rp, off, _cnt, meta in pending_bv:
                bv = ctx.batched_verify_by_row.get(int(rp))
                rid2 = str(meta.request_id)
                if bv is None or not self.spec.can_batch_draft(self.requests.get(rid2)):
                    continue
                acc, corrected = _count_greedy_accepted(bv.argmaxes, meta.buffer_draft_tokens)
                known_len = int(meta.start_pos) + int(meta.real_count) + acc + 1
                early_seeds.append((rid2, int(meta.req_idx), corrected, max(0, known_len - 2), int(off) + acc))
                ctx.early_draft_by_rid[rid2] = (int(meta.req_idx), known_len)
            if len(early_seeds) >= min_batch:
                early_handle = self.spec.begin_batched_draft(early_seeds, seed_hidden_matrix=gathered_hidden)
                ctx.early_draft_batches.append((early_handle, ctx.early_draft_by_rid))
            else:
                ctx.early_draft_by_rid.clear()
            ctx.step_perf.spec_draft_time += time.time() - draft_start

    def _verify_spec_row(
        self,
        ctx: _SpecWindowCtx,
        *,
        row_pos: int,
        rid: str,
        req_state: CachedRequestState,
        scheduled_n: int,
        real_count: int,
        verify_meta: typing.Any,
        greedy_spec: bool,
        want_output_scores: bool,
    ) -> tuple[int, int, jax.Array | None, list[jax.Array], bool, list[int] | None, int | None]:
        """Verify one request's scheduled drafts across batched, full-hidden, or replay paths."""
        draft_tokens = verify_meta.buffer_draft_tokens
        accepted = 0
        output_score_rows: list[jax.Array] = []
        recurrent_state_advanced_by_suffix = False
        can_project_full_hidden = ctx.has_token_hidden and ctx.hidden_len >= int(verify_meta.bonus_local_index) + 1
        bv = ctx.batched_verify_by_row.get(int(row_pos)) if can_project_full_hidden else None

        if bv is not None:
            emitted_ovr = list(bv.emitted) if (bv.emitted is not None and bv.accepted is not None) else None
            if emitted_ovr is not None:
                accepted = int(bv.accepted)
                corrected_token = (
                    int(emitted_ovr[-1]) if emitted_ovr else int(bv.argmaxes[min(accepted, len(bv.argmaxes) - 1)])
                )
                known_ovr = bv.known_len
            else:
                accepted, corrected_token = _count_greedy_accepted(bv.argmaxes, draft_tokens)
                known_ovr = None
            seed_hidden = None if str(rid) in ctx.early_draft_by_rid else bv.gathered_hidden[bv.offset + accepted]
            if self.spec_decode_debug_max_traces > 0:
                self.spec.record_verify_trace(
                    meta=verify_meta,
                    logits_rows=bv.batched_logits[bv.offset : bv.offset + bv.count],
                    accepted=accepted,
                    corrected_token=corrected_token,
                    greedy=True,
                    source="full-hidden-batched",
                )
            return accepted, corrected_token, seed_hidden, output_score_rows, False, emitted_ovr, known_ovr

        if can_project_full_hidden:
            hidden_rows = ctx.hidden[
                np.asarray([*verify_meta.target_local_indices, verify_meta.bonus_local_index], dtype=np.int32)
            ]
            project_start = time.time()
            logits_rows = self.spec.project_hidden_rows(hidden_rows)
            ctx.step_perf.spec_project_time += time.time() - project_start
            if greedy_spec:
                projected_tokens = self._greedy_verify_argmax(
                    logits_rows, [(verify_meta, 0, int(logits_rows.shape[0]))], ctx.step_perf
                ).tolist()
                accepted, corrected_token = _count_greedy_accepted(projected_tokens, draft_tokens)
                if self.spec_decode_recurrent_candidates and self.spec_decode_recurrent_replay:
                    corrected_token, replay_hidden = ctx.replay_prefix_sequential(
                        int(row_pos), prefix_len=int(real_count + accepted)
                    )
                    corrected_token = self._apply_penalized_replay(
                        corrected_token,
                        meta=verify_meta,
                        req_state=req_state,
                        hidden_row=replay_hidden,
                        draft_prefix=accepted,
                    )
                    hidden_rows = hidden_rows.at[accepted].set(replay_hidden)
                    recurrent_state_advanced_by_suffix = True
            else:
                if want_output_scores:
                    output_score_rows = list(self.spec.filtered_log_probs(logits_rows, req_state))
                draft_fulls = self.spec.draft_full_log_probs_by_req.pop(str(rid), None)
                if draft_fulls is None or int(draft_fulls.shape[0]) < len(draft_tokens):
                    target_fulls = self.spec.filtered_log_probs(logits_rows, req_state)
                    corrected_token = self.spec.sample_distribution(
                        target_fulls[:1], req_state, position=int(verify_meta.start_pos + real_count)
                    )
                else:
                    accepted, corrected_token = self.spec.verify_sampled_window(
                        target_logits=logits_rows,
                        draft_log_probs=draft_fulls[: len(draft_tokens)],
                        draft_tokens=draft_tokens,
                        req_state=req_state,
                        start_position=int(verify_meta.start_pos + real_count),
                    )
            seed_hidden = (
                None if (ctx.whole_block_batch_ok and ctx.spec_token_ids_all is not None) else hidden_rows[accepted]
            )
            self.spec.record_verify_trace(
                meta=verify_meta,
                logits_rows=logits_rows,
                accepted=accepted,
                corrected_token=corrected_token,
                greedy=greedy_spec,
                source="full-hidden",
            )
            return (
                accepted,
                corrected_token,
                seed_hidden,
                output_score_rows,
                recurrent_state_advanced_by_suffix,
                None,
                None,
            )

        corrected_token = ctx.sampled_token_at(row_pos)
        seed_hidden = window_hidden_row(
            ctx.hidden,
            row_pos=int(row_pos),
            token_offset=int(ctx.token_offsets[int(row_pos)]),
            token_index=max(0, scheduled_n - 1),
            total_window_tokens=int(ctx.total_scheduled),
            padded_reqs=int(ctx.padded_num_reqs),
            output_layout=ctx.hidden_layout,
        )
        trace_logits_rows: list[jax.Array] = []
        want_trace = (
            0 < self.spec_decode_debug_max_traces
            and len(self.spec_decode_debug_traces) < self.spec_decode_debug_max_traces
        )
        if greedy_spec:
            for draft_idx, draft_token in enumerate(draft_tokens):
                target_token, target_hidden = ctx.replay_prefix_sample(row_pos, real_count + draft_idx)
                corrected_token = self._apply_penalized_replay(
                    target_token, meta=verify_meta, req_state=req_state, hidden_row=target_hidden, draft_prefix=draft_idx
                )
                seed_hidden = target_hidden
                if want_trace:
                    trace_logits_rows.append(self.spec.project_hidden_rows(target_hidden[None, :])[0])
                if corrected_token != int(draft_token):
                    break
                accepted += 1
            if accepted == len(draft_tokens):
                corrected_token, seed_hidden = ctx.replay_prefix_sample(row_pos, real_count + accepted)
                corrected_token = self._apply_penalized_replay(
                    corrected_token, meta=verify_meta, req_state=req_state, hidden_row=seed_hidden, draft_prefix=accepted
                )
        else:

            def _replay_log_probs(prefix_len: int, *, record_trace: bool = False) -> tuple[jax.Array, jax.Array]:
                _tok, h = ctx.replay_prefix_sample(row_pos, prefix_len)
                lp = self.spec.filtered_log_probs(self.spec.project_hidden_rows(h[None, :]), req_state)
                if want_output_scores:
                    output_score_rows.append(lp[0])
                if record_trace and want_trace:
                    trace_logits_rows.append(lp[0])
                return h, lp

            draft_fulls = self.spec.draft_full_log_probs_by_req.pop(str(rid), None)
            if draft_fulls is not None and int(draft_fulls.shape[0]) >= len(draft_tokens):
                for draft_idx, draft_token in enumerate(draft_tokens):
                    target_hidden, target_full = _replay_log_probs(real_count + draft_idx, record_trace=True)
                    step_pos = int(verify_meta.start_pos + real_count + draft_idx)
                    acc_i, emit_i = spec_rejection_sample(
                        jnp.stack([target_full[0], target_full[0]], axis=0)[None, :, :],
                        draft_fulls[draft_idx : draft_idx + 1, None, :],
                        jnp.asarray([[int(draft_token)]], dtype=jnp.int32),
                        jnp.asarray([1], dtype=jnp.int32),
                        self.spec.request_rng_key(req_state, position=step_pos, stream=2),
                        jnp.asarray([step_pos], dtype=jnp.int32),
                    )
                    seed_hidden = target_hidden
                    if int(np.asarray(acc_i).reshape(-1)[0]) == 1:
                        accepted += 1
                        continue
                    corrected_token = int(np.asarray(emit_i)[0, 0])
                    break
                else:
                    seed_hidden, bonus_full = _replay_log_probs(real_count + accepted)
                    corrected_token = self.spec.sample_distribution(
                        bonus_full, req_state, position=int(verify_meta.start_pos + real_count + accepted)
                    )
            else:
                seed_hidden, target_full = _replay_log_probs(real_count, record_trace=True)
                corrected_token = self.spec.sample_distribution(
                    target_full, req_state, position=int(verify_meta.start_pos + real_count)
                )

        self.spec.record_verify_trace(
            meta=verify_meta,
            logits_rows=jnp.stack(trace_logits_rows, axis=0) if trace_logits_rows else None,
            accepted=accepted,
            corrected_token=corrected_token,
            greedy=greedy_spec,
            source="replay",
        )
        return accepted, corrected_token, seed_hidden, output_score_rows, False, None, None

    def _emit_non_spec_draft(
        self,
        ctx: _SpecWindowCtx,
        *,
        row_pos: int,
        rid: str,
        req_state: CachedRequestState,
        req_idx: int,
        seq_len: int,
        tid: int,
        scheduled_n: int,
        spec_slot: int,
    ) -> list[int]:
        """Draft or queue next-step draft tokens for a request that had no drafts to verify this step."""
        next_drafts: list[int] = []
        known_len = int(seq_len) + 1
        token_offset_i = int(ctx.token_offsets[int(row_pos)])
        seed_row = window_hidden_index(
            ctx.hidden_len,
            row_pos=int(row_pos),
            token_offset=token_offset_i,
            token_index=max(0, scheduled_n - 1),
            total_window_tokens=int(ctx.total_scheduled),
            padded_reqs=int(ctx.padded_num_reqs),
            output_layout=ctx.hidden_layout,
        )
        seed_hidden = None
        if (
            not ctx.whole_block_batch_ok
            and ctx.first_window_pool_ok
            and ctx.hidden_len > 0
            and self.spec.can_batch_draft(req_state)
        ):
            ctx.first_window_by_rid[str(rid)] = (int(req_idx), int(known_len), spec_slot)
            ctx.first_window_seeds.append((str(rid), int(req_idx), int(tid), max(0, int(known_len) - 2), int(seed_row)))
        else:
            seed_hidden = ctx.hidden[seed_row]
            prefix_input_ids = prefix_hidden_states = prefix_position_ids = None
            if (
                scheduled_n > 1
                and bool(getattr(self.drafter, "supports_prefix_draft", False))
                and ctx.has_token_hidden
                and ctx.hidden_len >= token_offset_i + int(scheduled_n)
            ):
                prefix_start = int(ctx.num_computed[int(row_pos)])
                shifted = np.asarray(ctx.token_ids[int(row_pos)])[prefix_start + 1 : prefix_start + int(scheduled_n)]
                if int(shifted.shape[0]) == int(scheduled_n) - 1:
                    prefix_input_ids = jnp.asarray(
                        np.concatenate([shifted.astype(np.int32), np.asarray([tid], dtype=np.int32)], axis=0)[None, :],
                        dtype=jnp.int32,
                    )
                    prefix_hidden_states = ctx.hidden[token_offset_i : token_offset_i + int(scheduled_n)][None, :, :]
                    prefix_position_ids = jnp.arange(prefix_start, prefix_start + int(scheduled_n), dtype=jnp.int32)[
                        None, :
                    ]
            if ctx.whole_block_batch_ok:
                ctx.pending_whole_block_drafts.append(
                    (str(rid), int(req_idx), int(tid), max(0, int(known_len) - 2), req_state, int(known_len), spec_slot)
                )
            else:
                draft_start = time.time()
                next_drafts = self.spec.draft_next(
                    req_id=rid,
                    seed_token=tid,
                    seed_position=max(0, int(known_len) - 2),
                    seed_hidden=seed_hidden,
                    req_state=req_state,
                    prefix_input_ids=prefix_input_ids,
                    prefix_hidden_states=prefix_hidden_states,
                    prefix_position_ids=prefix_position_ids,
                    row_pos=int(req_idx),
                )
                ctx.step_perf.spec_draft_time += time.time() - draft_start

        clamped_known = min(known_len, self.max_model_len)
        self.sequence_buffer.num_tokens_no_spec[req_idx] = clamped_known
        self.sequence_buffer.num_tokens[req_idx] = clamped_known
        self._write_drafts_to_buffer(req_idx, known_len, next_drafts)
        if ctx.hidden_states_by_req is not None and seed_hidden is not None:
            ctx.hidden_states_by_req[rid] = seed_hidden
        if ctx.accepted_spec_tokens_by_req is not None:
            ctx.accepted_spec_tokens_by_req.setdefault(rid, 0)
        return next_drafts

    def _flush_deferred_draft_batches(
        self,
        *,
        early_draft_batches: list[tuple[dict, dict]],
        fused_draft_batches: list[tuple[dict[str, list[int]], dict]],
        pending_batched_drafts: list[tuple],
        spec_token_ids_all: list[list[int]] | None,
        step_perf: StepPerfAccumulator,
    ) -> None:
        """Read back and scatter all deferred pooled/fused/batched drafts into ``sequence_buffer`` and output slots."""
        if spec_token_ids_all is None:
            return

        def _scatter(batch_drafts: dict[str, list[int]], items) -> None:
            for rid, req_idx, known_len, spec_idx in items:
                next_drafts = batch_drafts.get(rid, [])
                self._write_drafts_to_buffer(req_idx, known_len, next_drafts)
                spec_token_ids_all[spec_idx] = next_drafts

        if early_draft_batches or fused_draft_batches:
            t0 = time.time()
            resolved = [
                *((self.spec.finish_batched_draft(h), by_rid) for h, by_rid in early_draft_batches),
                *fused_draft_batches,
            ]
            for batch_drafts, by_rid in resolved:
                _scatter(batch_drafts, ((rid, *e) for rid, e in by_rid.items() if len(e) == 3))
            step_perf.spec_draft_time += time.time() - t0
        if pending_batched_drafts:
            t0 = time.time()
            batched = self.spec.draft_next_batched(
                [(r, i, st, sp, sh) for (r, i, st, sp, sh, *_) in pending_batched_drafts]
            )
            _scatter(batched, ((r, i, kl, si) for (r, i, _st, _sp, _sh, _rs, kl, si) in pending_batched_drafts))
            step_perf.spec_draft_time += time.time() - t0

    def _build_runner_output(
        self,
        *,
        req_ids: list[str] | None = None,
        req_id_to_out_index: dict[str, int] | None = None,
        req_id_to_row_index: dict[str, int] | None = None,
        sampled_token_ids: list[list[int]] | None = None,
        spec_token_ids: list[list[int]] | None = None,
        logprobs: LogprobsLists | None = None,
        token_logprobs: dict[str, float] | None = None,
        accepted_spec_tokens_by_req: dict[str, int] | None = None,
        hidden_states_by_req: dict[str, typing.Any] | None = None,
        materialize_spec_views: bool = False,
        empty: bool = False,
    ) -> ModelRunnerOutput:
        """Assemble a :class:`ModelRunnerOutput`, materializing packed spec views on host when synchronous."""
        if empty:
            return ModelRunnerOutput(
                req_ids=[],
                req_id_to_index={},
                req_id_to_row_index={},
                sampled_token_ids=[],
                spec_token_ids=None,
                logprobs=None,
                prompt_logprobs_dict={},
                finished_sending=None,
                finished_recving=None,
                num_nans_in_logits=None,
            )
        rids = req_ids or []
        spec_emitted, spec_drafts = self._spec_output_views()[0], getattr(self.spec, "last_spec_drafts", None)
        if materialize_spec_views:
            spec_emitted, spec_drafts = _host_packed_rows(spec_emitted), _host_packed_rows(spec_drafts)
        return ModelRunnerOutput(
            req_ids=rids,
            req_id_to_index=req_id_to_out_index or {},
            req_id_to_row_index=req_id_to_row_index or {},
            sampled_token_ids=sampled_token_ids if sampled_token_ids is not None else [],
            spec_token_ids=spec_token_ids,
            logprobs=logprobs,
            prompt_logprobs_dict={rid: None for rid in rids},
            finished_sending=None,
            finished_recving=None,
            token_logprobs=token_logprobs,
            num_accepted_spec_tokens=accepted_spec_tokens_by_req,
            hidden_states=hidden_states_by_req,
            spec_emitted=spec_emitted,
            spec_drafts=spec_drafts,
        )

    def _execute_model_impl(
        self,
        scheduler_output: SchedulerOutput,
        *,
        return_async_output: bool = False,
    ) -> ModelRunnerOutput | _AsyncExecutionHandle:
        """Execute scheduled requests across windows, handling state sync, VLM, speculation, and overlap output."""
        execution_start_time = time.time()
        updating_states_start = time.time()
        layout_version_before = self.sequence_buffer.layout_version
        prev_recurrent_row_owner = (
            list(self.sequence_buffer.req_ids) if self._plain_recurrent_row_sync_enabled() else None
        )
        self._update_states(scheduler_output)
        self.spec.on_states_applied(scheduler_output)
        if self.drafter is not None and return_async_output and not self._can_defer_spec_step(scheduler_output):
            return_async_output = False
        updating_states_time = time.time() - updating_states_start
        step_prefill_tokens, step_decode_tokens = self._phase_token_split(scheduler_output)

        prev_async_start = time.time()
        pending_pre_async_results = self._pre_async_results
        self._pre_async_results = None
        pre_async_repair_pending = pending_pre_async_results is not None
        prev_async_time = time.time() - prev_async_start

        dp_size = int(getattr(self.metadata, "data_parallel_size", 1) or 1)
        if self.sequence_buffer.num_reqs > 1:
            if dp_size <= 1:
                self._reorder_decode_first(scheduler_output)
            else:
                self._reorder_decode_first_per_shard(scheduler_output, dp_size)

        if self.sequence_buffer.layout_version != layout_version_before:
            self.executor_manager.invalidate_sampler_penalty_state(
                self.sequence_buffer.token_ids, self.sequence_buffer.num_tokens
            )
            self._sync_recurrent_rows(
                prev_recurrent_row_owner,
                set(scheduler_output.finished_req_ids) | set(scheduler_output.preempted_req_ids),
            )
        if self.drafter is not None:
            self._spec_recorded_this_step = False
            self.spec.last_spec_emitted = self.spec.last_spec_accepted = self.spec.last_spec_drafts = None
            self.spec.sync_penalty_counts(scheduler_output)
        self._apply_recurrent_snapshot_restores(scheduler_output)

        if not scheduler_output.total_num_scheduled_tokens:
            if pending_pre_async_results is not None and pre_async_repair_pending:
                self._modify_prev_results(pending_pre_async_results)
            return self._build_runner_output(empty=True)

        can_defer_async_output = (
            self.drafter is None
            and bool(scheduler_output.async_scheduling)
            and self.can_dispatch_next_before_async_drain(scheduler_output)
        )
        needs_async_output = return_async_output or can_defer_async_output
        if self.drafter is not None and return_async_output and not callable(getattr(self.drafter, "spec_step", None)):
            raise ValueError("This drafter requires synchronous scheduling because it has no spec_step program.")
        if self.drafter is not None:
            scheduled_k_next = getattr(scheduler_output, "num_draft_tokens_next", -1)
            self.spec.resolve_step_draft_budget(
                len(scheduler_output.num_scheduled_tokens),
                num_draft_tokens_next=(
                    None if scheduled_k_next is None or int(scheduled_k_next) < 0 else int(scheduled_k_next)
                ),
            )

        step_perf = StepPerfAccumulator()
        self._spec_suffix_time_acc = 0.0
        self._spec_replay_time_acc = 0.0

        req_ids_all: list[str] = []
        sampled_token_ids_all: list[list[int]] = []
        host_emitted_by_out: dict[int, list[int]] = {}
        spec_token_ids_all: list[list[int]] | None = [] if self.drafter is not None else None
        accepted_spec_tokens_by_req: dict[str, int] | None = {} if self.drafter is not None else None
        hidden_states_by_req: dict[str, typing.Any] | None = {} if self.drafter is not None else None
        token_logprobs: dict[str, float] = {}
        logprob_payloads: dict[str, tuple[typing.Any, typing.Any, typing.Any] | _BatchedLogprobRow] = {}
        requested_logprobs = {rid for rid, state in self.requests.items() if state.sampling_params.logprobs is not None}
        async_windows: list[AsyncWindowResult] = []
        sync_finalize_entries: list[tuple[CachedRequestState | None, int | None, int | None]] = []
        pending_batched_drafts: list[tuple] = []
        early_draft_batches: list[tuple[dict, dict]] = []
        fused_draft_batches: list[tuple[dict[str, list[int]], dict]] = []
        request_seq_lens: list[tuple[int, int, CachedRequestState, int]] = []
        discard_sampled_tokens_req_indices: list[int] = []

        single_ok = not bool(getattr(self.spec, "rolls_back_cache", False)) and not self.spec_decode_recurrent_replay
        min_batch = 1 if single_ok else 2
        step_batch_candidate_count = (
            sum(
                1
                for rid, toks in scheduler_output.scheduled_spec_decode_tokens.items()
                if toks and self.spec.can_batch_draft(self.requests.get(rid))
            )
            if (self.drafter is not None and scheduler_output.scheduled_spec_decode_tokens)
            else 0
        )
        step_allows_batch = step_batch_candidate_count >= min_batch
        step_pool_candidate_count = (
            sum(1 for rid in scheduler_output.num_scheduled_tokens if self.spec.can_batch_draft(self.requests.get(rid)))
            if self.drafter is not None
            else 0
        )
        first_window_pool_ok = step_pool_candidate_count >= min_batch

        is_vlm_model = self._model_uses_vlm_inputs()
        uses_mrope_model = is_vlm_model and model_uses_mrope(self.model)
        step_needs_sync_vlm = self._step_requires_sync_vlm_or_side_inputs(scheduler_output) if is_vlm_model else False

        start_index = 0
        while start_index < self.sequence_buffer.num_slots:
            host_start = time.time()
            window_stop_index = min(self.sequence_buffer.num_slots, start_index + self.num_reqs_max_model_len)
            (
                window_row_indices,
                req_ids_window,
                scheduled_list,
                next_start_index,
                packed_window_rows,
            ) = self._collect_schedulable_window_rows(
                start_index=start_index,
                stop_index=window_stop_index,
                scheduled_tokens_by_req=scheduler_output.num_scheduled_tokens,
                allow_sparse_packing=self._allow_sparse_window_packing and not scheduler_output.async_scheduling,
            )
            num_reqs = len(scheduled_list)
            if num_reqs == 0:
                start_index = next_start_index
                continue

            model_scheduled_list = [int(n) for n in scheduled_list]
            total_scheduled = sum(model_scheduled_list)
            token_bucket_target = total_scheduled
            if self._uses_spmd_dp():
                dp_eff = max(1, dp_size)
                rows_per_rank = int(self.num_reqs_max_model_len) // dp_eff
                rank_tokens = [0] * dp_eff
                for row_pos, count in enumerate(model_scheduled_list):
                    rank = min(max(int(window_row_indices[row_pos]), 0) // rows_per_rank, dp_eff - 1)
                    rank_tokens[rank] += int(count)
                token_bucket_target = (max(rank_tokens) if rank_tokens else 0) * dp_eff

            padded_num_reqs = self._get_current_bucket(num_reqs)
            num_tokens_static = int(
                self.window_planner.get_token_bucket(
                    token_bucket_target, active_buckets=self.num_tokens_paddings, request_bucket=padded_num_reqs
                )
            )

            scheduled_full_cpu = self._scheduled_full_cpu
            active_mask_full_cpu = self._active_mask_full_cpu
            req_num_tokens_np = self._req_num_tokens_cpu
            window_row_indices_cpu = self._window_row_indices_cpu
            recurrent_slot_indices_cpu = self._window_recurrent_slot_indices_cpu
            for buf in (scheduled_full_cpu, req_num_tokens_np, window_row_indices_cpu, recurrent_slot_indices_cpu):
                buf.fill(0)
            scheduled_full_cpu[:num_reqs] = model_scheduled_list
            req_num_tokens_np[:num_reqs] = self.sequence_buffer.num_tokens[window_row_indices]
            active_mask_full_cpu.fill(False)
            active_mask_full_cpu[:num_reqs] = [rid is not None for rid in req_ids_window]
            window_row_indices_cpu[:num_reqs] = window_row_indices
            slot_by_req, dp_rank_by_req = self.slot_pool.slot_by_req, self.slot_pool.dp_rank_by_req
            for row_pos, rid in enumerate(req_ids_window):
                if rid is None:
                    continue
                slot = slot_by_req.get(str(rid))
                if slot is None:
                    if self._uses_spmd_dp():
                        rank = dp_rank_by_req.get(str(rid))
                        if rank is None:
                            rank = min(
                                max(int(window_row_indices[row_pos]), 0) // self.slot_pool.rows_per_dp_rank(),
                                dp_size - 1,
                            )
                        slot = self.slot_pool.assign_slot(str(rid), int(rank))
                    elif self.slot_pool.is_enabled():
                        slot = self.slot_pool.assign_slot(str(rid), None)
                    else:
                        slot = int(window_row_indices[row_pos])
                recurrent_slot_indices_cpu[row_pos] = int(slot)
            if host_payload_broadcast_needed(self.host_payloads_replicated):
                req_num_tokens_np = multihost_utils.broadcast_one_to_all(req_num_tokens_np)

            prefill_embeds_cpu = prefill_embeds_mask_cpu = mrope_position_ids_cpu = None
            visual_pos_masks_cpu = deepstack_visual_embeds_cpu = None
            if is_vlm_model:
                vlm_buffers = self._get_vlm_cpu_buffers(
                    num_tokens_static=num_tokens_static, uses_mrope_model=uses_mrope_model
                )
                if step_needs_sync_vlm:
                    token_offsets, _ = self.token_offsets_for_window(
                        scheduled_list=model_scheduled_list,
                        window_row_indices=window_row_indices,
                        num_tokens_static=num_tokens_static,
                    )
                    pack_vlm_window_buffers(
                        cpu_buffers=vlm_buffers,
                        uses_mrope_model=uses_mrope_model,
                        req_ids_window=req_ids_window,
                        window_row_indices=window_row_indices,
                        model_scheduled_list=model_scheduled_list,
                        requests=self.requests,
                        num_computed_tokens=self.sequence_buffer.num_computed_tokens,
                        token_offsets=token_offsets,
                        precompute_fn=self._precompute_vlm_prefill,
                    )
                (
                    prefill_embeds_cpu,
                    prefill_embeds_mask_cpu,
                    mrope_position_ids_cpu,
                    visual_pos_masks_cpu,
                    deepstack_visual_embeds_cpu,
                ) = vlm_buffers

            pt_group_idx = self._get_full_attention_page_table_index()
            page_table_cpu = self.sequence_buffer.page_table[pt_group_idx].get_cpu_tensor()
            page_table_version = getattr(self.sequence_buffer.page_table[pt_group_idx], "cpu_version", None)
            self._check_dp_page_table_preflight(
                dp_size=dp_size,
                page_table_cpu=page_table_cpu,
                page_table_version=page_table_version,
                num_reqs=num_reqs,
                req_ids_window=req_ids_window,
                model_scheduled_list=model_scheduled_list,
                window_row_indices=window_row_indices,
            )

            device_token_handoff: DeviceInputTokenHandoff | None = None
            if pending_pre_async_results is not None and pre_async_repair_pending:
                if self._can_delay_async_result_repair(
                    scheduler_output=scheduler_output,
                    return_async_output=return_async_output,
                    is_vlm_model=is_vlm_model,
                    frequency_penalties_cpu=self.sequence_buffer.frequency_penalties,
                    presence_penalties_cpu=self.sequence_buffer.presence_penalties,
                    repetition_penalties_cpu=self.sequence_buffer.repetition_penalties,
                ):
                    device_token_handoff = self._build_device_token_handoff(
                        pre_results=pending_pre_async_results,
                        req_ids_window=req_ids_window,
                        scheduled_list=model_scheduled_list,
                        window_row_indices=window_row_indices,
                        num_tokens_static=num_tokens_static,
                    )
                if device_token_handoff is None:
                    prev_async_start = time.time()
                    self._modify_prev_results(pending_pre_async_results)
                    pre_async_repair_pending = False
                    pending_pre_async_results = None
                    prev_async_time += time.time() - prev_async_start

            (
                token_ids_window_cpu,
                num_computed_tokens_window_cpu,
                temperature_window_cpu,
                top_p_window_cpu,
                top_k_window_cpu,
                min_p_window_cpu,
                page_table_window_cpu,
                frequency_penalties_window_cpu,
                presence_penalties_window_cpu,
                repetition_penalties_window_cpu,
                page_table_window_version,
            ) = self._get_window_state_views(
                start_index=start_index,
                row_count=num_reqs,
                page_table_cpu=page_table_cpu,
                page_table_version=page_table_version,
                row_indices=window_row_indices if packed_window_rows else None,
            )
            model_side_inputs_cpu = (
                self._build_model_side_inputs(
                    req_ids_window=req_ids_window,
                    scheduled_list=model_scheduled_list,
                    window_row_indices=window_row_indices,
                    num_tokens_static=num_tokens_static,
                )
                if model_has_side_inputs(self.model)
                else None
            )
            step_perf.runner_host_time += time.time() - host_start

            spec_decode_active_window = self.drafter is not None and bool(scheduler_output.scheduled_spec_decode_tokens)
            spec_window_needs_snapshot = self._should_snapshot_recurrent_for_spec(
                spec_decode_active_window=spec_decode_active_window,
                num_tokens_static=num_tokens_static,
                req_ids_window=req_ids_window,
                model_scheduled_list=model_scheduled_list,
                scheduled_spec=scheduler_output.scheduled_spec_decode_tokens,
            )
            pre_step_kv_pages = (
                snapshot_recurrent_state(self.executor_manager.kv_pages) if spec_window_needs_snapshot else None
            )
            window_token_offsets = (
                np.cumsum([0, *model_scheduled_list[:-1]], dtype=np.int32)
                if (self.drafter is not None and model_scheduled_list)
                else np.zeros((num_reqs,), dtype=np.int32)
            )
            spec_recurrent_commit_cpu = None
            applied_pending_commit_req_ids: list[str] = []
            if self.spec_decode_recurrent_candidates:
                spec_recurrent_commit_cpu = self._spec_recurrent_commit_cpu
                spec_recurrent_commit_cpu.fill(0)
                for row_pos, rid in enumerate(req_ids_window):
                    if rid is None:
                        continue
                    prefix = self._pending_spec_recurrent_commit_by_req.get(str(rid))
                    if prefix is not None and int(prefix) > 0:
                        spec_recurrent_commit_cpu[0, int(row_pos)] = 1
                        spec_recurrent_commit_cpu[1, int(row_pos)] = int(prefix)
                        applied_pending_commit_req_ids.append(str(rid))

            sampling_constraints = self._sampling_processors_for_window(
                req_ids_window, token_ids_window_cpu, num_computed_tokens_window_cpu, scheduled_full_cpu
            )
            step_start = time.time()
            (
                out_tokens_win,
                _valid_mask_win,
                self.input_ids_buf,
                self.position_ids_buf,
                _hidden_states,
                _logits,
                window_metrics,
            ) = self.executor_manager.execute(
                num_tokens=num_tokens_static,
                scheduled_full_cpu=scheduled_full_cpu,
                req_num_tokens_full_cpu=req_num_tokens_np,
                active_mask_full_cpu=active_mask_full_cpu,
                window_row_indices_cpu=window_row_indices_cpu,
                recurrent_slot_indices_cpu=recurrent_slot_indices_cpu,
                input_ids_buf=self.input_ids_buf,
                position_ids_buf=self.position_ids_buf,
                padded_num_reqs=padded_num_reqs,
                token_ids_cpu=token_ids_window_cpu,
                num_computed_tokens_cpu=num_computed_tokens_window_cpu,
                temperature_cpu=temperature_window_cpu,
                top_p_cpu=top_p_window_cpu,
                top_k_cpu=top_k_window_cpu,
                min_p_cpu=min_p_window_cpu,
                frequency_penalties_cpu=frequency_penalties_window_cpu,
                presence_penalties_cpu=presence_penalties_window_cpu,
                repetition_penalties_cpu=repetition_penalties_window_cpu,
                page_table_cpu=page_table_window_cpu,
                sampling_constraints=sampling_constraints,
                page_table_version=page_table_window_version,
                cache_group_inputs=self.cache_group_inputs_for_execute(
                    window_row_indices_cpu=window_row_indices_cpu,
                    num_computed_tokens_cpu=num_computed_tokens_window_cpu,
                ),
                spec_recurrent_commit_cpu=spec_recurrent_commit_cpu,
                mrope_position_ids_cpu=mrope_position_ids_cpu,
                prefill_embeds_cpu=prefill_embeds_cpu,
                prefill_embeds_mask_cpu=prefill_embeds_mask_cpu,
                visual_pos_masks_cpu=visual_pos_masks_cpu,
                deepstack_visual_embeds_cpu=deepstack_visual_embeds_cpu,
                device_token_handoff=device_token_handoff,
                spec_window_handoff=self._spec_window_handoff_for(scheduler_output, req_ids_window),
                wait_for_outputs=not needs_async_output,
                model_side_inputs_cpu=model_side_inputs_cpu,
            )
            if self.spec_decode_recurrent_candidates:
                self._spec_recurrent_commit_cpu.fill(0)
                for rid in applied_pending_commit_req_ids:
                    self._pending_spec_recurrent_commit_by_req.pop(str(rid), None)

            step_perf.add_window(
                window_metrics,
                step_elapsed=time.time() - step_start,
                num_tokens_static=num_tokens_static,
                padded_num_reqs=padded_num_reqs,
            )

            up_wtime = time.time()
            window_entries: list[tuple[int, str, CachedRequestState | None, int | None, int | None, bool]] = []
            for i, rid in enumerate(req_ids_window):
                if rid is None:
                    continue
                out_idx = len(req_ids_all)
                req_ids_all.append(rid)
                req_state = self.requests.get(rid)
                req_idx = self.sequence_buffer.req_id_to_index.get(rid) if req_state is not None else None
                seq_len: int | None = None
                is_valid = False
                if req_state is not None:
                    seq_len = req_state.num_computed_tokens + scheduler_output.num_scheduled_tokens.get(rid, 0)
                    target_len = int(self.sequence_buffer.num_tokens[int(window_row_indices[i])])
                    is_valid = int(scheduled_list[i]) > 0 and seq_len >= target_len
                window_entries.append((i, rid, req_state, req_idx, seq_len, is_valid))
                if scheduler_output.async_scheduling:
                    if is_valid:
                        if req_state is None or req_idx is None or seq_len is None:
                            raise RuntimeError(f"Missing runner state for async request {rid!r}")
                        request_seq_lens.append((out_idx, req_idx, req_state, int(seq_len)))
                    else:
                        discard_sampled_tokens_req_indices.append(out_idx)
                elif return_async_output:
                    sync_finalize_entries.append((req_state, req_idx, seq_len))

            window_metric_scores = None
            if (
                _logits is not None
                and (requested_logprobs or self.enable_sampler_metrics)
                and getattr(self.executor_manager, "last_logits_layout", "requests") == "tokens"
                and (last_bm := getattr(self.executor_manager, "last_batch_metadata", None)) is not None
            ):
                _logits = _logits[last_bm.logits_indices[: int(padded_num_reqs)]]

            use_batched_scoring = (
                "_score_output_row" not in self.__dict__
                and type(self)._score_output_row is eSurgeRunner._score_output_row
            )
            if use_batched_scoring:
                window_payloads, window_metric_scores = self._score_output_window(
                    logits=_logits,
                    sampled_tokens=out_tokens_win,
                    token_ids_window_cpu=token_ids_window_cpu,
                    window_entries=window_entries,
                    requested_logprobs=requested_logprobs,
                    sampling_constraints=sampling_constraints,
                    padded_num_reqs=int(padded_num_reqs),
                )
                if window_payloads:
                    logprob_payloads.update(window_payloads)
            else:
                _, _, _metric_sharding = _align_logits_and_tokens_sharding(_logits, None)
                for row_pos, rid, req_state, _req_idx, seq_len, is_valid in window_entries:
                    if (
                        not is_valid
                        or req_state is None
                        or (rid not in requested_logprobs and not self.enable_sampler_metrics)
                    ):
                        continue
                    payload = self._score_output_row(
                        logits=_logits[row_pos : row_pos + 1],
                        sampled_tokens=out_tokens_win[row_pos : row_pos + 1],
                        history=token_ids_window_cpu[row_pos],
                        seq_len=int(seq_len),
                        sampling_params=req_state.sampling_params,
                        sampling_constraints=sampling_constraints,
                        row_pos=int(row_pos),
                    )
                    logprob_payloads[rid] = payload
                    if self.enable_sampler_metrics:
                        if window_metric_scores is None:
                            zeros = np.zeros((padded_num_reqs,), dtype=np.float32)
                            window_metric_scores = (
                                put_host_payload(
                                    zeros,
                                    _metric_sharding,
                                    host_payloads_replicated=getattr(self, "host_payloads_replicated", None),
                                )
                                if _metric_sharding is not None
                                else jnp.zeros((padded_num_reqs,), dtype=jnp.float32)
                            )
                        score_val = payload[1][0, 0]
                        if _metric_sharding is not None and getattr(score_val, "sharding", None) != _metric_sharding:
                            score_val = jax.device_put(score_val, _metric_sharding)
                        window_metric_scores = window_metric_scores.at[row_pos].set(score_val)

            if needs_async_output:
                copy_enqueue_start = time.time()
                out_tokens_len = int(out_tokens_win.shape[0])
                max_reqs = int(getattr(self, "max_num_reqs", padded_num_reqs))
                handoff_dev = out_tokens_win if out_tokens_len >= max_reqs else None
                tokens_for_host = out_tokens_win if out_tokens_len <= max_reqs else out_tokens_win[:padded_num_reqs]
                async_windows.append(
                    AsyncWindowResult(
                        req_ids=[rid for _, rid, *_rest in window_entries],
                        row_positions=[row_pos for row_pos, *_rest in window_entries],
                        sampled_token_ids=jax.copy_to_host_async(tokens_for_host),
                        valid_mask=[is_valid for *_, is_valid in window_entries],
                        token_logprobs=(
                            jax.copy_to_host_async(window_metric_scores) if window_metric_scores is not None else None
                        ),
                        device_handoff_token_ids=handoff_dev,
                    )
                )
                step_perf.async_copy_enqueue_time += time.time() - copy_enqueue_start
                step_perf.post_proc_time += time.time() - up_wtime
                start_index = next_start_index
                if self.drafter is None:
                    continue

            token_materialize_start = time.time()
            sampled_tokens_host: list[np.ndarray] = []

            def sampled_token_at(row: int, _tokens=out_tokens_win, _host=sampled_tokens_host) -> int:
                if not _host:
                    _host.append(np.asarray(_tokens))
                return int(_host[0][row])

            hidden_states_for_spec = _hidden_states
            hidden_layout = getattr(self.executor_manager, "last_hidden_layout", None)
            has_token_hidden_layout = hidden_layout != "requests"
            hidden_np_len = (
                int(getattr(hidden_states_for_spec, "shape", (0,))[0]) if hidden_states_for_spec is not None else 0
            )
            if self.drafter is not None and bool(getattr(self.drafter, "whole_block_draft", False)):
                self.spec.observe_window_hidden(
                    hidden_states_for_spec,
                    req_ids_window=req_ids_window,
                    scheduled_list=scheduled_list,
                    token_offsets=window_token_offsets,
                    start_positions=num_computed_tokens_window_cpu,
                    scheduled_spec=scheduler_output.scheduled_spec_decode_tokens,
                )
            logits_np = np.asarray(window_metric_scores) if window_metric_scores is not None else None
            step_perf.token_materialize_time += time.time() - token_materialize_start

            spec_commit_scheduled_list = [int(n) for n in scheduled_list]
            spec_window_needs_commit = False
            spec_window_requires_replay = False
            rng_after_verify = self.executor_manager.rng_key if spec_decode_active_window else None

            replay_common_kwargs = dict(
                pre_step_kv_pages=pre_step_kv_pages,
                num_computed_tokens_window_cpu=num_computed_tokens_window_cpu,
                recurrent_slot_indices_cpu=recurrent_slot_indices_cpu,
                padded_num_reqs=padded_num_reqs,
                token_ids_window_cpu=token_ids_window_cpu,
                temperature_window_cpu=temperature_window_cpu,
                top_p_window_cpu=top_p_window_cpu,
                top_k_window_cpu=top_k_window_cpu,
                min_p_window_cpu=min_p_window_cpu,
                frequency_penalties_window_cpu=frequency_penalties_window_cpu,
                presence_penalties_window_cpu=presence_penalties_window_cpu,
                repetition_penalties_window_cpu=repetition_penalties_window_cpu,
                page_table_window_cpu=page_table_window_cpu,
                page_table_window_version=page_table_window_version,
                mrope_position_ids_cpu=mrope_position_ids_cpu,
                prefill_embeds_cpu=prefill_embeds_cpu,
                prefill_embeds_mask_cpu=prefill_embeds_mask_cpu,
                visual_pos_masks_cpu=visual_pos_masks_cpu,
                deepstack_visual_embeds_cpu=deepstack_visual_embeds_cpu,
            )
            replay_prefix_sample = partial(
                self.spec.replay_prefix_sample,
                **replay_common_kwargs,
                window_row_indices_cpu=window_row_indices_cpu,
                num_tokens_static=num_tokens_static,
                window_token_offsets=window_token_offsets,
                total_scheduled=total_scheduled,
                rng_after_verify=rng_after_verify,
            )
            replay_prefix_sequential = partial(
                self.spec.replay_prefix_sequential,
                **replay_common_kwargs,
                window_row_indices_cpu=window_row_indices_cpu,
                rng_after_verify=rng_after_verify,
            )

            ctx = _SpecWindowCtx(
                hidden=hidden_states_for_spec,
                hidden_layout=hidden_layout,
                has_token_hidden=has_token_hidden_layout,
                hidden_len=hidden_np_len,
                token_offsets=window_token_offsets,
                total_scheduled=total_scheduled,
                padded_num_reqs=padded_num_reqs,
                num_computed=num_computed_tokens_window_cpu,
                token_ids=token_ids_window_cpu,
                scheduled_list=scheduled_list,
                scheduled_spec=scheduler_output.scheduled_spec_decode_tokens,
                window_entries=window_entries,
                single_ok=single_ok,
                step_allows_batch=step_allows_batch,
                first_window_pool_ok=first_window_pool_ok,
                whole_block_batch_ok=self.drafter is not None and self.spec.can_batch_whole_block_draft(),
                spec_token_ids_all=spec_token_ids_all,
                early_draft_batches=early_draft_batches,
                fused_draft_batches=fused_draft_batches,
                hidden_states_by_req=hidden_states_by_req,
                accepted_spec_tokens_by_req=accepted_spec_tokens_by_req,
                step_perf=step_perf,
                sampled_token_at=sampled_token_at,
                replay_prefix_sample=replay_prefix_sample,
                replay_prefix_sequential=replay_prefix_sequential,
            )
            self._run_batched_verify_and_early_draft(ctx, spec_decode_active=spec_decode_active_window)

            for row_pos, rid, req_state, req_idx, seq_len, is_valid in window_entries:
                if not is_valid:
                    sampled_token_ids_all.append([])
                    if spec_token_ids_all is not None:
                        spec_token_ids_all.append([])
                    continue

                scheduled_n = int(scheduled_list[row_pos])
                scheduled_spec_tokens = [int(t) for t in scheduler_output.scheduled_spec_decode_tokens.get(rid, [])]
                resolved_overlapped_bv = ctx.batched_verify_by_row.get(int(row_pos))
                has_scheduled_specs = (
                    self.drafter is not None
                    and bool(scheduled_spec_tokens)
                    and (
                        all(int(t) >= 0 for t in scheduled_spec_tokens)
                        or (resolved_overlapped_bv is not None and resolved_overlapped_bv.emitted is not None)
                    )
                    and self.spec.is_spec_request(req_state)
                )

                if has_scheduled_specs:
                    real_count = scheduled_n - len(scheduled_spec_tokens)
                    if req_state is None or req_idx is None or real_count <= 0:
                        sampled_token_ids_all.append([])
                        if spec_token_ids_all is not None:
                            spec_token_ids_all.append([])
                        continue

                    verify_meta = ctx.verify_meta_by_row.get(int(row_pos))
                    if verify_meta is None:
                        meta_start = time.time()
                        verify_meta = self.spec.build_verify_metadata(
                            request_id=rid,
                            row_pos=int(row_pos),
                            req_idx=int(req_idx),
                            start_pos=int(num_computed_tokens_window_cpu[row_pos]),
                            real_count=int(real_count),
                            scheduled_draft_tokens=scheduled_spec_tokens,
                            token_ids_window_cpu=token_ids_window_cpu,
                            token_offset=int(window_token_offsets[int(row_pos)]),
                        )
                        step_perf.spec_meta_time += time.time() - meta_start
                    draft_tokens_for_verify = verify_meta.buffer_draft_tokens
                    greedy_spec = self.spec.is_greedy_request(req_state)
                    want_output_scores = rid in requested_logprobs or self.enable_sampler_metrics
                    (
                        accepted,
                        corrected_token,
                        seed_hidden,
                        output_score_rows,
                        recurrent_state_advanced_by_suffix,
                        bv_emitted_override,
                        bv_known_len_override,
                    ) = self._verify_spec_row(
                        ctx,
                        row_pos=row_pos,
                        rid=rid,
                        req_state=req_state,
                        scheduled_n=scheduled_n,
                        real_count=real_count,
                        verify_meta=verify_meta,
                        greedy_spec=greedy_spec,
                        want_output_scores=want_output_scores,
                    )

                    emit_write_start = time.time()
                    emitted = (
                        list(bv_emitted_override)
                        if bv_emitted_override is not None
                        else ([int(t) for t in draft_tokens_for_verify[:accepted]] + [int(corrected_token)])
                    )
                    if want_output_scores:
                        emitted_array = jnp.asarray(emitted, dtype=jnp.int32)
                        output_log_probs = (
                            jnp.where(jnp.arange(_logits.shape[-1])[None, :] == emitted_array[:, None], 0.0, -jnp.inf)
                            if greedy_spec
                            else jnp.stack(output_score_rows[: len(emitted)])
                        )
                        logprob_payloads[rid] = tuple(
                            jax.copy_to_host_async(array)
                            for array in summarize_logprobs(
                                output_log_probs,
                                emitted_array,
                                num_logprobs=max(0, int(req_state.sampling_params.logprobs or 0)),
                            )
                        )
                        if self.enable_sampler_metrics:
                            token_logprobs[rid] = float(np.asarray(logprob_payloads[rid][1])[-1, 0])
                    host_emitted_by_out[len(sampled_token_ids_all)] = list(emitted)
                    sampled_token_ids_all.append(emitted)
                    if bv_known_len_override is not None:
                        known_len = int(bv_known_len_override)
                        emit_start = max(0, known_len - len(emitted))
                    else:
                        emit_start = int(num_computed_tokens_window_cpu[row_pos]) + real_count
                        known_len = emit_start + len(emitted)
                    self._write_emitted_to_buffer(req_idx, req_state, emit_start, emitted, known_len)
                    step_perf.spec_emit_write_time += time.time() - emit_write_start

                    self.spec.record_acceptance(rid, accepted=int(accepted), num_drafts=len(draft_tokens_for_verify))
                    seed_tok, seed_pos = int(emitted[-1]), max(0, int(known_len) - 2)
                    if str(rid) in ctx.early_draft_by_rid:
                        ctx.early_draft_by_rid[str(rid)] = (int(req_idx), int(known_len), len(spec_token_ids_all))
                        spec_token_ids_all.append([])
                    elif ctx.whole_block_batch_ok and spec_token_ids_all is not None:
                        ctx.pending_whole_block_drafts.append(
                            (
                                str(rid),
                                int(req_idx),
                                seed_tok,
                                seed_pos,
                                req_state,
                                int(known_len),
                                len(spec_token_ids_all),
                            )
                        )
                        spec_token_ids_all.append([])
                    elif self.spec.can_batch_draft(req_state) and step_allows_batch and spec_token_ids_all is not None:
                        pending_batched_drafts.append(
                            (
                                rid,
                                int(req_idx),
                                seed_tok,
                                seed_pos,
                                seed_hidden,
                                req_state,
                                int(known_len),
                                len(spec_token_ids_all),
                            )
                        )
                        spec_token_ids_all.append([])
                    else:
                        draft_start = time.time()
                        next_drafts = self.spec.draft_next(
                            req_id=rid,
                            seed_token=seed_tok,
                            seed_position=seed_pos,
                            seed_hidden=seed_hidden,
                            req_state=req_state,
                            row_pos=int(req_idx),
                        )
                        step_perf.spec_draft_time += time.time() - draft_start
                        self._write_drafts_to_buffer(req_idx, known_len, next_drafts)
                        if spec_token_ids_all is not None:
                            spec_token_ids_all.append(next_drafts)
                    if accepted_spec_tokens_by_req is not None:
                        accepted_spec_tokens_by_req[rid] = int(accepted)
                    if hidden_states_by_req is not None and seed_hidden is not None:
                        hidden_states_by_req[rid] = seed_hidden
                    self.spec_decode_num_drafts_accepted += int(accepted)
                    self.spec_decode_num_verify_steps += 1
                    spec_commit_scheduled_list[row_pos] = int(real_count + accepted)
                    spec_window_needs_commit = True
                    committed_candidate = not (self.spec.rolls_back_cache and not self.spec_decode_recurrent_candidates)
                    if (
                        self.spec_decode_recurrent_candidates
                        and int(real_count) > 0
                        and not recurrent_state_advanced_by_suffix
                    ):
                        commit_start = time.time()
                        committed_candidate = self.spec.queue_or_commit_recurrent_candidate_state(
                            req_id=str(rid),
                            row_pos=int(row_pos),
                            prefix_len=int(real_count + accepted),
                            defer=not bool(getattr(self.drafter, "requires_target_kv_cache", False)),
                        )
                        step_perf.spec_commit_time += time.time() - commit_start
                    if not committed_candidate and (
                        self.spec.recurrent_candidate_count() > 0
                        or (accepted < len(draft_tokens_for_verify) and self.spec.cache_replay_required())
                    ):
                        spec_window_requires_replay = True
                else:
                    tid = sampled_token_at(row_pos)
                    if req_state is not None and seq_len is not None:
                        self._write_emitted_to_buffer(req_idx, req_state, int(seq_len), [tid], int(seq_len) + 1)
                    host_emitted_by_out[len(sampled_token_ids_all)] = [tid]
                    sampled_token_ids_all.append([tid])

                    if spec_token_ids_all is not None:
                        next_drafts = (
                            self._emit_non_spec_draft(
                                ctx,
                                row_pos=row_pos,
                                rid=rid,
                                req_state=req_state,
                                req_idx=req_idx,
                                seq_len=seq_len,
                                tid=tid,
                                scheduled_n=scheduled_n,
                                spec_slot=len(spec_token_ids_all),
                            )
                            if (
                                self.drafter is not None
                                and req_state is not None
                                and req_idx is not None
                                and seq_len is not None
                                and self.spec.is_spec_request(req_state)
                            )
                            else []
                        )
                        spec_token_ids_all.append(next_drafts)

                if (
                    self.enable_sampler_metrics
                    and rid not in token_logprobs
                    and logits_np is not None
                    and row_pos < logits_np.shape[0]
                ):
                    token_logprobs[rid] = float(logits_np[row_pos])

            if ctx.first_window_seeds and spec_token_ids_all is not None:
                draft_start = time.time()
                early_draft_batches.append(
                    (
                        self.spec.begin_batched_draft(ctx.first_window_seeds, seed_hidden_matrix=hidden_states_for_spec),
                        ctx.first_window_by_rid,
                    )
                )
                step_perf.spec_draft_time += time.time() - draft_start

            if ctx.pending_whole_block_drafts and spec_token_ids_all is not None:
                draft_start = time.time()
                whole_drafts = self.spec.draft_whole_block_batched(
                    [(r, tok, pos, rs, idx) for (r, idx, tok, pos, rs, _kl, _si) in ctx.pending_whole_block_drafts]
                )
                for r, idx, _tok, _pos, _rs, kl, si in ctx.pending_whole_block_drafts:
                    next_drafts = whole_drafts.get(r, [])
                    self._write_drafts_to_buffer(idx, kl, next_drafts)
                    spec_token_ids_all[si] = next_drafts
                step_perf.spec_draft_time += time.time() - draft_start

            if spec_window_needs_commit and spec_window_requires_replay and pre_step_kv_pages is not None:
                commit_start = time.time()
                self.spec.commit_cache_replay(
                    **replay_common_kwargs,
                    commit_scheduled_list=spec_commit_scheduled_list,
                    window_row_indices=window_row_indices_cpu,
                    num_tokens_static_original=num_tokens_static,
                )
                if rng_after_verify is not None:
                    self.executor_manager.rng_key = rng_after_verify
                step_perf.spec_commit_time += time.time() - commit_start

            step_perf.post_proc_time += time.time() - up_wtime
            start_index = next_start_index

        self._apply_recurrent_snapshot_saves(scheduler_output)
        self._flush_deferred_draft_batches(
            early_draft_batches=early_draft_batches,
            fused_draft_batches=fused_draft_batches,
            pending_batched_drafts=pending_batched_drafts,
            spec_token_ids_all=spec_token_ids_all,
            step_perf=step_perf,
        )

        req_id_to_row_index = {
            rid: int(req_idx)
            for rid in req_ids_all
            if (req_idx := self.sequence_buffer.req_id_to_index.get(rid)) is not None
        }
        req_id_to_out_index = {rid: i for i, rid in enumerate(req_ids_all)}

        if not getattr(self, "_spec_recorded_this_step", False):
            self._record_plain_spec_out(async_windows)

        accepted_packed = getattr(self.spec, "last_spec_accepted", None)
        spec_carry = getattr(self, "_spec_carry", None)
        if accepted_packed is None and spec_carry is not None and getattr(self, "_spec_recorded_this_step", False):
            accepted_packed = spec_carry.spec_out[:, int(self.num_draft_tokens) + 1]
        if accepted_packed is not None and accepted_spec_tokens_by_req is not None:
            for rid, row in req_id_to_row_index.items():
                if 0 <= int(row) < len(accepted_packed) and int(accepted_packed[row]) >= 0:
                    accepted_spec_tokens_by_req[rid] = int(accepted_packed[row])

        output_common = dict(
            req_ids=req_ids_all,
            req_id_to_out_index=req_id_to_out_index,
            req_id_to_row_index=req_id_to_row_index,
            spec_token_ids=spec_token_ids_all,
            accepted_spec_tokens_by_req=accepted_spec_tokens_by_req,
            hidden_states_by_req=hidden_states_by_req,
        )
        final_output: ModelRunnerOutput | _AsyncExecutionHandle
        if needs_async_output:
            if host_emitted_by_out:
                request_seq_lens[:] = [entry for entry in request_seq_lens if entry[0] not in host_emitted_by_out]
                for out_idx in host_emitted_by_out:
                    if out_idx < len(sync_finalize_entries):
                        sync_finalize_entries[out_idx] = (None, None, None)
            if scheduler_output.async_scheduling:
                self._update_placeholder(discard_sampled_tokens_req_indices, request_seq_lens)
                async_request_seq_lens = list(request_seq_lens)
                async_pre_results = AsyncPreResults(windows=async_windows, request_seq_lens=async_request_seq_lens)
                self._pre_async_results = async_pre_results
            else:
                async_request_seq_lens, async_pre_results = [], None

            def _finalize_sync_runner_state(sampled_token_ids: list[list[int]]) -> None:
                for sampled_ids, (req_state, req_idx, seq_len) in zip(
                    sampled_token_ids, sync_finalize_entries, strict=False
                ):
                    if not sampled_ids or req_state is None or seq_len is None:
                        continue
                    tid = int(sampled_ids[-1])
                    if req_idx is not None and 0 <= seq_len < self.max_model_len:
                        self.sequence_buffer.token_ids[req_idx, seq_len] = tid
                    req_state.output_token_ids.append(tid)

            async_output = _AsyncExecutionHandle(
                model_runner_output=self._build_runner_output(
                    **output_common,
                    sampled_token_ids=[],
                    logprobs=None,
                    token_logprobs=None,
                    materialize_spec_views=False,
                ),
                windows=async_windows,
                host_rows=host_emitted_by_out,
                host_token_logprobs=token_logprobs,
                resolve_logprobs=partial(
                    _materialize_logprobs, req_ids_all, payloads=logprob_payloads, requested=requested_logprobs
                ),
                finalize=(
                    partial(
                        self._finalize_async_scheduler_runner_state,
                        request_seq_lens=async_request_seq_lens,
                        expected_pre_results=async_pre_results,
                    )
                    if scheduler_output.async_scheduling
                    else _finalize_sync_runner_state
                ),
            )
            if return_async_output:
                final_output = async_output
            else:
                token_materialize_start = time.time()
                final_output = async_output.get_output()
                step_perf.token_materialize_time += time.time() - token_materialize_start
                token_logprobs = final_output.token_logprobs or token_logprobs
        else:
            final_output = self._build_runner_output(
                **output_common,
                sampled_token_ids=sampled_token_ids_all,
                logprobs=_materialize_logprobs(req_ids_all, sampled_token_ids_all, logprob_payloads, requested_logprobs),
                token_logprobs=token_logprobs or None,
                materialize_spec_views=True,
            )

        metrics_start = time.time()
        metrics_collector = get_metrics_collector()
        if metrics_collector:
            metrics_collector.record_runner_metrics(
                execution_time=time.time() - execution_start_time,
                batch_size=len(req_ids_all),
                num_tokens=scheduler_output.total_num_scheduled_tokens,
            )
            metrics_collector.record_step_tokens(step_prefill_tokens, step_decode_tokens)
        metrics_time = time.time() - metrics_start

        self.log_it(
            step_perf.finalize(
                self.perf,
                scheduler_output=scheduler_output,
                num_reqs_all=len(req_ids_all),
                total_time=time.time() - execution_start_time,
                updating_states_time=updating_states_time,
                prev_async_time=prev_async_time,
                metrics_time=metrics_time,
                spec_suffix_time=self._spec_suffix_time_acc,
                spec_replay_time=self._spec_replay_time_acc,
            )
        )
        return final_output

    def execute_model(self, scheduler_output: SchedulerOutput) -> ModelRunnerOutput:
        """Execute scheduled requests synchronously and return a finalized :class:`ModelRunnerOutput`."""
        return typing.cast(ModelRunnerOutput, self._execute_model_impl(scheduler_output))

    def execute_model_async(self, scheduler_output: SchedulerOutput) -> _AsyncExecutionHandle:
        """Dispatch model work on the calling thread and defer host token materialization."""
        return typing.cast(_AsyncExecutionHandle, self._execute_model_impl(scheduler_output, return_async_output=True))

    def initialize_async_executor(self) -> None:
        """Retire any legacy background executor and use same-thread async execution handles."""
        if self._executor is not None:
            logger.debug("Shutting down legacy async executor")
            self._executor.shutdown(wait=True)
            self._executor = None
        logger.debug("Using same-thread async execution handles for overlap")

    def reset_state(self) -> None:
        """Clear all active requests, sequence buffers, slot pools, and pending async/spec state."""
        self.requests.clear()
        self.sequence_buffer.clear()
        if (slot_pool := getattr(self, "slot_pool", None)) is not None:
            slot_pool.reset()
        self._pre_async_results = None
        self._spec_carry = None
        self._spec_recorded_this_step = False
        if hasattr(self, "_pending_spec_recurrent_commit_by_req"):
            self._pending_spec_recurrent_commit_by_req.clear()
        if hasattr(self, "_spec_recurrent_commit_cpu"):
            self._spec_recurrent_commit_cpu.fill(0)
        if (em := getattr(self, "executor_manager", None)) is not None:
            em.last_batch_metadata = None
            em.last_spec_window_delta = None
            _reset_executor_recurrent_state(em, zero_base_fallback=True)
        if (spec := getattr(self, "spec", None)) is not None:
            spec.on_reset()

    def wait_for_execution(self, future: Future | _AsyncExecutionHandle) -> ModelRunnerOutput:
        """Wait for an async handle or future to complete and return its :class:`ModelRunnerOutput`."""
        return future.get_output() if isinstance(future, _AsyncExecutionHandle) else future.result()

    def shutdown(self) -> None:
        """Shut down any legacy thread executor and forward shutdown to the executor manager."""
        self._side_input_provider = None
        if getattr(self, "_executor", None) is not None:
            logger.debug("Shutting down async executor")
            self._executor.shutdown(wait=True)
            self._executor = None
        if getattr(self, "executor_manager", None) is not None:
            self.executor_manager.shutdown()

    def close(self) -> None:
        """Terminal, idempotent teardown releasing drafter, VLM, executor, and model references."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        if getattr(self, "requests", None) is not None and getattr(self, "sequence_buffer", None) is not None:
            _safe_close_step("reset_state", self.reset_state)
        if getattr(self, "executor_manager", None) is not None:
            _safe_close_step("destroy_kv_cache", self.destroy_kv_cache)
            if getattr(self, "model", None) is not None:
                _safe_close_step("release_model_state", lambda: self.release_model_state(clear_compiled_cache=True))
        _safe_close_step("shutdown", self.shutdown)
        if (spec := getattr(self, "spec", None)) is not None:
            if callable(getattr(spec, "close", None)):
                _safe_close_step("spec.close", spec.close)
            else:
                for attr in ("drafter", "_runner"):
                    if hasattr(spec, attr):
                        setattr(spec, attr, None)
            self.spec = None
        if (drafter := getattr(self, "drafter", None)) is not None:
            if callable(release_target := getattr(drafter, "release_target_model", None)):
                _safe_close_step("drafter.release_target_model", release_target)
            self.drafter = None
        if (vlm := getattr(self, "vlm", None)) is not None:
            if callable(getattr(vlm, "close", None)):
                vlm.close()
            elif hasattr(vlm, "model_getter"):
                vlm.model_getter = None
            self.vlm = None
        if (em := getattr(self, "executor_manager", None)) is not None:
            if callable(getattr(em, "close", None)):
                _safe_close_step("executor_manager.close", em.close)
            self.executor_manager = None
        for attr in ("_state_sync", "_side_input_provider", "_side_input_tokenizer_state", "model"):
            if attr != "_state_sync" or hasattr(self, attr):
                setattr(self, attr, None)
