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

"""Pipeline-parallel decode microbatching (wavefront execution) for eSurge."""

from __future__ import annotations

import logging
import time
import typing as tp
from functools import partial

import jax
import numpy
from eformer.loggings import get_logger
from ejkernel.ops import forward_autotune_only  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp

from easydel.caching import HybridCache
from easydel.infra.sharding import replicate_on_array_mesh

from ..async_types import DeviceInputTokenHandoff
from ..execution_types import BatchMetadata, CacheGroupInputs
from .sampler_executor import _get_padded_num_reqs_with_upper_limit

if tp.TYPE_CHECKING:
    from ..execution_manager import ExecutionManager

logger = get_logger("eSurge-PipelineMicrobatch")


class _PipelineMicrobatchScratchSlot(tp.TypedDict):
    """Reusable host buffers for one PP decode microbatch."""

    scheduled: numpy.ndarray
    active: numpy.ndarray
    token_ids: numpy.ndarray
    num_computed: numpy.ndarray
    temperature: numpy.ndarray
    top_p: numpy.ndarray
    top_k: numpy.ndarray
    min_p: numpy.ndarray
    frequency: numpy.ndarray
    presence: numpy.ndarray
    repetition: numpy.ndarray
    page_table: numpy.ndarray
    prev_count: int


# Ordered scratch field spec: (slot_key, kwarg_name, neutral_fill, clear_tail_only)
_SCRATCH_FIELDS: tuple[tuple[str, str, int | float | bool, bool], ...] = (
    ("scheduled", "scheduled_full_cpu", 0, False),
    ("active", "active_mask_full_cpu", False, False),
    ("token_ids", "token_ids_cpu", 0, True),
    ("num_computed", "num_computed_tokens_cpu", 0, False),
    ("temperature", "temperature_cpu", 1.0, False),
    ("top_p", "top_p_cpu", 1.0, False),
    ("top_k", "top_k_cpu", 0, False),
    ("min_p", "min_p_cpu", 0.0, False),
    ("frequency", "frequency_penalties_cpu", 0.0, False),
    ("presence", "presence_penalties_cpu", 0.0, False),
    ("repetition", "repetition_penalties_cpu", 1.0, False),
    ("page_table", "page_table_cpu", 0, True),
)

# Maps sample_tokens() keyword names to manager-exposed compact scratch buffer attributes.
_COMPACT_SAMPLER_ATTR_MAP: tuple[tuple[str, str], ...] = (
    ("gather_positions_cpu", "_sampler_gather_positions_cpu"),
    ("sampling_seeds_cpu", "_sampler_sampling_seeds_cpu"),
    ("scatter_positions_cpu", "_sampler_scatter_positions_cpu"),
    ("compact_window_row_indices_cpu", "_sampler_window_row_indices_cpu"),
    ("compact_scheduled_cpu", "_sampler_scheduled_cpu"),
    ("compact_seq_lens_cpu", "_sampler_seq_lens_cpu"),
    ("compact_active_mask_cpu", "_sampler_active_mask_cpu"),
    ("compact_temperature_cpu", "_sampler_temperature_cpu"),
    ("compact_top_p_cpu", "_sampler_top_p_cpu"),
    ("compact_top_k_cpu", "_sampler_top_k_cpu"),
    ("compact_min_p_cpu", "_sampler_min_p_cpu"),
    ("compact_frequency_penalties_cpu", "_sampler_frequency_penalties_cpu"),
    ("compact_presence_penalties_cpu", "_sampler_presence_penalties_cpu"),
    ("compact_repetition_penalties_cpu", "_sampler_repetition_penalties_cpu"),
)

_PipelineExecuteResult = tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, dict[str, tp.Any]]
_ScratchTuple = tuple[numpy.ndarray, ...]


@partial(jax.jit, static_argnames=("padded_num_reqs",))
def _combine_pipeline_hidden_parts(
    hidden_parts: tuple[jax.Array, ...],
    logits_index_parts: tuple[jax.Array, ...],
    position_parts: tuple[jax.Array, ...],
    *,
    padded_num_reqs: int,
) -> jax.Array:
    """Scatter per-microbatch gathered hidden rows back into a ``[padded_num_reqs, hidden]`` array."""
    with jax.named_scope("easydel/esurge/pp_hidden_parts/combine"):
        hidden = hidden_parts[0]
        combined = jnp.zeros((int(padded_num_reqs), int(hidden.shape[-1])), dtype=hidden.dtype)
        for part_hidden, part_indices, part_positions in zip(
            hidden_parts, logits_index_parts, position_parts, strict=True
        ):
            combined = combined.at[part_positions].set(part_hidden[part_indices])
        return combined


@jax.jit
def _window_handoff_positions(input_positions, count, offset, token_start, token_count):
    """Mask live sparse handoff slots to ``[token_start, token_start + token_count)`` and rebase to 0."""
    slots = jnp.arange(input_positions.shape[0], dtype=jnp.int32)
    live = (slots >= offset) & (slots < offset + count)
    live &= (input_positions >= token_start) & (input_positions < token_start + token_count)
    return jnp.where(live, input_positions - token_start, -1)


class PipelineMicrobatchExecutor:
    """SpectraX PP decode-wavefront executor driven by :class:`ExecutionManager`."""

    supports_cache_groups = True

    @staticmethod
    def _window_cache_groups(
        groups: tuple[CacheGroupInputs, ...], chunk: numpy.ndarray, capacity: int
    ) -> tuple[CacheGroupInputs, ...]:
        """Window and pad every cache-group leaf together, preserving pool-local versions."""
        windowed = []
        count = len(chunk)
        for group in groups:
            selected = group.for_rows(chunk)
            table = numpy.zeros((capacity, selected.page_table_cpu.shape[1]), dtype=selected.page_table_cpu.dtype)
            table[:count] = selected.page_table_cpu
            progress = None
            if selected.num_computed_tokens_cpu is not None:
                progress = numpy.zeros((capacity,), dtype=selected.num_computed_tokens_cpu.dtype)
                progress[:count] = selected.num_computed_tokens_cpu
            windowed.append(
                CacheGroupInputs(
                    page_table_cpu=table,
                    page_table_version=selected.page_table_version,
                    window_identity=selected.window_identity + (-1,) * (capacity - count),
                    num_computed_tokens_cpu=progress,
                )
            )
        return tuple(windowed)

    def __init__(self, manager: "ExecutionManager") -> None:
        """Bind the owning manager and initialize scratch/index caches."""
        self._manager = manager
        self._pipeline_microbatch_scratch: list[_PipelineMicrobatchScratchSlot] = []
        self._pipeline_microbatch_scratch_signature: tuple[tuple[tuple[int, ...], str], ...] | None = None
        self._pipeline_logits_index_cache: dict[tuple[int, str], jax.Array] = {}
        self._pipeline_handoff_scalar_cache: dict[tuple[int, int], tuple[jax.Array, jax.Array]] = {}

    def clear_cache(self) -> None:
        """Drop CPU scratch slots and cached device index/scalar buffers."""
        self._pipeline_microbatch_scratch.clear()
        self._pipeline_microbatch_scratch_signature = None
        self._pipeline_logits_index_cache.clear()
        self._pipeline_handoff_scalar_cache.clear()

    def close(self) -> None:
        """Drop caches and break the back-reference to the owning manager."""
        self.clear_cache()
        self._manager = None

    @staticmethod
    def _skip(reason: str, **ctx: tp.Any) -> None:
        """Log why PP wavefront execution was skipped (at DEBUG level) and return ``None``."""
        if logger.level <= logging.DEBUG:
            extra = " ".join(f"{k}={v}" for k, v in ctx.items())
            logger.debug("[pp-mb-skip] %s", f"{reason} {extra}".rstrip())
        return None

    def _get_pipeline_handoff_scalars(self, *, offset: int, count: int) -> tuple[jax.Array, jax.Array]:
        """Return cached device int32 scalars ``(offset, count)`` for a PP handoff span."""
        key = (int(offset), int(count))
        cached = self._pipeline_handoff_scalar_cache.get(key)
        if cached is None:
            cached = (
                jax.device_put(numpy.asarray(key[0], dtype=numpy.int32), self._manager._empty_sharding),
                jax.device_put(numpy.asarray(key[1], dtype=numpy.int32), self._manager._empty_sharding),
            )
            self._pipeline_handoff_scalar_cache[key] = cached
        return cached

    def _ensure_pipeline_microbatch_scratch(
        self,
        count: int,
        *,
        scheduled_full_cpu: numpy.ndarray,
        active_mask_full_cpu: numpy.ndarray,
        token_ids_cpu: numpy.ndarray,
        num_computed_tokens_cpu: numpy.ndarray,
        temperature_cpu: numpy.ndarray,
        top_p_cpu: numpy.ndarray,
        top_k_cpu: numpy.ndarray,
        min_p_cpu: numpy.ndarray,
        frequency_penalties_cpu: numpy.ndarray,
        presence_penalties_cpu: numpy.ndarray,
        repetition_penalties_cpu: numpy.ndarray,
        page_table_cpu: numpy.ndarray,
    ) -> list[_PipelineMicrobatchScratchSlot]:
        """Return reusable CPU scratch slots matching the current window shapes/dtypes."""
        srcs = locals()
        signature = tuple((tuple(srcs[kw].shape), str(srcs[kw].dtype)) for _, kw, _, _ in _SCRATCH_FIELDS)
        if self._pipeline_microbatch_scratch_signature != signature:
            self._pipeline_microbatch_scratch = []
            self._pipeline_microbatch_scratch_signature = signature
        while len(self._pipeline_microbatch_scratch) < int(count):
            slot: dict[str, tp.Any] = {
                key: (numpy.ones_like(srcs[kw]) if fill == 1.0 else numpy.zeros_like(srcs[kw]))
                for key, kw, fill, _ in _SCRATCH_FIELDS
            }
            slot["prev_count"] = 0
            self._pipeline_microbatch_scratch.append(tp.cast(_PipelineMicrobatchScratchSlot, slot))
        return self._pipeline_microbatch_scratch[: int(count)]

    @staticmethod
    def _populate_pipeline_microbatch_scratch(
        slot: _PipelineMicrobatchScratchSlot,
        *,
        chunk: numpy.ndarray,
        scheduled_full_cpu: numpy.ndarray,
        token_ids_cpu: numpy.ndarray,
        num_computed_tokens_cpu: numpy.ndarray,
        temperature_cpu: numpy.ndarray,
        top_p_cpu: numpy.ndarray,
        top_k_cpu: numpy.ndarray,
        min_p_cpu: numpy.ndarray,
        frequency_penalties_cpu: numpy.ndarray,
        presence_penalties_cpu: numpy.ndarray,
        repetition_penalties_cpu: numpy.ndarray,
        page_table_cpu: numpy.ndarray,
    ) -> _ScratchTuple:
        """Populate one scratch slot with rows ``chunk``, clearing any stale tail from previous uses."""
        srcs = locals()
        real_count = len(chunk)
        prev_count = int(slot["prev_count"])
        clear_count = max(prev_count, real_count)

        for key, kw, fill, tail_only in _SCRATCH_FIELDS:
            buf = slot[key]
            if tail_only:
                if prev_count > real_count:
                    buf[real_count:prev_count] = fill
            elif clear_count:
                buf[:clear_count] = fill
            if real_count:
                buf[:real_count] = True if key == "active" else srcs[kw][chunk]

        slot["prev_count"] = real_count
        return tuple(slot[key] for key, _, _, _ in _SCRATCH_FIELDS)  # type: ignore[return-value]

    def _get_pipeline_logits_indices(self, count: int, like: jax.Array) -> jax.Array:
        """Return cached decode logits indices ``arange(count)`` placed like ``like``."""
        key = (int(count), repr(like.sharding))
        cached = self._pipeline_logits_index_cache.get(key)
        if cached is None:
            cached = replicate_on_array_mesh(jnp.arange(key[0], dtype=jnp.int32), like)
            self._pipeline_logits_index_cache[key] = cached
        return cached

    @staticmethod
    def _use_pipeline_microbatching(
        *,
        active_count: int,
        num_stages: int,
        microbatch_count: int,
        microbatch_req_count: int,
        min_token_bucket: int,
        has_compiled_handoff: bool,
    ) -> bool:
        """Return whether active decode rows are sufficient to fill a PP wavefront."""
        if int(active_count) < int(num_stages) or int(microbatch_count) < int(num_stages):
            return False
        if bool(has_compiled_handoff):
            return int(microbatch_req_count) >= 1
        return int(microbatch_req_count) >= max(1, int(min_token_bucket))

    @staticmethod
    def _resolve_pipeline_microbatch_shape(
        *,
        active_count: int,
        num_stages: int,
        pp_microbatch_count: int | str | None,
        pp_microbatch_size: int | str | None,
    ) -> tuple[int, int] | None:
        """Resolve ``(microbatch_count, rows_per_microbatch)`` or ``None`` if disabled."""

        def _policy_value(value: int | str | None) -> int | str | None:
            if value is None:
                return None
            if isinstance(value, str):
                lowered = value.strip().lower()
                if lowered == "auto":
                    return "auto"
                if lowered in {"none", "off", "disable", "disabled"}:
                    return None
                value = int(lowered)
            value = int(value)
            return None if value == 0 else value

        active_count, num_stages = int(active_count), int(num_stages)
        pp_microbatch_count = _policy_value(pp_microbatch_count)
        pp_microbatch_size = _policy_value(pp_microbatch_size)
        if active_count <= 0 or num_stages <= 0 or pp_microbatch_count is None or pp_microbatch_size is None:
            return None

        count_is_auto, size_is_auto = pp_microbatch_count == "auto", pp_microbatch_size == "auto"
        if not count_is_auto and not size_is_auto:
            raise ValueError("Only one of pp_microbatch_count or pp_microbatch_size may be a positive integer.")

        if not size_is_auto:
            rows = max(1, int(pp_microbatch_size))
            count = (active_count + rows - 1) // rows
        else:
            count = (
                min(num_stages, active_count) if count_is_auto else max(1, min(int(pp_microbatch_count), active_count))
            )
            rows = (active_count + count - 1) // count
        return int(count), int(rows)

    def try_execute(
        self,
        *,
        num_tokens: int,
        scheduled_full_cpu: numpy.ndarray,
        active_mask_full_cpu: numpy.ndarray,
        window_row_indices_cpu: numpy.ndarray,
        input_ids_buf: jax.Array,
        position_ids_buf: jax.Array,
        padded_num_reqs: int,
        req_num_tokens_full_cpu: numpy.ndarray,
        token_ids_cpu: numpy.ndarray,
        num_computed_tokens_cpu: numpy.ndarray,
        temperature_cpu: numpy.ndarray,
        top_p_cpu: numpy.ndarray,
        top_k_cpu: numpy.ndarray,
        min_p_cpu: numpy.ndarray,
        frequency_penalties_cpu: numpy.ndarray,
        presence_penalties_cpu: numpy.ndarray,
        repetition_penalties_cpu: numpy.ndarray,
        page_table_cpu: numpy.ndarray,
        mrope_position_ids_cpu: numpy.ndarray | None,
        prefill_embeds_cpu: numpy.ndarray | None,
        prefill_embeds_mask_cpu: numpy.ndarray | None,
        visual_pos_masks_cpu: numpy.ndarray | None,
        deepstack_visual_embeds_cpu: list[numpy.ndarray] | None,
        pixel_values: numpy.ndarray | None,
        image_grid_thw: numpy.ndarray | None,
        pixel_values_videos: numpy.ndarray | None,
        video_grid_thw: numpy.ndarray | None,
        device_token_handoff: DeviceInputTokenHandoff | None,
        wait_for_outputs: bool,
        cache_group_inputs: tuple[CacheGroupInputs, ...] = (),
    ) -> _PipelineExecuteResult | None:
        """Run decode-only microbatches as a SpectraX PP wavefront, or return ``None`` to fall back."""
        mgr = self._manager
        model_executor = mgr._model_executor
        pipeline_plan = model_executor.pipeline_plan
        if pipeline_plan is None or not pipeline_plan.is_enabled or model_executor.pipeline_runtime is None:
            return self._skip("plan_disabled")
        kv_pages = getattr(mgr, "kv_pages", None)
        if isinstance(kv_pages, HybridCache):
            from ..execution_manager import _recurrent_leaf_entries

            if _recurrent_leaf_entries(getattr(kv_pages, "views", ())):
                return self._skip("recurrent_views")
        if int(getattr(model_executor, "full_hidden_state_max_tokens", 0) or 0) > 0:
            return self._skip("full_hidden_state_required")
        if any(
            x is not None
            for x in (
                mrope_position_ids_cpu,
                prefill_embeds_cpu,
                prefill_embeds_mask_cpu,
                visual_pos_masks_cpu,
                deepstack_visual_embeds_cpu,
                pixel_values,
                image_grid_thw,
                pixel_values_videos,
                video_grid_thw,
            )
        ):
            return self._skip("multimodal_inputs")

        active_window = numpy.asarray(active_mask_full_cpu[:padded_num_reqs], dtype=numpy.bool_)
        scheduled_window = numpy.asarray(scheduled_full_cpu[:padded_num_reqs], dtype=numpy.int32)
        active_positions = numpy.flatnonzero(active_window & (scheduled_window > 0))
        active_count = int(active_positions.size)
        if active_count < 2:
            return self._skip("active_count<2", active_count=active_count)
        if not numpy.all(scheduled_window[active_positions] == 1):
            return self._skip("not_decode_only")

        num_stages = len(pipeline_plan.stage_meshes)
        if num_stages < 2:
            return self._skip("num_stages<2", num_stages=num_stages)
        microbatch_shape = self._resolve_pipeline_microbatch_shape(
            active_count=active_count,
            num_stages=num_stages,
            pp_microbatch_count=mgr.pp_microbatch_count,
            pp_microbatch_size=mgr.pp_microbatch_size,
        )
        if microbatch_shape is None:
            return self._skip(
                "microbatch_shape_disabled",
                pp_microbatch_count=mgr.pp_microbatch_count,
                pp_microbatch_size=mgr.pp_microbatch_size,
            )
        microbatch_count, microbatch_req_count = microbatch_shape
        if not self._use_pipeline_microbatching(
            active_count=active_count,
            num_stages=num_stages,
            microbatch_count=microbatch_count,
            microbatch_req_count=microbatch_req_count,
            min_token_bucket=int(mgr.min_input_pad),
            has_compiled_handoff=device_token_handoff is not None,
        ):
            return self._skip(
                "use_microbatching=False",
                active_count=active_count,
                num_stages=num_stages,
                microbatch_count=microbatch_count,
                microbatch_req_count=microbatch_req_count,
                min_input_pad=int(mgr.min_input_pad),
                has_handoff=device_token_handoff is not None,
            )

        microbatch_padded_reqs = _get_padded_num_reqs_with_upper_limit(
            microbatch_req_count, upper_limit=int(padded_num_reqs), min_input_pad=int(mgr.min_input_pad)
        )
        token_paddings = mgr._model_num_tokens_paddings
        if token_paddings:
            candidates = [int(x) for x in token_paddings if int(x) >= int(microbatch_req_count)]
            if not candidates:
                return self._skip(
                    "no_token_bucket", microbatch_req_count=microbatch_req_count, token_paddings=list(token_paddings)
                )
            microbatch_num_tokens = min(candidates)
        else:
            microbatch_num_tokens = max(int(num_tokens), int(microbatch_req_count), int(mgr.min_input_pad))
        if not mgr._has_backbone_variant(microbatch_num_tokens, use_pipeline_runtime=True):
            return self._skip(
                "no_pp_backbone_variant",
                microbatch_num_tokens=microbatch_num_tokens,
                microbatch_req_count=microbatch_req_count,
            )
        if not model_executor.has_lm_head(padded_num_reqs):
            return self._skip("no_lm_head", padded_num_reqs=padded_num_reqs)

        start_prep = time.time()
        chunks = [active_positions[i : i + microbatch_req_count] for i in range(0, active_count, microbatch_req_count)]
        if len(chunks) < 2:
            return self._skip("chunks<2", num_chunks=len(chunks), microbatch_req_count=microbatch_req_count)

        loc = locals()
        window_arrays = {kw: loc[kw] for _, kw, _, _ in _SCRATCH_FIELDS}
        populate_arrays = {kw: loc[kw] for key, kw, _, _ in _SCRATCH_FIELDS if key != "active"}
        scratch_slots = self._ensure_pipeline_microbatch_scratch(len(chunks), **window_arrays)

        input_batches: list[tuple[tp.Any, tp.Any, tp.Any, BatchMetadata]] = []
        metadata_batches: list[BatchMetadata] = []
        original_positions: list[numpy.ndarray] = []
        prep_stats_accum: dict[str, float] = {}
        microbatch_scratch_time = microbatch_metadata_time = microbatch_handoff_time = 0.0

        token_offset = 0
        for chunk, scratch_slot in zip(chunks, scratch_slots, strict=True):
            scratch_start = time.time()
            mb_values = self._populate_pipeline_microbatch_scratch(scratch_slot, chunk=chunk, **populate_arrays)
            mb_kwargs = {kw: val for (_, kw, _, _), val in zip(_SCRATCH_FIELDS, mb_values, strict=True)}
            microbatch_scratch_time += time.time() - scratch_start

            metadata_start = time.time()
            group_kwargs: dict[str, tp.Any] = {}
            prepare = mgr._batch_preparer.prepare_batch_metadata
            if cache_group_inputs:
                prepare = mgr.prepare_batch_metadata
                group_kwargs["cache_group_inputs"] = self._window_cache_groups(
                    cache_group_inputs, chunk, int(mb_kwargs["token_ids_cpu"].shape[0])
                )
            batch_metadata, input_ids_buf, position_ids_buf, _sched_dev, _act_dev = prepare(
                num_tokens_static=microbatch_num_tokens,
                input_ids_buf=input_ids_buf,
                position_ids_buf=position_ids_buf,
                page_table_version=None,
                padded_num_reqs_in=microbatch_padded_reqs,
                **mb_kwargs,
                **group_kwargs,
            )
            microbatch_metadata_time += time.time() - metadata_start

            local_count = int(chunk.shape[0])
            if device_token_handoff is not None and local_count > 0:
                handoff_start = time.time()
                handoff_offset_dev, handoff_count_dev = self._get_pipeline_handoff_scalars(
                    offset=0, count=int(device_token_handoff.input_positions.shape[0])
                )
                original_offset = (
                    handoff_offset_dev if device_token_handoff.offset is None else device_token_handoff.offset
                )
                local_handoff = DeviceInputTokenHandoff(
                    input_positions=_window_handoff_positions(
                        device_token_handoff.input_positions,
                        device_token_handoff.count,
                        original_offset,
                        token_offset,
                        local_count,
                    ),
                    token_ids=device_token_handoff.token_ids,
                    count=handoff_count_dev,
                    offset=handoff_offset_dev,
                )
                batch_metadata = mgr._apply_device_token_handoff(batch_metadata, local_handoff)
                microbatch_handoff_time += time.time() - handoff_start
            token_offset += local_count
            for key, value in mgr._batch_preparer.last_prep_stats.items():
                prep_stats_accum[key] = prep_stats_accum.get(key, 0.0) + float(value)

            input_batches.append((mgr.graphstate, mgr.graphother, mgr.kv_pages, batch_metadata))
            metadata_batches.append(batch_metadata)
            original_positions.append(numpy.asarray(chunk, dtype=numpy.int32))

        sampler_window_start = time.time()
        sampler_window_kwargs = {
            kw: loc[kw] for key, kw, _, _ in _SCRATCH_FIELDS if key not in ("token_ids", "page_table")
        }
        sampler_num_reqs, sampler_padded_num_reqs, sampler_total_tokens = mgr._prepare_compact_sampler_window(
            padded_num_reqs=padded_num_reqs,
            window_row_indices_cpu=window_row_indices_cpu,
            **sampler_window_kwargs,
        )
        sampler_window_time = time.time() - sampler_window_start
        compact_sampler_kwargs = {kw: getattr(mgr, attr).copy() for kw, attr in _COMPACT_SAMPLER_ATTR_MAP}
        need_penalties = bool(
            numpy.any(frequency_penalties_cpu[:padded_num_reqs] != 0.0)
            or numpy.any(presence_penalties_cpu[:padded_num_reqs] != 0.0)
            or numpy.any(repetition_penalties_cpu[:padded_num_reqs] != 1.0)
        )
        ensure_start = time.time()
        mgr._require_precompiled_variants(
            num_tokens=microbatch_num_tokens,
            padded_num_reqs=padded_num_reqs,
            sampler_padded_num_reqs=sampler_padded_num_reqs,
            use_pipeline_runtime=True,
        )
        ensure_variants_time = time.time() - ensure_start
        prep_took = time.time() - start_prep

        start_backbone = time.time()
        with forward_autotune_only():
            backbone_outputs_list = model_executor.execute_backbones_many(
                num_tokens=microbatch_num_tokens, input_batches=input_batches
            )
        mgr.kv_pages = backbone_outputs_list[-1].kv_pages
        backbone_took = time.time() - start_backbone

        start_combine = time.time()
        hidden_parts: list[jax.Array] = []
        logits_index_parts: list[jax.Array] = []
        position_parts: list[jax.Array] = []
        positions_are_prefix = bool(
            active_count <= int(padded_num_reqs)
            and active_positions.shape[0] == active_count
            and numpy.array_equal(active_positions, numpy.arange(active_count, dtype=active_positions.dtype))
        )
        for metadata, backbone_out, positions in zip(
            metadata_batches, backbone_outputs_list, original_positions, strict=True
        ):
            local_count = int(positions.shape[0])
            logits_indices = (
                self._get_pipeline_logits_indices(local_count, backbone_out.hidden_states)
                if positions_are_prefix
                else replicate_on_array_mesh(metadata.logits_indices[:local_count], backbone_out.hidden_states)
            )
            hidden_parts.append(backbone_out.hidden_states)
            logits_index_parts.append(logits_indices)
            if not positions_are_prefix:
                position_parts.append(
                    replicate_on_array_mesh(jnp.asarray(positions, dtype=jnp.int32), backbone_out.hidden_states)
                )

        combined_hidden = (
            None
            if positions_are_prefix
            else _combine_pipeline_hidden_parts(
                tuple(hidden_parts),
                tuple(logits_index_parts),
                tuple(position_parts),
                padded_num_reqs=int(padded_num_reqs),
            )
        )
        combine_took = time.time() - start_combine

        start_lm_head = time.time()
        if positions_are_prefix:
            part_rows = tuple(int(positions.shape[0]) for positions in original_positions)
            part_token_shapes = tuple(int(part.shape[0]) for part in hidden_parts)
            get_pp_lm_head = model_executor.get_pipeline_lm_head
            try:
                lm_head_fn = get_pp_lm_head(
                    padded_num_reqs=padded_num_reqs, part_rows=part_rows, part_token_shapes=part_token_shapes
                )
            except TypeError as exc:
                if "part_token_shapes" not in str(exc):
                    raise
                lm_head_fn = get_pp_lm_head(padded_num_reqs=padded_num_reqs, part_rows=part_rows)
            logits = lm_head_fn(mgr.graphstate, mgr.graphother, tuple(hidden_parts), tuple(logits_index_parts))
        else:
            combined_hidden = model_executor._place_lm_head_hidden(combined_hidden)
            logits = model_executor.get_lm_head(padded_num_reqs=padded_num_reqs)(
                mgr.graphstate, mgr.graphother, combined_hidden
            )
        lm_head_took = time.time() - start_lm_head

        start_sampler = time.time()
        rng_key_out, out_tokens_full, valid_mask_full, token_counts_out = mgr.sample_tokens(
            num_tokens=num_tokens,
            padded_num_reqs=padded_num_reqs,
            sampler_padded_num_reqs=sampler_padded_num_reqs,
            sampler_num_reqs=sampler_num_reqs,
            sampler_total_tokens=sampler_total_tokens,
            req_num_tokens_full_cpu=req_num_tokens_full_cpu,
            logits=logits,
            rng_key=mgr.rng_key,
            need_penalties=need_penalties,
            **compact_sampler_kwargs,
        )
        mgr.rng_key = rng_key_out
        mgr._sampler_token_counts = token_counts_out
        mgr._last_model_request_bucket = int(padded_num_reqs)
        mgr.last_batch_metadata = metadata_batches[-1]
        mgr.last_spec_window_delta = None
        sampler_enqueue_took = time.time() - start_sampler
        exec_took = backbone_took + combine_took + lm_head_took + sampler_enqueue_took

        if wait_for_outputs:
            jax.block_until_ready(logits)
            start_sample = time.time()
            jax.block_until_ready(out_tokens_full)
            sample_took = time.time() - start_sample
        else:
            sample_took = 0.0

        metrics = {
            "exec_time": exec_took,
            "sample_time": sample_took,
            "prep_time": prep_took,
            "execute_overhead_time": 0.0,
            "buckets_processed": int(microbatch_num_tokens) * len(chunks),
            "token_bucket": int(microbatch_num_tokens),
            "padded_num_reqs": int(microbatch_padded_reqs),
            "sampler_padded_num_reqs": int(sampler_padded_num_reqs),
            "sampler_num_reqs": int(active_count),
            "pp_microbatches": len(chunks),
            "pp_backbone_time": backbone_took,
            "pp_combine_time": combine_took,
            "pp_lm_head_time": lm_head_took,
            "pp_sampler_enqueue_time": sampler_enqueue_took,
            "pp_microbatch_scratch_time": microbatch_scratch_time,
            "pp_microbatch_metadata_time": microbatch_metadata_time,
            "pp_microbatch_handoff_time": microbatch_handoff_time,
            "pp_sampler_window_time": sampler_window_time,
            "pp_ensure_variants_time": ensure_variants_time,
            **model_executor.last_pipeline_stats(),
            **prep_stats_accum,
        }
        return (
            out_tokens_full,
            valid_mask_full,
            input_ids_buf,
            position_ids_buf,
            backbone_outputs_list[-1].hidden_states,
            logits,
            metrics,
        )
