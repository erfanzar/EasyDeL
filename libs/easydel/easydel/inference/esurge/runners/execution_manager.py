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

"""Execution manager orchestrating batch prep, model steps, sampling, and recurrent slot maintenance."""

from __future__ import annotations

import time
import typing
import typing as tp
from functools import lru_cache, partial

import jax
import numpy
import spectrax as spx
from eformer.loggings import get_logger
from ejkernel.ops import forward_autotune_only  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec

from easydel.axis import resolve_attention_data_parallel_axis
from easydel.caching import (
    HybridCache,
    KDACacheView,
    ParallelHybridCacheView,
    RaggedPagesCache,
    RaggedPagesCacheConfig,
    RecurrentCacheView,
    UnifiedAttentionCache,
    UnifiedAttentionCacheConfig,
)
from easydel.inference.sampling_processors import SamplingConstraints
from easydel.infra.sharding import replicated_named_sharding
from easydel.layers.quantization import TurboQuantConfig
from easydel.utils import flags

from ..multimodal.side_inputs import empty_side_inputs, prefill_embeds_dtype
from ..utils import model_uses_mrope
from .async_types import DeviceInputTokenHandoff, DeviceSpecWindowHandoff
from .execution_types import CacheGroupInputs, ModelStepOutputs, StepFunctionInputs
from .executors import BatchMetadataPreparer, ModelStepExecutor, SamplerExecutor, SamplerRuntime
from .executors.batch_preparer import (
    validate_cache_group_configs,
    validate_cache_group_inputs,
    validate_cache_group_rows,
)
from .executors.compile_orchestrator import CompileOrchestrator, _tree_hash, _tree_hash_diff
from .executors.model_executor import resolve_model_logits_dtype, resolve_serving_vocab_size
from .executors.pipeline_microbatch import PipelineMicrobatchExecutor
from .executors.sampler_executor import (
    _cpu_vector_size,
    _greedy_argmax_tokens,
    _mask_greedy_tokens,
    _padded_cpu_window,
    _scratch_copy,
    gather_handoff_tokens,
)
from .host_sync import host_payload_broadcast_needed, put_host_payload
from .pipeline_plan import PipelineInferencePlan, metadata_num_pages, set_metadata_num_pages
from .sequence_buffer import SequenceBuffer

DEBUG_MODE = False

if typing.TYPE_CHECKING:
    from easydel.infra import EasyDeLBaseModule
    from easydel.infra.etils import MpMdSchedulers

logger = get_logger("eSurge-ExecutionManager")

# Opt-in host-device sync after prep for timing attribution.
SYNC_INPUTS_FOR_TIMING = flags.get_bool(flags.EASYDEL_SYNC_INPUTS_FOR_TIMING)

_SNAPSHOT_DROP_INDEX = 2**30

_SIDECAR_SPECS: tuple[tuple[str, int], ...] = (
    ("positions", 0),
    ("ple_conv_state", 0),
    ("ple_token_context", 0),
    ("ple_segment_context", -1),
)

_SAMPLER_READONLY_ATTRS = tuple(
    "_sampler_gather_positions_cpu _sampler_sampling_seeds_cpu _sampler_scatter_positions_cpu "
    "_sampler_window_row_indices_cpu _sampler_scheduled_cpu _sampler_seq_lens_cpu "
    "_sampler_active_mask_cpu _sampler_temperature_cpu _sampler_top_p_cpu _sampler_top_k_cpu "
    "_sampler_min_p_cpu _sampler_frequency_penalties_cpu _sampler_presence_penalties_cpu "
    "_sampler_repetition_penalties_cpu _sampler_prefix_cpu_by_reqs".split()
)
_STEP_HOST_KEYS = tuple(
    "scheduled_full_cpu active_mask_full_cpu window_row_indices_cpu input_ids_buf position_ids_buf "
    "token_ids_cpu num_computed_tokens_cpu temperature_cpu top_p_cpu top_k_cpu min_p_cpu "
    "frequency_penalties_cpu presence_penalties_cpu repetition_penalties_cpu page_table_cpu "
    "mrope_position_ids_cpu prefill_embeds_cpu prefill_embeds_mask_cpu visual_pos_masks_cpu "
    "deepstack_visual_embeds_cpu pixel_values image_grid_thw pixel_values_videos video_grid_thw".split()
)
_SAMPLER_WINDOW_KEYS = tuple(
    "scheduled_full_cpu active_mask_full_cpu window_row_indices_cpu num_computed_tokens_cpu "
    "temperature_cpu top_p_cpu top_k_cpu min_p_cpu frequency_penalties_cpu "
    "presence_penalties_cpu repetition_penalties_cpu".split()
)
_TEMP_BUFFER_CPU_FIELDS = tuple(
    "token_ids num_computed_tokens temperature top_p top_k min_p "
    "frequency_penalties presence_penalties repetition_penalties".split()
)


def _broadcast_keep(keep: jax.Array, ndim: int) -> jax.Array:
    return keep.reshape(-1, *([1] * (ndim - 1)))


@lru_cache(maxsize=32)
def _jit_zero_rows(output_shardings: tuple[jax.sharding.Sharding, ...]):
    """Compile the slot-clear transform pinned to ``output_shardings``."""
    return jax.jit(
        lambda arrays, keep: [jnp.where(_broadcast_keep(keep, a.ndim), a, 0) for a in arrays],
        out_shardings=list(output_shardings),
    )


@lru_cache(maxsize=1024)
def _jit_permute_rows(output_shardings: tuple[jax.sharding.Sharding, ...]):
    """Compile the slot-permute transform pinned to ``output_shardings``."""
    return jax.jit(
        lambda arrays, gather, keep: [
            jnp.where(_broadcast_keep(keep, a.ndim), a[gather], 0).astype(a.dtype) for a in arrays
        ],
        out_shardings=list(output_shardings),
    )


@lru_cache(maxsize=128)
def _jit_slot_sidecar_rows(output_shardings, fill_values):
    """Compile the auxiliary slot-sidecar row transform pinned to ``output_shardings``."""
    return jax.jit(
        lambda arrays, gather, keep: [
            jnp.where(_broadcast_keep(keep, a.ndim), a[gather], fill)
            for a, fill in zip(arrays, fill_values, strict=True)
        ],
        out_shardings=list(output_shardings),
    )


def _slot_axis_size(mesh: jax.sharding.Mesh, slot_axis: typing.Any) -> int:
    """Return the product of mesh axis sizes along ``slot_axis``."""
    names = slot_axis if isinstance(slot_axis, tuple) else (slot_axis,)
    size = 1
    for name in names:
        size *= int(mesh.shape[name])
    return size


def _snapshot_sharding(array: tp.Any, num_slots: int | None = None) -> jax.sharding.Sharding:
    """Derive snapshot-store sharding from ``array``, keeping axis-0 sharding when ``num_slots`` divides it."""
    sharding = array.sharding
    if isinstance(sharding, NamedSharding):
        spec = tuple(sharding.spec)[: array.ndim]
        spec = spec + (None,) * (array.ndim - len(spec))
        slot_axis = spec[0]
        if slot_axis is not None and num_slots is not None:
            size = _slot_axis_size(sharding.mesh, slot_axis)
            if size <= 1 or int(num_slots) % size != 0:
                slot_axis = None
        else:
            slot_axis = None
        return NamedSharding(sharding.mesh, PartitionSpec(slot_axis, *spec[1:]))
    return sharding


def _snapshot_transfer_body(pools, snapshots, rows, slots, *, restore: bool):
    """Shared scatter body for global and rank-local DP snapshot save/restore."""
    if restore:
        return [p.at[rows].set(s[slots].astype(p.dtype), mode="drop") for p, s in zip(pools, snapshots, strict=True)]
    return [s.at[slots].set(p[rows].astype(s.dtype), mode="drop") for p, s in zip(pools, snapshots, strict=True)]


@lru_cache(maxsize=64)
def _jit_snapshot_transfer(output_shardings: tuple[jax.sharding.Sharding, ...], *, restore: bool):
    """Compile snapshot save (``restore=False``) or restore (``restore=True``) for global indices."""
    return jax.jit(
        lambda pools, snapshots, rows, slots: _snapshot_transfer_body(pools, snapshots, rows, slots, restore=restore),
        out_shardings=list(output_shardings),
        **({} if restore else {"donate_argnums": (1,)}),
    )


_jit_snapshot_save = partial(_jit_snapshot_transfer, restore=False)
_jit_snapshot_restore = partial(_jit_snapshot_transfer, restore=True)


def _dp_snapshot_leaf_key(pool_sharding: typing.Any, snap_sharding: typing.Any, n_rows: int, n_slots: int):
    """Return ``(mesh, slot_axis, dp_size, rows_per_rank, slots_per_rank)`` if both leaves share DP axis 0."""
    if not isinstance(pool_sharding, NamedSharding) or not isinstance(snap_sharding, NamedSharding):
        return None
    if pool_sharding.mesh != snap_sharding.mesh or not pool_sharding.spec or not snap_sharding.spec:
        return None
    slot_axis = pool_sharding.spec[0]
    if slot_axis is None or snap_sharding.spec[0] != slot_axis:
        return None
    dp_size = _slot_axis_size(pool_sharding.mesh, slot_axis)
    if dp_size <= 1 or n_rows % dp_size != 0 or n_slots % dp_size != 0:
        return None
    return pool_sharding.mesh, slot_axis, dp_size, n_rows // dp_size, n_slots // dp_size


def _pack_dp_local_snapshot_indices(
    rows: list[int],
    slots: list[int],
    *,
    dp_size: int,
    rows_per_rank: int,
    slots_per_rank: int,
    pad_rows: bool,
) -> tuple[numpy.ndarray, numpy.ndarray] | None:
    """Pack rank-local ``(row, slot)`` pairs into ``[dp_size, width]`` arrays, or ``None`` if cross-rank."""
    total_rows, total_slots = dp_size * rows_per_rank, dp_size * slots_per_rank
    per_rank: list[list[tuple[int, int]]] = [[] for _ in range(dp_size)]
    for raw_r, raw_s in zip(rows, slots, strict=True):
        r, s = int(raw_r), int(raw_s)
        if not (0 <= r < total_rows and 0 <= s < total_slots):
            return None
        r_rank, r_loc = divmod(r, rows_per_rank)
        s_rank, s_loc = divmod(s, slots_per_rank)
        if r_rank != s_rank:
            return None
        per_rank[r_rank].append((r_loc, s_loc))
    width = max(rows_per_rank, max((len(items) for items in per_rank), default=0))
    rows_np = numpy.full((dp_size, width), _SNAPSHOT_DROP_INDEX if pad_rows else 0, dtype=numpy.int32)
    slots_np = numpy.full((dp_size, width), 0 if pad_rows else _SNAPSHOT_DROP_INDEX, dtype=numpy.int32)
    for rank, items in enumerate(per_rank):
        for idx, (r_loc, s_loc) in enumerate(items):
            rows_np[rank, idx], slots_np[rank, idx] = r_loc, s_loc
    return rows_np, slots_np


@lru_cache(maxsize=64)
def _jit_dp_snapshot_transfer(
    pool_shardings: tuple[NamedSharding, ...],
    snapshot_shardings: tuple[NamedSharding, ...],
    slot_axis: typing.Any,
    *,
    restore: bool,
):
    """Compile rank-local ``shard_map`` snapshot save or restore to avoid cross-DP all-gathers."""
    target_shardings = pool_shardings if restore else snapshot_shardings
    pool_specs = [s.spec for s in pool_shardings]
    snap_specs = [s.spec for s in snapshot_shardings]
    idx_spec = PartitionSpec(slot_axis, None)
    mapped = jax.shard_map(
        lambda pools, snaps, r, s: _snapshot_transfer_body(pools, snaps, r[0], s[0], restore=restore),
        mesh=target_shardings[0].mesh,
        in_specs=(pool_specs, snap_specs, idx_spec, idx_spec),
        out_specs=pool_specs if restore else snap_specs,
        check_vma=False,
    )
    return jax.jit(mapped, out_shardings=list(target_shardings), **({} if restore else {"donate_argnums": (1,)}))


_jit_dp_snapshot_save = partial(_jit_dp_snapshot_transfer, restore=False)
_jit_dp_snapshot_restore = partial(_jit_dp_snapshot_transfer, restore=True)


@lru_cache(maxsize=32)
def _jit_snapshot_zeros(
    shapes: tuple[tuple[tuple[int, ...], typing.Any], ...], output_shardings: tuple[jax.sharding.Sharding, ...]
):
    """Allocate a zeroed snapshot store placed with ``output_shardings``."""
    return jax.jit(lambda: [jnp.zeros(shape, dtype) for shape, dtype in shapes], out_shardings=list(output_shardings))


def _snapshot_zeros_key(leaves: list[tuple[int, str, typing.Any]], positions: list[int], num_slots: int):
    """Return ``(shapes, shardings)`` for snapshot allocation of ``leaves`` at ``positions``."""
    shapes = tuple(((num_slots, *leaves[i][2].shape[1:]), jnp.dtype(leaves[i][2].dtype)) for i in positions)
    shardings = tuple(_snapshot_sharding(leaves[i][2], num_slots) for i in positions)
    return shapes, shardings


def _iter_sidecar_arrays(views):
    """Yield ``(view_index, field_name, array, fill_value)`` for every non-None recurrent sidecar."""
    for idx, view in enumerate(views):
        rec = view.recurrent if isinstance(view, ParallelHybridCacheView) else view
        specs = (
            _SIDECAR_SPECS[:1]
            if isinstance(rec, KDACacheView)
            else (_SIDECAR_SPECS if isinstance(rec, RecurrentCacheView) else ())
        )
        for name, fill in specs:
            array = getattr(rec, name, None)
            if array is not None:
                yield idx, name, array, fill


def _per_slot_state_leaves(views) -> list[tuple[int, str, typing.Any]]:
    """Collect every per-slot recurrent leaf and sidecar as ``(view_index, field_name, array)``."""
    leaves: list[tuple[int, str, typing.Any]] = [
        (idx, name, array)
        for idx, _rec, entry_leaves, _n_slots in _recurrent_leaf_entries(views)
        for name, array in entry_leaves
        if array is not None
    ]
    leaves.extend((idx, name, array) for idx, name, array, _fill in _iter_sidecar_arrays(views))
    return leaves


def _reassemble_conv_state_updates(rec: typing.Any, updates: dict[str, typing.Any]) -> dict[str, typing.Any]:
    """Fold expanded ``conv_state:{i}`` leaf updates back into a tuple ``conv_state``."""
    existing_conv = getattr(rec, "conv_state", None)
    if not isinstance(existing_conv, tuple) or not any(name.startswith("conv_state:") for name in updates):
        return updates
    bufs = list(existing_conv)
    resolved: dict[str, typing.Any] = {}
    for name, value in updates.items():
        if name.startswith("conv_state:"):
            bufs[int(name.split(":", 1)[1])] = value
        else:
            resolved[name] = value
    resolved["conv_state"] = tuple(bufs)
    return resolved


def _replace_per_slot_leaves(views: list, updates: dict[int, dict[str, typing.Any]]) -> None:
    """Write per-slot leaf replacements into ``views``, keeping ``ParallelHybridCacheView`` mirrors in sync."""
    for idx, values in updates.items():
        view = views[idx]
        if isinstance(view, ParallelHybridCacheView):
            resolved = _reassemble_conv_state_updates(view.recurrent, values)
            mirrors = {
                name: resolved[name] for name in ("conv_state", "recurrent_state", "positions") if name in resolved
            }
            views[idx] = view.replace(recurrent=view.recurrent.replace(**resolved), **mirrors)
        else:
            views[idx] = view.replace(**_reassemble_conv_state_updates(view, values))


def _recurrent_leaf_entries(views):
    """Collect per-slot recurrent state leaves as ``(view_index, inner_view, leaves, n_slots)`` tuples."""
    entries: list[tuple[int, typing.Any, tuple[tuple[str, jax.Array | None], ...], int]] = []
    for idx, view in enumerate(views):
        if isinstance(view, RecurrentCacheView | KDACacheView):
            rec = view
        elif isinstance(view, ParallelHybridCacheView) and view.recurrent is not None:
            rec = view.recurrent
        else:
            continue
        if isinstance(rec, KDACacheView):
            leaves: tuple[tuple[str, jax.Array | None], ...] = (
                ("q_conv_state", rec.q_conv_state),
                ("k_conv_state", rec.k_conv_state),
                ("v_conv_state", rec.v_conv_state),
                ("recurrent_state", rec.recurrent_state),
            )
        elif isinstance(rec.conv_state, tuple):
            leaves = (
                *((f"conv_state:{i}", buf) for i, buf in enumerate(rec.conv_state)),
                ("recurrent_state", rec.recurrent_state),
            )
        else:
            leaves = (("conv_state", rec.conv_state), ("recurrent_state", rec.recurrent_state))
        n_slots = next((int(typing.cast(jax.Array, arr).shape[0]) for _name, arr in leaves if arr is not None), None)
        if n_slots is not None:
            entries.append((idx, rec, leaves, n_slots))
    return entries


def _sorted_device_ids(sharding: typing.Any) -> tuple[int, ...]:
    """Return sorted integer device IDs for ``sharding``."""
    devices = getattr(sharding, "device_set", None)
    return tuple(sorted(int(device.id) for device in devices)) if devices else ()


@lru_cache(maxsize=1024)
def _sharding_device_key(sharding: jax.sharding.Sharding) -> tuple[int, ...]:
    """Memoized :func:`_sorted_device_ids` per hashable sharding."""
    return _sorted_device_ids(sharding)


def _device_key(array: typing.Any) -> tuple[int, ...]:
    """Sorted device IDs holding ``array`` (separates disjoint PP stage meshes)."""
    sharding = getattr(array, "sharding", None)
    if sharding is None:
        return ()
    try:
        return _sharding_device_key(sharding)
    except TypeError:
        return _sorted_device_ids(sharding)


def _group_by_devices(leaves: list[tuple[int, str, typing.Any]]) -> dict[tuple[int, ...], list[int]]:
    """Group ``leaves`` positions by device set."""
    groups: dict[tuple[int, ...], list[int]] = {}
    for position, (_idx, _name, array) in enumerate(leaves):
        groups.setdefault(_device_key(array), []).append(position)
    return groups


def _bucket_leaf_arrays(entries):
    """Group entry leaves by ``(n_slots, device_key)`` preserving leaf order."""
    by_pool: dict[tuple[int, tuple[int, ...]], list[jax.Array]] = {}
    for _idx, _rec, leaves, n_slots in entries:
        for _name, arr in leaves:
            if arr is not None:
                by_pool.setdefault((n_slots, _device_key(arr)), []).append(arr)
    return by_pool


def _write_back_leaf_results(new_views, entries, results_by_pool) -> bool:
    """Write transformed per-pool leaf arrays back into ``new_views``."""
    cursors = dict.fromkeys(results_by_pool, 0)
    view_updates: dict[int, dict[str, jax.Array]] = {}
    for idx, _rec, leaves, n_slots in entries:
        updates: dict[str, jax.Array] = {}
        for name, arr in leaves:
            if arr is None:
                continue
            key = (n_slots, _device_key(arr))
            results = results_by_pool.get(key)
            if results is None:
                continue
            updates[name] = results[cursors[key]]
            cursors[key] += 1
        if updates:
            view_updates[idx] = updates
    if view_updates:
        _replace_per_slot_leaves(new_views, view_updates)
    return bool(view_updates)


def _recurrent_sidecar_pools(views) -> dict[tuple[int, tuple[int, ...]], list[tuple[int, str, typing.Any, int]]]:
    """Collect per-slot sidecars (positions, PLE continuations) grouped by ``(n_slots, device_key)``."""
    by_pool: dict[tuple[int, tuple[int, ...]], list[tuple[int, str, typing.Any, int]]] = {}
    for index, name, array, fill in _iter_sidecar_arrays(views):
        by_pool.setdefault((int(array.shape[0]), _device_key(array)), []).append((index, name, array, fill))
    return by_pool


def _pool_replicated_sharding(array: typing.Any) -> jax.sharding.Sharding | None:
    """Return a replicated sharding on ``array``'s mesh/device set for host index/mask vectors."""
    sharding = getattr(array, "sharding", None)
    if isinstance(sharding, NamedSharding):
        return NamedSharding(sharding.mesh, PartitionSpec())
    return sharding if isinstance(sharding, jax.sharding.Sharding) else None


def _broadcast_put(
    values: typing.Any,
    sharding: jax.sharding.Sharding | None,
    *,
    host_payloads_replicated: bool | None = None,
) -> typing.Any:
    """Broadcast ``values`` when multi-host replicated drivers need it, then place via ``put_host_payload``."""
    if host_payload_broadcast_needed(host_payloads_replicated):
        from jax.experimental import multihost_utils

        values = multihost_utils.broadcast_one_to_all(values)
        host_payloads_replicated = True
    if sharding is None:
        return values
    return put_host_payload(values, sharding, host_payloads_replicated=host_payloads_replicated)


def _place_recurrent_host_payload(
    values: typing.Any,
    array: typing.Any,
    *,
    host_payloads_replicated: bool | None = None,
) -> typing.Any:
    """Broadcast (when needed) and place recurrent slot index/mask arrays onto ``array``'s mesh."""
    return _broadcast_put(values, _pool_replicated_sharding(array), host_payloads_replicated=host_payloads_replicated)


def _transform_recurrent_sidecars(views, make_indices, *, host_payloads_replicated: bool | None = None):
    """Apply ``make_indices(n_slots)`` to all sidecar pools and write updates back into ``views``."""
    updates: dict[int, dict[str, typing.Any]] = {}
    for (n_slots, _devices), entries in _recurrent_sidecar_pools(views).items():
        indices = make_indices(n_slots)
        if indices is None:
            continue
        gather, keep = indices
        arrays = [entry[2] for entry in entries]
        transform = _jit_slot_sidecar_rows(
            tuple(array.sharding for array in arrays), tuple(entry[3] for entry in entries)
        )
        gather_dev, keep_dev = _place_recurrent_host_payload(
            (numpy.asarray(gather, numpy.int32), numpy.asarray(keep, bool)),
            arrays[0],
            host_payloads_replicated=host_payloads_replicated,
        )
        for (index, name, _array, _fill), value in zip(entries, transform(arrays, gather_dev, keep_dev), strict=True):
            updates.setdefault(index, {})[name] = value
    if updates:
        _replace_per_slot_leaves(views, updates)
    return bool(updates)


class ExecutionManager:
    """Coordinates batch metadata preparation, model execution, sampling, and KV/recurrent cache lifecycle."""

    def __init__(
        self,
        model: EasyDeLBaseModule,
        use_aot_forward: bool = True,
        min_input_pad: int = 8,
        max_model_len: int = 2**13,
        max_num_reqs: int = 16,
        max_num_tokens: int | None = None,
        metadata: RaggedPagesCacheConfig | UnifiedAttentionCacheConfig | None = None,
        verbose: bool = False,
        mpmd_scheduler: MpMdSchedulers | None = None,
        pipeline_plan: PipelineInferencePlan | None = None,
        pp_microbatch_count: int | str | None = "auto",
        pp_microbatch_size: int | str | None = "auto",
        full_hidden_state_max_tokens: int = 0,
        return_hidden_states: bool = True,
        speculative_recurrent_state_tokens: int = 0,
        speculative_trace_tokens: int = 0,
        debug_mode: bool | None = None,
        cache_group_configs: tuple[RaggedPagesCacheConfig | UnifiedAttentionCacheConfig, ...] = (),
        layer_to_cache_group: tuple[int, ...] = (),
        host_payloads_replicated: bool = False,
        request_seeds: tp.Mapping[int, int] | None = None,
        recurrent_slots_pooled: bool = False,
        recurrent_slot_group_size: int = 1,
    ):
        """Initialize KV cache, graph split, preparer, model/sampler executors, and optional PP runtime."""
        if metadata is None:
            raise ValueError("ExecutionManager requires a paged cache config `metadata`.")

        text_config = model.config.get_text_config()
        _max_tok = max_num_tokens if max_num_tokens is not None else max_model_len
        logger.info(
            f"initializing eSurge-ExecutionManager {text_config.attn_mechanism} "
            f"(cache={metadata.version}, max_tokens={_max_tok})"
        )
        self.model = model
        self.mesh = model.mesh
        self.host_payloads_replicated = host_payloads_replicated

        self.use_aot_forward = use_aot_forward
        self.full_hidden_state_max_tokens = max(0, int(full_hidden_state_max_tokens))
        self.return_hidden_states = bool(return_hidden_states)
        self.mpmd_scheduler = mpmd_scheduler
        self.pipeline_plan = pipeline_plan
        self.pp_microbatch_count = pp_microbatch_count
        self.pp_microbatch_size = pp_microbatch_size
        self.speculative_recurrent_state_tokens = max(0, int(speculative_recurrent_state_tokens))
        self.recurrent_slot_group_size = max(1, int(recurrent_slot_group_size))
        self.enable_spec_recurrent_commit_metadata = (
            self.speculative_recurrent_state_tokens > 0 or self.recurrent_slot_group_size > 1
        )
        self._recurrent_base_cpu = numpy.zeros((2, int(max_num_reqs)), dtype=numpy.int32)
        self._recurrent_base_by_slot = numpy.zeros((int(max_num_reqs) * self.recurrent_slot_group_size,), numpy.int64)
        self._pending_recurrent_base_deltas: dict[int, tuple[jax.Array, int]] = {}
        self.speculative_trace_tokens = max(0, int(speculative_trace_tokens))
        self._slot_indexed_state = bool(recurrent_slots_pooled) or (
            getattr(model, "esurge_cache_family", None) == "compressed_window"
        )
        self.min_input_pad = min_input_pad
        self.max_model_len = max_model_len
        self.max_num_reqs = max_num_reqs
        if (
            bool(verbose)
            and self.pipeline_plan is not None
            and self.pipeline_plan.is_enabled
            and int(self.max_num_reqs) < int(self.pipeline_plan.mpmd_dim) * int(self.min_input_pad)
        ):
            logger.warning(
                "Forced PP inference is underfilled for decode wavefronts: pp=%d min_input_pad=%d "
                "requires at least %d active rows to fill the pipeline without shrinking buckets, "
                "but max_num_seqs=%d. Keeping PP enabled as requested; single-request/token latency "
                "will mostly measure serialized one-stage-per-chip execution.",
                int(self.pipeline_plan.mpmd_dim),
                int(self.min_input_pad),
                int(self.pipeline_plan.mpmd_dim) * int(self.min_input_pad),
                int(self.max_num_reqs),
            )
        self.max_num_tokens = _max_tok
        self.metadata = metadata
        self.cache_group_configs = tuple(cache_group_configs)
        self.layer_to_cache_group = tuple(layer_to_cache_group)
        self._validate_cache_group_mapping()
        self._metadata_version = metadata.version
        self._use_slot_mapping = metadata.version == "v2"
        self._use_request_distribution = not self._use_slot_mapping

        kv_quant_cfg = text_config.kv_cache_quantization_config
        self._cache_quantizer = model._quant_class(
            quantization_config=None if isinstance(kv_quant_cfg, TurboQuantConfig) else kv_quant_cfg
        )
        self._cache_masking_details = getattr(text_config, "get_mask_details", lambda: None)()
        self.kv_pages = self._init_operations_cache_with_retry(
            quantizer=self._cache_quantizer, masking_details=self._cache_masking_details
        )

        self.graphdef, self.graphstate, self.graphother = model.split_module()
        self._last_graphdef_id: int | None = None
        self._compiled_graphstate_shardings: tp.Any = None
        self._compiled_graphother_shardings: tp.Any = None
        self._snapshot_compiled_graph_shardings()

        self.log_it = logger.info if verbose else logger.debug
        self._verbose = verbose
        self._empty_sharding = replicated_named_sharding(model.mesh)
        self._input_sharding = self._empty_sharding
        self._greedy_mask_cache: tuple[bytes, jax.Array] | None = None
        self._greedy_total_tokens_cache: dict[int, jax.Array] = {}
        self.last_hidden_layout: tp.Literal["tokens", "requests"] | None = None
        if int(getattr(metadata, "data_parallel_size", 1) or 1) > 1:
            resolver = getattr(metadata, "runtime_sharding_resolver", None) or text_config.runtime_sharding_resolver
            dp_jax_mesh = getattr(model.mesh, "jax_mesh", model.mesh)
            self._input_sharding = NamedSharding(
                dp_jax_mesh, PartitionSpec(resolve_attention_data_parallel_axis(resolver))
            )

        self._sampler_sharding = self._empty_sharding
        self.rng_key = jax.device_put(jax.random.PRNGKey(0), self._sampler_sharding)
        self._debug_baselines = {}
        self._debug_mode = DEBUG_MODE if debug_mode is None else bool(debug_mode)

        shared_layout_kwargs = dict(
            metadata=self.metadata,
            empty_sharding=self._empty_sharding,
            max_num_reqs=self.max_num_reqs,
            enable_spec_recurrent_commit=self.enable_spec_recurrent_commit_metadata,
            input_sharding=self._input_sharding,
            slot_indexed_state=self._slot_indexed_state,
            recurrent_slot_group_size=self.recurrent_slot_group_size,
            cache_group_configs=self.cache_group_configs,
            layer_to_cache_group=self.layer_to_cache_group,
        )
        self._batch_preparer = BatchMetadataPreparer(
            **shared_layout_kwargs,
            max_num_tokens=self.max_num_tokens,
            max_model_len=self.max_model_len,
            min_input_pad=self.min_input_pad,
            host_payloads_replicated=self.host_payloads_replicated,
        )
        self._model_executor = ModelStepExecutor(
            **shared_layout_kwargs,
            model=self.model,
            mesh=self.mesh,
            kv_pages_template=self.kv_pages,
            graphstate_template=self.graphstate,
            graphother_template=self.graphother,
            graphdef=self.graphdef,
            use_aot_forward=self.use_aot_forward,
            mpmd_scheduler=self.mpmd_scheduler,
            pipeline_plan=self.pipeline_plan,
            full_hidden_state_max_tokens=self.full_hidden_state_max_tokens,
            return_hidden_states=self.return_hidden_states,
        )
        self._sampler_vocab_size = resolve_serving_vocab_size(self.model)
        sampler_row_sharding = None
        if self.model.mesh is not None and not bool(getattr(self.model.mesh, "is_mpmd", False)):
            sampler_jax_mesh = getattr(self.model.mesh, "jax_mesh", self.model.mesh)
            if sampler_jax_mesh is not None and getattr(sampler_jax_mesh, "axis_names", None):
                sampler_row_sharding = NamedSharding(sampler_jax_mesh, PartitionSpec(tuple(sampler_jax_mesh.axis_names)))
        sampler_logits_sharding = (
            self._sampler_sharding
            if self._model_executor is None or self._model_executor._uses_mpmd_mesh()
            else self._model_executor._resolve_spmd_logits_sharding()[0]
        )
        self._sampler_executor = SamplerExecutor(
            model=self.model,
            max_model_len=self.max_model_len,
            empty_sharding=self._sampler_sharding,
            use_aot_forward=self.use_aot_forward,
            row_sharding=sampler_row_sharding,
            logits_sharding=sampler_logits_sharding,
        )
        self._sampler_min_input_pad = 1
        self.sampler_runtime = SamplerRuntime(
            sampler_executor=self._sampler_executor,
            vocab_size=self._sampler_vocab_size,
            max_num_reqs=self.max_num_reqs,
            min_input_pad=self._sampler_min_input_pad,
            sampler_sharding=self._sampler_sharding,
            empty_sharding=self._empty_sharding,
            host_payloads_replicated=self.host_payloads_replicated,
            request_seeds=request_seeds,
        )
        self._req_num_tokens_placeholder = jnp.zeros(
            (self.max_num_reqs,), dtype=jnp.int32, out_sharding=self._empty_sharding
        )
        self._model_num_tokens_paddings: list[int] = []
        self._pp_microbatch: PipelineMicrobatchExecutor | None = (
            PipelineMicrobatchExecutor(self)
            if self.pipeline_plan is not None and self.pipeline_plan.is_enabled
            else None
        )

    @property
    def host_payloads_replicated(self) -> bool:
        """Whether this manager's coordinator guarantees identical host payloads."""
        return getattr(self, "_host_payloads_replicated", False)

    @host_payloads_replicated.setter
    def host_payloads_replicated(self, enabled: bool) -> None:
        """Propagate host-payload replication policy to preparer and sampler runtime."""
        self._host_payloads_replicated = bool(enabled)
        for attr in ("_batch_preparer", "sampler_runtime"):
            component = getattr(self, attr, None)
            if component is not None:
                component.host_payloads_replicated = self._host_payloads_replicated

    def _init_operations_cache_with_retry(self, *, quantizer: tp.Any, masking_details: tp.Any) -> tp.Any:
        """Allocate operations KV cache, shrinking ``num_pages`` by 0.78x on PP HBM OOM."""

        def _allocate() -> tp.Any:
            cache_batch_size = int(self.max_num_reqs) * int(getattr(self, "recurrent_slot_group_size", 1) or 1)
            if self.speculative_recurrent_state_tokens > 0:
                cache_batch_size += cache_batch_size * int(self.speculative_recurrent_state_tokens)
            extra = {"spec_trace_len": int(self.speculative_trace_tokens)} if self.speculative_trace_tokens > 0 else {}
            return self.model.init_operations_cache(
                **extra,
                batch_size=cache_batch_size,
                max_length=int(self.max_model_len),
                page_size=int(getattr(self.metadata, "page_size", 128)),
                hbm_utilization=float(getattr(self.metadata, "hbm_utilization", 0.9)),
                dtype=getattr(self.metadata, "kvdtype", None),
                quantizer=quantizer,
                masking_details=masking_details,
                ragged_config=self.metadata if isinstance(self.metadata, RaggedPagesCacheConfig) else None,
                unified_config=self.metadata if isinstance(self.metadata, UnifiedAttentionCacheConfig) else None,
                pipeline_plan=self.pipeline_plan,
            )

        initial_pages = metadata_num_pages(self.metadata)
        dp_size = max(1, int(getattr(self.metadata, "data_parallel_size", 1) or 1))
        max_attempts = 10 if getattr(self.pipeline_plan, "is_enabled", False) else 1
        for attempt in range(max_attempts):
            try:
                cache = _allocate()
                model_executor = getattr(self, "_model_executor", None)
                if model_executor is not None and hasattr(model_executor, "refresh_kv_pages_template"):
                    model_executor.refresh_kv_pages_template(cache)
                if metadata_num_pages(self.metadata) != initial_pages:
                    preparer = getattr(self, "_batch_preparer", None)
                    if preparer is not None and hasattr(preparer, "invalidate_page_table_cache"):
                        preparer.invalidate_page_table_cache()
                    self._clear_pipeline_runtime_caches(clear_carry=True)
                return cache
            except Exception as exc:
                msg = str(exc)
                oom = "RESOURCE_EXHAUSTED" in msg or "RuntimeBufferAllocationFailure" in msg
                current_pages = metadata_num_pages(self.metadata)
                if not oom or current_pages is None or attempt + 1 >= max_attempts:
                    raise
                next_pages = max(1, int(current_pages * 0.78))
                if dp_size > 1:
                    next_pages = max(dp_size, (next_pages // dp_size) * dp_size)
                if next_pages >= current_pages:
                    raise
                logger.warning(
                    "PP cache allocation failed with num_pages=%s; retrying with num_pages=%s (%s/%s).",
                    current_pages,
                    next_pages,
                    attempt + 1,
                    max_attempts,
                )
                set_metadata_num_pages(self.metadata, next_pages)
                for owner_attr in ("_batch_preparer", "_model_executor"):
                    owner = getattr(self, owner_attr, None)
                    owner_meta = getattr(owner, "metadata", None) if owner is not None else None
                    if owner_meta is not None and owner_meta is not self.metadata:
                        set_metadata_num_pages(owner_meta, next_pages)

        raise RuntimeError("unreachable: cache allocation retry loop exhausted")

    def clear_cache(self) -> None:
        """Clear all compiled model/sampler caches, debug baselines, and PP microbatch scratch."""
        self._model_executor.clear_cache()
        self._sampler_executor.clear_cache()
        self._debug_baselines.clear()
        if self._pp_microbatch is not None:
            self._pp_microbatch.clear_cache()

    @property
    def main_hidden_enabled(self) -> bool:
        """Whether model steps include auxiliary DSpark main-hidden channels."""
        return bool(self._model_executor.main_hidden_enabled)

    def set_main_hidden_enabled(self, enabled: bool = True) -> None:
        """Enable or disable DSpark main-hidden output before model compilation."""
        enabled = bool(enabled)
        if enabled == self._model_executor.main_hidden_enabled:
            return
        if self._model_executor.cache_keys():
            raise RuntimeError("Configure main-hidden output before compiling model steps")
        self._model_executor.main_hidden_enabled = enabled

    def project_hidden_rows(self, hidden_rows: jax.Array) -> jax.Array:
        """Project ``[num_rows, hidden_dim]`` through the LM head, compiling missing row buckets."""
        if self.model is None or self.graphstate is None or self.graphother is None:
            raise RuntimeError("Restore model state with update_graphs before projecting hidden rows")
        if hidden_rows.ndim != 2:
            raise ValueError("hidden_rows must have shape [num_rows, hidden_dim]")
        num_rows = int(hidden_rows.shape[0])
        try:
            lm_head_fn = self._model_executor.get_lm_head(padded_num_reqs=num_rows)
        except KeyError:
            self._model_executor.compile_lm_head(
                padded_num_reqs=num_rows,
                graphdef=self.graphdef,
                graphstate=self.graphstate,
                graphother=self.graphother,
                inputs=None,
                hidden_dim=int(hidden_rows.shape[1]),
                dtype=hidden_rows.dtype,
            )
            lm_head_fn = self._model_executor.get_lm_head(padded_num_reqs=num_rows)
        graphstate_arg, graphother_arg = self._model_executor.runtime_graph_args()
        return lm_head_fn(graphstate_arg, graphother_arg, hidden_rows)

    def _clear_pipeline_runtime_caches(self, *, clear_carry: bool = False) -> None:
        """Clear PP prepare cache (and optionally KV carry-map cache) on ``_model_executor``."""
        model_executor = getattr(self, "_model_executor", None)
        if model_executor is None:
            return
        pr = getattr(model_executor, "pipeline_runtime", None)
        if pr is not None and hasattr(pr, "clear_prepare_cache"):
            pr.clear_prepare_cache()
        if clear_carry:
            carry = getattr(model_executor, "_pipeline_kv_carry_map_cache", None)
            if carry is not None:
                carry.clear()

    def _clear_transient_device_caches(self) -> None:
        """Drop snapshots, preparer/sampler device caches, greedy caches, and PP prepare plans."""
        self.drop_recurrent_snapshots()
        self.last_batch_metadata = None
        self.last_spec_window_delta = None
        preparer = getattr(self, "_batch_preparer", None)
        if preparer is not None:
            if hasattr(preparer, "clear_device_caches"):
                preparer.clear_device_caches()
            elif hasattr(preparer, "invalidate_page_table_cache"):
                preparer.invalidate_page_table_cache()
        sampler_runtime = getattr(self, "sampler_runtime", None)
        if sampler_runtime is not None and hasattr(sampler_runtime, "release_device_buffers"):
            sampler_runtime.release_device_buffers()
        self._greedy_mask_cache = None
        greedy_cache = getattr(self, "_greedy_total_tokens_cache", None)
        if greedy_cache is not None:
            greedy_cache.clear()
        self._clear_pipeline_runtime_caches()

    def destroy_kv_cache(self) -> None:
        """Drop live KV cache pages, recurrent snapshots, device caches, and PP carry/prepare caches."""
        self.kv_pages = None
        self._clear_transient_device_caches()
        model_executor = getattr(self, "_model_executor", None)
        if model_executor is not None and hasattr(model_executor, "refresh_kv_pages_template"):
            model_executor.refresh_kv_pages_template(None)
        self._clear_pipeline_runtime_caches(clear_carry=True)

    def _snapshot_compiled_graph_shardings(self) -> None:
        """Capture current graphstate/graphother sharding structures and graphdef identity."""
        mesh = getattr(self, "mesh", None)
        if mesh is not None:
            if self.graphstate is not None:
                self._compiled_graphstate_shardings = spx.extract_sharding_structure(self.graphstate, mesh=mesh)
            if self.graphother is not None:
                self._compiled_graphother_shardings = spx.extract_sharding_structure(self.graphother, mesh=mesh)
        if self.graphdef is not None:
            self._last_graphdef_id = id(self.graphdef)

    def release_model_state(self, *, clear_compiled_cache: bool = False) -> None:
        """Drop live model and runtime graph references, optionally discarding compiled caches."""
        if clear_compiled_cache:
            self.clear_cache()
            self._compiled_graphstate_shardings = self._compiled_graphother_shardings = self._last_graphdef_id = None
            clear_templates = getattr(self._model_executor, "clear_pipeline_templates", None)
            if callable(clear_templates):
                clear_templates()
        else:
            self._snapshot_compiled_graph_shardings()

        self._clear_transient_device_caches()
        self.model = self.graphdef = self.graphstate = self.graphother = None
        self._model_executor.model = self._model_executor.graphdef = None
        self._model_executor.clear_runtime_graph_args()
        self._sampler_executor.model = None

    def invalidate_sampler_penalty_state(
        self,
        token_ids_cpu: numpy.ndarray | None = None,
        seq_lens_cpu: numpy.ndarray | None = None,
    ) -> None:
        """Delegate to :meth:`SamplerRuntime.invalidate_sampler_penalty_state`."""
        self.sampler_runtime.invalidate_sampler_penalty_state(token_ids_cpu, seq_lens_cpu)

    def overwrite_sampler_penalty_rows(self, rows) -> None:
        """Delegate to :meth:`SamplerRuntime.overwrite_sampler_penalty_rows`."""
        self.sampler_runtime.overwrite_sampler_penalty_rows(rows)

    def _prepare_compact_sampler_window(self, **kwargs) -> tuple[int, int, int]:
        """Delegate to :meth:`SamplerRuntime._prepare_compact_sampler_window`."""
        return self.sampler_runtime._prepare_compact_sampler_window(**kwargs)

    _cpu_vector_size = staticmethod(_cpu_vector_size)
    _padded_cpu_window = staticmethod(_padded_cpu_window)

    @property
    def _sampler_zero_token_counts(self) -> jax.Array:
        if hasattr(self.sampler_runtime, "_get_zero_token_counts"):
            return self.sampler_runtime._get_zero_token_counts()
        return self.sampler_runtime._sampler_zero_token_counts

    @property
    def _sampler_token_counts(self) -> jax.Array | None:
        return self.sampler_runtime._sampler_token_counts

    @_sampler_token_counts.setter
    def _sampler_token_counts(self, value: jax.Array | None) -> None:
        self.sampler_runtime._sampler_token_counts = value

    def _pipeline_model_logits_bucket(self, *, padded_num_reqs: int, sampler_padded_num_reqs: int) -> int:
        """Return the fused PP model-step request bucket honoring ``min_input_pad``."""
        padded_num_reqs, sampler_padded_num_reqs = int(padded_num_reqs), int(sampler_padded_num_reqs)
        if padded_num_reqs <= 0:
            return 0
        min_model_bucket = min(max(1, int(self.min_input_pad)), padded_num_reqs)
        return min(max(sampler_padded_num_reqs, min_model_bucket), padded_num_reqs)

    def _should_use_fused_pipeline_model_step(self, *, num_tokens: int, padded_num_reqs: int) -> bool:
        """Whether ``(num_tokens, padded_num_reqs)`` should use the fused MPMD PP model step."""
        return (
            bool(self.model.mesh.is_mpmd)
            and bool(self._model_executor.supports_pipeline_model_step)
            and int(num_tokens) <= int(padded_num_reqs)
        )

    @staticmethod
    def _padded_sched_active(
        scheduled_full_cpu: numpy.ndarray, active_mask_full_cpu: numpy.ndarray, padded_num_reqs: int
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        pnr = int(padded_num_reqs)
        return (
            ExecutionManager._padded_cpu_window(
                scheduled_full_cpu, padded_num_reqs=pnr, dtype=numpy.int32, fill_value=0
            ),
            ExecutionManager._padded_cpu_window(
                active_mask_full_cpu, padded_num_reqs=pnr, dtype=numpy.bool_, fill_value=False
            ),
        )

    @staticmethod
    def _is_decode_only_window(
        *, scheduled_full_cpu: numpy.ndarray, active_mask_full_cpu: numpy.ndarray, padded_num_reqs: int
    ) -> bool:
        """Return whether every packed row up to the last live row schedules at most one token."""
        scheduled_window, active_window = ExecutionManager._padded_sched_active(
            scheduled_full_cpu, active_mask_full_cpu, padded_num_reqs
        )
        active_scheduled = scheduled_window[active_window & (scheduled_window > 0)]
        if not (active_scheduled.size > 0 and numpy.all(active_scheduled == 1)):
            return False
        last_live = int(numpy.flatnonzero(numpy.asarray(active_mask_full_cpu, dtype=numpy.bool_).reshape(-1))[-1])
        return last_live < int(padded_num_reqs) and bool(numpy.all(scheduled_window[: last_live + 1] <= 1))

    @staticmethod
    def _window_emits_token(
        *,
        scheduled_full_cpu: numpy.ndarray,
        active_mask_full_cpu: numpy.ndarray,
        req_num_tokens_full_cpu: numpy.ndarray,
        num_computed_tokens_cpu: numpy.ndarray,
        padded_num_reqs: int,
    ) -> bool:
        """Return whether any active scheduled row reaches its target token length in this step."""
        pnr = int(padded_num_reqs)
        scheduled_window, active_window = ExecutionManager._padded_sched_active(
            scheduled_full_cpu, active_mask_full_cpu, pnr
        )
        avail = min(
            pnr,
            *(
                ExecutionManager._cpu_vector_size(a)
                for a in (scheduled_full_cpu, active_mask_full_cpu, req_num_tokens_full_cpu, num_computed_tokens_cpu)
            ),
        )
        if avail < pnr:
            active_window[avail:] = False
        active_scheduled = active_window & (scheduled_window > 0)
        if not bool(numpy.any(active_scheduled)):
            return False
        seq_lens_now = (
            ExecutionManager._padded_cpu_window(
                num_computed_tokens_cpu, padded_num_reqs=pnr, dtype=numpy.int32, fill_value=0
            )
            + scheduled_window
        )
        target_lens = ExecutionManager._padded_cpu_window(
            req_num_tokens_full_cpu, padded_num_reqs=pnr, dtype=numpy.int32, fill_value=numpy.iinfo(numpy.int32).max
        )
        return bool(numpy.any(seq_lens_now[active_scheduled] >= target_lens[active_scheduled]))

    def has_compiled_variants(self) -> bool:
        """Return whether both model and sampler executors have compiled variants cached."""
        return bool(self._model_executor.cache_keys()) and bool(self._sampler_executor.cache_keys())

    def _has_backbone_variant(self, num_tokens: int, *, use_pipeline_runtime: bool = True) -> bool:
        """Compatibility wrapper for checking a compiled backbone bucket."""
        return bool(self._model_executor.has_backbone(int(num_tokens), use_pipeline_runtime=bool(use_pipeline_runtime)))

    def _reshard_graph_part(self, new_part: tp.Any, current_part: tp.Any, saved_attr: str) -> tp.Any:
        """Reshard ``new_part`` onto existing or saved compiled shardings and record them."""

        def _same_structure(left, right) -> bool:
            return jax.tree_util.tree_structure(left, is_leaf=lambda x: x is None) == jax.tree_util.tree_structure(
                right, is_leaf=lambda x: x is None
            )

        saved_shardings = getattr(self, saved_attr, None)
        if current_part is not None and _same_structure(current_part, new_part):
            shardings = spx.extract_sharding_structure(current_part, mesh=self.mesh)
        elif saved_shardings is not None and _same_structure(saved_shardings, new_part):
            shardings = saved_shardings
        else:
            shardings = spx.extract_sharding_structure(new_part, mesh=self.mesh)
        placed = jax.tree_util.tree_map(
            lambda x, s: jax.device_put(x, s) if hasattr(x, "dtype") else x, new_part, shardings
        )
        setattr(self, saved_attr, shardings)
        return placed

    def update_graphs(
        self,
        model: EasyDeLBaseModule | None = None,
        *,
        graphdef=None,
        graphstate=None,
        graphother=None,
    ) -> None:
        """Hot-swap model weights/graph components without recompiling executables."""
        if model is not None:
            self.model = model
            self._model_executor.model = model
            self._sampler_executor.model = model
            if graphdef is None or graphstate is None or graphother is None:
                new_graphdef, new_graphstate, new_graphother = model.split_module()
                graphdef = new_graphdef if graphdef is None else graphdef
                graphstate = new_graphstate if graphstate is None else graphstate
                graphother = new_graphother if graphother is None else graphother

        if graphdef is None and graphstate is None and graphother is None:
            raise ValueError("No graph components supplied for update")

        prev_graphdef = self.graphdef
        prev_graphdef_id = getattr(self, "_last_graphdef_id", None)
        if graphdef is not None:
            self.graphdef = graphdef
            self._model_executor.graphdef = graphdef

        graphdef_changed = False
        if self.graphdef is not None:
            if prev_graphdef is not None:
                graphdef_changed = self.graphdef is not prev_graphdef
            elif prev_graphdef_id is not None:
                graphdef_changed = id(self.graphdef) != prev_graphdef_id
            self._last_graphdef_id = id(self.graphdef)

        if graphstate is not None:
            self.graphstate = self._reshard_graph_part(graphstate, self.graphstate, "_compiled_graphstate_shardings")
        if graphother is not None:
            self.graphother = self._reshard_graph_part(graphother, self.graphother, "_compiled_graphother_shardings")

        refresh_templates = getattr(self._model_executor, "refresh_graph_templates", None)
        if callable(refresh_templates) and (self.graphstate is not None or self.graphother is not None):
            refresh_templates(self.graphstate, self.graphother)
        on_graphs_updated = getattr(self._model_executor, "on_graphs_updated", None)
        if callable(on_graphs_updated):
            on_graphs_updated(graphdef_changed=graphdef_changed)

        if (
            self.mesh.is_mpmd
            and self.graphdef is not None
            and self.graphstate is not None
            and self.graphother is not None
        ):
            self._model_executor.refresh_lm_head_state(
                graphdef=self.graphdef, graphstate=self.graphstate, graphother=self.graphother
            )
        if self.graphstate is not None and self.graphother is not None:
            self._model_executor.set_runtime_graph_args(self.graphstate, self.graphother)

        self.drop_recurrent_snapshots()
        self.last_batch_metadata = None
        self.last_spec_window_delta = None
        self._debug_baselines.clear()

    def _validate_cache_group_mapping(self) -> None:
        """Validate static grouped KV-cache configs and layer mapping."""
        validate_cache_group_configs(
            self.metadata, self.cache_group_configs, self.layer_to_cache_group, self.max_num_reqs
        )

    def prepare_batch_metadata(self, *, cache_group_inputs: tuple[CacheGroupInputs, ...] = (), **kwargs):
        """Validate grouped pool inputs and delegate batch metadata preparation."""
        configs = getattr(self, "cache_group_configs", ())
        validate_cache_group_inputs(configs, cache_group_inputs)
        validate_cache_group_rows(cache_group_inputs, int(kwargs["token_ids_cpu"].shape[0]))
        return self._batch_preparer.prepare_batch_metadata(
            **({"cache_group_inputs": cache_group_inputs} if configs else {}), **kwargs
        )

    def _pack_step_inputs(
        self, scheduled_full: jax.Array, active_mask_full: jax.Array, batch_metadata
    ) -> StepFunctionInputs:
        """Build ``StepFunctionInputs`` and optionally sync when ``SYNC_INPUTS_FOR_TIMING`` is enabled."""
        inputs = StepFunctionInputs(
            kv_pages=self.kv_pages,
            scheduled_full=scheduled_full,
            req_num_tokens_full=self._req_num_tokens_placeholder,
            active_mask_full=active_mask_full,
            rng_key=self.rng_key,
            batch_metadata=batch_metadata,
        )
        return jax.block_until_ready(inputs) if (self._verbose and SYNC_INPUTS_FOR_TIMING) else inputs

    def _build_step_metrics(
        self,
        *,
        start_prep: float,
        prep_took: float,
        exec_took: float,
        sample_took: float,
        prep_timings: dict[str, float],
        batch_metadata,
        num_tokens: int,
        padded_num_reqs: int,
        sampler_padded_num_reqs: int,
        sampler_num_reqs: int,
        extra: dict[str, tp.Any],
    ) -> tuple[dict[str, tp.Any], float, float]:
        """Build the per-step metrics dict merged with PP and batch-preparer timings."""
        execute_total_took = time.time() - start_prep
        execute_overhead_took = max(0.0, float(execute_total_took - (prep_took + exec_took + sample_took)))
        metrics: dict[str, tp.Any] = {
            "exec_time": exec_took,
            "sample_time": sample_took,
            "prep_time": prep_took,
            **prep_timings,
            "execute_overhead_time": execute_overhead_took,
            "buckets_processed": int(batch_metadata.input_ids_buf.shape[-1]),
            "token_bucket": int(num_tokens),
            "padded_num_reqs": int(padded_num_reqs),
            "sampler_padded_num_reqs": int(sampler_padded_num_reqs),
            "sampler_num_reqs": int(sampler_num_reqs),
            **extra,
            **self._model_executor.last_pipeline_stats(),
            **self._batch_preparer.last_prep_stats,
        }
        return metrics, execute_overhead_took, execute_total_took

    def execute(
        self,
        num_tokens: int,
        scheduled_full_cpu: numpy.ndarray,
        req_num_tokens_full_cpu: numpy.ndarray,
        active_mask_full_cpu: numpy.ndarray,
        window_row_indices_cpu: numpy.ndarray,
        input_ids_buf: jax.Array,
        position_ids_buf: jax.Array,
        padded_num_reqs: int,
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
        sampling_constraints: SamplingConstraints | None = None,
        recurrent_slot_indices_cpu: numpy.ndarray | None = None,
        page_table_version: int | None = None,
        spec_recurrent_commit_cpu: numpy.ndarray | None = None,
        mrope_position_ids_cpu: numpy.ndarray | None = None,
        prefill_embeds_cpu: numpy.ndarray | None = None,
        prefill_embeds_mask_cpu: numpy.ndarray | None = None,
        visual_pos_masks_cpu: numpy.ndarray | None = None,
        deepstack_visual_embeds_cpu: list[numpy.ndarray] | None = None,
        pixel_values: numpy.ndarray | None = None,
        image_grid_thw: numpy.ndarray | None = None,
        pixel_values_videos: numpy.ndarray | None = None,
        video_grid_thw: numpy.ndarray | None = None,
        device_token_handoff: DeviceInputTokenHandoff | None = None,
        wait_for_outputs: bool = True,
        model_side_inputs_cpu: dict[str, numpy.ndarray] | None = None,
        cache_group_inputs: tuple[CacheGroupInputs, ...] = (),
        spec_window_handoff: DeviceSpecWindowHandoff | None = None,
    ) -> tuple[
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array | None,
        dict[str, float | int],
    ]:
        """Run one end-to-end step (metadata prep, model forward, sampling) and return outputs + metrics."""

        def _prof_log(fmt: str, *args: tp.Any) -> None:
            if self._verbose and num_tokens > 0:
                logger.info(fmt, *args)

        if cache_group_inputs or getattr(self, "cache_group_configs", ()):
            validate_cache_group_inputs(self.cache_group_configs, cache_group_inputs)
            if self._pp_microbatch is not None and not getattr(self._pp_microbatch, "supports_cache_groups", False):
                raise NotImplementedError(
                    "The PP microbatch executor must window every cache group before grouped execution"
                )
        _prof_log(
            "[esurge-prof-exec] enter tok=%d reqs=%d wait=%s",
            int(num_tokens),
            int(padded_num_reqs),
            bool(wait_for_outputs),
        )

        recurrent_group_size = int(getattr(self, "recurrent_slot_group_size", 1) or 1)
        recurrent_fed_mask: numpy.ndarray | None = None
        if recurrent_group_size > 1 and recurrent_slot_indices_cpu is not None:
            skip_host_read_mask: numpy.ndarray | None = None
            if spec_window_handoff is not None and not isinstance(spec_window_handoff.sources, jax.Array):
                sources_host = numpy.asarray(spec_window_handoff.sources, dtype=numpy.int32)
                n_rows = min(
                    int(self._recurrent_base_cpu.shape[1]),
                    len(scheduled_full_cpu),
                    len(num_computed_tokens_cpu),
                    len(recurrent_slot_indices_cpu),
                )
                recurrent_fed_mask = numpy.zeros((n_rows,), dtype=bool)
                src_len = min(n_rows, int(sources_host.shape[1])) if sources_host.ndim == 2 else 0
                if src_len > 0:
                    recurrent_fed_mask[:src_len] = sources_host[0, :src_len] >= 0
                if spec_window_handoff.rewrite_recurrent_base:
                    skip_host_read_mask = recurrent_fed_mask
            spec_recurrent_commit_cpu = self._recurrent_slot_bases(
                scheduled_full_cpu,
                num_computed_tokens_cpu,
                recurrent_slot_indices_cpu,
                skip_host_read_mask=skip_host_read_mask,
            )

        loc = locals()
        step_host_kwargs = {k: loc[k] for k in _STEP_HOST_KEYS}

        has_recurrent_views = isinstance(self.kv_pages, HybridCache) and bool(
            _recurrent_leaf_entries(self.kv_pages.views)
        )
        microbatch_unsupported = (
            bool(model_side_inputs_cpu)
            or self._slot_indexed_state
            or has_recurrent_views
            or self._batch_preparer._uses_spmd_dp()
            or spec_recurrent_commit_cpu is not None
            or spec_window_handoff is not None
            or int(getattr(self._model_executor, "full_hidden_state_max_tokens", 0) or 0) > 0
            or sampling_constraints is not None
        )
        if self._pp_microbatch is not None and not microbatch_unsupported:
            microbatch_result = self._pp_microbatch.try_execute(
                num_tokens=num_tokens,
                padded_num_reqs=padded_num_reqs,
                req_num_tokens_full_cpu=req_num_tokens_full_cpu,
                device_token_handoff=device_token_handoff,
                wait_for_outputs=wait_for_outputs,
                **step_host_kwargs,
                **({"cache_group_inputs": cache_group_inputs} if cache_group_inputs else {}),
            )
            if microbatch_result is not None:
                self.last_spec_window_delta = None
                _prof_log("[esurge-prof-exec] microbatch path returned tok=%d", int(num_tokens))
                return microbatch_result

        start_prep = time.time()
        prep_timings = dict.fromkeys(
            (
                "prep_batch_metadata_time",
                "prep_handoff_time",
                "prep_sampler_window_time",
                "prep_ensure_variants_time",
                "prep_pack_inputs_time",
            ),
            0.0,
        )
        batch_metadata, input_ids_buf, position_ids_buf, scheduled_full, active_mask_full = self.prepare_batch_metadata(
            cache_group_inputs=cache_group_inputs,
            num_tokens_static=num_tokens,
            padded_num_reqs_in=padded_num_reqs,
            page_table_version=page_table_version,
            recurrent_slot_indices_cpu=recurrent_slot_indices_cpu,
            spec_recurrent_commit_cpu=spec_recurrent_commit_cpu,
            model_side_inputs_cpu=model_side_inputs_cpu,
            **step_host_kwargs,
        )
        prep_timings["prep_batch_metadata_time"] = time.time() - start_prep
        _prof_log("[esurge-prof-exec] prepared metadata tok=%d", int(num_tokens))

        if device_token_handoff is not None:
            t0 = time.time()
            batch_metadata = self._apply_device_token_handoff(batch_metadata, device_token_handoff)
            input_ids_buf = batch_metadata.input_ids_buf
            prep_timings["prep_handoff_time"] = time.time() - t0
        self.last_spec_window_delta = None
        if spec_window_handoff is not None:
            t0 = time.time()
            batch_metadata, self.last_spec_window_delta = self._batch_preparer.apply_spec_window_handoff(
                batch_metadata, spec_window_handoff
            )
            if (
                recurrent_group_size > 1
                and recurrent_slot_indices_cpu is not None
                and self.last_spec_window_delta is not None
            ):
                self._record_pending_recurrent_base_deltas(
                    scheduled_cpu=scheduled_full_cpu,
                    slot_indices_cpu=recurrent_slot_indices_cpu,
                    delta_dev=self.last_spec_window_delta,
                    fed_mask=recurrent_fed_mask,
                )
            input_ids_buf, position_ids_buf = batch_metadata.input_ids_buf, batch_metadata.position_ids_buf
            prep_timings["prep_handoff_time"] += time.time() - t0

        self.last_batch_metadata = batch_metadata
        window_emits_token = self._window_emits_token(
            scheduled_full_cpu=scheduled_full_cpu,
            active_mask_full_cpu=active_mask_full_cpu,
            req_num_tokens_full_cpu=req_num_tokens_full_cpu,
            num_computed_tokens_cpu=num_computed_tokens_cpu,
            padded_num_reqs=padded_num_reqs,
        )
        is_decode_window = self._is_decode_only_window(
            scheduled_full_cpu=scheduled_full_cpu,
            active_mask_full_cpu=active_mask_full_cpu,
            padded_num_reqs=padded_num_reqs,
        )
        use_pipeline_runtime_for_window = bool(
            self.model.mesh.is_mpmd and self._model_executor.pipeline_runtime is not None and is_decode_window
        )

        # MPMD prefill-only shortcut: run backbone only, skip LM head and sampler.
        if self.model.mesh.is_mpmd and not window_emits_token:
            if not self._has_backbone_variant(int(num_tokens), use_pipeline_runtime=use_pipeline_runtime_for_window):
                raise RuntimeError(
                    "Missing precompiled MPMD prefill backbone bucket "
                    f"num_tokens={int(num_tokens)} use_pipeline_runtime={use_pipeline_runtime_for_window}. "
                    "Runtime compilation is disabled; include this bucket in compile()."
                )
            _prof_log(
                "[esurge-prof-exec] prefill-only backbone ready tok=%d pp_runtime=%s",
                int(num_tokens),
                use_pipeline_runtime_for_window,
            )
            t0 = time.time()
            inputs = self._pack_step_inputs(scheduled_full, active_mask_full, batch_metadata)
            prep_timings["prep_pack_inputs_time"] = time.time() - t0
            prep_took = time.time() - start_prep

            start_exec = time.time()
            _prof_log("[esurge-prof-exec] launching prefill-only backbone tok=%d", int(num_tokens))
            backbone_fn = self._model_executor.get_backbone(
                num_tokens=num_tokens, use_pipeline_runtime=use_pipeline_runtime_for_window
            )
            with forward_autotune_only():
                backbone_outputs = backbone_fn(self.graphstate, self.graphother, inputs.kv_pages, inputs.batch_metadata)
            self.kv_pages = backbone_outputs.kv_pages
            if wait_for_outputs:
                _prof_log("[esurge-prof-exec] waiting prefill-only backbone tok=%d", int(num_tokens))
                jax.block_until_ready(backbone_outputs.hidden_states)
            exec_took = time.time() - start_exec
            out_tokens_full, valid_mask_full = put_host_payload(
                (
                    numpy.full((int(padded_num_reqs),), -1, dtype=numpy.int32),
                    numpy.zeros((int(padded_num_reqs),), dtype=numpy.bool_),
                ),
                self._empty_sharding,
                host_payloads_replicated=self.host_payloads_replicated,
            )
            metrics, _, _ = self._build_step_metrics(
                start_prep=start_prep,
                prep_took=prep_took,
                exec_took=exec_took,
                sample_took=0.0,
                prep_timings=prep_timings,
                batch_metadata=batch_metadata,
                num_tokens=num_tokens,
                padded_num_reqs=padded_num_reqs,
                sampler_padded_num_reqs=0,
                sampler_num_reqs=0,
                extra={"prefill_only": 1},
            )
            self.last_hidden_layout = "tokens"
            return (
                out_tokens_full,
                valid_mask_full,
                input_ids_buf,
                position_ids_buf,
                backbone_outputs.hidden_states,
                None,
                metrics,
            )

        t0 = time.time()
        model_logits_padded_num_reqs = int(padded_num_reqs)
        if not self.model.mesh.is_mpmd:
            spmd_bucket_map = getattr(self, "_spmd_model_req_bucket_by_tokens", None)
            if spmd_bucket_map and int(num_tokens) in spmd_bucket_map:
                candidate_reqs = int(spmd_bucket_map[int(num_tokens)])
                if candidate_reqs >= int(padded_num_reqs):
                    model_logits_padded_num_reqs = candidate_reqs

        need_penalties = bool(
            numpy.any(frequency_penalties_cpu != 0.0)
            or numpy.any(presence_penalties_cpu != 0.0)
            or numpy.any(repetition_penalties_cpu != 1.0)
        )
        sampler_window_kwargs = {"padded_num_reqs": padded_num_reqs, **{k: loc[k] for k in _SAMPLER_WINDOW_KEYS}}

        fast_spmd_greedy_host = False
        valid_mask_padded_cpu: numpy.ndarray | None = None
        sampler_num_reqs = sampler_padded_num_reqs = sampler_total_tokens = 0
        if (
            not self.model.mesh.is_mpmd
            and not self._model_executor._uses_mpmd_mesh()
            and not self._debug_mode
            and not need_penalties
            and sampling_constraints is None
            and model_logits_padded_num_reqs >= int(padded_num_reqs)
        ):
            n_pad = int(padded_num_reqs)
            n_avail = min(
                n_pad,
                len(scheduled_full_cpu),
                len(active_mask_full_cpu),
                len(window_row_indices_cpu),
                len(num_computed_tokens_cpu),
                len(temperature_cpu),
                len(req_num_tokens_full_cpu),
            )
            active_sched = active_mask_full_cpu[:n_avail].astype(numpy.bool_, copy=False) & (
                scheduled_full_cpu[:n_avail] > 0
            )
            if numpy.any(active_sched) and bool(
                numpy.all(numpy.where(active_sched, temperature_cpu[:n_avail] <= 0.0, True))
            ):
                fast_spmd_greedy_host = True
                seq_lens_avail = num_computed_tokens_cpu[:n_avail] + scheduled_full_cpu[:n_avail]
                valid_mask_padded_cpu = numpy.zeros((n_pad,), dtype=numpy.bool_)
                valid_mask_padded_cpu[:n_avail] = active_sched & (seq_lens_avail >= req_num_tokens_full_cpu[:n_avail])
                if wait_for_outputs:
                    sampler_total_tokens = int(numpy.sum(seq_lens_avail[active_sched]))
        if not fast_spmd_greedy_host:
            sampler_num_reqs, sampler_padded_num_reqs, sampler_total_tokens = self._prepare_compact_sampler_window(
                **sampler_window_kwargs
            )
            sampler_prefix = self._sampler_prefix_cpu_by_reqs.get(int(sampler_padded_num_reqs))
            if sampler_prefix is None:
                sampler_prefix = numpy.arange(int(sampler_padded_num_reqs), dtype=numpy.int32)
                self._sampler_prefix_cpu_by_reqs[int(sampler_padded_num_reqs)] = sampler_prefix
            if self.model.mesh.is_mpmd and self._model_executor.supports_pipeline_model_step:
                live_sampler_count = int(sampler_num_reqs)
                if live_sampler_count == 0 or numpy.array_equal(
                    self._sampler_gather_positions_cpu[:live_sampler_count], sampler_prefix[:live_sampler_count]
                ):
                    model_logits_padded_num_reqs = self._pipeline_model_logits_bucket(
                        padded_num_reqs=padded_num_reqs, sampler_padded_num_reqs=sampler_padded_num_reqs
                    )
        prep_timings["prep_sampler_window_time"] = time.time() - t0

        t0 = time.time()
        self._require_precompiled_variants(
            num_tokens=num_tokens,
            padded_num_reqs=model_logits_padded_num_reqs,
            sampler_padded_num_reqs=sampler_padded_num_reqs,
            use_pipeline_runtime=use_pipeline_runtime_for_window,
            check_sampler=not fast_spmd_greedy_host,
        )
        prep_timings["prep_ensure_variants_time"] = time.time() - t0
        _prof_log(
            "[esurge-prof-exec] variants ready tok=%d model_reqs=%d sampler_reqs=%d pp_runtime=%s",
            int(num_tokens),
            int(model_logits_padded_num_reqs),
            int(sampler_padded_num_reqs),
            use_pipeline_runtime_for_window,
        )

        t0 = time.time()
        inputs = self._pack_step_inputs(scheduled_full, active_mask_full, batch_metadata)
        prep_timings["prep_pack_inputs_time"] = time.time() - t0
        prep_took = time.time() - start_prep
        if self._debug_mode and (baseline := self._debug_baselines.get(f"{num_tokens}_hash_in_backbone")) is not None:
            _tree_hash_diff(baseline, _tree_hash((self.graphstate, self.graphother, inputs)))

        if fast_spmd_greedy_host:
            use_greedy_argmax_fastpath = True
        else:
            spnr = int(sampler_padded_num_reqs)
            sampler_active_cpu = self._sampler_active_mask_cpu[:spnr].astype(numpy.bool_, copy=False)
            req_num_tokens_for_sampler = numpy.zeros((spnr,), dtype=numpy.int32)
            live_gather_positions = self._sampler_gather_positions_cpu[: int(sampler_num_reqs)]
            if int(sampler_num_reqs) > 0:
                req_num_tokens_for_sampler[: int(sampler_num_reqs)] = req_num_tokens_full_cpu[live_gather_positions]
            valid_mask_cpu = (
                sampler_active_cpu
                & (self._sampler_scheduled_cpu[:spnr] > 0)
                & (self._sampler_seq_lens_cpu[:spnr] >= req_num_tokens_for_sampler)
            )
            use_greedy_argmax_fastpath = bool(
                not need_penalties
                and sampling_constraints is None
                and not self._model_executor._uses_mpmd_mesh()
                and model_logits_padded_num_reqs >= int(padded_num_reqs)
                and numpy.all(numpy.where(sampler_active_cpu, self._sampler_temperature_cpu[:spnr] <= 0.0, True))
            )

        start_exec = time.time()
        _prof_log("[esurge-prof-exec] launching model tok=%d", int(num_tokens))
        model_outputs = self.execute_model(
            num_tokens=num_tokens,
            padded_num_reqs=model_logits_padded_num_reqs,
            inputs=inputs,
            use_pipeline_runtime=use_pipeline_runtime_for_window,
            decode_only=bool(not self.model.mesh.is_mpmd and is_decode_window),
        )
        model_enqueue_took = time.time() - start_exec
        _prof_log("[esurge-prof-exec] model launched tok=%d", int(num_tokens))

        if (
            self._debug_mode
            and (baseline := self._debug_baselines.get(f"{num_tokens}_{sampler_padded_num_reqs}_hash_in_sampler"))
            is not None
        ):
            spnr = int(sampler_padded_num_reqs)
            sampler_inputs = (
                sampler_padded_num_reqs,
                sampler_num_reqs,
                sampler_total_tokens,
                *(getattr(self, attr)[:spnr] for attr in _SAMPLER_READONLY_ATTRS[:14]),
            )
            _tree_hash_diff(baseline, _tree_hash(sampler_inputs))

        token_indexed_logits = (
            not self.model.mesh.is_mpmd
            and int(num_tokens) < model_logits_padded_num_reqs
            and int(model_outputs.logits.shape[0]) == int(num_tokens)
        )
        in_step_greedy = getattr(model_outputs, "greedy_tokens", None)
        use_greedy_argmax_fastpath = bool(
            use_greedy_argmax_fastpath
            and (
                in_step_greedy is not None
                or (not token_indexed_logits and int(model_outputs.logits.shape[0]) >= int(padded_num_reqs))
            )
        )
        greedy_argmax_took = 0.0
        if use_greedy_argmax_fastpath:
            sampler_enqueue_took = 0.0
            t0 = time.time()
            if valid_mask_padded_cpu is None:
                valid_mask_padded_cpu = numpy.zeros((int(padded_num_reqs),), dtype=numpy.bool_)
                if int(sampler_num_reqs) > 0:
                    valid_mask_padded_cpu[live_gather_positions] = valid_mask_cpu[: int(sampler_num_reqs)]
            valid_mask_dev = self._greedy_valid_mask_device(valid_mask_padded_cpu)
            if in_step_greedy is not None and not wait_for_outputs:
                out_tokens_full, valid_mask_full, rng_key_out = in_step_greedy, valid_mask_dev, self.rng_key
            else:
                greedy_fn = _mask_greedy_tokens if in_step_greedy is not None else _greedy_argmax_tokens
                greedy_src = in_step_greedy if in_step_greedy is not None else model_outputs.logits
                rng_key_out, out_tokens_full, valid_mask_full = greedy_fn(
                    greedy_src,
                    valid_mask_dev,
                    self.rng_key,
                    self._greedy_total_tokens_device(int(sampler_total_tokens)),
                    padded_num_reqs=int(padded_num_reqs),
                )
            token_counts_out = self._sampler_token_counts
            greedy_argmax_took = time.time() - t0
            _prof_log("[esurge-prof-exec] greedy argmax launched tok=%d", int(num_tokens))
        else:
            if fast_spmd_greedy_host:
                sampler_num_reqs, sampler_padded_num_reqs, sampler_total_tokens = self._prepare_compact_sampler_window(
                    **sampler_window_kwargs
                )
                live_gather_positions = self._sampler_gather_positions_cpu[: int(sampler_num_reqs)]
                self._require_precompiled_variants(
                    num_tokens=num_tokens,
                    padded_num_reqs=model_logits_padded_num_reqs,
                    sampler_padded_num_reqs=sampler_padded_num_reqs,
                    use_pipeline_runtime=use_pipeline_runtime_for_window,
                    check_sampler=True,
                )
            logits_gather_positions_cpu = None
            if token_indexed_logits:
                logits_gather_positions_cpu = numpy.zeros((int(sampler_padded_num_reqs),), dtype=numpy.int32)
                if int(sampler_num_reqs) > 0:
                    logits_indices_cpu = getattr(self._batch_preparer, "last_logits_indices_cpu", None)
                    if logits_indices_cpu is not None:
                        logits_gather_positions_cpu[: int(sampler_num_reqs)] = logits_indices_cpu[live_gather_positions]
                    else:
                        sched_win = self.sampler_runtime._padded_cpu_window(
                            scheduled_full_cpu, padded_num_reqs=int(padded_num_reqs), dtype=numpy.int32, fill_value=0
                        )
                        logits_gather_positions_cpu[: int(sampler_num_reqs)] = numpy.maximum(
                            numpy.cumsum(sched_win)[live_gather_positions] - 1, 0
                        )
            t0 = time.time()
            rng_key_out, out_tokens_full, valid_mask_full, token_counts_out = self.sample_tokens(
                num_tokens=num_tokens,
                padded_num_reqs=padded_num_reqs,
                sampler_padded_num_reqs=sampler_padded_num_reqs,
                sampler_num_reqs=sampler_num_reqs,
                sampler_total_tokens=sampler_total_tokens,
                req_num_tokens_full_cpu=req_num_tokens_full_cpu,
                logits=model_outputs.logits,
                rng_key=self.rng_key,
                need_penalties=need_penalties,
                sampling_constraints=sampling_constraints,
                logits_gather_positions_cpu=logits_gather_positions_cpu,
            )
            sampler_enqueue_took = time.time() - t0
            _prof_log("[esurge-prof-exec] sampler launched tok=%d", int(num_tokens))

        self.rng_key = rng_key_out
        self._sampler_token_counts = token_counts_out
        logits_wait_took = 0.0
        if wait_for_outputs:
            _prof_log("[esurge-prof-exec] waiting model logits tok=%d", int(num_tokens))
            t0 = time.time()
            jax.block_until_ready(model_outputs.logits)
            logits_wait_took = time.time() - t0
            exec_took = time.time() - start_exec
            t0 = time.time()
            _prof_log("[esurge-prof-exec] waiting sampler tok=%d", int(num_tokens))
            jax.block_until_ready(out_tokens_full)
            sample_took = time.time() - t0
        else:
            exec_took = time.time() - start_exec
            sample_took = 0.0

        metrics, execute_overhead_took, execute_total_took = self._build_step_metrics(
            start_prep=start_prep,
            prep_took=prep_took,
            exec_took=exec_took,
            sample_took=sample_took,
            prep_timings=prep_timings,
            batch_metadata=batch_metadata,
            num_tokens=num_tokens,
            padded_num_reqs=padded_num_reqs,
            sampler_padded_num_reqs=sampler_padded_num_reqs,
            sampler_num_reqs=sampler_num_reqs,
            extra={
                "model_enqueue_time": model_enqueue_took,
                "sampler_enqueue_time": sampler_enqueue_took,
                "logits_wait_time": logits_wait_took,
                "exec_enqueue_time": model_enqueue_took + sampler_enqueue_took,
                "exec_wait_time": logits_wait_took,
                "sampler_wait_time": sample_took,
                "greedy_argmax_time": greedy_argmax_took,
                "greedy_argmax_fastpath": int(use_greedy_argmax_fastpath),
            },
        )
        _prof_log(
            "[esurge-prof-exec] tok=%d reqs=%d sampler_reqs=%d prep=%.3fms "
            "prep_batch=%.3fms handoff=%.3fms samplerwin=%.3fms ensure=%.3fms "
            "pack=%.3fms fwd=%.3fms sample=%.3fms overhead=%.3fms total=%.3fms",
            int(num_tokens),
            int(padded_num_reqs),
            int(sampler_padded_num_reqs),
            prep_took * 1e3,
            *(v * 1e3 for v in prep_timings.values()),
            exec_took * 1e3,
            sample_took * 1e3,
            execute_overhead_took * 1e3,
            execute_total_took * 1e3,
        )

        self.last_logits_layout = "tokens" if token_indexed_logits else "requests"
        if self.model.mesh.is_mpmd:
            self.last_hidden_layout = (
                "requests"
                if (use_pipeline_runtime_for_window and self._model_executor.supports_pipeline_model_step)
                else "tokens"
            )
        else:
            full_hidden_limit = int(getattr(self._model_executor, "full_hidden_state_max_tokens", 0) or 0)
            self.last_hidden_layout = (
                "tokens" if (full_hidden_limit > 0 and int(num_tokens) <= full_hidden_limit) else "requests"
            )

        return (
            out_tokens_full,
            valid_mask_full,
            input_ids_buf,
            position_ids_buf,
            model_outputs.hidden_states,
            model_outputs.logits,
            metrics,
        )

    _apply_device_token_handoff = staticmethod(BatchMetadataPreparer._apply_device_token_handoff)

    def _greedy_valid_mask_device(self, valid_mask_cpu) -> jax.Array:
        """Device copy of the greedy valid mask, cached by bytes when broadcast is not needed."""
        replicated = getattr(self, "host_payloads_replicated", False)
        if host_payload_broadcast_needed(replicated):
            return _broadcast_put(
                numpy.asarray(valid_mask_cpu, dtype=numpy.bool_),
                self._empty_sharding,
                host_payloads_replicated=replicated,
            )
        key = valid_mask_cpu.tobytes()
        cached = getattr(self, "_greedy_mask_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        self._greedy_mask_cache = (
            key,
            put_host_payload(valid_mask_cpu, self._empty_sharding, host_payloads_replicated=replicated),
        )
        return self._greedy_mask_cache[1]

    def _greedy_total_tokens_device(self, total_tokens: int) -> jax.Array:
        """Device scalar for greedy RNG fold-in, cached per value when broadcast is not needed."""
        replicated = getattr(self, "host_payloads_replicated", False)
        arr = numpy.asarray(total_tokens, dtype=numpy.int32)
        if host_payload_broadcast_needed(replicated):
            return _broadcast_put(arr, self._empty_sharding, host_payloads_replicated=replicated)
        cache = self.__dict__.setdefault("_greedy_total_tokens_cache", {})
        if total_tokens not in cache:
            cache[total_tokens] = put_host_payload(arr, self._empty_sharding, host_payloads_replicated=replicated)
        return cache[total_tokens]

    def execute_model(
        self,
        num_tokens: int,
        padded_num_reqs: int,
        inputs: StepFunctionInputs,
        use_pipeline_runtime: bool = True,
        decode_only: bool = False,
    ) -> ModelStepOutputs:
        """Run the compiled model step and update ``self.kv_pages``."""
        effective_use_pipeline_runtime = bool(use_pipeline_runtime)
        if (
            getattr(self.model.mesh, "is_mpmd", False)
            and getattr(self._model_executor, "pipeline_runtime", None) is None
        ):
            effective_use_pipeline_runtime = False
        model_fn = self._model_executor.get_compiled(
            num_tokens=num_tokens,
            padded_num_reqs=padded_num_reqs,
            use_pipeline_runtime=effective_use_pipeline_runtime,
            decode_only=decode_only,
        )
        if not self.model.mesh.is_mpmd:
            self.last_model_step_key = self._model_executor.model_step_key(
                num_tokens, padded_num_reqs, decode_only=decode_only
            )
        graphstate_arg, graphother_arg = self._model_executor.runtime_graph_args()
        with forward_autotune_only():
            outputs = model_fn(graphstate_arg, graphother_arg, inputs.kv_pages, inputs.batch_metadata)
        self.kv_pages = outputs.kv_pages
        return outputs

    def shutdown(self) -> None:
        """Shut down sub-executor background workers (restartable)."""
        model_executor = getattr(self, "_model_executor", None)
        if model_executor is not None and hasattr(model_executor, "shutdown"):
            model_executor.shutdown()

    def close(self) -> None:
        """Terminal teardown: drop caches/sub-executors and break reference cycles."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        has_executors = getattr(self, "_model_executor", None) and getattr(self, "_sampler_executor", None)
        for label, fn in (
            ("destroy_kv_cache", self.destroy_kv_cache),
            (
                "release_model_state",
                (lambda: self.release_model_state(clear_compiled_cache=True)) if has_executors else None,
            ),
            ("shutdown", self.shutdown),
        ):
            if fn is not None:
                try:
                    fn()
                except Exception:
                    logger.debug("ExecutionManager close: %s failed", label, exc_info=True)
        for attr in ("_pp_microbatch", "_compile_orchestrator"):
            helper = self.__dict__.pop(attr, None) if attr == "_compile_orchestrator" else getattr(self, attr, None)
            if helper is not None:
                if callable(getattr(helper, "close", None)):
                    helper.close()
                else:
                    if callable(getattr(helper, "clear_cache", None)):
                        helper.clear_cache()
                    if hasattr(helper, "_manager"):
                        helper._manager = None
            if attr == "_pp_microbatch" and hasattr(self, attr):
                self._pp_microbatch = None
        for attr in ("sampler_runtime", "_batch_preparer", "_model_executor", "_sampler_executor"):
            if hasattr(self, attr):
                setattr(self, attr, None)

    def _apply_recurrent_pool_transform(
        self,
        transform_pool: tp.Callable[[int, list[jax.Array], bool], list[jax.Array] | None],
        make_sidecar_indices: tp.Callable[[int], tuple[numpy.ndarray, numpy.ndarray] | None],
    ) -> None:
        """Apply a fused pool transform and matching sidecar transform to ``HybridCache`` views."""
        cache = self.kv_pages
        if not isinstance(cache, HybridCache):
            return
        new_views = list(cache.views)
        entries = _recurrent_leaf_entries(new_views)
        replicated = getattr(self, "host_payloads_replicated", False)
        results_by_pool: dict[tuple[int, tuple[int, ...]], list[jax.Array]] = {}
        for key, arrays in _bucket_leaf_arrays(entries).items():
            transformed = transform_pool(key[0], arrays, replicated)
            if transformed is not None:
                results_by_pool[key] = transformed
        changed = _write_back_leaf_results(new_views, entries, results_by_pool)
        changed = (
            _transform_recurrent_sidecars(new_views, make_sidecar_indices, host_payloads_replicated=replicated)
            or changed
        )
        if changed:
            self.kv_pages = HybridCache(views=new_views)

    def clear_recurrent_slots(self, slot_indices: list[int]) -> None:
        """Zero recurrent/SSM/compressed-window state in freed slots before reuse."""
        if not slot_indices:
            return
        by_slot = getattr(self, "_recurrent_base_by_slot", None)
        pending_deltas = getattr(self, "_pending_recurrent_base_deltas", None)
        if by_slot is not None or pending_deltas:
            for s in slot_indices:
                idx = int(s)
                if by_slot is not None and 0 <= idx < int(by_slot.shape[0]):
                    by_slot[idx] = 0
                if pending_deltas is not None:
                    pending_deltas.pop(idx, None)
        cache = self.kv_pages
        from easydel.caching import CompressedWindowCache
        from easydel.caching.compressed_window import SharedCompressedWindowCache

        if isinstance(cache, CompressedWindowCache | SharedCompressedWindowCache):
            self.kv_pages = cache.reset_slots(numpy.asarray(sorted({int(s) for s in slot_indices}), dtype=numpy.int32))
            return
        if not isinstance(cache, HybridCache):
            return

        slot_indices_to_clear = list(slot_indices)
        candidate_count = max(0, int(getattr(self, "speculative_recurrent_state_tokens", 0) or 0))
        if candidate_count > 0:
            base_slots = int(self.max_num_reqs)
            for slot in slot_indices:
                if 0 <= int(slot) < base_slots:
                    slot_indices_to_clear.extend(base_slots + k * base_slots + int(slot) for k in range(candidate_count))

        def _keep_mask(n_slots: int) -> numpy.ndarray | None:
            filtered = sorted({int(s) for s in slot_indices_to_clear if 0 <= int(s) < n_slots})
            if not filtered:
                return None
            keep = numpy.ones((n_slots,), dtype=bool)
            keep[numpy.asarray(filtered, dtype=numpy.int32)] = False
            return keep

        def _zero_pool(n_slots: int, arrays: list[jax.Array], replicated: bool) -> list[jax.Array] | None:
            keep_np = _keep_mask(n_slots)
            if keep_np is None:
                return None
            transform = _jit_zero_rows(tuple(array.sharding for array in arrays))
            keep_dev = _place_recurrent_host_payload(keep_np, arrays[0], host_payloads_replicated=replicated)
            return list(transform(arrays, keep_dev))

        def _sidecar_clear(n_slots: int):
            keep = _keep_mask(n_slots)
            return None if keep is None else (numpy.arange(n_slots, dtype=numpy.int32), keep)

        self._apply_recurrent_pool_transform(_zero_pool, _sidecar_clear)

    def reset_recurrent_bases(self) -> None:
        """Reset tracked verify-contract recurrent slot bases and pending overlapped deltas."""
        by_slot = getattr(self, "_recurrent_base_by_slot", None)
        if by_slot is not None:
            by_slot.fill(0)
        pending = getattr(self, "_pending_recurrent_base_deltas", None)
        if pending is not None:
            pending.clear()

    def _flush_pending_recurrent_bases(self, slots_needed: typing.Iterable[int]) -> None:
        """Apply deferred overlapped ``-delta`` corrections for ``slots_needed`` before host read."""
        pending = getattr(self, "_pending_recurrent_base_deltas", None)
        if not pending:
            return
        needed_delta_ids = {id(entry[0]) for slot in slots_needed if (entry := pending.get(int(slot))) is not None}
        if not needed_delta_ids:
            return
        by_slot = self._recurrent_base_by_slot
        host_deltas: dict[int, numpy.ndarray] = {}
        to_pop: list[int] = []
        for slot, (delta_dev, row_idx) in pending.items():
            did = id(delta_dev)
            if did not in needed_delta_ids:
                continue
            arr = host_deltas.get(did)
            if arr is None:
                arr = numpy.asarray(delta_dev, dtype=numpy.int64).reshape(-1)
                host_deltas[did] = arr
            if 0 <= row_idx < arr.shape[0] and 0 <= slot < by_slot.shape[0]:
                by_slot[slot] -= int(arr[row_idx])
            to_pop.append(slot)
        for slot in to_pop:
            pending.pop(slot, None)

    def _record_pending_recurrent_base_deltas(
        self,
        *,
        scheduled_cpu: numpy.ndarray,
        slot_indices_cpu: numpy.ndarray,
        delta_dev: jax.Array,
        fed_mask: numpy.ndarray | None,
    ) -> None:
        """Record deferred ``delta`` corrections for slots written during an overlapped step."""
        by_slot = getattr(self, "_recurrent_base_by_slot", None)
        if by_slot is None:
            return
        pending = getattr(self, "_pending_recurrent_base_deltas", None)
        if pending is None:
            pending = {}
            self._pending_recurrent_base_deltas = pending
        n = min(int(self._recurrent_base_cpu.shape[1]), len(scheduled_cpu), len(slot_indices_cpu))
        sched = numpy.asarray(scheduled_cpu[:n], dtype=numpy.int64)
        slots = numpy.asarray(slot_indices_cpu[:n], dtype=numpy.int64)
        for row in range(n):
            slot = int(slots[row])
            if sched[row] <= 0 or not (0 <= slot < by_slot.shape[0]):
                continue
            if fed_mask is not None and (row >= len(fed_mask) or not bool(fed_mask[row])):
                continue
            pending[slot] = (delta_dev, row)

    def _recurrent_slot_bases(
        self,
        scheduled_cpu: numpy.ndarray,
        num_computed_cpu: numpy.ndarray,
        slot_indices_cpu: numpy.ndarray,
        *,
        skip_host_read_mask: numpy.ndarray | None = None,
    ) -> numpy.ndarray:
        """Return pre-step slot bases ``[2, max_num_reqs]`` and record post-step bases."""
        width = self.recurrent_slot_group_size
        out = self._recurrent_base_cpu
        out.fill(0)
        by_slot = self._recurrent_base_by_slot
        n = min(out.shape[1], len(scheduled_cpu), len(num_computed_cpu), len(slot_indices_cpu))
        sched = numpy.asarray(scheduled_cpu[:n], dtype=numpy.int64)
        computed = numpy.asarray(num_computed_cpu[:n], dtype=numpy.int64)
        slots = numpy.asarray(slot_indices_cpu[:n], dtype=numpy.int64)
        live = (sched > 0) & (slots >= 0) & (slots < by_slot.shape[0])
        if skip_host_read_mask is not None:
            skip = numpy.zeros((n,), dtype=bool)
            m = min(n, len(skip_host_read_mask))
            skip[:m] = numpy.asarray(skip_host_read_mask[:m], dtype=bool)
            need_host_read = live & ~skip
        else:
            need_host_read = live
        if numpy.any(need_host_read):
            self._flush_pending_recurrent_bases(int(s) for s in slots[need_host_read])
        out[0, :n] = numpy.where(live, by_slot[numpy.clip(slots, 0, by_slot.shape[0] - 1)], 0)
        live_slots = slots[live]
        by_slot[live_slots] = (computed + numpy.where(sched <= width, 1, sched))[live]
        pending = getattr(self, "_pending_recurrent_base_deltas", None)
        if pending:
            for s in live_slots:
                pending.pop(int(s), None)
        return out

    def _recurrent_snapshot_store(self, leaves: list[tuple[int, str, typing.Any]]) -> list[jax.Array]:
        """Return (allocating on first use) snapshot device arrays matching ``leaves``."""
        signature = tuple((idx, name, tuple(array.shape[1:]), str(array.dtype)) for idx, name, array in leaves)
        store = getattr(self, "_recurrent_snapshot_arrays", None)
        if store is not None and getattr(self, "_recurrent_snapshot_signature", None) == signature:
            return store
        unsupported = [f"view {idx}.{name}" for idx, name, array in leaves if not isinstance(array, jax.Array)]
        if unsupported:
            raise RuntimeError(
                "Recurrent prefix snapshots need plain device arrays for per-slot state; got "
                f"{', '.join(unsupported)}. Set cache.recurrent_prefix_snapshots=0 to disable prefix caching instead."
            )
        num_slots = int(getattr(self, "recurrent_snapshot_slots", 0) or 0)
        if num_slots <= 0:
            raise RuntimeError("Recurrent prefix snapshots were requested but no snapshot slots are configured.")
        store = [None] * len(leaves)
        for positions in _group_by_devices(leaves).values():
            make = _jit_snapshot_zeros(*_snapshot_zeros_key(leaves, positions, num_slots))
            for i, value in zip(positions, make(), strict=True):
                store[i] = value
        self._recurrent_snapshot_arrays = store
        self._recurrent_snapshot_signature = signature
        return store

    def _recurrent_snapshot_index_arrays(
        self, rows: list[int], slots: list[int], *, pad_rows: bool
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Build fixed-width ``(rows, slots)`` index arrays with dropped padding."""
        width = max(int(self.max_num_reqs), len(rows))
        rows_np = numpy.full((width,), _SNAPSHOT_DROP_INDEX if pad_rows else 0, dtype=numpy.int32)
        slots_np = numpy.full((width,), 0 if pad_rows else _SNAPSHOT_DROP_INDEX, dtype=numpy.int32)
        rows_np[: len(rows)] = numpy.asarray(rows, dtype=numpy.int32)
        slots_np[: len(slots)] = numpy.asarray(slots, dtype=numpy.int32)
        return rows_np, slots_np

    @staticmethod
    def _group_snapshot_positions(
        leaves: list[tuple[int, str, typing.Any]],
        positions: list[int],
        store: typing.Mapping[int, typing.Any] | typing.Sequence[typing.Any],
    ) -> dict[typing.Any, list[int]]:
        """Subgroup device-colocated snapshot leaves by shared DP slot-sharding contract."""
        groups: dict[typing.Any, list[int]] = {}
        for i in positions:
            pool, snap = leaves[i][2], store[i]
            key = _dp_snapshot_leaf_key(pool.sharding, snap.sharding, int(pool.shape[0]), int(snap.shape[0]))
            groups.setdefault(key, []).append(i)
        return groups

    @staticmethod
    def _place_dp_snapshot_indices(
        local_rows_np: numpy.ndarray,
        local_slots_np: numpy.ndarray,
        mesh: jax.sharding.Mesh,
        slot_axis: typing.Any,
        *,
        replicated: bool,
    ) -> tuple[jax.Array, jax.Array]:
        """Place ``[dp_size, width]`` local indices onto ``PartitionSpec(slot_axis, None)``."""
        return _broadcast_put(
            (local_rows_np, local_slots_np),
            NamedSharding(mesh, PartitionSpec(slot_axis, None)),
            host_payloads_replicated=replicated,
        )

    def _run_recurrent_snapshot_transfer(self, rows: list[int], slots: list[int], *, restore: bool) -> None:
        """Save (``restore=False``) or restore (``restore=True``) recurrent snapshot rows."""
        cache = self.kv_pages
        if not rows or not isinstance(cache, HybridCache):
            return
        views = list(cache.views)
        leaves = _per_slot_state_leaves(views)
        if not leaves:
            return
        store = self._recurrent_snapshot_store(leaves) if restore else list(self._recurrent_snapshot_store(leaves))
        global_indices: tuple[numpy.ndarray, numpy.ndarray] | None = None
        replicated = getattr(self, "host_payloads_replicated", False)
        updates: dict[int, dict[str, jax.Array]] = {}

        for positions in _group_by_devices(leaves).values():
            for dp_key, sub_positions in self._group_snapshot_positions(leaves, positions, store).items():
                pools = [leaves[i][2] for i in sub_positions]
                snapshots = [store[i] for i in sub_positions]
                packed = None
                if dp_key is not None:
                    mesh, slot_axis, dp_size, rows_per_rank, slots_per_rank = dp_key
                    packed = _pack_dp_local_snapshot_indices(
                        rows,
                        slots,
                        dp_size=dp_size,
                        rows_per_rank=rows_per_rank,
                        slots_per_rank=slots_per_rank,
                        pad_rows=restore,
                    )
                if packed is not None:
                    mesh, slot_axis = dp_key[0], dp_key[1]
                    transform = _jit_dp_snapshot_transfer(
                        tuple(a.sharding for a in pools),
                        tuple(a.sharding for a in snapshots),
                        slot_axis,
                        restore=restore,
                    )
                    rows_dev, slots_dev = self._place_dp_snapshot_indices(
                        packed[0], packed[1], mesh, slot_axis, replicated=replicated
                    )
                else:
                    if global_indices is None:
                        global_indices = self._recurrent_snapshot_index_arrays(rows, slots, pad_rows=restore)
                    target = pools if restore else snapshots
                    transform = _jit_snapshot_transfer(tuple(a.sharding for a in target), restore=restore)
                    rows_dev, slots_dev = _place_recurrent_host_payload(
                        global_indices, target[0], host_payloads_replicated=replicated
                    )
                transferred = transform(pools, snapshots, rows_dev, slots_dev)
                if restore:
                    for i, value in zip(sub_positions, transferred, strict=True):
                        idx, name, _array = leaves[i]
                        updates.setdefault(idx, {})[name] = value
                else:
                    for i, value in zip(sub_positions, transferred, strict=True):
                        store[i] = value

        if restore:
            _replace_per_slot_leaves(views, updates)
            self.kv_pages = HybridCache(views=views)
        else:
            self._recurrent_snapshot_arrays = store

    def save_recurrent_snapshots(self, rows: list[int], slots: list[int]) -> None:
        """Copy physical recurrent rows ``rows`` into snapshot slots ``slots``."""
        self._run_recurrent_snapshot_transfer(rows, slots, restore=False)

    def restore_recurrent_snapshots(self, rows: list[int], slots: list[int]) -> None:
        """Overwrite physical recurrent rows ``rows`` from snapshot slots ``slots``."""
        self._run_recurrent_snapshot_transfer(rows, slots, restore=True)

    def drop_recurrent_snapshots(self) -> None:
        """Release snapshot arrays, reset verify-contract bases, and clear stale PP prepare cache."""
        self._recurrent_snapshot_arrays = None
        self._recurrent_snapshot_signature = None
        self.reset_recurrent_bases()
        self._clear_pipeline_runtime_caches()

    def permute_recurrent_slots(self, perm: numpy.ndarray) -> None:
        """Gather recurrent/SSM state rows and sidecars according to ``perm`` (``-1`` zeroes a row)."""
        if not isinstance(self.kv_pages, HybridCache):
            return
        base_slots = int(self.max_num_reqs)
        perm = numpy.asarray(perm, dtype=numpy.int32).reshape(-1)
        if perm.shape[0] < base_slots:
            perm = numpy.concatenate([perm, numpy.full((base_slots - perm.shape[0],), -1, dtype=numpy.int32)])
        else:
            perm = perm[:base_slots]
        candidate_count = max(0, int(getattr(self, "speculative_recurrent_state_tokens", 0) or 0))

        def _gather_keep(n_slots: int) -> tuple[numpy.ndarray, numpy.ndarray] | None:
            gather = numpy.arange(n_slots, dtype=numpy.int32)
            keep = numpy.ones((n_slots,), dtype=bool)
            upper = min(base_slots, n_slots)
            base = perm[:upper]
            gather[:upper] = numpy.where(base >= 0, base, 0)
            keep[:upper] = base >= 0
            if candidate_count > 0 and n_slots > base_slots:
                for k in range(candidate_count):
                    lo = base_slots + k * base_slots
                    hi = min(lo + base_slots, n_slots)
                    width = hi - lo
                    if width <= 0:
                        break
                    seg_base = perm[:width]
                    src = lo + numpy.where(seg_base >= 0, seg_base, 0)
                    valid = (seg_base >= 0) & (src < n_slots)
                    gather[lo:hi] = numpy.where(valid, src, 0)
                    keep[lo:hi] = valid
            if keep.all() and numpy.array_equal(gather, numpy.arange(n_slots, dtype=numpy.int32)):
                return None
            return gather, keep

        def _permute_pool(n_slots: int, arrays: list[jax.Array], replicated: bool) -> list[jax.Array] | None:
            gk = _gather_keep(n_slots)
            if gk is None:
                return None
            gather, keep = gk
            transform = _jit_permute_rows(tuple(array.sharding for array in arrays))
            gather_dev, keep_dev = _place_recurrent_host_payload(
                (numpy.asarray(gather, dtype=numpy.int32), keep), arrays[0], host_payloads_replicated=replicated
            )
            return list(transform(arrays, gather_dev, keep_dev))

        self._apply_recurrent_pool_transform(_permute_pool, _gather_keep)

    def sample_tokens(
        self,
        num_tokens: int,
        padded_num_reqs: int,
        **kwargs,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Delegate to :meth:`SamplerRuntime.sample_tokens`."""
        return self.sampler_runtime.sample_tokens(num_tokens, padded_num_reqs, **kwargs)

    def _get_compile_orchestrator(self) -> CompileOrchestrator:
        """Return (lazily creating) the :class:`CompileOrchestrator` bound to ``self``."""
        orchestrator = self.__dict__.get("_compile_orchestrator")
        if orchestrator is None:
            orchestrator = CompileOrchestrator(self)
            self._compile_orchestrator = orchestrator
        return orchestrator

    _get_feasible_compile_pairs = staticmethod(CompileOrchestrator._get_feasible_compile_pairs)

    def compile(
        self,
        num_tokens_paddings: list[int],
        num_reqs_max_model_len: int,
        max_pages_per_req: int,
        max_num_reqs: int,
        metadata: RaggedPagesCacheConfig | UnifiedAttentionCacheConfig,
        num_reqs_paddings: list[int] | None = None,
        prune_infeasible_pairs: bool = True,
    ) -> None:
        """Delegate startup bucket compilation to :meth:`CompileOrchestrator.compile`."""
        self._get_compile_orchestrator().compile(
            num_tokens_paddings=num_tokens_paddings,
            num_reqs_max_model_len=num_reqs_max_model_len,
            max_pages_per_req=max_pages_per_req,
            max_num_reqs=max_num_reqs,
            metadata=metadata,
            num_reqs_paddings=num_reqs_paddings,
            prune_infeasible_pairs=prune_infeasible_pairs,
        )

    def _require_precompiled_variants(
        self,
        *,
        num_tokens: int,
        padded_num_reqs: int,
        sampler_padded_num_reqs: int,
        use_pipeline_runtime: bool = True,
        check_sampler: bool = True,
    ) -> None:
        """Verify that ``compile()`` already compiled the exact runtime bucket."""
        missing: list[str] = []
        t, r = int(num_tokens), int(padded_num_reqs)
        if not self.model.mesh.is_mpmd:
            if not self._model_executor.has_model_step(t, r):
                missing.append(f"SPMD model_step({t}, {r})")
        else:
            has_fused = bool(
                self._should_use_fused_pipeline_model_step(num_tokens=t, padded_num_reqs=r)
                and self._model_executor.has_model_step(t, r)
            )
            has_split = bool(
                self._has_backbone_variant(t, use_pipeline_runtime=bool(use_pipeline_runtime))
                and self._model_executor.has_lm_head(r)
            )
            if not (has_fused or has_split):
                missing.append(
                    f"MPMD model bucket tokens={t} reqs={r} use_pipeline_runtime={bool(use_pipeline_runtime)}"
                )

        if check_sampler:
            sr = int(sampler_padded_num_reqs)
            if not self._sampler_executor.has(self._sampler_executor.cache_key(padded_num_reqs=sr)):
                missing.append(f"sampler({sr})")
            if not self._sampler_executor.has(self._sampler_executor.cache_key(padded_num_reqs=sr, greedy=True)):
                missing.append(f"greedy_sampler({sr})")
        if missing:
            raise RuntimeError(
                "Missing precompiled eSurge bucket(s): "
                + ", ".join(missing)
                + ". Runtime compilation is disabled; include these buckets in compile()."
            )

    def _compile_model_step_variant(self, **kwargs) -> None:
        """Delegate to :meth:`CompileOrchestrator._compile_model_step_variant`."""
        self._get_compile_orchestrator()._compile_model_step_variant(**kwargs)

    def _compile_pipeline_model_step_variant(self, **kwargs) -> None:
        """Delegate to :meth:`CompileOrchestrator._compile_pipeline_model_step_variant`."""
        self._get_compile_orchestrator()._compile_pipeline_model_step_variant(**kwargs)

    def _compile_backbone_variant(self, **kwargs) -> None:
        """Delegate to :meth:`CompileOrchestrator._compile_backbone_variant`."""
        self._get_compile_orchestrator()._compile_backbone_variant(**kwargs)

    def _reset_kv_pages_after_compile_warmup(self, *, force: bool = False) -> None:
        """Delegate to :meth:`CompileOrchestrator._reset_kv_pages_after_compile_warmup`."""
        self._get_compile_orchestrator()._reset_kv_pages_after_compile_warmup(force=force)

    def _compile_lm_head_variant(self, **kwargs) -> None:
        """Delegate to :meth:`CompileOrchestrator._compile_lm_head_variant`."""
        self._get_compile_orchestrator()._compile_lm_head_variant(**kwargs)

    def _compile_sampler_variant(self, **kwargs) -> None:
        """Delegate to :meth:`CompileOrchestrator._compile_sampler_variant`."""
        self._get_compile_orchestrator()._compile_sampler_variant(**kwargs)

    def _warm_step_programs(self, *, logits_buckets: list[int], sampler_buckets: list[int]) -> None:
        """Pre-warm sampler compaction, greedy mask, handoff gather, and recurrent maintenance programs."""
        if self._model_executor._uses_mpmd_mesh():
            logits_sharding = self._model_executor._lm_head_replicated_sharding() or self._empty_sharding
        else:
            logits_sharding, _ = self._model_executor._resolve_spmd_logits_sharding()
        tokens = self.sampler_runtime.warm_compaction_programs(
            logits_buckets=logits_buckets,
            sampler_buckets=sampler_buckets,
            logits_dtype=resolve_model_logits_dtype(self.model),
            logits_sharding=logits_sharding,
            rng_key=self.rng_key,
        )
        replicated = self.host_payloads_replicated
        if not self._model_executor._uses_mpmd_mesh():
            key = _scratch_copy(self.rng_key)
            greedy_buf = jnp.zeros((int(self.max_num_reqs),), dtype=jnp.int32, device=self._empty_sharding)
            for m in sorted({int(b) for b in sampler_buckets if int(b) > 0}):
                mask, total = put_host_payload(
                    (numpy.ones((m,), dtype=numpy.bool_), numpy.asarray(m, dtype=numpy.int32)),
                    self._empty_sharding,
                    host_payloads_replicated=replicated,
                )
                tokens.append(_mask_greedy_tokens(greedy_buf, mask, key, total, padded_num_reqs=m)[1])
        rows = put_host_payload(
            numpy.zeros((int(self.max_num_reqs),), dtype=numpy.int32),
            self._empty_sharding,
            host_payloads_replicated=replicated,
        )
        seen: set[tuple[int, typing.Any]] = set()
        warmed = []
        for out in tokens:
            m = int(out.shape[0])
            if (m, out.sharding) in seen:
                continue
            seen.add((m, out.sharding))
            source = out[:m]
            warmed.append(gather_handoff_tokens([source, source], [rows, rows], self._empty_sharding))
        jax.block_until_ready(warmed)
        self._warm_recurrent_slot_programs()

    def _warm_recurrent_slot_programs(self) -> None:
        """Lower and compile recurrent slot-maintenance and prefix-snapshot programs from abstract shapes."""
        cache = self.kv_pages
        if not isinstance(cache, HybridCache):
            return

        abstract = lambda array: jax.ShapeDtypeStruct(array.shape, array.dtype, sharding=array.sharding)  # noqa: E731
        views = list(cache.views)
        for (n_slots, _devices), arrays in _bucket_leaf_arrays(_recurrent_leaf_entries(views)).items():
            shardings = tuple(array.sharding for array in arrays)
            pool_sharding = _pool_replicated_sharding(arrays[0])
            leaves = [abstract(array) for array in arrays]
            index = jax.ShapeDtypeStruct((n_slots,), jnp.int32, sharding=pool_sharding)
            keep = jax.ShapeDtypeStruct((n_slots,), jnp.bool_, sharding=pool_sharding)
            _jit_zero_rows(shardings).lower(leaves, keep).compile()
            _jit_permute_rows(shardings).lower(leaves, index, keep).compile()
        for (n_slots, _devices), entries in _recurrent_sidecar_pools(views).items():
            arrays = [entry[2] for entry in entries]
            pool_sharding = _pool_replicated_sharding(arrays[0])
            _jit_slot_sidecar_rows(
                tuple(array.sharding for array in arrays), tuple(entry[3] for entry in entries)
            ).lower(
                [abstract(array) for array in arrays],
                jax.ShapeDtypeStruct((n_slots,), jnp.int32, sharding=pool_sharding),
                jax.ShapeDtypeStruct((n_slots,), jnp.bool_, sharding=pool_sharding),
            ).compile()

        num_slots = int(getattr(self, "recurrent_snapshot_slots", 0) or 0)
        leaves = _per_slot_state_leaves(views)
        if num_slots <= 0 or not leaves or not all(isinstance(leaf[2], jax.Array) for leaf in leaves):
            return
        for positions in _group_by_devices(leaves).values():
            shapes, snapshot_shardings = _snapshot_zeros_key(leaves, positions, num_slots)
            _jit_snapshot_zeros(shapes, snapshot_shardings).lower().compile()
            abstract_snaps = {
                i: jax.ShapeDtypeStruct(shape, dtype, sharding=sharding)
                for i, (shape, dtype), sharding in zip(positions, shapes, snapshot_shardings, strict=True)
            }
            for dp_key, sub_positions in self._group_snapshot_positions(leaves, positions, abstract_snaps).items():
                pools = [abstract(leaves[i][2]) for i in sub_positions]
                snapshots = [abstract_snaps[i] for i in sub_positions]
                pool_shs = tuple(pool.sharding for pool in pools)
                snap_shs = tuple(snap.sharding for snap in snapshots)
                if dp_key is not None:
                    mesh, slot_axis, dp_size, rows_per_rank, _slots_per_rank = dp_key
                    idx_struct = jax.ShapeDtypeStruct(
                        (dp_size, rows_per_rank), jnp.int32, sharding=NamedSharding(mesh, PartitionSpec(slot_axis, None))
                    )
                    for restore in (False, True):
                        _jit_dp_snapshot_transfer(pool_shs, snap_shs, slot_axis, restore=restore).lower(
                            pools, snapshots, idx_struct, idx_struct
                        ).compile()
                else:
                    for restore, out_shs, sample_leaf in ((False, snap_shs, snapshots[0]), (True, pool_shs, pools[0])):
                        rows_sds = jax.ShapeDtypeStruct(
                            (int(self.max_num_reqs),), jnp.int32, sharding=_pool_replicated_sharding(sample_leaf)
                        )
                        _jit_snapshot_transfer(out_shs, restore=restore).lower(
                            pools, snapshots, rows_sds, rows_sds
                        ).compile()

    def get_compile_configurations(
        self,
        kv_pages: HybridCache | RaggedPagesCache | UnifiedAttentionCache,
        rng_key: jax.random.PRNGKey,
        num_tokens: int,
        max_num_reqs: int,
        padded_num_reqs: int,
        metadata: RaggedPagesCacheConfig | UnifiedAttentionCacheConfig,
        *,
        timing_mode: bool = False,
    ):
        """Build dummy ``[graphdef, graphstate, graphother, StepFunctionInputs]`` matching runtime shardings."""
        vocab_size = resolve_serving_vocab_size(self.model)
        temp_buffer = SequenceBuffer(
            max_num_reqs=max_num_reqs,
            max_model_len=self.max_model_len,
            max_num_batched_tokens=self.max_num_tokens,
            vocab_size=vocab_size,
            page_sizes=[metadata.page_size],
            sharding=self._empty_sharding,
        )

        scheduled_full_cpu = numpy.zeros((max_num_reqs,), dtype=numpy.int32)
        active_mask_full_cpu = numpy.zeros((max_num_reqs,), dtype=bool)
        window_row_indices_cpu = numpy.arange(max_num_reqs, dtype=numpy.int32)
        recurrent_slot_indices_cpu = numpy.arange(max_num_reqs, dtype=numpy.int32)
        active_reqs = max(1, min(padded_num_reqs, max_num_reqs, num_tokens))
        dp_size = max(1, int(getattr(self.metadata, "data_parallel_size", 1) or 1))
        if timing_mode and dp_size == 1:
            rem, per_seq_cap, max_pref_reqs, r_idx = (
                int(num_tokens),
                max(1, int(self.max_model_len)),
                max(1, min(padded_num_reqs, max_num_reqs)),
                0,
            )
            while rem > 0 and r_idx < max_pref_reqs:
                take = min(rem, per_seq_cap)
                scheduled_full_cpu[r_idx] = take
                active_mask_full_cpu[r_idx] = True
                if vocab_size > 1:
                    temp_buffer.token_ids[r_idx, :take] = (
                        numpy.arange(take, dtype=numpy.int64) * 31 + r_idx * 97 + 17
                    ) % int(vocab_size)
                rem -= take
                r_idx += 1
            active_reqs = max(1, r_idx)
        else:
            scheduled_full_cpu[:active_reqs] = 1
            active_mask_full_cpu[:active_reqs] = True
        if dp_size > 1 and int(max_num_reqs) % dp_size == 0:
            rows_per_rank = int(max_num_reqs) // dp_size
            slot_group = max(1, int(getattr(self, "recurrent_slot_group_size", 1) or 1))
            dummy = numpy.arange(active_reqs, dtype=numpy.int32)
            global_rows = (dummy % dp_size) * rows_per_rank + dummy // dp_size
            window_row_indices_cpu[:active_reqs] = global_rows
            recurrent_slot_indices_cpu[:active_reqs] = global_rows * slot_group

        input_ids_buf = jax.device_put(jnp.zeros((self.max_num_tokens,), dtype=jnp.int32), self._empty_sharding)
        position_ids_buf = jax.device_put(jnp.zeros((self.max_num_tokens,), dtype=jnp.int32), self._empty_sharding)

        mrope_position_ids_cpu = prefill_embeds_cpu = prefill_embeds_mask_cpu = None
        visual_pos_masks_cpu = deepstack_visual_embeds_cpu = None
        cfg = getattr(self.model, "config", None)
        is_vlm_model = getattr(self.model, "_task_type", None) == "image-text-to-text" or (
            cfg is not None
            and (getattr(cfg, "image_token_id", None) is not None or getattr(cfg, "video_token_id", None) is not None)
            and callable(getattr(self.model, "get_image_features", None))
        )
        if is_vlm_model:
            hidden_size = int(getattr(self.model.config.get_text_config(), "hidden_size", 0) or 1)
            prefill_embeds_cpu = numpy.zeros((int(num_tokens), hidden_size), dtype=prefill_embeds_dtype(self.model))
            prefill_embeds_mask_cpu = numpy.zeros((int(num_tokens),), dtype=bool)
            if model_uses_mrope(self.model):
                mrope_position_ids_cpu = numpy.zeros((3, int(num_tokens)), dtype=numpy.int32)
                deepstack_indexes = getattr(
                    getattr(self.model.config, "vision_config", None), "deepstack_visual_indexes", None
                )
                if deepstack_indexes:
                    visual_pos_masks_cpu = numpy.zeros((int(num_tokens),), dtype=bool)
                    deepstack_visual_embeds_cpu = [
                        numpy.zeros((int(num_tokens), hidden_size), dtype=numpy.float16) for _ in deepstack_indexes
                    ]

        cache_group_inputs = tuple(
            CacheGroupInputs(
                page_table_cpu=numpy.zeros((max_num_reqs, int(config.max_num_pages_per_req)), dtype=numpy.int32),
                window_identity=tuple(range(max_num_reqs)),
            )
            for config in getattr(self, "cache_group_configs", ())
        )
        dummy_metadata, input_ids_buf, position_ids_buf, scheduled_full, active_mask_full = self.prepare_batch_metadata(
            cache_group_inputs=cache_group_inputs,
            num_tokens_static=num_tokens,
            scheduled_full_cpu=scheduled_full_cpu,
            active_mask_full_cpu=active_mask_full_cpu,
            input_ids_buf=input_ids_buf,
            position_ids_buf=position_ids_buf,
            page_table_cpu=temp_buffer.page_table[0].page_table_cpu,
            padded_num_reqs_in=padded_num_reqs,
            window_row_indices_cpu=window_row_indices_cpu,
            recurrent_slot_indices_cpu=recurrent_slot_indices_cpu,
            mrope_position_ids_cpu=mrope_position_ids_cpu,
            prefill_embeds_cpu=prefill_embeds_cpu,
            prefill_embeds_mask_cpu=prefill_embeds_mask_cpu,
            visual_pos_masks_cpu=visual_pos_masks_cpu,
            deepstack_visual_embeds_cpu=deepstack_visual_embeds_cpu,
            model_side_inputs_cpu=empty_side_inputs(self.model, int(num_tokens)),
            **{f"{k}_cpu": getattr(temp_buffer, k) for k in _TEMP_BUFFER_CPU_FIELDS},
        )
        inputs = StepFunctionInputs(
            kv_pages=kv_pages,
            scheduled_full=scheduled_full,
            req_num_tokens_full=jax.device_put(jnp.full((max_num_reqs,), 10, dtype=jnp.int32), self._empty_sharding),
            active_mask_full=active_mask_full,
            rng_key=jax.device_put(rng_key, self._empty_sharding),
            batch_metadata=dummy_metadata,
        )
        return [self.graphdef, self.graphstate, self.graphother, inputs]


for _sampler_attr in _SAMPLER_READONLY_ATTRS:
    setattr(ExecutionManager, _sampler_attr, property(lambda self, _a=_sampler_attr: getattr(self.sampler_runtime, _a)))
