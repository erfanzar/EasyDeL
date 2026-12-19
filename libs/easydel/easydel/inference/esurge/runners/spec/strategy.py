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

"""Runner-native speculative decoding strategy backed by a :class:`DrafterProtocol`."""

from __future__ import annotations

import functools
import math
import time
import typing
from bisect import bisect_left
from dataclasses import dataclass

import jax
import numpy as np
from eformer.loggings import get_logger
from jax import numpy as jnp

from easydel.caching import RaggedPagesMetadata
from easydel.utils import flags

from ...config import normalize_draft_schedule, resolve_num_draft_tokens
from ..executors.model_executor import resolve_lm_logit_postprocess
from ..host_sync import host_payload_broadcast_needed, put_host_payload
from .penalties import HistoryCountCache, VerifyPenaltyRows, history_penalty_params, penalized_verify_argmax
from .rejection import spec_rejection_sample
from .support import build_target_kv_pairs
from .verify import filter_logits, pack_pooled_drafts, split_packed

if typing.TYPE_CHECKING:
    from easydel.inference.speculative import DrafterProtocol

    from ...scheduler import SchedulerOutput
    from ..model_runner import eSurgeRunner
    from ..states import CachedRequestState

logger = get_logger("eSurge")


@dataclass(frozen=True)
class _SpecVerifyMetadata:
    """Host-side token and index contract for one speculative verification window."""

    request_id: str
    row_pos: int
    req_idx: int
    start_pos: int
    real_count: int
    target_local_indices: list[int]
    bonus_local_index: int
    draft_token_positions: list[int]
    scheduled_draft_tokens: list[int]
    buffer_draft_tokens: list[int]

    @property
    def num_drafts(self) -> int:
        """Number of draft tokens described by this verification metadata."""
        return len(self.buffer_draft_tokens)


def window_hidden_index(
    hidden_len: int,
    *,
    row_pos: int,
    token_offset: int,
    token_index: int,
    total_window_tokens: int,
    padded_reqs: int,
    output_layout: typing.Literal["tokens", "requests"] | None = None,
) -> int:
    """Resolve a token or request row index in a window's hidden output."""
    hidden_len = int(hidden_len)
    full_index = int(token_offset) + int(token_index)
    if output_layout is not None:
        if output_layout not in ("tokens", "requests"):
            raise ValueError(f"Unknown hidden output layout: {output_layout!r}")
        index = full_index if output_layout == "tokens" else int(row_pos)
        if not 0 <= index < hidden_len:
            raise IndexError(f"Hidden row {index} is outside the {output_layout} output of length {hidden_len}.")
        return index
    if hidden_len >= int(total_window_tokens) and 0 <= full_index < hidden_len:
        return full_index
    if hidden_len >= int(padded_reqs) and 0 <= int(row_pos) < hidden_len:
        return int(row_pos)
    return min(max(full_index, 0), hidden_len - 1)


def window_hidden_row(
    hidden_states: jax.Array,
    *,
    row_pos: int,
    token_offset: int,
    token_index: int,
    total_window_tokens: int,
    padded_reqs: int,
    output_layout: typing.Literal["tokens", "requests"] | None = None,
) -> jax.Array:
    """Select the row of ``hidden_states`` chosen by :func:`window_hidden_index`."""
    index = window_hidden_index(
        int(hidden_states.shape[0]),
        row_pos=row_pos,
        token_offset=token_offset,
        token_index=token_index,
        total_window_tokens=total_window_tokens,
        padded_reqs=padded_reqs,
        output_layout=output_layout,
    )
    return hidden_states[index]


def _replicated_over(array: typing.Any, *, fallback_sharding: bool = False) -> jax.sharding.Sharding | None:
    """Return a replicated ``NamedSharding`` over ``array``'s mesh, or optionally its raw ``Sharding``."""
    sharding = getattr(array, "sharding", None)
    if isinstance(sharding, jax.sharding.NamedSharding):
        return jax.sharding.NamedSharding(sharding.mesh, jax.sharding.PartitionSpec())
    if fallback_sharding and isinstance(sharding, jax.sharding.Sharding):
        return sharding
    return None


@functools.cache
def _hidden_row_programs(out_sharding: jax.sharding.Sharding | None) -> tuple[typing.Callable, typing.Callable]:
    """Build jitted row-gather programs for :func:`take_hidden_rows` and :func:`pool_seed_hidden`."""
    kwargs = {} if out_sharding is None else {"out_shardings": out_sharding}

    def take_rows(hidden_states: jax.Array, rows: jax.Array) -> jax.Array:
        return hidden_states[rows]

    def pool_seeds(matrix: jax.Array, source_rows: jax.Array, live: jax.Array) -> jax.Array:
        rows = matrix[source_rows]
        return jnp.where((live != 0)[:, None], rows, jnp.zeros_like(rows))[:, None, :]

    return jax.jit(take_rows, **kwargs), jax.jit(pool_seeds, **kwargs)


def take_hidden_rows(hidden_states: jax.Array, rows: jax.Array) -> jax.Array:
    """Gather ``hidden_states[rows]`` as one compiled program replicated over ``hidden_states``'s mesh."""
    if not isinstance(rows, jax.Array):
        rows = jax.device_put(np.asarray(rows, dtype=np.int32))
    return _hidden_row_programs(_replicated_over(hidden_states))[0](hidden_states, rows)


def pool_seed_hidden(matrix: jax.Array, source_rows: jax.Array, live: jax.Array) -> jax.Array:
    """Gather ``[N, 1, H]`` draft seed hidden rows in pool order with idle rows zeroed."""
    source_rows = jax.device_put(np.asarray(source_rows, dtype=np.int32))
    live = jax.device_put(np.asarray(live).astype(np.int32))
    return _hidden_row_programs(_replicated_over(matrix))[1](matrix, source_rows, live)


@functools.cache
def _id_pad_program(width: int) -> typing.Callable:
    return jax.jit(lambda ids: jnp.pad(ids, (0, width - ids.shape[0])))


def fixed_width_ids(ids: jax.Array | None, width: int | None) -> jax.Array | None:
    """Zero-pad a flat token-id buffer to ``width`` so downstream programs see one static shape."""
    if ids is None or width is None:
        return ids
    length, width = int(ids.shape[0]), int(width)
    if length == width:
        return ids
    if length > width:
        raise ValueError(f"A token-id buffer of {length} entries does not fit the {width}-entry width.")
    return _id_pad_program(width)(ids)


@jax.jit
def _filter_and_sample_jit(
    logits: jax.Array,
    rng_key: jax.Array,
    temperature: jax.Array,
    top_p: jax.Array,
    top_k: jax.Array,
    min_p: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Filter logits, compute log-softmax, and draw categorical token ids."""
    log_probs = jax.nn.log_softmax(filter_logits(logits, temperature, top_p, top_k, min_p), axis=-1)
    return jax.random.categorical(rng_key, log_probs).astype(jnp.int32), log_probs


@jax.jit
def _verify_sampled_window_jit(
    target_logits_i: jax.Array,
    draft_log_probs_i: jax.Array,
    draft_token_ids: jax.Array,
    rng_key: jax.Array,
    position: jax.Array,
    temperature: jax.Array,
    top_p: jax.Array,
    top_k: jax.Array,
    min_p: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Filter target logits and run single-row rejection sampling via :func:`spec_rejection_sample`."""
    target_log_probs = jax.nn.log_softmax(filter_logits(target_logits_i, temperature, top_p, top_k, min_p), axis=-1)
    num_drafts = draft_token_ids.shape[0]
    accepted, emitted = spec_rejection_sample(
        target_log_probs[: num_drafts + 1][None],
        draft_log_probs_i[None],
        draft_token_ids[None],
        jnp.full((1,), num_drafts, dtype=jnp.int32),
        rng_key,
        jnp.reshape(position.astype(jnp.int32), (1,)),
    )
    return accepted[0], emitted[0, accepted[0]]


_REC_ARRAY_FIELDS = ("conv_state", "recurrent_state", "positions", "seqlen_offset")
_KDA_ARRAY_FIELDS = ("q_conv_state", "k_conv_state", "v_conv_state", "recurrent_state", "positions")


def _sorted_device_ids(sharding: typing.Any) -> tuple[int, ...]:
    devices = getattr(sharding, "device_set", None)
    return tuple(sorted(int(getattr(dev, "id", 0)) for dev in devices)) if devices else ()


@functools.lru_cache(maxsize=64)
def _sharding_device_key(sharding: typing.Any) -> tuple[int, ...]:
    return _sorted_device_ids(sharding)


def _device_key(array: typing.Any) -> tuple[int, ...]:
    sharding = getattr(array, "sharding", None)
    if sharding is None:
        return ()
    try:
        return _sharding_device_key(sharding)
    except TypeError:
        return _sorted_device_ids(sharding)


def _place_host_for_array(
    values: typing.Any,
    target_array: typing.Any,
    *,
    host_payloads_replicated: bool | None = None,
) -> typing.Any:
    """Broadcast (when replicated multi-host) and place host values on ``target_array``'s mesh."""
    sharding = _replicated_over(target_array, fallback_sharding=True)
    if host_payload_broadcast_needed(host_payloads_replicated):
        from jax.experimental import multihost_utils

        values = multihost_utils.broadcast_one_to_all(values)
    if sharding is None:
        return jnp.asarray(values)
    return put_host_payload(values, sharding, host_payloads_replicated=host_payloads_replicated)


@jax.jit
def _jit_copy_tuple(arrays: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
    return tuple(jnp.array(a, copy=True) for a in arrays)


def _jit_copy_arrays(arrays: list[jax.Array]) -> list[jax.Array]:
    """Copy a flat list of device arrays in one fused dispatch per device-set bucket."""
    if not arrays:
        return []
    by_device: dict[tuple[int, ...], list[int]] = {}
    for idx, arr in enumerate(arrays):
        by_device.setdefault(_device_key(arr), []).append(idx)
    if len(by_device) == 1:
        return list(_jit_copy_tuple(tuple(arrays)))
    copied: list[jax.Array | None] = [None] * len(arrays)
    for indices in by_device.values():
        for idx, arr in zip(indices, _jit_copy_tuple(tuple(arrays[i] for i in indices)), strict=True):
            copied[idx] = arr
    return copied  # type: ignore[return-value]


def _iter_recurrent_views(views: typing.Sequence[typing.Any]):
    """Yield ``(idx, view, rec_view, is_parallel, is_kda, fields)`` for recurrent/KDA views."""
    from easydel.caching import KDACacheView, ParallelHybridCacheView, RecurrentCacheView

    for idx, view in enumerate(views):
        if isinstance(view, KDACacheView):
            yield idx, view, view, False, True, _KDA_ARRAY_FIELDS
        elif isinstance(view, RecurrentCacheView):
            yield idx, view, view, False, False, _REC_ARRAY_FIELDS
        elif isinstance(view, ParallelHybridCacheView) and view.recurrent is not None:
            yield idx, view, view.recurrent, True, False, _REC_ARRAY_FIELDS


def _apply_recurrent_updates(views: list, view_idx: int, is_parallel: bool, updates: dict[str, typing.Any]) -> None:
    """Replace recurrent fields on ``views[view_idx]``, syncing ``ParallelHybridCacheView.recurrent``."""
    live_view = views[view_idx]
    if is_parallel:
        views[view_idx] = live_view.replace(recurrent=live_view.recurrent.replace(**updates), **updates)
    else:
        views[view_idx] = live_view.replace(**updates)


class _CompressedWindowSnapshot(typing.NamedTuple):
    """Device copy of a compressed-window cache's per-stream state taken before verify."""

    treedef: typing.Any
    leaves: list[typing.Any]
    array_indices: list[int]
    copied: list[jax.Array]
    live_indices: tuple[int, ...] = ()


_COMPRESSED_WINDOW_LIVE_FIELDS = frozenset(
    {
        "compressor_entries",
        "indexer_entries",
        "compressed_kv",
        "index_k",
        "compressor_trace_kv",
        "compressor_trace_score",
        "compressor_trace_gate",
        "compressor_trace_overlap_kv",
        "compressor_trace_overlap_gate",
        "indexer_trace_kv",
        "indexer_trace_gate",
        "indexer_trace_overlap_kv",
        "indexer_trace_overlap_gate",
    }
)


def _path_field_name(path: tuple[typing.Any, ...]) -> str | None:
    if not path:
        return None
    last = path[-1]
    for attr in ("name", "key"):
        value = getattr(last, attr, None)
        if isinstance(value, str):
            return value
    return None


def _is_compressed_window_cache(cache: typing.Any) -> bool:
    from easydel.caching import CompressedWindowCache
    from easydel.caching.compressed_window import SharedCompressedWindowCache

    return isinstance(cache, CompressedWindowCache | SharedCompressedWindowCache)


def _snapshot_compressed_window(cache: typing.Any) -> _CompressedWindowSnapshot:
    """Copy per-stream array leaves of a compressed-window cache, skipping compressed-entry buffers."""
    with_paths, treedef = jax.tree_util.tree_flatten_with_path(cache)
    leaves = [leaf for _, leaf in with_paths]
    live = tuple(
        i
        for i, (path, leaf) in enumerate(with_paths)
        if isinstance(leaf, jax.Array) and _path_field_name(path) in _COMPRESSED_WINDOW_LIVE_FIELDS
    )
    indices = [i for i, leaf in enumerate(leaves) if isinstance(leaf, jax.Array) and i not in live]
    copied = _jit_copy_arrays([leaves[i] for i in indices])
    kept = [None if isinstance(leaf, jax.Array) else leaf for leaf in leaves]
    return _CompressedWindowSnapshot(treedef, kept, indices, copied, live)


def _restore_compressed_window(
    live_cache: typing.Any, snapshot: _CompressedWindowSnapshot, *, copy: bool = True
) -> typing.Any:
    """Rebuild a compressed-window cache from snapshot per-stream leaves and live entry buffers."""
    fresh = _jit_copy_arrays(snapshot.copied) if copy else snapshot.copied
    leaves = list(snapshot.leaves)
    for index, array in zip(snapshot.array_indices, fresh, strict=True):
        leaves[index] = array
    if snapshot.live_indices:
        live_leaves, live_treedef = jax.tree_util.tree_flatten(live_cache)
        if live_treedef != snapshot.treedef:
            raise ValueError("compressed-window cache structure changed between snapshot and restore")
        for index in snapshot.live_indices:
            leaves[index] = live_leaves[index]
    return jax.tree_util.tree_unflatten(snapshot.treedef, leaves)


@functools.partial(jax.jit, static_argnums=(3,))
def _window_exceeds_limit(
    live_positions: list[jax.Array], pre_positions: list[jax.Array], committed: jax.Array, limit: int
) -> jax.Array:
    """Return whether any rolled-back row of any view has a verify window longer than ``limit``."""
    exceeds = jnp.zeros((), dtype=bool)
    for live_pos, pre_pos in zip(live_positions, pre_positions, strict=True):
        count = live_pos.astype(jnp.int32) - pre_pos.astype(jnp.int32)
        exceeds = exceeds | jnp.any((committed < count) & (count > limit))
    return exceeds


def snapshot_recurrent_state(kv_pages: typing.Any) -> typing.Any:
    """Snapshot recurrent/KDA or compressed-window state in one fused copy dispatch for spec rollback."""
    if _is_compressed_window_cache(kv_pages):
        return _snapshot_compressed_window(kv_pages)
    views = getattr(kv_pages, "views", None)
    if views is None:
        return None
    layout: list[tuple[int, bool, dict[str, int | tuple[int, ...] | None]]] = []
    flat: list[jax.Array] = []
    for idx, _view, rec, is_parallel, _is_kda, fields in _iter_recurrent_views(views):
        field_map: dict[str, int | tuple[int, ...] | None] = {}
        for field_name in fields:
            val = getattr(rec, field_name, None)
            if isinstance(val, jax.Array):
                field_map[field_name] = len(flat)
                flat.append(val)
            elif isinstance(val, tuple) and val and all(isinstance(v, jax.Array) for v in val):
                start_idx = len(flat)
                flat.extend(val)
                field_map[field_name] = tuple(range(start_idx, len(flat)))
            else:
                field_map[field_name] = None
        layout.append((idx, is_parallel, field_map))
    return (layout, _jit_copy_arrays(flat)) if flat else None


@jax.jit
def _gather_spec_delta(last_delta: jax.Array, row_pos: jax.Array) -> jax.Array:
    """Gather window-local ``last_spec_window_delta`` entries by ``row_pos`` (0 for inactive rows)."""
    delta = jnp.asarray(last_delta, dtype=jnp.int32).reshape(-1)
    idx = jnp.asarray(row_pos, dtype=jnp.int32).reshape(-1)
    n_delta = int(delta.shape[0])
    if n_delta <= 0:
        return jnp.zeros_like(idx, dtype=jnp.int32)
    valid = (idx >= 0) & (idx < n_delta)
    return jnp.where(valid, delta[jnp.clip(idx, 0, n_delta - 1)], jnp.int32(0))


@functools.cache
def _jit_merge_slot_rows(shardings: tuple[typing.Any, ...]) -> typing.Callable:
    """Build a fused slot-selective restore overwriting masked leading-axis rows from snapshot."""
    use_shardings = bool(shardings) and all(isinstance(s, jax.sharding.Sharding) for s in shardings)
    jit_kwargs = {"out_shardings": shardings} if use_shardings else {}

    def _merge(
        live_arrays: tuple[jax.Array, ...],
        snap_arrays: tuple[jax.Array, ...],
        restore_mask: jax.Array,
    ) -> tuple[jax.Array, ...]:
        return tuple(
            jnp.where(restore_mask.reshape((restore_mask.shape[0],) + (1,) * (live_arr.ndim - 1)), snap_arr, live_arr)
            for live_arr, snap_arr in zip(live_arrays, snap_arrays, strict=True)
        )

    return jax.jit(_merge, **jit_kwargs)


def _merge_slot_arrays(
    live_arrays: list[jax.Array],
    snap_arrays: list[jax.Array],
    slots: typing.Sequence[int],
    *,
    host_payloads_replicated: bool | None = None,
) -> list[jax.Array]:
    """Replace only ``slots`` along axis 0 in ``live_arrays`` using values from ``snap_arrays``."""
    by_pool: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    for idx, (live_arr, snap_arr) in enumerate(zip(live_arrays, snap_arrays, strict=True)):
        if live_arr.ndim >= 1 and live_arr.shape == snap_arr.shape:
            by_pool.setdefault((int(live_arr.shape[0]), _device_key(live_arr)), []).append(idx)
    merged = list(live_arrays)
    for (n_slots, _devices), group_indices in by_pool.items():
        valid_slots = sorted({int(s) for s in slots if 0 <= int(s) < n_slots})
        if not valid_slots:
            continue
        mask_np = np.zeros((n_slots,), dtype=bool)
        mask_np[np.asarray(valid_slots, dtype=np.int64)] = True
        live_group = tuple(live_arrays[i] for i in group_indices)
        snap_group = tuple(snap_arrays[i] for i in group_indices)
        shardings = tuple(getattr(a, "sharding", None) for a in live_group)
        mask_dev = _place_host_for_array(mask_np, live_group[0], host_payloads_replicated=host_payloads_replicated)
        for idx, arr in zip(
            group_indices, _jit_merge_slot_rows(shardings)(live_group, snap_group, mask_dev), strict=True
        ):
            merged[idx] = arr
    return merged


def _restore_recurrent_state_for_slots(
    live_kv_pages: typing.Any,
    snapshot: typing.Any,
    slots: typing.Sequence[int],
    *,
    host_payloads_replicated: bool | None = None,
) -> typing.Any:
    """Restore only ``slots`` from ``snapshot`` into ``live_kv_pages``, leaving other rows intact."""
    from easydel.caching import HybridCache

    slot_list = [int(s) for s in slots if int(s) >= 0]
    if snapshot is None or not slot_list:
        return live_kv_pages
    if isinstance(snapshot, _CompressedWindowSnapshot):
        live_leaves, live_treedef = jax.tree_util.tree_flatten(live_kv_pages)
        if live_treedef != snapshot.treedef:
            raise ValueError("compressed-window cache structure changed between snapshot and restore")
        merged_arrays = _merge_slot_arrays(
            [live_leaves[i] for i in snapshot.array_indices],
            snapshot.copied,
            slot_list,
            host_payloads_replicated=host_payloads_replicated,
        )
        leaves = list(live_leaves)
        for index, array in zip(snapshot.array_indices, merged_arrays, strict=True):
            leaves[index] = array
        return jax.tree_util.tree_unflatten(snapshot.treedef, leaves)

    if not isinstance(snapshot, tuple) or len(snapshot) != 2:
        return _restore_recurrent_state(live_kv_pages, snapshot)
    layout, copied = snapshot
    views = list(live_kv_pages.views)
    live_flat: list[jax.Array] = []
    snap_flat: list[jax.Array] = []
    flat_targets: list[tuple[int, str, int | None]] = []
    tuple_sizes: dict[tuple[int, str], int] = {}
    for pos, (view_idx, is_parallel, field_map) in enumerate(layout):
        live_view = views[view_idx]
        rec = live_view.recurrent if is_parallel else live_view
        for name, snap_idx in field_map.items():
            if snap_idx is None:
                continue
            live_val = getattr(rec, name, None)
            if isinstance(snap_idx, tuple):
                if isinstance(live_val, tuple) and len(live_val) == len(snap_idx):
                    tuple_sizes[(pos, name)] = len(snap_idx)
                    for sub_i, (lv, si) in enumerate(zip(live_val, snap_idx, strict=True)):
                        if isinstance(lv, jax.Array):
                            live_flat.append(lv)
                            snap_flat.append(copied[si])
                            flat_targets.append((pos, name, sub_i))
            elif isinstance(live_val, jax.Array):
                live_flat.append(live_val)
                snap_flat.append(copied[snap_idx])
                flat_targets.append((pos, name, None))
    if not live_flat:
        return live_kv_pages
    merged_flat = _merge_slot_arrays(live_flat, snap_flat, slot_list, host_payloads_replicated=host_payloads_replicated)
    updates_by_pos: dict[int, dict[str, typing.Any]] = {}
    tuple_buffers: dict[tuple[int, str], list[typing.Any]] = {key: [None] * size for key, size in tuple_sizes.items()}
    for (pos, name, sub_i), arr in zip(flat_targets, merged_flat, strict=True):
        if sub_i is None:
            updates_by_pos.setdefault(pos, {})[name] = arr
        else:
            tuple_buffers[(pos, name)][sub_i] = arr
    for (pos, name), bufs in tuple_buffers.items():
        if all(b is not None for b in bufs):
            updates_by_pos.setdefault(pos, {})[name] = tuple(bufs)
    for pos, (view_idx, is_parallel, _field_map) in enumerate(layout):
        updates = updates_by_pos.get(pos)
        if updates:
            _apply_recurrent_updates(views, view_idx, is_parallel, updates)
    return HybridCache(views=views)


def _restore_recurrent_state(live_kv_pages: typing.Any, snapshot: typing.Any) -> typing.Any:
    """Splice fresh copies of snapshot recurrent leaves onto ``live_kv_pages``."""
    from easydel.caching import HybridCache

    if isinstance(snapshot, _CompressedWindowSnapshot):
        return _restore_compressed_window(live_kv_pages, snapshot)
    if snapshot is None:
        return live_kv_pages
    layout, copied = snapshot
    fresh = _jit_copy_arrays(copied)
    views = list(live_kv_pages.views)
    for view_idx, is_parallel, field_map in layout:
        updates = {
            name: (tuple(fresh[j] for j in i) if isinstance(i, tuple) else (fresh[i] if i is not None else None))
            for name, i in field_map.items()
        }
        _apply_recurrent_updates(views, view_idx, is_parallel, updates)
    return HybridCache(views=views)


class DrafterSpeculation:
    """Runner-native speculative decoding strategy backed by a drafter."""

    def __init__(
        self,
        *,
        runner: eSurgeRunner,
        drafter: DrafterProtocol,
        num_draft_tokens: int,
        draft_schedule: list[tuple[int, int, int]] | None = None,
        debug_max_traces: int = 0,
        adaptive_conf_threshold: float = 0.0,
    ) -> None:
        """Initialize the drafter-backed speculative strategy."""
        if int(debug_max_traces) < 0:
            raise ValueError("debug_max_traces must be nonnegative")
        if not math.isfinite(float(adaptive_conf_threshold)) or not 0.0 <= float(adaptive_conf_threshold) <= 1.0:
            raise ValueError("adaptive_conf_threshold must be finite and in [0, 1]")
        self._runner = runner
        self.drafter = drafter
        self.num_draft_tokens = int(num_draft_tokens)
        self.draft_schedule = (
            normalize_draft_schedule(draft_schedule, max_num_draft_tokens=self.num_draft_tokens)
            if draft_schedule is not None
            else None
        )
        self.live_num_draft_tokens = int(num_draft_tokens)
        self.num_drafts_generated = 0
        self.num_drafts_accepted = 0
        self.num_verify_steps = 0
        self.num_replay_free_commits = 0
        self.debug_traces: list[dict[str, typing.Any]] = []
        self.debug_max_traces = int(debug_max_traces)
        self.adaptive_conf_threshold = float(adaptive_conf_threshold)
        self.draft_full_log_probs_by_req: dict[str, jax.Array] = {}
        self._recurrent_commit_fn: typing.Callable | None = None
        self._recurrent_commit_candidate_count: int = 0
        self.reject_backoff_steps = 0
        self._backoff_by_req: dict[str, int] = {}
        self._mtp_persist_base_pos_by_row: dict[int, int] = {}
        self._mtp_persist_req_by_row: dict[int, str] = {}
        self._mtp_persist_last_seed_by_row: dict[int, int] = {}
        self._mtp_persist_written_by_row: dict[int, int] = {}
        self._warned_missing_target_kv = False
        self._mtp_row_by_req: dict[str, int] = {}
        self._mtp_row_free: list[int] = []
        self._mtp_row_capacity: int = 0
        self._whole_block_hidden: jax.Array | None = None
        self._whole_block_window: dict[str, tuple[int, int, int]] = {}
        self._history_counts = HistoryCountCache()
        self._penalty_counts_stale: set[str] = set()
        self.num_penalized_verify_rows = 0

    def _clear_persist_row(self, row: int) -> None:
        self._mtp_persist_req_by_row.pop(row, None)
        self._mtp_persist_base_pos_by_row.pop(row, None)
        self._mtp_persist_last_seed_by_row.pop(row, None)
        self._mtp_persist_written_by_row.pop(row, None)

    def _reset_persist_row(
        self,
        row: int,
        req_id: str,
        base_pos: int | None,
        *,
        last_seed: int | None = None,
        written: int | None = 0,
    ) -> None:
        self._mtp_persist_req_by_row[row] = req_id
        for mapping, val in (
            (self._mtp_persist_base_pos_by_row, base_pos),
            (self._mtp_persist_last_seed_by_row, last_seed),
            (self._mtp_persist_written_by_row, written),
        ):
            if val is None:
                mapping.pop(row, None)
            else:
                mapping[row] = int(val)

    def _consume_backoff(self, rid: str, seed_position: int) -> bool:
        backoff = int(self._backoff_by_req.get(rid, 0))
        if backoff <= 0:
            return False
        self._backoff_by_req[rid] = backoff - 1
        self._mtp_persist_checkpoint_skipped_window(rid, int(seed_position))
        return True

    def _ensure_drafter_pool(self) -> int:
        n = max(1, int(getattr(self._runner, "max_num_reqs", 1)))
        ensure = getattr(self.drafter, "ensure_batch_size", None)
        if callable(ensure):
            ensure(n)
        return n

    def _record_runner_spec_out(self, spec_out: jax.Array, *, replace: bool = False) -> None:
        record = getattr(self._runner, "record_spec_out", None)
        if callable(record):
            if replace:
                record(spec_out, replace=True)
            else:
                record(spec_out)

    def _stable_drafter_row(self, req_id: str, fallback_row: int) -> int:
        """Return this request's lifetime-stable row in the pooled MTP cache."""
        rid = str(req_id)
        capacity = max(1, int(getattr(self._runner, "max_num_reqs", 1)))
        if self._mtp_row_capacity != capacity:
            live = set(self._mtp_row_by_req.values())
            self._mtp_row_capacity = capacity
            self._mtp_row_free = [r for r in range(capacity - 1, -1, -1) if r not in live]
        row = self._mtp_row_by_req.get(rid)
        if row is not None:
            return row
        if not self._mtp_row_free:
            seq_buf = getattr(self._runner, "sequence_buffer", None)
            live_reqs = (
                getattr(seq_buf, "req_id_to_index", None)
                if seq_buf is not None and getattr(seq_buf, "req_id_to_index", None) is not None
                else (getattr(self._runner, "requests", {}) or {})
            )
            for other_rid in sorted(str(r) for r in self._mtp_row_by_req if r not in live_reqs):
                self._release_drafter_request(other_rid)
        row = self._mtp_row_free.pop() if self._mtp_row_free else int(fallback_row)
        self._mtp_row_by_req[rid] = row
        return row

    def _release_drafter_request(self, rid: str) -> None:
        """Release all per-request drafter state and stable pool row for ``rid``."""
        rid = str(rid)
        self._history_counts.drop(rid)
        self._penalty_counts_stale.discard(rid)
        self.draft_full_log_probs_by_req.pop(rid, None)
        self._backoff_by_req.pop(rid, None)
        self._whole_block_window.pop(rid, None)
        release_req = getattr(self.drafter, "release_request", None)
        if callable(release_req):
            release_req(rid)
        row = self._mtp_row_by_req.pop(rid, None)
        if row is None:
            return
        if row not in self._mtp_row_free:
            self._mtp_row_free.append(row)
        if self._mtp_persist_req_by_row.get(row) == rid:
            self._clear_persist_row(row)

    def _release_finished_drafter_rows(self, scheduler_output: SchedulerOutput) -> None:
        finished = getattr(scheduler_output, "finished_req_ids", None) or ()
        preempted = getattr(scheduler_output, "preempted_req_ids", None) or ()
        for rid in sorted({str(r) for r in finished} | {str(r) for r in preempted}):
            self._release_drafter_request(rid)

    def _mtp_persist_committed_len(self, row: int, seed_position: int) -> int:
        """Return ``row``'s committed MTP slot count and advance base across fully-accepted gaps."""
        seed_position = int(seed_position)
        base = int(self._mtp_persist_base_pos_by_row.get(row, seed_position))
        last_seed = self._mtp_persist_last_seed_by_row.get(row)
        written = self._mtp_persist_written_by_row.get(row)
        if last_seed is not None and written is not None:
            gap = (seed_position - int(last_seed)) - int(written)
            if gap > 0:
                base += gap
        self._mtp_persist_base_pos_by_row[row] = base
        self._mtp_persist_last_seed_by_row[row] = seed_position
        self._mtp_persist_written_by_row[row] = 0
        return max(0, seed_position - base)

    def _mtp_persist_checkpoint_skipped_window(self, req_id: str, seed_position: int) -> None:
        if not self._mtp_persist_enabled():
            return
        row = self._mtp_row_by_req.get(str(req_id))
        if row is not None and self._mtp_persist_req_by_row.get(row) == str(req_id):
            self._mtp_persist_committed_len(row, int(seed_position))

    @property
    def uses_recurrent_candidates(self) -> bool:
        """Whether hybrid recurrent caches keep speculative candidate rows."""
        return bool(getattr(self._runner, "spec_decode_recurrent_candidates", False))

    def resolve_step_draft_budget(self, concurrency: int, *, num_draft_tokens_next: int | None = None) -> int:
        """Resolve this step's dynamic draft-token budget from live concurrency and core verify budget."""
        disable_dynamic = flags.get_bool(flags.EASYDEL_DISABLE_DYNAMIC_SPEC)
        if self.draft_schedule is None or disable_dynamic:
            budget = int(self.num_draft_tokens)
        else:
            budget = resolve_num_draft_tokens(
                self.draft_schedule, batch_size=int(concurrency), num_draft_tokens=self.num_draft_tokens
            )
        if not disable_dynamic and num_draft_tokens_next is not None and int(num_draft_tokens_next) >= 0:
            budget = min(budget, int(num_draft_tokens_next))
        self.live_num_draft_tokens = max(0, min(int(budget), int(self.num_draft_tokens)))
        return self.live_num_draft_tokens

    def on_reset(self) -> None:
        """Clear per-request speculative state and reset the drafter."""
        for attr in (
            "draft_full_log_probs_by_req",
            "_backoff_by_req",
            "_mtp_persist_base_pos_by_row",
            "_mtp_persist_req_by_row",
            "_mtp_persist_last_seed_by_row",
            "_mtp_persist_written_by_row",
            "_mtp_row_by_req",
            "_whole_block_window",
            "_history_counts",
            "_penalty_counts_stale",
        ):
            getattr(self, attr).clear()
        self._mtp_row_free = []
        self._mtp_row_capacity = 0
        self._whole_block_hidden = self.last_spec_emitted = self.last_spec_accepted = self.last_spec_drafts = None
        self.live_num_draft_tokens = int(self.num_draft_tokens)
        if self.drafter is not None:
            try:
                self.drafter.reset(batch_size=max(1, int(self._runner.max_num_reqs)))
            except Exception:
                logger.debug("Speculative drafter reset failed.", exc_info=True)

    def update_target_model(self, model: typing.Any) -> None:
        """Bind a refreshed target model on the attached drafter."""
        if self.drafter is None:
            return
        update_fn = getattr(self.drafter, "update_target_model", None)
        if callable(update_fn):
            update_fn(model)
            return
        for attr in ("model", "target_model"):
            if hasattr(self.drafter, attr):
                setattr(self.drafter, attr, model)
        for cache_attr in ("_graphdef", "_bundle_graphdefs", "_programs"):
            if hasattr(self.drafter, cache_attr):
                setattr(self.drafter, cache_attr, None)

    def release_target_model(self) -> None:
        """Release target model references and device buffers held by the strategy and drafter."""
        self._whole_block_hidden = self.last_spec_emitted = self.last_spec_accepted = self.last_spec_drafts = None
        self._whole_block_window.clear()
        self.draft_full_log_probs_by_req.clear()
        if self.drafter is None:
            return
        release_fn = getattr(self.drafter, "release_target_model", None)
        if callable(release_fn):
            release_fn()
            return
        for attr in ("model", "target_model"):
            if hasattr(self.drafter, attr):
                setattr(self.drafter, attr, None)

    def close(self) -> None:
        """Release drafter state/references and break runner cycles on engine close."""
        for label, step in (("reset", self.on_reset), ("target release", self.release_target_model)):
            try:
                step()
            except Exception:
                logger.debug("Speculative strategy %s failed during close.", label, exc_info=True)
        self._recurrent_commit_fn = None
        self.debug_traces.clear()
        self.drafter = None
        self._runner = None

    def is_greedy_request(self, req_state: CachedRequestState | None) -> bool:
        """Return whether ``req_state`` uses the greedy speculative path."""
        if self.drafter is None or req_state is None:
            return False
        return float(getattr(req_state.sampling_params, "temperature", 0.0) or 0.0) <= 0.0

    def is_spec_request(self, req_state: CachedRequestState | None) -> bool:
        """Return whether ``req_state`` is eligible for speculative decoding."""
        if self.drafter is None or req_state is None or self.num_draft_tokens <= 0:
            return False
        sp = req_state.sampling_params
        if (
            getattr(sp, "n", 1) != 1
            or any(getattr(sp, a, None) for a in ("logit_bias", "bad_words_token_ids", "bad_words"))
            or getattr(sp, "allowed_token_ids", None) is not None
        ):
            return False
        return not (self.uses_history_penalties(req_state) and not self.is_greedy_request(req_state))

    @staticmethod
    def uses_history_penalties(req_state: CachedRequestState | None) -> bool:
        """Return whether ``req_state`` carries an active presence, frequency, or repetition penalty."""
        return False if req_state is None else (history_penalty_params(req_state.sampling_params) is not None)

    def verify_penalty_rows(
        self,
        *,
        meta: _SpecVerifyMetadata,
        req_state: CachedRequestState | None,
        offset: int,
        num_rows: int,
        draft_prefix: int = 0,
    ) -> VerifyPenaltyRows | None:
        """Build penalty metadata for ``num_rows`` consecutive verify logit rows, or ``None`` if unpenalised."""
        if req_state is None:
            return None
        params = history_penalty_params(req_state.sampling_params)
        if params is None:
            return None
        history_ids, history_counts = self._history_counts.counts(
            str(meta.request_id), req_state.get_token_id, int(meta.start_pos) + int(meta.real_count)
        )
        return VerifyPenaltyRows(
            offset=int(offset),
            num_rows=int(num_rows),
            history_ids=history_ids,
            history_counts=history_counts,
            draft_tokens=tuple(int(t) for t in meta.buffer_draft_tokens),
            presence_penalty=params[0],
            frequency_penalty=params[1],
            repetition_penalty=params[2],
            draft_prefix=int(draft_prefix),
        )

    def penalized_verify_argmaxes(
        self,
        logits: jax.Array,
        entries: typing.Sequence[tuple[_SpecVerifyMetadata, int, int]],
    ) -> np.ndarray | None:
        """Compute greedy verify argmaxes with history penalties applied, or ``None`` if none are penalised."""
        rows: list[VerifyPenaltyRows] = []
        for meta, offset, count in entries:
            spec = self.verify_penalty_rows(
                meta=meta,
                req_state=self._runner.requests.get(str(meta.request_id)),
                offset=int(offset),
                num_rows=int(count),
            )
            if spec is not None:
                rows.append(spec)
        if not rows:
            return None
        self.num_penalized_verify_rows += sum(int(spec.num_rows) for spec in rows)
        return penalized_verify_argmax(logits, rows)

    def penalized_replay_token(
        self,
        *,
        meta: _SpecVerifyMetadata,
        req_state: CachedRequestState | None,
        hidden_row: jax.Array,
        draft_prefix: int,
    ) -> int | None:
        """Compute penalised greedy token from a replay hidden row, or ``None`` if unpenalised."""
        spec = self.verify_penalty_rows(meta=meta, req_state=req_state, offset=0, num_rows=1, draft_prefix=draft_prefix)
        if spec is None:
            return None
        logits = self.project_hidden_rows(jnp.asarray(hidden_row)[None, :])
        self.num_penalized_verify_rows += 1
        return int(penalized_verify_argmax(logits, [spec])[0])

    def sync_penalty_counts(self, scheduler_output: SchedulerOutput) -> None:
        """Rewrite stale sampler device token counts for penalised requests returning to plain decode."""
        if self.drafter is None:
            return
        runner = self._runner
        scheduled_spec = scheduler_output.scheduled_spec_decode_tokens or {}
        rows: list[tuple[int, np.ndarray, np.ndarray]] = []
        for rid, num_scheduled in scheduler_output.num_scheduled_tokens.items():
            rid = str(rid)
            if int(num_scheduled) <= 0:
                continue
            req_state = runner.requests.get(rid)
            if not self.uses_history_penalties(req_state):
                continue
            spec_eligible = self.is_spec_request(req_state)
            drafts = scheduled_spec.get(rid) or []
            verifies = spec_eligible and bool(drafts) and all(int(t) >= 0 for t in drafts)
            if rid in self._penalty_counts_stale and not verifies:
                row = runner.sequence_buffer.req_id_to_index.get(rid)
                if row is not None:
                    ids, counts = self._history_counts.counts(rid, req_state.get_token_id, int(req_state.num_tokens))
                    rows.append((int(row), ids, counts))
                    self._penalty_counts_stale.discard(rid)
            if spec_eligible:
                self._penalty_counts_stale.add(rid)
        if rows:
            runner.executor_manager.overwrite_sampler_penalty_rows(rows)

    def filtered_log_probs(self, logits_or_log_probs: jax.Array, req_state: CachedRequestState) -> jax.Array:
        """Apply request top-k/top-p/temperature/min-p filters and return float32 log-probabilities."""
        temperature, top_p, top_k, min_p = self.sampling_args(req_state)
        return jax.nn.log_softmax(filter_logits(logits_or_log_probs, temperature, top_p, top_k, min_p), axis=-1)

    def rng_split(self, n: int = 1) -> list[jax.Array]:
        """Advance the manager-owned RNG by ``n`` and return ``n`` fresh keys."""
        keys = jax.random.split(self._runner.executor_manager.rng_key, int(n) + 1)
        self._runner.executor_manager.rng_key = keys[0]
        return list(keys[1:])

    def request_rng_key(
        self,
        req_state: CachedRequestState | None,
        *,
        position: int | None = None,
        stream: int = 0,
    ) -> jax.Array:
        """Return a deterministic seeded key for ``req_state`` when configured, else split the engine key."""
        seed = getattr(getattr(req_state, "sampling_params", None), "seed", None) if req_state is not None else None
        if seed is None:
            return self.rng_split(1)[0]
        base_rng = self._runner.executor_manager.rng_key
        impl = jax.random.key_impl(base_rng)
        unsigned_seed = int(seed) & ((1 << 64) - 1)
        key = jax.random.PRNGKey(jnp.uint32(unsigned_seed & 0xFFFFFFFF), impl=impl)
        if jax.dtypes.issubdtype(base_rng.dtype, jax.dtypes.prng_key):
            key = jax.random.wrap_key_data(key, impl=impl)
        key = jax.random.fold_in(key, jnp.uint32(unsigned_seed >> 32))
        key = jax.random.fold_in(key, jnp.int32(int(req_state.num_tokens if position is None else position)))
        return jax.random.fold_in(key, jnp.int32(int(stream))) if stream != 0 else key

    def sample_distribution(
        self,
        log_probs: jax.Array,
        req_state: CachedRequestState,
        *,
        position: int | None = None,
    ) -> int:
        """Sample one token id from ``log_probs`` (argmax for greedy, categorical otherwise)."""
        if self.is_greedy_request(req_state):
            return int(np.asarray(jnp.argmax(log_probs, axis=-1)).reshape(-1)[0])
        key = self.request_rng_key(req_state, position=position)
        return int(np.asarray(jax.random.categorical(key, log_probs)).reshape(-1)[0])

    @staticmethod
    def filter_logits_for_sampling(
        logits_or_log_probs: jax.Array,
        *,
        temperature: jax.Array,
        top_p: jax.Array,
        top_k: jax.Array,
        min_p: jax.Array,
    ) -> jax.Array:
        """Apply top-k, top-p, temperature, and min-p filters before log-softmax."""
        return filter_logits(logits_or_log_probs, temperature, top_p, top_k, min_p)

    def sampling_args(self, req_state: CachedRequestState) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Pack a request's sampling parameters into ``(temperature, top_p, top_k, min_p)`` scalars."""
        sp = req_state.sampling_params
        vals = [
            (getattr(sp, name, None), default, conv, dtype)
            for name, default, conv, dtype in (
                ("temperature", 1.0, float, jnp.float32),
                ("top_p", 1.0, float, jnp.float32),
                ("top_k", 0, int, jnp.int32),
                ("min_p", 0.0, float, jnp.float32),
            )
        ]
        return tuple(
            jnp.asarray(default if raw is None else conv(raw), dtype=dtype) for raw, default, conv, dtype in vals
        )

    def filter_and_sample_log_probs(
        self,
        logits_or_log_probs: jax.Array,
        req_state: CachedRequestState,
        *,
        position: int | None = None,
        stream: int = 1,
    ) -> tuple[jax.Array, jax.Array]:
        """Return ``(sampled_ids, filtered_log_probs)`` via the compiled filter+sample JIT."""
        return _filter_and_sample_jit(
            logits_or_log_probs,
            self.request_rng_key(req_state, position=position, stream=stream),
            *self.sampling_args(req_state),
        )

    def verify_sampled_window(
        self,
        *,
        target_logits: jax.Array,
        draft_log_probs: jax.Array,
        draft_tokens: list[int],
        req_state: CachedRequestState,
        start_position: int = 0,
    ) -> tuple[int, int]:
        """Run compiled rejection sampling for one non-greedy spec window."""
        accepted, corrected = _verify_sampled_window_jit(
            target_logits,
            draft_log_probs,
            jnp.asarray(draft_tokens, dtype=jnp.int32),
            self.request_rng_key(req_state, position=int(start_position), stream=2),
            jnp.asarray(int(start_position), dtype=jnp.int32),
            *self.sampling_args(req_state),
        )
        return int(np.asarray(accepted).reshape(-1)[0]), int(np.asarray(corrected).reshape(-1)[0])

    def build_verify_metadata(
        self,
        *,
        request_id: str,
        row_pos: int,
        req_idx: int,
        start_pos: int,
        real_count: int,
        scheduled_draft_tokens: list[int],
        token_ids_window_cpu: np.ndarray,
        token_offset: int,
    ) -> _SpecVerifyMetadata:
        """Build target-logit and draft-token verification indices for one request."""
        num_drafts = len(scheduled_draft_tokens)
        target_start = int(token_offset) + int(real_count) - 1
        draft_token_positions = [int(start_pos) + int(real_count) + i for i in range(num_drafts)]
        row_tokens = np.asarray(token_ids_window_cpu[int(row_pos)])
        row_len = int(row_tokens.shape[0])
        buffer_draft_tokens = [
            int(row_tokens[pos]) if 0 <= pos < row_len else int(scheduled_draft_tokens[i])
            for i, pos in enumerate(draft_token_positions)
        ]
        return _SpecVerifyMetadata(
            request_id=str(request_id),
            row_pos=int(row_pos),
            req_idx=int(req_idx),
            start_pos=int(start_pos),
            real_count=int(real_count),
            target_local_indices=[target_start + i for i in range(num_drafts)],
            bonus_local_index=int(target_start + num_drafts),
            draft_token_positions=draft_token_positions,
            scheduled_draft_tokens=[int(t) for t in scheduled_draft_tokens],
            buffer_draft_tokens=buffer_draft_tokens,
        )

    def record_verify_trace(
        self,
        *,
        meta: _SpecVerifyMetadata,
        logits_rows: jax.Array | np.ndarray | None,
        accepted: int,
        corrected_token: int,
        greedy: bool,
        source: str,
    ) -> None:
        """Record a diagnostic verify trace when ``debug_max_traces`` has remaining budget."""
        if self.debug_max_traces <= 0 or len(self.debug_traces) >= self.debug_max_traces:
            return
        rows: list[dict[str, typing.Any]] = []
        logits_np = np.asarray(logits_rows) if logits_rows is not None else None
        for i, draft_token in enumerate(meta.buffer_draft_tokens):
            row: dict[str, typing.Any] = {
                "draft_index": int(i),
                "target_local_index": int(meta.target_local_indices[i]),
                "draft_token_position": int(meta.draft_token_positions[i]),
                "scheduled_draft_token": int(meta.scheduled_draft_tokens[i]),
                "buffer_draft_token": int(draft_token),
                "scheduler_buffer_match": bool(int(meta.scheduled_draft_tokens[i]) == int(draft_token)),
            }
            if logits_np is not None and i < int(logits_np.shape[0]):
                row_logits = logits_np[i]
                draft_id = int(draft_token)
                row["target_argmax"] = int(np.argmax(row_logits))
                row["draft_rank_under_target"] = (
                    int(np.count_nonzero(row_logits > float(row_logits[draft_id])) + 1)
                    if 0 <= draft_id < int(row_logits.shape[-1])
                    else None
                )
            rows.append(row)
        trace = {
            "request_id": meta.request_id,
            "row_pos": int(meta.row_pos),
            "req_idx": int(meta.req_idx),
            "start_pos": int(meta.start_pos),
            "real_count": int(meta.real_count),
            "bonus_local_index": int(meta.bonus_local_index),
            "accepted": int(accepted),
            "corrected_token": int(corrected_token),
            "greedy": bool(greedy),
            "source": source,
            "rows": rows,
        }
        self.debug_traces.append(trace)
        logger.warning("Spec decode verify trace: %s", trace)

    def on_states_applied(self, scheduler_output: SchedulerOutput) -> None:
        """Release finished drafter rows and materialize scheduled draft tokens into ``sequence_buffer``."""
        if self.drafter is None:
            return
        self._release_finished_drafter_rows(scheduler_output)
        if not scheduler_output.scheduled_spec_decode_tokens:
            return
        seq_buf = self._runner.sequence_buffer
        for req_id, spec_tokens in scheduler_output.scheduled_spec_decode_tokens.items():
            if not spec_tokens:
                continue
            req_state = self._runner.requests.get(req_id)
            req_idx = seq_buf.req_id_to_index.get(req_id)
            if req_state is None or req_idx is None:
                continue
            scheduled = int(scheduler_output.num_scheduled_tokens.get(req_id, 0))
            start = int(seq_buf.num_computed_tokens[req_idx])
            real_count = scheduled - len(spec_tokens)
            if scheduled <= 0 or real_count <= 0:
                continue
            all_known_tokens = list(req_state.prompt_token_ids) + list(req_state.output_token_ids)
            real_tokens = all_known_tokens[start : start + real_count]
            if len(real_tokens) != real_count:
                logger.debug(
                    "Skipping spec-token materialization for %s: need %d real tokens at %d, have %d.",
                    req_id,
                    real_count,
                    start,
                    len(real_tokens),
                )
                continue
            full_tokens = real_tokens + [int(t) for t in spec_tokens]
            end = start + len(full_tokens)
            if end > self._runner.max_model_len:
                continue
            seq_buf.token_ids[req_idx, start:end] = np.asarray(full_tokens, dtype=np.int32)
            seq_buf.num_tokens_no_spec[req_idx] = start + real_count
            seq_buf.num_tokens[req_idx] = end

    def project_hidden_rows(self, hidden_rows: jax.Array) -> jax.Array:
        """Project arbitrary-row hidden states through the LM head for verification."""
        if bool(getattr(self.drafter, "needs_main_hidden", False)):
            hidden_rows = hidden_rows[..., : int(self._runner.model.config.get_text_config().hidden_size)]
        return self._runner.executor_manager.project_hidden_rows(hidden_rows)

    def cache_group_index_for_layer(self, layer_idx: int) -> int | None:
        """Resolve the eSurge page-table group index owning ``layer_idx``."""
        groups = self._runner.kv_cache_groups
        if not groups:
            return 0
        target = f"layer.{int(layer_idx)}"
        for group_idx, group in enumerate(groups):
            layer_names = getattr(group, "layer_names", None)
            if (layer_names is None and len(groups) == 1) or (layer_names is not None and target in set(layer_names)):
                return group_idx
        return None

    def target_kv_payload_for_drafter(
        self,
        *,
        req_id: str,
        seed_position: int,
    ) -> tuple[list[tuple[jax.Array, jax.Array] | None], jax.Array] | None:
        """Gather target K/V pairs and attention mask for a cross-attending assistant drafter."""
        if self.drafter is None or not bool(getattr(self.drafter, "requires_target_kv_cache", False)):
            return None
        req_idx = self._runner.sequence_buffer.req_id_to_index.get(req_id)
        target_cache = self._runner.executor_manager.kv_pages
        views = getattr(target_cache, "views", None)
        if req_idx is None or views is None:
            return None
        resolver = getattr(self.drafter, "resolve_layer_mapping", None)
        layer_mapping = list(resolver(target_cache) if callable(resolver) else range(len(views)))
        kv_len = int(self._runner.max_model_len)
        target_context_len = max(1, min(kv_len, int(seed_position) + 1))

        layer_to_group: dict[int, int] = {}
        for layer in layer_mapping:
            li = int(layer)
            if (
                0 <= li < len(views)
                and getattr(getattr(views[li], "transformer", views[li]), "key_pages", None) is not None
            ):
                group = self.cache_group_index_for_layer(li)
                if group is not None:
                    layer_to_group[li] = group
        page_table = getattr(self._runner.sequence_buffer, "page_table", None)
        pairs = build_target_kv_pairs(
            target_cache,
            layer_mapping,
            page_tables=getattr(page_table, "page_tables", page_table),
            layer_to_group=layer_to_group,
            batch_index=int(req_idx),
            kv_len=kv_len,
            page_size=int(getattr(self._runner, "page_size", 1)),
        )
        if not any(pair is not None for pair in pairs):
            return None
        mask_builder = getattr(self.drafter, "build_target_attention_mask", None)
        if callable(mask_builder):
            return pairs, mask_builder(kv_len=kv_len, context_len=target_context_len)
        mask_positions = jnp.arange(kv_len, dtype=jnp.int32)[None, None, None, :]
        attention_mask = jnp.where(
            mask_positions < jnp.asarray(target_context_len, dtype=jnp.int32),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(-1.0e10, dtype=jnp.float32),
        )
        return pairs, attention_mask

    def _mtp_persist_enabled(self) -> bool:
        """Return whether the inline-MTP drafter persists KV across verify windows."""
        if self.drafter is None or not callable(getattr(self.drafter, "rollback_to", None)):
            return False
        override = flags.get_str(flags.EASYDEL_MTP_PERSIST_KV)
        if isinstance(override, str) and override.strip():
            return flags.get_bool(flags.EASYDEL_MTP_PERSIST_KV)
        return bool(getattr(self.drafter, "persist_kv", False))

    def _persisted_drafter_capacity(self, persist_on: bool) -> int | None:
        if not persist_on:
            return None
        capacity_fn = getattr(self.drafter, "mtp_cache_capacity", None)
        capacity = capacity_fn() if callable(capacity_fn) else None
        return None if capacity is None else int(capacity)

    def _adaptive_conf_threshold(self) -> float:
        return self.adaptive_conf_threshold

    def draft_next(
        self,
        *,
        req_id: str,
        seed_token: int,
        seed_position: int,
        seed_hidden: jax.Array,
        req_state: CachedRequestState | None,
        prefix_input_ids: jax.Array | None = None,
        prefix_hidden_states: jax.Array | None = None,
        prefix_position_ids: jax.Array | None = None,
        row_pos: int = 0,
    ) -> list[int]:
        """Generate up to ``live_num_draft_tokens`` draft tokens for one request."""
        k_live = int(self.live_num_draft_tokens)
        rid = str(req_id)
        if self.drafter is None or not self.is_spec_request(req_state):
            return []
        if k_live <= 0:
            self._mtp_persist_checkpoint_skipped_window(rid, int(seed_position))
            return []
        if self._consume_backoff(rid, int(seed_position)):
            return []
        if bool(getattr(self.drafter, "whole_block_draft", False)):
            return self._draft_next_whole_block(
                req_id=rid,
                seed_token=int(seed_token),
                seed_position=int(seed_position),
                req_state=req_state,
                row_pos=int(row_pos),
                k=k_live,
            )
        use_prefix = (
            prefix_input_ids is not None
            and prefix_hidden_states is not None
            and prefix_position_ids is not None
            and bool(getattr(self.drafter, "supports_prefix_draft", False))
        )
        block_draft = bool(getattr(self.drafter, "block_draft", False)) and not use_prefix
        advance_position = bool(getattr(self.drafter, "advance_draft_position", True))
        cur_token = (
            jnp.asarray(prefix_input_ids, dtype=jnp.int32)
            if use_prefix
            else jnp.asarray([[int(seed_token)]], dtype=jnp.int32)
        )
        cur_position = int(seed_position) + int(getattr(self.drafter, "draft_position_offset", 0))
        seed_hidden_bsh = jnp.asarray(prefix_hidden_states) if use_prefix else jnp.asarray(seed_hidden)[None, None, :]
        drafted_dev: list[jax.Array] = []
        draft_fulls: list[jax.Array] = []
        greedy = self.is_greedy_request(req_state)
        target_kv_payload = self.target_kv_payload_for_drafter(req_id=req_id, seed_position=seed_position)
        if bool(getattr(self.drafter, "requires_target_kv_cache", False)) and target_kv_payload is None:
            if not self._warned_missing_target_kv:
                self._warned_missing_target_kv = True
                logger.warning(
                    "Speculative assistant drafter got no target K/V payload (the mapped target layers own no "
                    "cache view — e.g. KV-shared layers — or the request is unknown); drafting is skipped. "
                    "Check the drafter's `layer_mapping`."
                )
            return []

        reset_request = getattr(self.drafter, "reset_request", None)
        persist_on = self._mtp_persist_enabled()
        row = self._stable_drafter_row(rid, int(row_pos)) if persist_on else int(row_pos)
        if persist_on:
            self._ensure_drafter_pool()
            fresh_base = (
                int(np.asarray(prefix_position_ids).reshape(-1)[0])
                if use_prefix and prefix_position_ids is not None
                else int(seed_position)
            )
            if self._mtp_persist_req_by_row.get(row) != rid:
                self._reset_persist_row(row, rid, fresh_base, last_seed=int(seed_position), written=0)
                self.drafter.rollback_to(0, row_pos=row)
                write_from = 0
            else:
                write_from = int(self._mtp_persist_committed_len(row, int(seed_position)))
                self.drafter.rollback_to(write_from, row_pos=row)
            capacity = self._persisted_drafter_capacity(persist_on)
            if capacity is not None:
                window_slots = (int(np.asarray(prefix_position_ids).size) if use_prefix else 0) + int(k_live)
                if write_from > 0 and write_from + window_slots > capacity:
                    self._reset_persist_row(row, rid, fresh_base, last_seed=int(seed_position), written=0)
                    self.drafter.rollback_to(0, row_pos=row)
                if window_slots > capacity:
                    return []
        elif callable(reset_request):
            reset_request(request_id=rid)

        adaptive_conf = self._adaptive_conf_threshold()
        if (
            adaptive_conf > 0.0
            and greedy
            and not use_prefix
            and target_kv_payload is None
            and callable(getattr(self.drafter, "draft_adaptive", None))
        ):
            try:
                drafts_dev, valid_count_dev = self.drafter.draft_adaptive(
                    seed_token=int(seed_token),
                    seed_hidden=seed_hidden_bsh,
                    seed_position=int(seed_position),
                    k_max=k_live,
                    conf_threshold=adaptive_conf,
                    row_pos=(row if persist_on else None),
                    logit_bias=None,
                    allowed_token_ids_mask=None,
                    bad_words_token_ids=None,
                )
            except Exception:
                logger.warning("Adaptive speculative drafter failed; disabling drafts for this request.", exc_info=True)
                return []
            drafts_host, valid_host = jax.device_get((drafts_dev, valid_count_dev))
            valid = max(0, int(np.asarray(valid_host).reshape(-1)[0]))
            if persist_on:
                self._mtp_persist_written_by_row[row] = valid
            drafted = [int(t) for t in np.asarray(drafts_host).reshape(-1)[:valid]]
            return self._finish_single_draft(rid, row, int(seed_token), drafted)

        for draft_idx in range(k_live):
            position_ids = (
                jnp.asarray(prefix_position_ids, dtype=jnp.int32)
                if use_prefix and draft_idx == 0
                else jnp.asarray([[cur_position]], dtype=jnp.int32)
            )
            try:
                draft_kwargs: dict[str, typing.Any] = {
                    "input_ids": cur_token,
                    "target_hidden_states": seed_hidden_bsh,
                    "position_ids": position_ids,
                    "sample": False,
                    "rng_key": None,
                }
                if persist_on:
                    draft_kwargs["row_pos"] = row
                if not greedy and bool(getattr(self.drafter, "supports_return_full_log_probs", False)):
                    draft_kwargs["return_full_log_probs"] = True
                if target_kv_payload is not None:
                    draft_kwargs["target_kv_cache"], draft_kwargs["attention_mask"] = target_kv_payload
                step = self.drafter.draft(**draft_kwargs)
            except Exception:
                logger.warning("Speculative drafter failed; disabling drafts for this request.", exc_info=True)
                return []
            if persist_on:
                self._mtp_persist_written_by_row[row] = draft_idx + 1
            if greedy:
                tok_dev = step.token_ids.reshape(-1)[:1].astype(jnp.int32)
            else:
                if step.full_log_probs is None or req_state is None:
                    return []
                sampled_ids, filtered = self.filter_and_sample_log_probs(
                    step.full_log_probs, req_state, position=cur_position, stream=1
                )
                draft_fulls.append(filtered[0])
                tok_dev = sampled_ids.reshape(-1)[:1].astype(jnp.int32)
            drafted_dev.append(tok_dev)
            if block_draft:
                cur_token = jnp.concatenate([cur_token, tok_dev.reshape(1, 1)], axis=1)
                continue
            cur_token = tok_dev.reshape(1, 1)
            if advance_position:
                cur_position += 1
            step_hidden = getattr(step, "hidden_states", None)
            if step_hidden is not None:
                seed_hidden_bsh = step_hidden[:, -1:, :]
        if not drafted_dev:
            return []
        drafted = [int(t) for t in np.asarray(jnp.concatenate(drafted_dev, axis=0)).reshape(-1)]
        if not greedy and draft_fulls:
            self.draft_full_log_probs_by_req[rid] = jnp.stack(draft_fulls, axis=0)
        return self._finish_single_draft(rid, row, int(seed_token), drafted)

    @property
    def rolls_back_cache(self) -> bool:
        """Whether rejected drafts require snapshot-restore rollback of a non-paged cache."""
        return bool(getattr(self.drafter, "rolls_back_cache", False))

    @property
    def acceptance_rate(self) -> float:
        """Fraction of proposed draft tokens accepted so far."""
        generated = int(self.num_drafts_generated)
        return float(self.num_drafts_accepted) / generated if generated else 0.0

    def observe_window_hidden(
        self,
        hidden_states: jax.Array | None,
        *,
        req_ids_window: list[str | None],
        scheduled_list: typing.Sequence[int],
        token_offsets: np.ndarray,
        start_positions: np.ndarray,
        scheduled_spec: dict[str, list[int]],
    ) -> None:
        """Provide step hidden rows to a whole-block drafter (DSpark)."""
        self._whole_block_hidden = hidden_states
        self._whole_block_window = {}
        if self.drafter is None:
            return
        self._ensure_drafter_pool()
        hidden_len = 0 if hidden_states is None else int(hidden_states.shape[0])
        entries: list[tuple[str, int, int, int, int, int]] = []
        for row_pos, rid in enumerate(req_ids_window):
            if rid is None:
                continue
            count = int(scheduled_list[row_pos])
            req_state = self._runner.requests.get(rid)
            if (
                count <= 0
                or req_state is None
                or not self.is_spec_request(req_state)
                or not self.is_greedy_request(req_state)
            ):
                continue
            offset, start = int(token_offsets[row_pos]), int(start_positions[row_pos])
            real = max(0, count - len(scheduled_spec.get(rid, ())))
            req_idx = self._runner.sequence_buffer.req_id_to_index.get(rid, row_pos)
            row = self._stable_drafter_row(str(rid), int(req_idx))
            self._whole_block_window[str(rid)] = (offset, start, count)
            entries.append((str(rid), row, offset, start, real if offset + count <= hidden_len else -1, count))
        self.drafter.observe_window(hidden_states, entries)

    def _draft_next_whole_block(
        self,
        *,
        req_id: str,
        seed_token: int,
        seed_position: int,
        req_state: CachedRequestState | None,
        row_pos: int,
        k: int,
    ) -> list[int]:
        if not self.is_greedy_request(req_state):
            return []
        info, hidden = self._whole_block_window.get(req_id), self._whole_block_hidden
        if info is None or hidden is None:
            return []
        offset, start, count = info
        drafted = self.drafter.draft_window(
            req_id=req_id,
            row=self._stable_drafter_row(req_id, row_pos),
            seed_token=seed_token,
            seed_position=seed_position,
            hidden=hidden,
            offset=offset,
            start=start,
            n=count,
            k=k,
        )
        self.num_drafts_generated += len(drafted)
        return drafted

    def can_batch_whole_block_draft(self) -> bool:
        """Return whether whole-block drafts can be dispatched in one batched call."""
        return (
            self.drafter is not None
            and self.num_draft_tokens > 0
            and not flags.get_bool(flags.EASYDEL_DISABLE_BATCHED_DRAFT)
            and bool(getattr(self.drafter, "whole_block_draft", False))
            and callable(getattr(self.drafter, "draft_windows", None))
        )

    def draft_whole_block_batched(
        self, seeds: list[tuple[str, int, int, CachedRequestState | None, int]]
    ) -> dict[str, list[int]]:
        """Draft multiple requests with a whole-block drafter in one batched call."""
        out: dict[str, list[int]] = {str(seed[0]): [] for seed in seeds}
        k_live = int(self.live_num_draft_tokens)
        draft_windows = getattr(self.drafter, "draft_windows", None)
        hidden = self._whole_block_hidden
        if self.drafter is None or k_live <= 0 or not callable(draft_windows) or hidden is None:
            return out
        entries: list[tuple[str, int, int, int, int, int, int, int]] = []
        for req_id, seed_token, seed_position, req_state, row_pos in seeds:
            rid = str(req_id)
            if not self.is_spec_request(req_state) or self._consume_backoff(rid, int(seed_position)):
                continue
            if not self.is_greedy_request(req_state):
                continue
            info = self._whole_block_window.get(rid)
            if info is None:
                continue
            offset, start, count = info
            row = self._stable_drafter_row(rid, int(row_pos))
            entries.append((rid, row, int(seed_token), int(seed_position), offset, start, count, k_live))
        if not entries:
            return out
        for entry, drafted in zip(entries, draft_windows(hidden, entries), strict=True):
            out[entry[0]] = drafted
            self.num_drafts_generated += len(drafted)
        return out

    def can_batch_draft(self, req_state: CachedRequestState | None) -> bool:
        """Return whether ``req_state`` is eligible for pooled batched MTP drafting."""
        return (
            self.drafter is not None
            and self.num_draft_tokens > 0
            and not flags.get_bool(flags.EASYDEL_DISABLE_BATCHED_DRAFT)
            and bool(getattr(self.drafter, "supports_batched_draft", False))
            and callable(getattr(self.drafter, "draft_batched", None))
            and not bool(getattr(self.drafter, "requires_target_kv_cache", False))
            and self.is_spec_request(req_state)
            and self.is_greedy_request(req_state)
        )

    def draft_next_batched(self, seeds: list[tuple[str, int, int, int, jax.Array]]) -> dict[str, list[int]]:
        """Draft ``k`` tokens synchronously for a batch of requests in one pooled MTP pass."""
        return self.finish_batched_draft(self.begin_batched_draft(seeds))

    def _record_single_draft(self, req_id: str, output_row: int, seed_token: int, drafted: list[int]) -> None:
        del req_id
        if not drafted:
            return
        n = max(1, int(getattr(self._runner, "max_num_reqs", 1)))
        if not 0 <= int(output_row) < n:
            return
        spec_out = pack_pooled_drafts(
            jnp.asarray([int(seed_token)], dtype=jnp.int32),
            jnp.asarray([drafted], dtype=jnp.int32),
            jnp.asarray([int(output_row)], dtype=jnp.int32),
            num_rows=n,
            num_draft_tokens=int(self.num_draft_tokens),
        )
        self._record_runner_spec_out(spec_out)

    def _drafter_cache_io(self):
        """Return the shared draft-layer paged view and shortened metadata when the model writes draft KV."""
        if not getattr(self.drafter, "writes_draft_kv", False):
            return None, None
        manager = getattr(self._runner, "executor_manager", None)
        pages = getattr(manager, "kv_pages", None) if manager is not None else None
        if pages is None or not getattr(pages, "views", None):
            return None, None
        num_layers = int(self._runner.model.config.get_text_config().num_hidden_layers)
        if len(pages.views) <= num_layers or int(getattr(pages.views[num_layers], "layer_index", -1)) != num_layers:
            return None, None
        view = pages.views[num_layers]
        batch = getattr(manager, "last_batch_metadata", None)
        if batch is None:
            return view, None
        metadata = RaggedPagesMetadata(
            pages_tables=batch.pages_tables,
            context_lens=batch.seq_lens,
            query_start_loc=batch.query_start_loc,
            num_seqs=batch.num_requests,
            position_ids=batch.position_ids_buf,
        )
        shorten = getattr(self._runner.model, "_nextn_metadata", None)
        return view, (shorten(metadata) if shorten is not None else metadata)

    def begin_batched_draft(
        self,
        seeds: list[tuple[str, int, int, int, typing.Any]],
        *,
        seed_hidden_matrix: jax.Array | None = None,
    ) -> dict:
        """Dispatch a pooled batched MTP draft asynchronously and return a handle for :meth:`finish_batched_draft`."""
        out: dict[str, list[int]] = {str(rid): [] for (rid, *_rest) in seeds}
        k_live = int(self.live_num_draft_tokens)
        if not seeds or self.drafter is None or not callable(getattr(self.drafter, "draft_batched", None)):
            return {"out": out, "drafts_dev": None, "active_reqs": []}
        if k_live <= 0:
            for rid, _row, _seed_token, seed_position, _seed_hidden in seeds:
                self._mtp_persist_checkpoint_skipped_window(str(rid), int(seed_position))
            return {"out": out, "drafts_dev": None, "active_reqs": []}

        persist_on = self._mtp_persist_enabled()
        n = self._ensure_drafter_pool()
        capacity = self._persisted_drafter_capacity(persist_on)
        seed_tokens, seed_positions, committed_lens = (np.zeros((n,), dtype=np.int32) for _ in range(3))
        collected_mask = np.zeros((n,), dtype=bool)
        output_rows = np.full((n,), -1, dtype=np.int32)
        seed_rows: list[tuple[int, typing.Any]] = []
        active_reqs: list[tuple[str, int]] = []

        for rid, row, seed_token, seed_position, seed_hidden in seeds:
            rid = str(rid)
            output_row = int(row)
            row = self._stable_drafter_row(rid, output_row) if persist_on else output_row
            if not (0 <= row < n) or self._consume_backoff(rid, int(seed_position)):
                continue
            if persist_on:
                if self._mtp_persist_req_by_row.get(row) != rid:
                    self._reset_persist_row(row, rid, int(seed_position), last_seed=int(seed_position), written=k_live)
                    committed = 0
                else:
                    committed = self._mtp_persist_committed_len(row, int(seed_position))
                    if capacity is not None and committed + k_live > capacity:
                        self._mtp_persist_base_pos_by_row[row] = int(seed_position)
                        committed = 0
                    self._mtp_persist_written_by_row[row] = k_live
            else:
                committed = 0
            seed_tokens[row] = int(seed_token)
            seed_positions[row] = int(seed_position)
            committed_lens[row] = int(committed)
            collected_mask[row] = True
            output_rows[row] = output_row
            seed_rows.append((row, seed_hidden))
            active_reqs.append((rid, row))

        if not active_reqs:
            return {"out": out, "drafts_dev": None, "active_reqs": []}

        source_rows = np.zeros((n,), dtype=np.int32)
        if seed_hidden_matrix is not None and all(isinstance(seed, (int, np.integer)) for _row, seed in seed_rows):
            matrix = seed_hidden_matrix
            for row, seed in seed_rows:
                source_rows[row] = int(seed)
        else:
            stacked = []
            for i, (row, seed) in enumerate(seed_rows):
                arr = (
                    jnp.asarray(seed_hidden_matrix)[int(seed)]
                    if seed_hidden_matrix is not None and isinstance(seed, (int, np.integer))
                    else jnp.asarray(seed)
                )
                stacked.append(arr.reshape(-1))
                source_rows[row] = i
            matrix = jnp.stack(stacked, axis=0)
        hidden_full = pool_seed_hidden(matrix, source_rows, collected_mask)

        cache_view, cache_metadata = self._drafter_cache_io()
        drafts_dev = self.drafter.draft_batched(
            seed_tokens=seed_tokens,
            seed_hidden=hidden_full,
            seed_positions=seed_positions,
            committed_lens=committed_lens,
            collected_mask=collected_mask,
            num_draft_tokens=k_live,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            logit_bias=None,
            allowed_token_ids_mask=None,
            bad_words_token_ids=None,
        )
        spec_out = pack_pooled_drafts(
            jnp.asarray(seed_tokens, dtype=jnp.int32),
            drafts_dev,
            jnp.asarray(output_rows, dtype=jnp.int32),
            num_rows=n,
            num_draft_tokens=int(self.num_draft_tokens),
        )
        self._record_runner_spec_out(spec_out)
        return {"out": out, "drafts_dev": drafts_dev, "spec_out": spec_out, "active_reqs": active_reqs}

    def finish_batched_draft(self, handle: dict) -> dict[str, list[int]]:
        """Read back a batched draft dispatched by :meth:`begin_batched_draft`."""
        out = handle["out"]
        drafts_dev = handle.get("drafts_dev")
        if drafts_dev is None:
            return out
        drafts_host = np.asarray(jax.device_get(drafts_dev))
        total = 0
        for rid, row in handle["active_reqs"]:
            drafted = [int(t) for t in drafts_host[row, :]]
            out[rid] = drafted
            total += len(drafted)
        self.num_drafts_generated += total
        return out

    def can_draft_in_verify(self) -> bool:
        """Return whether the fused draft-in-verify program can serve the attached drafter."""
        if (
            self.drafter is None
            or self.num_draft_tokens <= 0
            or flags.get_bool(flags.EASYDEL_DISABLE_DRAFT_IN_VERIFY)
            or flags.get_bool(flags.EASYDEL_DISABLE_BATCHED_DRAFT)
            or not bool(getattr(self.drafter, "supports_draft_in_verify", False))
            or not callable(getattr(self.drafter, "verify_draft_batched", None))
            or bool(getattr(self.drafter, "requires_target_kv_cache", False))
        ):
            return False
        if self.draft_in_verify_project_fn() is None:
            if resolve_lm_logit_postprocess(getattr(self._runner, "model", None)) is not None:
                return False
        return True

    def draft_in_verify_project_fn(self) -> typing.Callable | None:
        """Optional stable traceable verify-projection override for the fused program."""
        return None

    def begin_draft_in_verify(
        self,
        entries: list[tuple[_SpecVerifyMetadata, int, int]],
        *,
        gathered_hidden: jax.Array,
        k_pad: int,
    ) -> dict | None:
        """Dispatch the fused verify+draft program asynchronously, or return ``None`` to fall back."""
        k_live = int(self.live_num_draft_tokens)
        has_overlapped = any(
            any(int(t) < 0 for t in getattr(meta, "scheduled_draft_tokens", ())) for meta, _off, _cnt in entries
        )
        if not entries or not self.can_draft_in_verify():
            return None
        if not has_overlapped and (k_live <= 0 or int(k_pad) != k_live):
            return None
        n = max(1, int(getattr(self._runner, "max_num_reqs", 1)))
        persist_on = self._mtp_persist_enabled()

        rows_by_entry: list[int] = []
        for meta, _off, _cnt in entries:
            rid = str(meta.request_id)
            if int(self._backoff_by_req.get(rid, 0)) > 0 or len(meta.buffer_draft_tokens) > int(k_pad):
                return None
            row = self._stable_drafter_row(rid, int(meta.req_idx)) if persist_on else int(meta.req_idx)
            if not (0 <= row < n):
                return None
            rows_by_entry.append(row)

        self._ensure_drafter_pool()
        capacity = self._persisted_drafter_capacity(persist_on)
        row_offsets, draft_counts, seed_pos_base, committed_base = (np.zeros((n,), dtype=np.int32) for _ in range(4))
        draft_tokens, draft_indices = (np.zeros((n, int(k_pad)), dtype=np.int32) for _ in range(2))
        fresh_mask, collected_mask = np.zeros((n,), dtype=bool), np.zeros((n,), dtype=bool)
        output_rows, delta_row_pos = np.full((n,), -1, dtype=np.int32), np.full((n,), -1, dtype=np.int32)
        last_delta = getattr(getattr(self._runner, "executor_manager", None), "last_spec_window_delta", None)
        active: list[tuple[str, int, int, int, int, int]] = []

        for (meta, off, cnt), row in zip(entries, rows_by_entry, strict=True):
            rid = str(meta.request_id)
            base_known = int(meta.start_pos) + int(meta.real_count) - 1
            drafts_row = [int(t) for t in meta.buffer_draft_tokens]
            if persist_on:
                fresh = self._mtp_persist_req_by_row.get(row) != rid
                if not fresh:
                    base = int(self._mtp_persist_base_pos_by_row.get(row, base_known))
                    committed_base[row] = base_known - base
                    fresh = capacity is not None and int(committed_base[row]) + len(drafts_row) + k_live > capacity
                if fresh:
                    self._reset_persist_row(row, rid, None, last_seed=None, written=None)
                    committed_base[row] = 0
                    fresh_mask[row] = True
            else:
                fresh_mask[row] = True
            draft_tokens[row, : len(drafts_row)] = drafts_row
            draft_indices[row, : len(drafts_row)] = np.asarray(meta.target_local_indices, dtype=np.int32) + 1
            draft_counts[row] = len(drafts_row)
            row_offsets[row] = int(off)
            seed_pos_base[row] = base_known
            delta_row_pos[row] = int(meta.row_pos)
            collected_mask[row] = True
            output_rows[row] = int(meta.req_idx)
            active.append((rid, row, int(off), int(cnt), base_known, int(meta.req_idx)))

        if last_delta is not None:
            delta_row_pos_dev = _place_host_for_array(
                delta_row_pos,
                last_delta,
                host_payloads_replicated=getattr(self._runner.executor_manager, "host_payloads_replicated", None),
            )
            spec_delta: typing.Any = _gather_spec_delta(last_delta, delta_row_pos_dev)
        else:
            spec_delta = np.zeros((n,), dtype=np.int32)

        cache_view, cache_metadata = self._drafter_cache_io()
        arg_mat, accepted, seed_positions, spec_out = self.drafter.spec_step(
            gathered_hidden=gathered_hidden,
            row_offsets=row_offsets,
            draft_tokens=draft_tokens,
            draft_counts=draft_counts,
            seed_pos_base=seed_pos_base,
            committed_base=committed_base,
            fresh_mask=fresh_mask,
            collected_mask=collected_mask,
            num_draft_tokens=k_live,
            output_rows=output_rows,
            input_ids=fixed_width_ids(
                getattr(self._runner, "input_ids_buf", None), getattr(self._runner, "max_num_tokens", None)
            ),
            draft_indices=draft_indices,
            spec_delta=spec_delta,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            logit_bias=None,
            allowed_token_ids_mask=None,
            bad_words_token_ids=None,
            project_fn=self.draft_in_verify_project_fn(),
        )
        self._record_runner_spec_out(spec_out, replace=True)
        return {
            "arg_mat": arg_mat,
            "accepted": accepted,
            "seed_positions": seed_positions,
            "spec_out": spec_out,
            "active": active,
            "fresh": fresh_mask,
            "persist_on": persist_on,
            "k_live": k_live,
        }

    def finish_draft_in_verify(self, handle: dict) -> dict[str, dict[str, typing.Any]]:
        """Read back a fused verify+draft dispatched by :meth:`begin_draft_in_verify`."""
        arg_np, packed, seed_pos_np = jax.device_get((handle["arg_mat"], handle["spec_out"], handle["seed_positions"]))
        arg_np, packed_np, seed_pos_np = np.asarray(arg_np), np.asarray(packed), np.asarray(seed_pos_np)
        k_live = int(handle["k_live"])
        emitted, accepted, drafts = split_packed(packed_np, max(0, (int(packed_np.shape[1]) - 2) // 2))
        self.last_spec_emitted, self.last_spec_accepted, self.last_spec_drafts = emitted, accepted, drafts
        persist_on, fresh = bool(handle["persist_on"]), handle["fresh"]
        out: dict[str, dict[str, typing.Any]] = {}
        total = 0
        for rid, row, _off, cnt, base_known, out_row in handle["active"]:
            accepted_count = int(accepted[out_row])
            emitted_row = [int(t) for t in emitted[out_row, :] if int(t) >= 0]
            drafted = [int(t) for t in drafts[out_row, :] if int(t) >= 0]
            seed_pos = (
                int(seed_pos_np[row])
                if 0 <= int(row) < int(seed_pos_np.shape[0])
                else (int(base_known) + accepted_count)
            )
            if persist_on:
                if bool(fresh[row]):
                    self._mtp_persist_base_pos_by_row[row] = seed_pos
                    self._mtp_persist_last_seed_by_row[row] = seed_pos
                else:
                    self._mtp_persist_committed_len(row, seed_pos)
                self._mtp_persist_written_by_row[row] = k_live
            out[rid] = {
                "argmaxes": [int(t) for t in arg_np[row, : int(cnt)]],
                "accepted": accepted_count,
                "emitted": emitted_row,
                "known_len": seed_pos + 2,
                "drafts": drafted,
            }
            total += len(drafted)
        self.num_drafts_generated += total
        return out

    def record_acceptance(self, req_id: str, accepted: int, num_drafts: int) -> None:
        """Update the adaptive drafter reject-backoff state after a verify window."""
        if self.reject_backoff_steps <= 0 or num_drafts <= 0:
            return
        key = str(req_id)
        if int(accepted) <= 0:
            self._backoff_by_req[key] = int(self.reject_backoff_steps)
        else:
            self._backoff_by_req.pop(key, None)

    def _hybrid_kv_cache(self) -> typing.Any | None:
        try:
            from easydel.caching import HybridCache
        except Exception:
            return None
        cache = self._runner.executor_manager.kv_pages
        return cache if isinstance(cache, HybridCache) else None

    def recurrent_candidate_count(self) -> int:
        """Return per-request speculative recurrent candidate row count, or ``0``."""
        if not getattr(self._runner, "spec_decode_recurrent_candidates", False):
            return 0
        cache = self._hybrid_kv_cache()
        if cache is None:
            return 0
        base_slots = max(1, int(self._runner.max_num_reqs))
        for _idx, _view, rec, _is_parallel, is_kda, _fields in _iter_recurrent_views(cache.views):
            state = (
                rec.recurrent_state
                if is_kda
                else (rec.conv_state if rec.conv_state is not None else rec.recurrent_state)
            )
            if isinstance(state, tuple):
                state = state[0] if state else None
            n_slots = int(getattr(state, "shape", (0,))[0]) if state is not None else 0
            if n_slots > base_slots:
                return max(0, (n_slots - base_slots) // base_slots)
        return 0

    def cache_has_recurrent_state(self) -> bool:
        """Return whether the live eSurge cache contains recurrent/SSM or KDA views."""
        cache = self._hybrid_kv_cache()
        if cache is None:
            return False
        for _idx, _view, rec, _is_parallel, is_kda, _fields in _iter_recurrent_views(cache.views):
            if is_kda:
                return True
            return rec.conv_state is not None or rec.recurrent_state is not None
        return False

    def cache_replay_required(self) -> bool:
        """Return whether rejected drafts require explicit KV snapshot-restore replay."""
        if self.rolls_back_cache:
            return True
        if not self.cache_has_recurrent_state():
            return False
        if int(getattr(self._runner, "recurrent_slot_group_size", 1) or 1) > 1:
            return False
        return self.recurrent_candidate_count() <= 0

    def commit_recurrent_candidate_state(self, row_pos: int, prefix_len: int) -> bool:
        """Copy a speculative recurrent candidate row into the live recurrent row."""
        candidate_count = self.recurrent_candidate_count()
        cache = self._hybrid_kv_cache()
        base_slots = max(1, int(self._runner.max_num_reqs))
        row_pos = int(row_pos)
        if (
            candidate_count <= 0
            or prefix_len <= 0
            or prefix_len > candidate_count
            or cache is None
            or not (0 <= row_pos < base_slots)
        ):
            return False

        from easydel.caching import HybridCache

        commit_fn = self._recurrent_commit_fn
        if commit_fn is None or int(self._recurrent_commit_candidate_count) != int(candidate_count):

            def _copy_candidate_row(arr: jax.Array | None, row: jax.Array, prefix: jax.Array) -> jax.Array | None:
                if arr is None:
                    return None
                n_slots = int(arr.shape[0])
                candidate_row = base_slots + (prefix - 1) * base_slots + row
                valid = (
                    (row >= 0)
                    & (row < n_slots)
                    & (prefix > 0)
                    & (prefix <= int(candidate_count))
                    & (candidate_row >= 0)
                    & (candidate_row < n_slots)
                )
                return jax.lax.cond(
                    valid,
                    lambda x: x.at[jnp.clip(row, 0, n_slots - 1)].set(x[jnp.clip(candidate_row, 0, n_slots - 1)]),
                    lambda x: x,
                    arr,
                )

            @jax.jit
            def _commit(cache_in: HybridCache, row: jax.Array, prefix: jax.Array) -> HybridCache:
                new_views = list(cache_in.views)
                for idx, view, rec, is_parallel, is_kda, _fields in _iter_recurrent_views(new_views):
                    if is_kda:
                        new_views[idx] = view.update_kda_states(
                            new_q_conv_state=_copy_candidate_row(view.q_conv_state, row, prefix),
                            new_k_conv_state=_copy_candidate_row(view.k_conv_state, row, prefix),
                            new_v_conv_state=_copy_candidate_row(view.v_conv_state, row, prefix),
                            new_recurrent_state=_copy_candidate_row(view.recurrent_state, row, prefix),
                        )
                        continue
                    new_conv = (
                        tuple(_copy_candidate_row(buf, row, prefix) for buf in rec.conv_state)
                        if isinstance(rec.conv_state, tuple)
                        else _copy_candidate_row(rec.conv_state, row, prefix)
                    )
                    new_rec = _copy_candidate_row(rec.recurrent_state, row, prefix)
                    _apply_recurrent_updates(
                        new_views, idx, is_parallel, {"conv_state": new_conv, "recurrent_state": new_rec}
                    )
                return HybridCache(views=new_views)

            commit_fn = _commit
            self._recurrent_commit_fn = commit_fn
            self._recurrent_commit_candidate_count = int(candidate_count)

        self._runner.executor_manager.kv_pages = commit_fn(
            cache, jnp.asarray(row_pos, dtype=jnp.int32), jnp.asarray(int(prefix_len), dtype=jnp.int32)
        )
        return True

    def queue_or_commit_recurrent_candidate_state(
        self,
        *,
        req_id: str,
        row_pos: int,
        prefix_len: int,
        defer: bool,
    ) -> bool:
        """Queue or immediately commit the accepted speculative recurrent candidate row."""
        candidate_count = self.recurrent_candidate_count()
        prefix_len = int(prefix_len)
        if candidate_count <= 0 or prefix_len <= 0 or prefix_len > candidate_count:
            return False
        if defer:
            self._runner.queue_speculative_recurrent_commit(str(req_id), prefix_len)
            return True
        return self.commit_recurrent_candidate_state(row_pos=int(row_pos), prefix_len=prefix_len)

    def _commit_compressed_window_without_replay(
        self,
        *,
        pre_step_kv_pages: typing.Any,
        commit_scheduled_list: list[int],
        recurrent_slot_indices_cpu: np.ndarray | None,
    ) -> bool:
        """Replay-free rollback of a traced compressed-window cache when every row fits the trace/ring."""
        from easydel.caching.compressed_window import commit_speculative_window, speculative_commit_limit

        if not isinstance(pre_step_kv_pages, _CompressedWindowSnapshot) or recurrent_slot_indices_cpu is None:
            return False
        live = self._runner.executor_manager.kv_pages
        limit = speculative_commit_limit(live)
        if limit <= 0:
            return False
        views = [v for v in live.views if v is not None]
        batch = int(views[0].cache_position.shape[0])
        committed = np.full((batch,), np.iinfo(np.int32).max // 2, dtype=np.int32)
        for row, n_commit in enumerate(commit_scheduled_list):
            slot = int(recurrent_slot_indices_cpu[row])
            if 0 <= slot < batch:
                committed[slot] = int(n_commit)
        pre = _restore_compressed_window(live, pre_step_kv_pages, copy=False)
        live_positions = [lv.cache_position for lv in live.views if lv is not None]
        pre_positions = [pv.cache_position for pv in pre.views if pv is not None]
        committed_device = jnp.asarray(committed)
        if bool(_window_exceeds_limit(live_positions, pre_positions, committed_device, int(limit))):
            return False
        self._runner.executor_manager.kv_pages = commit_speculative_window(live, pre, committed_device)
        self.num_replay_free_commits += 1
        return True

    def _token_bucket_for(self, total_tokens: int, *, cap: int | None = None) -> int:
        paddings = self._runner.num_tokens_paddings
        bucket = int(paddings[min(bisect_left(paddings, int(total_tokens)), len(paddings) - 1)])
        return min(bucket, int(cap)) if cap is not None else bucket

    def _execute_window_call(
        self,
        *,
        num_tokens: int,
        scheduled_full_cpu: np.ndarray,
        req_num_tokens_full_cpu: np.ndarray,
        active_mask_full_cpu: np.ndarray,
        window_row_indices_cpu: np.ndarray,
        recurrent_slot_indices_cpu: np.ndarray | None,
        padded_num_reqs: int,
        token_ids_window_cpu: np.ndarray,
        num_computed_tokens_cpu: np.ndarray,
        temperature_window_cpu: np.ndarray,
        top_p_window_cpu: np.ndarray,
        top_k_window_cpu: np.ndarray,
        min_p_window_cpu: np.ndarray,
        frequency_penalties_window_cpu: np.ndarray,
        presence_penalties_window_cpu: np.ndarray,
        repetition_penalties_window_cpu: np.ndarray,
        page_table_window_cpu: np.ndarray,
        page_table_window_version: int | None,
        mrope_position_ids_cpu: np.ndarray | None,
        prefill_embeds_cpu: np.ndarray | None,
        prefill_embeds_mask_cpu: np.ndarray | None,
        visual_pos_masks_cpu: np.ndarray | None,
        deepstack_visual_embeds_cpu: list[np.ndarray] | None,
    ):
        runner = self._runner
        return runner.executor_manager.execute(
            num_tokens=num_tokens,
            scheduled_full_cpu=scheduled_full_cpu,
            cache_group_inputs=runner.cache_group_inputs_for_execute(
                window_row_indices_cpu=window_row_indices_cpu,
                num_computed_tokens_cpu=num_computed_tokens_cpu,
            ),
            model_side_inputs_cpu=runner.side_inputs_for_execute(
                token_ids_cpu=token_ids_window_cpu,
                num_computed_tokens_cpu=num_computed_tokens_cpu,
                scheduled_full_cpu=scheduled_full_cpu,
                window_row_indices_cpu=window_row_indices_cpu,
                num_tokens_static=num_tokens,
            ),
            req_num_tokens_full_cpu=req_num_tokens_full_cpu,
            active_mask_full_cpu=active_mask_full_cpu,
            window_row_indices_cpu=window_row_indices_cpu,
            recurrent_slot_indices_cpu=recurrent_slot_indices_cpu,
            input_ids_buf=runner.input_ids_buf,
            position_ids_buf=runner.position_ids_buf,
            padded_num_reqs=padded_num_reqs,
            token_ids_cpu=token_ids_window_cpu,
            num_computed_tokens_cpu=num_computed_tokens_cpu,
            temperature_cpu=temperature_window_cpu,
            top_p_cpu=top_p_window_cpu,
            top_k_cpu=top_k_window_cpu,
            min_p_cpu=min_p_window_cpu,
            frequency_penalties_cpu=frequency_penalties_window_cpu,
            presence_penalties_cpu=presence_penalties_window_cpu,
            repetition_penalties_cpu=repetition_penalties_window_cpu,
            page_table_cpu=page_table_window_cpu,
            page_table_version=page_table_window_version,
            mrope_position_ids_cpu=mrope_position_ids_cpu,
            prefill_embeds_cpu=prefill_embeds_cpu,
            prefill_embeds_mask_cpu=prefill_embeds_mask_cpu,
            visual_pos_masks_cpu=visual_pos_masks_cpu,
            deepstack_visual_embeds_cpu=deepstack_visual_embeds_cpu,
            wait_for_outputs=True,
        )

    def _extract_replay_row(
        self,
        out_tokens: jax.Array,
        hidden: jax.Array,
        *,
        row_pos: int,
        token_index: int,
        total_window_tokens: int,
        num_tokens_static: int,
        padded_num_reqs: int,
    ) -> tuple[int, jax.Array]:
        tok = int(np.asarray(out_tokens)[int(row_pos)])
        hid = window_hidden_row(
            hidden,
            row_pos=int(row_pos),
            token_offset=0,
            token_index=int(token_index),
            total_window_tokens=int(total_window_tokens),
            padded_reqs=int(padded_num_reqs),
            output_layout=self._runner.executor_manager.hidden_state_layout(
                hidden, num_tokens=int(num_tokens_static), padded_num_reqs=int(padded_num_reqs)
            ),
        )
        return tok, hid

    def _slots_for_replay_row(self, row_pos: int, recurrent_slot_indices_cpu: typing.Any) -> list[int]:
        if recurrent_slot_indices_cpu is not None and 0 <= int(row_pos) < len(recurrent_slot_indices_cpu):
            base_slot = int(recurrent_slot_indices_cpu[int(row_pos)])
        else:
            base_slot = int(row_pos)
        group_size = max(1, int(getattr(self._runner, "recurrent_slot_group_size", 1) or 1))
        slots = [base_slot + j for j in range(group_size)]
        candidate_count = max(0, int(self.recurrent_candidate_count() or 0))
        if candidate_count > 0:
            base_slots = int(getattr(self._runner, "max_num_reqs", 0) or 0)
            if 0 <= base_slot < base_slots:
                slots.extend(base_slots + k * base_slots + base_slot for k in range(candidate_count))
        return slots

    def _restore_replay_slots(
        self, row_pos: int, pre_step_kv_pages: typing.Any, recurrent_slot_indices_cpu: typing.Any
    ) -> None:
        slots = self._slots_for_replay_row(int(row_pos), recurrent_slot_indices_cpu)
        self._runner.executor_manager.kv_pages = _restore_recurrent_state_for_slots(
            self._runner.executor_manager.kv_pages,
            pre_step_kv_pages,
            slots,
            host_payloads_replicated=getattr(self._runner.executor_manager, "host_payloads_replicated", None),
        )

    def commit_cache_replay(
        self,
        *,
        pre_step_kv_pages: typing.Any,
        commit_scheduled_list: list[int],
        window_row_indices: np.ndarray,
        recurrent_slot_indices_cpu: np.ndarray | None,
        num_tokens_static_original: int,
        num_computed_tokens_window_cpu: np.ndarray,
        **window_kwargs: typing.Any,
    ) -> None:
        """Restore the pre-step snapshot and replay the executor over the committed speculative prefix."""
        if self._commit_compressed_window_without_replay(
            pre_step_kv_pages=pre_step_kv_pages,
            commit_scheduled_list=commit_scheduled_list,
            recurrent_slot_indices_cpu=recurrent_slot_indices_cpu,
        ):
            return
        total_commit = int(sum(commit_scheduled_list))
        self._runner.executor_manager.kv_pages = _restore_recurrent_state(
            self._runner.executor_manager.kv_pages, pre_step_kv_pages
        )
        if total_commit <= 0:
            return
        num_tokens_static = (
            int(num_tokens_static_original)
            if self.rolls_back_cache
            else self._token_bucket_for(total_commit, cap=int(num_tokens_static_original))
        )
        commit_scheduled_full_cpu = self._runner.scheduled_token_counts_cpu.copy()
        commit_scheduled_full_cpu.fill(0)
        commit_scheduled_full_cpu[: len(commit_scheduled_list)] = np.asarray(commit_scheduled_list, dtype=np.int32)
        commit_req_num_tokens = np.asarray(num_computed_tokens_window_cpu).copy()
        for i, n in enumerate(commit_scheduled_list):
            commit_req_num_tokens[i] = int(num_computed_tokens_window_cpu[i]) + int(n) + 1
        self._execute_window_call(
            num_tokens=num_tokens_static,
            scheduled_full_cpu=commit_scheduled_full_cpu,
            req_num_tokens_full_cpu=commit_req_num_tokens,
            active_mask_full_cpu=self._runner.active_request_mask_cpu,
            window_row_indices_cpu=window_row_indices,
            recurrent_slot_indices_cpu=recurrent_slot_indices_cpu,
            num_computed_tokens_cpu=num_computed_tokens_window_cpu,
            **window_kwargs,
        )

    def _finish_single_draft(self, rid: str, row: int, seed_token: int, drafted: list[int]) -> list[int]:
        """Record single-request draft output and update generated-draft counter."""
        self._record_single_draft(
            rid, int(self._runner.sequence_buffer.req_id_to_index.get(rid, int(row))), int(seed_token), drafted
        )
        self.num_drafts_generated += len(drafted)
        return drafted

    def _run_single_row_forward(
        self,
        rp: int,
        *,
        scheduled_len: int,
        num_tokens: int,
        num_computed: np.ndarray,
        req_num_tokens: np.ndarray,
        window_row_indices_cpu: np.ndarray,
        recurrent_slot_indices_cpu: np.ndarray,
        padded_num_reqs: int,
        window_kwargs: dict[str, typing.Any],
    ) -> tuple[int, jax.Array]:
        """Execute a single active row through the executor and extract its token and hidden row."""
        scheduled = np.zeros_like(self._runner.scheduled_token_counts_cpu)
        scheduled[rp] = int(scheduled_len)
        active = np.zeros_like(self._runner.active_request_mask_cpu, dtype=bool)
        active[rp] = True
        out_tokens, _, _, _, hidden, _, _ = self._execute_window_call(
            num_tokens=num_tokens,
            scheduled_full_cpu=scheduled,
            req_num_tokens_full_cpu=req_num_tokens,
            active_mask_full_cpu=active,
            window_row_indices_cpu=window_row_indices_cpu,
            recurrent_slot_indices_cpu=recurrent_slot_indices_cpu,
            padded_num_reqs=padded_num_reqs,
            num_computed_tokens_cpu=num_computed,
            **window_kwargs,
        )
        return self._extract_replay_row(
            out_tokens,
            hidden,
            row_pos=rp,
            token_index=max(0, int(scheduled_len) - 1),
            total_window_tokens=int(scheduled_len),
            num_tokens_static=int(num_tokens),
            padded_num_reqs=int(padded_num_reqs),
        )

    def run_suffix_sample(
        self,
        row_pos: int,
        start_len: int,
        suffix_len: int = 1,
        *,
        num_computed_tokens_window_cpu,
        window_row_indices_cpu,
        recurrent_slot_indices_cpu,
        padded_num_reqs,
        **window_kwargs: typing.Any,
    ) -> tuple[int, jax.Array]:
        """Execute a one-row suffix forward pass and return ``(sampled_token, hidden_row)``."""
        t0 = time.time()
        rp = int(row_pos)
        base_comp = int(num_computed_tokens_window_cpu[rp]) + int(start_len)
        num_computed = np.asarray(num_computed_tokens_window_cpu).copy()
        num_computed[rp] = base_comp
        req_num_tokens = np.asarray(num_computed_tokens_window_cpu).copy()
        req_num_tokens[rp] = base_comp + int(suffix_len)
        tok, hid = self._run_single_row_forward(
            rp,
            scheduled_len=int(suffix_len),
            num_tokens=self._token_bucket_for(int(suffix_len)),
            num_computed=num_computed,
            req_num_tokens=req_num_tokens,
            window_row_indices_cpu=window_row_indices_cpu,
            recurrent_slot_indices_cpu=recurrent_slot_indices_cpu,
            padded_num_reqs=int(padded_num_reqs),
            window_kwargs=window_kwargs,
        )
        self._runner.record_speculative_execution_time(suffix=time.time() - t0)
        return tok, hid

    def replay_prefix_sample(
        self,
        row_pos: int,
        prefix_len: int,
        *,
        pre_step_kv_pages,
        num_computed_tokens_window_cpu,
        num_tokens_static,
        window_row_indices_cpu,
        recurrent_slot_indices_cpu,
        padded_num_reqs,
        window_token_offsets=None,
        total_scheduled=None,
        rng_after_verify=None,
        **window_kwargs: typing.Any,
    ) -> tuple[int, jax.Array]:
        """Restore the row's pre-step snapshot and replay its accepted prefix in one fused forward."""
        del window_token_offsets, total_scheduled
        t0 = time.time()
        if pre_step_kv_pages is None:
            raise RuntimeError("Speculative replay requires a pre-step KV snapshot.")
        rp = int(row_pos)
        req_num_tokens = np.asarray(num_computed_tokens_window_cpu).copy()
        req_num_tokens[rp] = int(num_computed_tokens_window_cpu[rp]) + int(prefix_len)
        self._restore_replay_slots(rp, pre_step_kv_pages, recurrent_slot_indices_cpu)
        tok, hid = self._run_single_row_forward(
            rp,
            scheduled_len=int(prefix_len),
            num_tokens=int(num_tokens_static),
            num_computed=num_computed_tokens_window_cpu,
            req_num_tokens=req_num_tokens,
            window_row_indices_cpu=window_row_indices_cpu,
            recurrent_slot_indices_cpu=recurrent_slot_indices_cpu,
            padded_num_reqs=int(padded_num_reqs),
            window_kwargs=window_kwargs,
        )
        if rng_after_verify is not None:
            self._runner.executor_manager.rng_key = rng_after_verify
        self._runner.record_speculative_execution_time(replay=time.time() - t0)
        return tok, hid

    def replay_prefix_sequential(
        self,
        row_pos: int,
        prefix_len: int,
        *,
        pre_step_kv_pages,
        num_computed_tokens_window_cpu,
        window_row_indices_cpu,
        recurrent_slot_indices_cpu,
        padded_num_reqs,
        rng_after_verify=None,
        **window_kwargs: typing.Any,
    ) -> tuple[int, jax.Array]:
        """Restore the row's pre-step snapshot and replay its accepted prefix one token at a time."""
        t0 = time.time()
        if pre_step_kv_pages is None:
            raise RuntimeError("Speculative sequential replay requires a pre-step KV snapshot.")
        prefix_len = int(prefix_len)
        if prefix_len <= 0:
            raise ValueError("prefix_len must be positive for speculative sequential replay.")
        rp = int(row_pos)
        self._restore_replay_slots(rp, pre_step_kv_pages, recurrent_slot_indices_cpu)
        replay_num_computed = np.asarray(num_computed_tokens_window_cpu).copy()
        replay_req_num_tokens = np.asarray(num_computed_tokens_window_cpu).copy()
        one_token_static = self._token_bucket_for(1)
        base_comp = int(num_computed_tokens_window_cpu[rp])
        replay_token, replay_hidden = 0, None
        for step_idx in range(prefix_len):
            replay_num_computed[rp] = base_comp + step_idx
            replay_req_num_tokens[rp] = base_comp + step_idx + 1
            replay_token, replay_hidden = self._run_single_row_forward(
                rp,
                scheduled_len=1,
                num_tokens=one_token_static,
                num_computed=replay_num_computed,
                req_num_tokens=replay_req_num_tokens,
                window_row_indices_cpu=window_row_indices_cpu,
                recurrent_slot_indices_cpu=recurrent_slot_indices_cpu,
                padded_num_reqs=int(padded_num_reqs),
                window_kwargs=window_kwargs,
            )
        if rng_after_verify is not None:
            self._runner.executor_manager.rng_key = rng_after_verify
        self._runner.record_speculative_execution_time(replay=time.time() - t0)
        if replay_hidden is None:
            raise RuntimeError("Speculative sequential replay did not produce hidden state.")
        return replay_token, replay_hidden
