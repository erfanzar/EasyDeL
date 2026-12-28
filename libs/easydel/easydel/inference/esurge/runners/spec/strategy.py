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

"""Runner-native speculative decoding as a pluggable strategy.

:class:`DrafterSpeculation` owns every piece of the eSurge runner's
draft/verify/commit machinery that used to live inline on
:class:`~easydel.inference.esurge.runners.model_runner.eSurgeRunner` as
``_spec_*`` methods: drafter invocation, verify/resample JIT caches,
rejection-backoff state, recurrent-candidate commits, KV replay, and the
acceptance counters. The code was moved verbatim; only attribute paths
changed (runner-owned state is reached through the documented ``_runner``
back-reference).
"""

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
from ...core.binary_search import apply_topk_mask, apply_topk_mask_bf16, apply_topp_mask, apply_topp_mask_bf16
from ..executors.model_executor import resolve_lm_logit_postprocess
from ..host_sync import host_payload_broadcast_needed, put_host_payload
from .penalties import HistoryCountCache, VerifyPenaltyRows, history_penalty_params, penalized_verify_argmax
from .rejection import spec_rejection_sample
from .support import build_target_kv_pairs, gather_paged_kv
from .verify import pack_pooled_drafts, split_packed

if typing.TYPE_CHECKING:
    from easydel.inference.speculative import DrafterProtocol

    from ...scheduler import SchedulerOutput
    from ..model_runner import eSurgeRunner
    from ..states import CachedRequestState

logger = get_logger("eSurge")


@dataclass(frozen=True)
class _SpecVerifyMetadata:
    """Host-side token/index contract for one speculative verification window."""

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
    """Index of a token or request row in a window's hidden output, using an explicit layout when available.

    ``None`` falls back to a shape heuristic. Runner executions supply their bucket's layout, since active token
    counts alone cannot distinguish full outputs from padded gathered request rows.

    Args:
        hidden_len: Rows of the window's hidden output.
        row_pos: The request's row in the window (its row in a request-layout output).
        token_offset: The request's first token in the window's flat token stream.
        token_index: The wanted token's offset within the request's scheduled tokens.
        total_window_tokens: Tokens scheduled in the window.
        padded_reqs: The window's padded request count.
        output_layout: ``"tokens"`` (one row per token), ``"requests"`` (one row per request) or ``None``.

    Returns:
        The row index, in ``[0, hidden_len)``.

    Raises:
        ValueError: If ``output_layout`` is not a known layout.
        IndexError: If an explicit layout's row is outside the output.
    """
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
    """Select a token or request row of a window's hidden output (the row :func:`window_hidden_index` picks)."""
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


def _replicated_over(array: typing.Any) -> jax.sharding.Sharding | None:
    """A sharding replicating over the mesh ``array`` is placed on, or ``None`` when it is not on a mesh."""
    sharding = getattr(array, "sharding", None)
    if isinstance(sharding, jax.sharding.NamedSharding):
        return jax.sharding.NamedSharding(sharding.mesh, jax.sharding.PartitionSpec())
    return None


@functools.cache
def _hidden_row_programs(out_sharding: jax.sharding.Sharding | None) -> tuple[typing.Callable, typing.Callable]:
    """The row gathers of :func:`take_hidden_rows` and :func:`pool_seed_hidden`, with outputs on ``out_sharding``.

    Args:
        out_sharding: Output placement, or ``None`` to leave it to the compiler.

    Returns:
        ``(take_rows, pool_seeds)`` jitted programs.
    """
    kwargs = {} if out_sharding is None else {"out_shardings": out_sharding}

    def take_rows(hidden_states: jax.Array, rows: jax.Array) -> jax.Array:
        return hidden_states[rows]

    def pool_seeds(matrix: jax.Array, source_rows: jax.Array, live: jax.Array) -> jax.Array:
        rows = matrix[source_rows]
        return jnp.where((live != 0)[:, None], rows, jnp.zeros_like(rows))[:, None, :]

    return jax.jit(take_rows, **kwargs), jax.jit(pool_seeds, **kwargs)


def take_hidden_rows(hidden_states: jax.Array, rows: jax.Array) -> jax.Array:
    """``hidden_states[rows]`` as one compiled program, replicated over the mesh ``hidden_states`` is placed on.

    Eager advanced indexing runs one program per primitive of the gather (index normalization, broadcasts, the
    gather itself), and on a multi-host mesh every launch waits for all hosts. The fixed output placement gives the
    drafter programs that read the rows one input placement, at warm-up and in serving alike.

    Args:
        hidden_states: ``[R, H]`` hidden rows.
        rows: ``[M]`` row indices (host or device).

    Returns:
        ``[M, H]`` rows.
    """
    if not isinstance(rows, jax.Array):
        # A plain transfer: a cast or reshape on the device would run a program of its own.
        rows = jax.device_put(np.asarray(rows, dtype=np.int32))
    return _hidden_row_programs(_replicated_over(hidden_states))[0](hidden_states, rows)


def pool_seed_hidden(matrix: jax.Array, source_rows: jax.Array, live: jax.Array) -> jax.Array:
    """Draft seeds in request-pool order, gathered by one fixed-shape program.

    Args:
        matrix: ``[R, H]`` hidden rows the seeds come from.
        source_rows: ``(N,)`` host row of ``matrix`` per pool row (any valid row for an idle one).
        live: ``(N,)`` host values, nonzero for pool rows that are drafted.

    Returns:
        ``[N, 1, H]``: ``matrix[source_rows[r]]`` for live rows ``r``, zeros elsewhere, replicated over the mesh
        ``matrix`` is placed on (see :func:`take_hidden_rows`).
    """
    source_rows = jax.device_put(np.asarray(source_rows, dtype=np.int32))
    live = jax.device_put(np.asarray(live).astype(np.int32))
    return _hidden_row_programs(_replicated_over(matrix))[1](matrix, source_rows, live)


@functools.cache
def _id_pad_program(width: int) -> typing.Callable:
    """A program padding a flat token-id buffer with zeros to ``width`` (one executable per input length)."""

    def pad(ids: jax.Array) -> jax.Array:
        return jnp.pad(ids, (0, width - ids.shape[0]))

    return jax.jit(pad)


def fixed_width_ids(ids: jax.Array | None, width: int | None) -> jax.Array | None:
    """The step's token-id buffer padded to ``width``, so programs reading it see one shape for every token bucket.

    The buffer the model step returns is sized to the step's token bucket; a drafter program that took it as is
    would compile again for each bucket serving uses. Indices into the buffer stay below the bucket, so the padding
    never changes a value they read.

    Args:
        ids: ``(T,)`` token ids of the step, or ``None``.
        width: Target length, at least ``T`` (the largest token bucket), or ``None`` to keep ``ids`` as it is.

    Returns:
        ``(width,)`` ids, ``ids`` itself when it already has that length or no width is given, or ``None``.

    Raises:
        ValueError: If ``ids`` is longer than ``width``.
    """
    if ids is None or width is None:
        return ids
    length, width = int(ids.shape[0]), int(width)
    if length == width:
        return ids
    if length > width:
        raise ValueError(f"A token-id buffer of {length} entries does not fit the {width}-entry width.")
    return _id_pad_program(width)(ids)


# Device-array fields carried by a recurrent cache view. These are the only
# leaves whose state advances irreversibly inside a fused speculative forward
# and therefore the only leaves a speculative rollback must restore.
_REC_ARRAY_FIELDS = ("conv_state", "recurrent_state", "positions", "seqlen_offset")
# ``KDACacheView`` (Kimi-Linear / GLM-5-Next KDA layers) extends ``BaseCacheView`` directly and keeps separate Q/K/V
# short-conv windows; none of its per-slot leaves share a name with the generic recurrent view.
_KDA_ARRAY_FIELDS = ("q_conv_state", "k_conv_state", "v_conv_state", "recurrent_state", "positions")


def _sorted_device_ids(sharding: typing.Any) -> tuple[int, ...]:
    devices = getattr(sharding, "device_set", None)
    if not devices:
        return ()
    return tuple(sorted(int(getattr(dev, "id", 0)) for dev in devices))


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


def _pool_replicated_sharding(array: typing.Any) -> jax.sharding.Sharding | None:
    """Return a replicated sharding on ``array``'s mesh/device set for host index/mask vectors."""
    sharding = getattr(array, "sharding", None)
    if isinstance(sharding, jax.sharding.NamedSharding):
        return jax.sharding.NamedSharding(sharding.mesh, jax.sharding.PartitionSpec())
    if isinstance(sharding, jax.sharding.Sharding):
        return sharding
    return None


def _place_host_for_array(
    values: typing.Any,
    target_array: typing.Any,
    *,
    host_payloads_replicated: bool | None = None,
) -> typing.Any:
    """Broadcast (when needed on replicated multi-host drivers) and place host values on ``target_array``'s mesh."""
    sharding = _pool_replicated_sharding(target_array)
    if host_payload_broadcast_needed(host_payloads_replicated):
        from jax.experimental import multihost_utils

        values = multihost_utils.broadcast_one_to_all(values)
    if sharding is None:
        return jnp.asarray(values)
    return put_host_payload(values, sharding, host_payloads_replicated=host_payloads_replicated)


@functools.lru_cache(maxsize=64)
def _jit_copy_tuple_sharded(shardings: tuple[typing.Any, ...]) -> typing.Callable:
    """Compile a fused copy of ``arrays`` that preserves every leaf's exact ``Sharding``.

    Without explicit ``out_shardings``, JAX's ``maybe_recover_user_shardings`` only
    preserves ``arrays[0].sharding`` for outputs sharing ``arrays[0].ndim``; leaves
    with a different rank (for example 4D ``recurrent_state`` alongside 3D
    ``conv_state``) degrade to ``PartitionSpec()`` on 1-device meshes, causing
    downstream AOT executables to see a sharding mismatch after snapshot restore.
    """
    use_shardings = bool(shardings) and all(isinstance(s, jax.sharding.Sharding) for s in shardings)
    jit_kwargs = {"out_shardings": shardings} if use_shardings else {}

    def _copy(arrays: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        return tuple(jnp.array(a, copy=True) for a in arrays)

    return jax.jit(_copy, **jit_kwargs)


def _jit_copy_tuple(arrays: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
    """Copy a homogeneous-device-set tuple of arrays in a single fused dispatch."""
    shardings = tuple(getattr(a, "sharding", None) for a in arrays)
    try:
        copy_fn = _jit_copy_tuple_sharded(shardings)
    except TypeError:
        copy_fn = _jit_copy_tuple_sharded(())
    return copy_fn(arrays)


def _jit_copy_arrays(arrays: list[jax.Array]) -> list[jax.Array]:
    """Copy a flat list of device arrays in one fused dispatch per device set.

    Eager ``jnp.array(x, copy=True)`` per leaf costs one host dispatch each; a
    hybrid model has ~4 recurrent leaves per linear layer (~200 for a 64-layer
    27B), so per-leaf copying spent ~30 ms/spec-step purely on dispatch. Copying
    each device-set bucket under one ``jax.jit`` collapses SPMD to one dispatch
    and keeps MPMD pipeline stages on their own disjoint stage meshes.
    ``jax.jit`` outputs are freshly allocated buffers (no input-output aliasing
    without ``donate_argnums``), so the copies survive the KV-buffer donation the
    fused forward performs on the originals.
    """
    if not arrays:
        return []
    by_device: dict[tuple[int, ...], list[int]] = {}
    for idx, arr in enumerate(arrays):
        by_device.setdefault(_device_key(arr), []).append(idx)
    if len(by_device) == 1:
        return list(_jit_copy_tuple(tuple(arrays)))
    copied: list[jax.Array | None] = [None] * len(arrays)
    for indices in by_device.values():
        group_copied = _jit_copy_tuple(tuple(arrays[i] for i in indices))
        for idx, arr in zip(indices, group_copied, strict=True):
            copied[idx] = arr
    return copied  # type: ignore[return-value]


def _recurrent_view_of(view: typing.Any, recurrent_cls: type, parallel_cls: type) -> typing.Any:
    """Return the ``RecurrentCacheView`` carried by ``view`` (or ``None``)."""
    if isinstance(view, recurrent_cls):
        return view
    if isinstance(view, parallel_cls) and view.recurrent is not None:
        return view.recurrent
    return None


class _CompressedWindowSnapshot(typing.NamedTuple):
    """Device copy of a compressed-window cache's per-stream state, taken before a speculative verify window.

    ``live_indices`` are the compressed-entry leaves left out of the copy: the rollback keeps the live arrays.
    """

    treedef: typing.Any
    leaves: list[typing.Any]
    array_indices: list[int]
    copied: list[jax.Array]
    live_indices: tuple[int, ...] = ()


# Compressed-entry / indexer-key buffers of the compressed-window caches (``CompressedWindowCacheView`` and
# ``SharedCompressedWindowCacheView``). They are the bulk of the cache bytes and need no rollback: entry ``w`` is
# written by the token that closes its window (``w * rate + rate - 1``) before any read in the same step, and every
# reader masks entries by reach ``(position + 1) // rate`` (decode visibility, block extend bias, and the indexer's
# ``select_candidates`` sets unreachable scores to ``-inf`` before its top-k). An entry left behind by a rejected
# draft therefore sits beyond the reach of every query until the real token at that position overwrites it.
# The replay-free rollback traces need no rollback either: a commit reads only trace slots the verify window itself
# wrote, and a replay rewrites every slot it reads.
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
    """Name of the dataclass field (or dict key) that owns a pytree leaf, from its key path."""
    if not path:
        return None
    last = path[-1]
    for attr in ("name", "key"):
        value = getattr(last, attr, None)
        if isinstance(value, str):
            return value
    return None


def _is_compressed_window_cache(cache: typing.Any) -> bool:
    """Whether ``cache`` is a per-slot compressed-window cache (DeepSeek-V4 / V4.1)."""
    from easydel.caching import CompressedWindowCache
    from easydel.caching.compressed_window import SharedCompressedWindowCache

    return isinstance(cache, CompressedWindowCache | SharedCompressedWindowCache)


def _snapshot_compressed_window(cache: typing.Any) -> _CompressedWindowSnapshot:
    """Copy the per-stream array leaves of a compressed-window cache in one fused dispatch.

    Ring / open-group compressor / overlap state and ``cache_position`` advance irreversibly on every consumed token,
    so rejected draft tokens are rolled back by restoring a pre-verify copy and replaying the accepted prefix. The
    compressed-entry buffers (:data:`_COMPRESSED_WINDOW_LIVE_FIELDS`) are not copied: the restore keeps them live.
    """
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
    """Rebuild the cache: the snapshot's per-stream leaves, live compressed-entry buffers.

    With ``copy`` (the default) the snapshot is re-copied so it survives the donation of each replay forward. The
    replay-free commit reads the pre-window cache through a non-donating jit, so it passes ``copy=False`` and saves
    one full copy of every per-stream leaf per rolled-back step.
    """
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


def _window_exceeds_limit_impl(
    live_positions: list[jax.Array], pre_positions: list[jax.Array], committed: jax.Array, limit: int
) -> jax.Array:
    """Whether any rolled-back row (``committed < live - pre``) of any view has a window longer than ``limit``."""
    exceeds = jnp.zeros((), dtype=bool)
    for live_pos, pre_pos in zip(live_positions, pre_positions, strict=True):
        count = live_pos.astype(jnp.int32) - pre_pos.astype(jnp.int32)
        exceeds = exceeds | jnp.any((committed < count) & (count > limit))
    return exceeds


_window_exceeds_limit = jax.jit(_window_exceeds_limit_impl, static_argnums=(3,))


def snapshot_recurrent_state(kv_pages: typing.Any) -> typing.Any:
    """Snapshot only the recurrent leaves of a hybrid KV cache for spec rollback.

    Speculative rollback for hybrid models only needs the recurrent leaves
    (:data:`_REC_ARRAY_FIELDS`) preserved. The paged full-attention KV is pure
    position-indexed storage (``RaggedPagesCacheView`` has no device-side length
    pointer): a replay forward re-derives the accepted positions deterministically
    from token id + position, and rejected draft positions are never read before a
    later step overwrites them. So the paged tree is rolled back by truncation
    (overwrite), never copied.

    All recurrent leaves across every layer are gathered into one flat list and
    copied in a single fused dispatch (:func:`_jit_copy_arrays`), which is what
    makes the per-spec-step snapshot cheap.

    Args:
        kv_pages: The live cache (expected to be a ``HybridCache`` when a
            snapshot is requested).

    Returns:
        ``(layout, copied_arrays)`` where ``layout`` records, per recurrent view,
        its cache-view index, whether it is a parallel-hybrid view, and the
        per-field index into ``copied_arrays`` (or ``None`` for a non-array
        field); or ``None`` when the cache has no recurrent leaves.
    """
    from easydel.caching import KDACacheView, ParallelHybridCacheView, RecurrentCacheView

    if _is_compressed_window_cache(kv_pages):
        return _snapshot_compressed_window(kv_pages)
    views = getattr(kv_pages, "views", None)
    if views is None:
        return None
    layout: list[tuple[int, bool, dict[str, int | tuple[int, ...] | None]]] = []
    flat: list[jax.Array] = []
    for idx, view in enumerate(views):
        rec = _recurrent_view_of(view, RecurrentCacheView, ParallelHybridCacheView)
        fields = _REC_ARRAY_FIELDS
        if rec is None and isinstance(view, KDACacheView):
            rec, fields = view, _KDA_ARRAY_FIELDS
        if rec is None:
            continue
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
        layout.append((idx, isinstance(view, ParallelHybridCacheView), field_map))
    if not flat:
        return None
    return (layout, _jit_copy_arrays(flat))


@jax.jit
def _gather_spec_delta(last_delta: jax.Array, row_pos: jax.Array) -> jax.Array:
    """Gather window-local ``last_spec_window_delta`` entries by ``row_pos`` on device (0 for inactive rows)."""
    delta = jnp.asarray(last_delta, dtype=jnp.int32).reshape(-1)
    idx = jnp.asarray(row_pos, dtype=jnp.int32).reshape(-1)
    n_delta = int(delta.shape[0])
    if n_delta <= 0:
        return jnp.zeros_like(idx, dtype=jnp.int32)
    valid = (idx >= 0) & (idx < n_delta)
    safe = jnp.clip(idx, 0, n_delta - 1)
    return jnp.where(valid, delta[safe], jnp.int32(0))


@functools.cache
def _jit_merge_slot_rows(shardings: tuple[typing.Any, ...]) -> typing.Callable:
    """Fused slot-selective restore: overwrite only masked leading-axis rows from snapshot."""
    use_shardings = bool(shardings) and all(isinstance(s, jax.sharding.Sharding) for s in shardings)
    jit_kwargs = {"out_shardings": shardings} if use_shardings else {}

    def _merge(
        live_arrays: tuple[jax.Array, ...],
        snap_arrays: tuple[jax.Array, ...],
        restore_mask: jax.Array,
    ) -> tuple[jax.Array, ...]:
        out = []
        for live_arr, snap_arr in zip(live_arrays, snap_arrays, strict=True):
            mask = restore_mask.reshape((restore_mask.shape[0],) + (1,) * (live_arr.ndim - 1))
            out.append(jnp.where(mask, snap_arr, live_arr))
        return tuple(out)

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
        updated = _jit_merge_slot_rows(shardings)(live_group, snap_group, mask_dev)
        for idx, arr in zip(group_indices, updated, strict=True):
            merged[idx] = arr
    return merged


def _restore_recurrent_state_for_slots(
    live_kv_pages: typing.Any,
    snapshot: typing.Any,
    slots: typing.Sequence[int],
    *,
    host_payloads_replicated: bool | None = None,
) -> typing.Any:
    """Restore ONLY ``slots`` from ``snapshot`` into ``live_kv_pages``, leaving all other rows intact."""
    from easydel.caching import HybridCache

    if snapshot is None:
        return live_kv_pages
    slot_list = [int(s) for s in slots if int(s) >= 0]
    if not slot_list:
        return live_kv_pages
    if isinstance(snapshot, _CompressedWindowSnapshot):
        live_leaves, live_treedef = jax.tree_util.tree_flatten(live_kv_pages)
        if live_treedef != snapshot.treedef:
            raise ValueError("compressed-window cache structure changed between snapshot and restore")
        live_arrays = [live_leaves[i] for i in snapshot.array_indices]
        merged_arrays = _merge_slot_arrays(
            live_arrays, snapshot.copied, slot_list, host_payloads_replicated=host_payloads_replicated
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
        if not updates:
            continue
        live_view = views[view_idx]
        if is_parallel:
            views[view_idx] = live_view.replace(recurrent=live_view.recurrent.replace(**updates), **updates)
        else:
            views[view_idx] = live_view.replace(**updates)
    return HybridCache(views=views)


def _restore_recurrent_state(live_kv_pages: typing.Any, snapshot: typing.Any) -> typing.Any:
    """Rebuild a hybrid cache from live attention pages + snapshot recurrent state.

    Keeps every full-attention/paged view of ``live_kv_pages`` (the post-forward
    cache) as-is and splices back fresh copies of the recurrent leaves captured by
    :func:`snapshot_recurrent_state`. The snapshot leaves are re-copied (one
    fused dispatch) on every restore so a single snapshot survives the KV-buffer
    donation performed by each replay forward (one snapshot may feed several
    replay calls within a verify window).

    Args:
        live_kv_pages: The current (post-forward) cache whose attention pages are
            reused verbatim.
        snapshot: ``(layout, copied_arrays)`` from
            :func:`snapshot_recurrent_state`; ``None`` returns ``live_kv_pages``
            unchanged.

    Returns:
        A ``HybridCache`` with live attention views and pre-step recurrent state.
    """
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
        live_view = views[view_idx]
        if is_parallel:
            views[view_idx] = live_view.replace(recurrent=live_view.recurrent.replace(**updates), **updates)
        else:
            views[view_idx] = live_view.replace(**updates)
    return HybridCache(views=views)


class DrafterSpeculation:
    """Runner-native speculative decoding driven by an attached drafter.

    Owns the drafter object, the verify/resample JIT caches, the
    rejection-backoff map, debug traces, and the acceptance counters.

    The strategy collaborates with the runner through a documented
    back-reference (``self._runner``). The moved methods touch well over six
    live runner handles (sequence buffer, request map, executor manager,
    cache metadata, KV-cache groups, token buckets, host scratch buffers,
    device input buffers, pending recurrent-commit queue), several of which
    are re-created by ``eSurgeRunner._setup_variables`` on weight updates -
    so holding the runner handle, rather than snapshotting individual
    collaborators, keeps this code byte-identical in behavior to its
    pre-extraction form.
    """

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
        """Initialize the drafter-backed strategy.

        Args:
            runner: Owning :class:`eSurgeRunner`; documented back-reference
                used to reach live runner state.
            drafter: Speculative drafter implementing
                :class:`~easydel.inference.speculative.DrafterProtocol`.
            num_draft_tokens: Static draft tokens proposed per verify window;
                the compiled maximum, and the fallback for concurrencies the
                schedule does not cover.
            draft_schedule: Optional dynamic draft-token schedule
                (``num_draft_tokens_per_batch_size``): inclusive
                ``(start, end, k)`` live-concurrency ranges resolved once per
                scheduler step via :meth:`resolve_step_draft_budget`. ``None``
                keeps the static count at every concurrency.
            debug_max_traces: Maximum verify-window debug traces to retain;
                zero disables trace capture.
            adaptive_conf_threshold: Top-1 confidence threshold for early-exit
                drafting, in [0, 1]. Zero keeps fixed-length drafting.
        """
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
        # Live per-step draft budget; re-resolved every scheduler step from
        # the schedule (static without one). Draft paths read THIS, never the
        # static maximum, so a K transition takes effect on the next window.
        self.live_num_draft_tokens = int(num_draft_tokens)
        self.num_drafts_generated = 0
        self.num_drafts_accepted = 0
        self.num_verify_steps = 0
        # Windows rolled back by :meth:`_commit_compressed_window_without_replay` (no replay forward).
        self.num_replay_free_commits = 0
        self.debug_traces: list[dict[str, typing.Any]] = []
        self.debug_max_traces = int(debug_max_traces)
        self.adaptive_conf_threshold = float(adaptive_conf_threshold)
        self.draft_full_log_probs_by_req: dict[str, jax.Array] = {}
        self._filter_sample_fns: dict[tuple, typing.Callable] = {}
        self._verify_sample_fns: dict[tuple, typing.Callable] = {}
        self._recurrent_commit_fn: typing.Callable | None = None
        self._recurrent_commit_candidate_count: int = 0
        self.reject_backoff_steps = 0
        self._backoff_by_req: dict[str, int] = {}
        # Persist-with-rollback of the inline-MTP KV cache (EAGLE-style), now
        # PER REQUEST for batched serving. The MTP cache is sized to the request
        # pool (``max_num_reqs`` rows) and each concurrent request keeps its own
        # row across verify windows, keyed on its stable KV-pool slot (the
        # runner's ``req_idx``). `_mtp_persist_base_pos_by_row` maps a row to that
        # request's first-window seed position (the RoPE origin of compacted cache
        # slot 0 for that row); `_mtp_persist_req_by_row` maps a row to the request
        # id currently occupying it, so a slot reused by a different request is
        # detected and re-based (its stale K/V dropped) instead of leaking.
        self._mtp_persist_base_pos_by_row: dict[int, int] = {}
        self._mtp_persist_req_by_row: dict[int, str] = {}
        # Per-row record of the last window: its seed position and how many MTP
        # cache slots it wrote from the seed slot onward. A fully accepted window
        # commits one more position than it wrote slots for, so the next window
        # re-bases ``_mtp_persist_base_pos_by_row`` by that gap (see
        # ``_mtp_persist_committed_len``) instead of letting ``slot = pos - base``
        # drift and keep rejected-draft K/V.
        self._mtp_persist_last_seed_by_row: dict[int, int] = {}
        self._mtp_persist_written_by_row: dict[int, int] = {}
        self._warned_missing_target_kv = False
        # STABLE per-request drafter rows. The runner's ``req_idx`` is NOT
        # stable: ``condense``/``reorder_decode_first`` relocate surviving
        # requests to different sequence-buffer rows, and while the paged KV
        # (page-table rows) and recurrent state (``permute_recurrent_slots``)
        # move in lockstep, the drafter's pooled MTP cache does not. Keying the
        # MTP rows on ``req_idx`` therefore cold-started (or, on an A->B->A
        # move, corrupted) a relocated request's MTP context - and relocation
        # frequency grows with concurrency, degrading acceptance as n grows.
        # Instead the strategy allocates each request its own drafter row for
        # its whole lifetime, released when the scheduler reports it finished.
        self._mtp_row_by_req: dict[str, int] = {}
        self._mtp_row_free: list[int] = []
        self._mtp_row_capacity: int = 0
        # Whole-block drafters (DSpark): the hidden rows of the step being verified and, per request, its
        # ``(row offset, first position, token count)`` there; refreshed every step by ``observe_window_hidden``.
        self._whole_block_hidden: jax.Array | None = None
        self._whole_block_window: dict[str, tuple[int, int, int]] = {}
        # History penalties on the greedy verify path: committed-history token counts per penalised request
        # (advanced incrementally) and the requests whose sampler device count row needs a rewrite before the
        # next plain-sampler step (see ``sync_penalty_counts``).
        self._history_counts = HistoryCountCache()
        self._penalty_counts_stale: set[str] = set()
        self.num_penalized_verify_rows = 0

    def _stable_drafter_row(self, req_id: str, fallback_row: int) -> int:
        """Return this request's lifetime-stable row in the pooled MTP cache.

        Allocates a free row on first use and keeps it until the request
        finishes (released in :meth:`on_states_applied`). Falls back to
        reclaiming rows of no-longer-live requests when the free list is
        empty (missed release), and only as a last resort to the caller's
        (unstable) ``req_idx``.

        Args:
            req_id: Request identifier.
            fallback_row: Row to use if allocation is impossible.

        Returns:
            The stable row index in ``[0, max_num_reqs)``.
        """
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
            # Self-heal: reclaim rows whose owners are no longer active in the sequence buffer
            # (preempted requests stay in ``runner.requests`` so checking ``requests`` misses them).
            seq_buf = getattr(self._runner, "sequence_buffer", None)
            live_reqs = (
                getattr(seq_buf, "req_id_to_index", None)
                if seq_buf is not None and getattr(seq_buf, "req_id_to_index", None) is not None
                else (getattr(self._runner, "requests", {}) or {})
            )
            stale_rids = sorted(str(r) for r in self._mtp_row_by_req if r not in live_reqs)
            for other_rid in stale_rids:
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
            self._mtp_persist_req_by_row.pop(row, None)
            self._mtp_persist_base_pos_by_row.pop(row, None)
            self._mtp_persist_last_seed_by_row.pop(row, None)
            self._mtp_persist_written_by_row.pop(row, None)

    def _release_finished_drafter_rows(self, scheduler_output: SchedulerOutput) -> None:
        """Free the stable drafter rows and per-request state of finished and preempted requests."""
        finished = getattr(scheduler_output, "finished_req_ids", None) or ()
        preempted = getattr(scheduler_output, "preempted_req_ids", None) or ()
        # Sorted: a set's order follows each process's string-hash seed, and the free-row order decides which pool
        # row the next request drafts in, so every process of a multi-host engine must release in the same order.
        to_release = sorted({str(r) for r in finished} | {str(r) for r in preempted})
        for rid in to_release:
            self._release_drafter_request(rid)

    def _mtp_persist_committed_len(self, row: int, seed_position: int) -> int:
        """Return ``row``'s committed MTP slot count for a window seeded at ``seed_position``.

        Persisted MTP slots map to sequence positions as ``slot = position - base``.
        A window seeded at ``s`` writes one slot per draft step for positions
        ``s, s + 1, ...``. When the verify accepts every draft the sequence
        advances ``k + 1`` positions while only ``k`` slots were written, so the
        position after the last written slot never enters the cache. Without
        re-basing, every later window would compute a committed length one slot
        too large per such gap - ``rollback_to`` clamps only the current window,
        so the offset grows and retains rejected-draft K/V. Here ``base`` is
        advanced by the gap, keeping ``slot = position - base`` exact.

        Records this window's seed as the new reference (nothing written yet);
        callers update ``_mtp_persist_written_by_row`` after drafting.

        Args:
            row: The request's stable drafter row.
            seed_position: Seed position of the window about to be drafted.

        Returns:
            Number of leading slots of ``row`` that hold committed context.
        """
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
        """Record a window whose draft was skipped (reject backoff) for persist bookkeeping.

        The skipped call's ``seed_position`` is the first post-verify seed of the
        previous drafted window, i.e. the only point where that window's accepted
        count is known. Checkpointing it (host-only; the device rollback happens
        at the next real draft) lets the next window drop the previous window's
        rejected-draft slots instead of keeping its whole written extent.

        Args:
            req_id: Request whose draft was skipped.
            seed_position: Seed position of the skipped window.
        """
        if not self._mtp_persist_enabled():
            return
        row = self._mtp_row_by_req.get(str(req_id))
        if row is None or self._mtp_persist_req_by_row.get(row) != str(req_id):
            return
        self._mtp_persist_committed_len(row, int(seed_position))

    @property
    def uses_recurrent_candidates(self) -> bool:
        """Whether hybrid recurrent caches keep speculative candidate rows."""
        return bool(getattr(self._runner, "spec_decode_recurrent_candidates", False))

    def resolve_step_draft_budget(self, concurrency: int, *, num_draft_tokens_next: int | None = None) -> int:
        """Resolve this step's draft-token budget from the live concurrency and core verify budget.

        Called ONCE per scheduler step by the runner (never per request) with
        the number of requests scheduled in the step. Drafts produced during a
        step are verified on the NEXT step at approximately the same
        concurrency, so the step's scheduled-request count is the natural
        predictor. Gap semantics follow
        :func:`~easydel.inference.esurge.config.resolve_num_draft_tokens`:
        concurrencies no range covers fall back to the static
        ``num_draft_tokens``. When the scheduler core supplies a nonnegative
        ``num_draft_tokens_next`` verify budget, the budget is capped to it.
        The ``EASYDEL_DISABLE_DYNAMIC_SPEC`` flag (read at call time) forces
        the static count for A/B comparisons.

        Args:
            concurrency: Number of requests scheduled in this step.
            num_draft_tokens_next: Optional scheduler-core verify-budget cap
                (nonnegative int when active; ``None`` or negative when unset).

        Returns:
            The resolved live budget in ``[0, num_draft_tokens]`` (also stored
            on :attr:`live_num_draft_tokens`).
        """
        disable_dynamic = flags.get_bool(flags.EASYDEL_DISABLE_DYNAMIC_SPEC)
        if self.draft_schedule is None or disable_dynamic:
            budget = int(self.num_draft_tokens)
        else:
            budget = resolve_num_draft_tokens(
                self.draft_schedule,
                batch_size=int(concurrency),
                num_draft_tokens=self.num_draft_tokens,
            )
        if not disable_dynamic and num_draft_tokens_next is not None and int(num_draft_tokens_next) >= 0:
            budget = min(budget, int(num_draft_tokens_next))
        self.live_num_draft_tokens = max(0, min(int(budget), int(self.num_draft_tokens)))
        return self.live_num_draft_tokens

    def on_reset(self) -> None:
        """Clear per-request speculative state and reset the drafter.

        Mirrors the speculative portion of ``eSurgeRunner.reset_state``.
        """
        self.draft_full_log_probs_by_req.clear()
        self._backoff_by_req.clear()
        self._mtp_persist_base_pos_by_row.clear()
        self._mtp_persist_req_by_row.clear()
        self._mtp_persist_last_seed_by_row.clear()
        self._mtp_persist_written_by_row.clear()
        self._mtp_row_by_req.clear()
        self._mtp_row_free = []
        self._mtp_row_capacity = 0
        self._whole_block_hidden = None
        self._whole_block_window.clear()
        self._history_counts.clear()
        self._penalty_counts_stale.clear()
        self.last_spec_emitted = None
        self.last_spec_accepted = None
        self.last_spec_drafts = None
        self.live_num_draft_tokens = int(self.num_draft_tokens)
        if self.drafter is not None:
            try:
                # Size to the request pool (``max_num_reqs`` == sequence-buffer
                # rows), not ``max_num_seqs`` - per-request persistence keys the MTP
                # cache row on ``req_idx``, which ranges over the full pool.
                self.drafter.reset(batch_size=max(1, int(self._runner.max_num_reqs)))
            except Exception:
                logger.debug("Speculative drafter reset failed.", exc_info=True)

    def update_target_model(self, model: typing.Any) -> None:
        """Bind a refreshed target model on the attached drafter and invalidate cached weights."""
        if self.drafter is None:
            return
        update_fn = getattr(self.drafter, "update_target_model", None)
        if callable(update_fn):
            update_fn(model)
            return
        if hasattr(self.drafter, "model"):
            self.drafter.model = model
        if hasattr(self.drafter, "target_model"):
            self.drafter.target_model = model
        for cache_attr in ("_graphdef", "_bundle_graphdefs", "_programs"):
            if hasattr(self.drafter, cache_attr):
                setattr(self.drafter, cache_attr, None)

    def release_target_model(self) -> None:
        """Release target model references and device buffers held by the strategy and drafter."""
        self._whole_block_hidden = None
        self._whole_block_window.clear()
        self.draft_full_log_probs_by_req.clear()
        self.last_spec_emitted = None
        self.last_spec_accepted = None
        self.last_spec_drafts = None
        if self.drafter is None:
            return
        release_fn = getattr(self.drafter, "release_target_model", None)
        if callable(release_fn):
            release_fn()
            return
        if hasattr(self.drafter, "model"):
            self.drafter.model = None
        if hasattr(self.drafter, "target_model"):
            self.drafter.target_model = None

    def close(self) -> None:
        """Release drafter state/references and break runner cycles on terminal engine close."""
        try:
            self.on_reset()
        except Exception:
            logger.debug("Speculative strategy reset failed during close.", exc_info=True)
        try:
            self.release_target_model()
        except Exception:
            logger.debug("Speculative strategy target release failed during close.", exc_info=True)
        self._filter_sample_fns.clear()
        self._verify_sample_fns.clear()
        self._recurrent_commit_fn = None
        self.debug_traces.clear()
        self.drafter = None
        self._runner = None
        for cache_attr in ("_graphdef", "_bundle_graphdefs", "_programs", "_mtp_cache"):
            if hasattr(self.drafter, cache_attr):
                setattr(self.drafter, cache_attr, None)

    def is_greedy_request(self, req_state: CachedRequestState | None) -> bool:
        """Return whether speculative decoding should use the greedy path for ``req_state``.

        Args:
            req_state: The cached request state to inspect; ``None`` short-circuits to False.

        Returns:
            ``True`` when a drafter is attached and the request's sampling
            temperature is non-positive (greedy).
        """
        if self.drafter is None or req_state is None:
            return False
        sampling_params = req_state.sampling_params
        temperature = float(getattr(sampling_params, "temperature", 0.0) or 0.0)
        return temperature <= 0.0

    def is_spec_request(self, req_state: CachedRequestState | None) -> bool:
        """Return whether ``req_state`` is eligible for speculative decoding.

        Requests with ``n > 1``, sampled (``temperature > 0``) requests carrying
        a presence/frequency/repetition penalty, and runs without a drafter fall
        back to the standard single-token decode path. Greedy requests with
        history penalties speculate: their verify rows are penalised exactly
        like the sampler would penalise them.

        Args:
            req_state: Cached request state to inspect.

        Returns:
            ``True`` if the drafter is set, ``num_draft_tokens > 0``, and
            the request uses default-shaped sampling parameters; ``False``
            otherwise.
        """
        if self.drafter is None or req_state is None or self.num_draft_tokens <= 0:
            return False
        sampling_params = req_state.sampling_params
        if getattr(sampling_params, "n", 1) != 1:
            return False
        # Requests with per-token sampling constraints (logit_bias, allowed_token_ids,
        # bad_words_token_ids) fall back to the standard sampler path so every emitted
        # token strictly enforces those constraints.
        if (
            bool(getattr(sampling_params, "logit_bias", None))
            or getattr(sampling_params, "allowed_token_ids", None) is not None
            or bool(getattr(sampling_params, "bad_words_token_ids", None))
            or bool(getattr(sampling_params, "bad_words", None))
        ):
            return False
        # Sampled verification uses the drafter's unpenalised q, so penalties are only speculated greedily.
        if self.uses_history_penalties(req_state) and not self.is_greedy_request(req_state):
            return False
        return True

    @staticmethod
    def uses_history_penalties(req_state: CachedRequestState | None) -> bool:
        """Return whether ``req_state`` carries a presence, frequency or repetition penalty.

        Args:
            req_state: Cached request state to inspect, or ``None``.

        Returns:
            ``True`` when any history penalty would change the request's logits (repetition is multiplicative,
            so ``1.0`` is its inactive value).
        """
        if req_state is None:
            return False
        return history_penalty_params(req_state.sampling_params) is not None

    def verify_penalty_rows(
        self,
        *,
        meta: _SpecVerifyMetadata,
        req_state: CachedRequestState | None,
        offset: int,
        num_rows: int,
        draft_prefix: int = 0,
    ) -> VerifyPenaltyRows | None:
        """Penalty state of ``num_rows`` consecutive verify logit rows of one request.

        Logit row ``offset + i`` predicts absolute position ``start_pos + real_count + draft_prefix + i``, so its
        count state is the committed history ``[0, start_pos + real_count)`` plus the drafts
        ``[0, draft_prefix + i)``: exactly the state the non-speculative sampler would hold at that position.

        Args:
            meta: Verify metadata of the request's window.
            req_state: The request's cached state (sampling params and committed tokens).
            offset: First logit row of the request.
            num_rows: Number of consecutive logit rows.
            draft_prefix: Drafts already preceding the first row.

        Returns:
            The rows' penalty state, or ``None`` when the request carries no history penalty.
        """
        if req_state is None:
            return None
        params = history_penalty_params(req_state.sampling_params)
        if params is None:
            return None
        history_ids, history_counts = self._history_counts.counts(
            str(meta.request_id),
            req_state.get_token_id,
            int(meta.start_pos) + int(meta.real_count),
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
        """Greedy verify argmaxes with every penalised request's history penalties applied.

        Returns ``None`` when no entry carries a penalty, so the caller keeps its plain device argmax unchanged.
        Otherwise the penalty is applied on device to the penalised rows only and one int per logit row is read
        back; unpenalised rows keep their plain argmax.

        Args:
            logits: Verify logits ``[rows, vocab]`` (left on device).
            entries: ``(verify_meta, offset, count)`` locating each request's verify rows in ``logits``.

        Returns:
            ``[rows]`` int64 argmax ids, or ``None`` when no request is penalised.
        """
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
        """Penalised greedy token predicted from a replay forward's hidden row.

        Replay forwards run the sampler with the device count state of the verify step, which no longer matches
        the replayed prefix, so their sampled token cannot be used for a penalised request. The hidden row is
        projected through the LM head and penalised with the replayed prefix's own counts instead.

        Args:
            meta: Verify metadata of the request's window.
            req_state: The request's cached state.
            hidden_row: Replay hidden state ``[hidden]`` of the last replayed position.
            draft_prefix: Number of drafts included in the replayed prefix.

        Returns:
            The penalised greedy token, or ``None`` when the request carries no history penalty.
        """
        spec = self.verify_penalty_rows(meta=meta, req_state=req_state, offset=0, num_rows=1, draft_prefix=draft_prefix)
        if spec is None:
            return None
        logits = self.project_hidden_rows(jnp.asarray(hidden_row)[None, :])
        self.num_penalized_verify_rows += 1
        return int(penalized_verify_argmax(logits, [spec])[0])

    def sync_penalty_counts(self, scheduler_output: SchedulerOutput) -> None:
        """Keep the sampler's device token counts exact for penalised speculative requests.

        The sampler increments a request's device count row with the token it sampled. In a step that verifies
        or drafts a request, that token is not what the request emits (accepted drafts plus a corrected token),
        replays sample again, and full rebuilds may count materialised drafts, so the row drifts. Such requests
        are marked stale; before a step that runs one of them through the plain sampler path (scheduled without
        drafts), its row is rewritten from the committed history. Must run after the step's row reordering.

        Args:
            scheduler_output: The step's scheduler decision.
        """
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

    def filtered_log_probs(
        self,
        logits_or_log_probs: jax.Array,
        req_state: CachedRequestState,
    ) -> jax.Array:
        """Apply the request's filtering+temperature and return log probabilities.

        Used by the eager (non-jit) speculative paths to score draft tokens
        against the target distribution under the same top-k / top-p / min-p
        filters that the runner sampler would have applied for this request.

        Args:
            logits_or_log_probs: Per-row logits (or already-log probabilities)
                with shape ``[..., vocab_size]``.
            req_state: Request state providing the sampling parameters.

        Returns:
            Log-softmax values of the filtered/scaled logits along the last
            axis, ``float32``.
        """
        sampling_params = req_state.sampling_params
        use_bf16 = logits_or_log_probs.dtype == jnp.bfloat16
        logits = logits_or_log_probs if use_bf16 else logits_or_log_probs.astype(jnp.float32)
        topk_mask = apply_topk_mask_bf16 if use_bf16 else apply_topk_mask
        topp_mask = apply_topp_mask_bf16 if use_bf16 else apply_topp_mask
        min_val = -1e10

        raw_top_k = getattr(sampling_params, "top_k", None)
        top_k = 0 if raw_top_k is None else int(raw_top_k)
        if top_k > 0:
            logits = topk_mask(logits, jnp.asarray(top_k, dtype=jnp.int32), min_val)

        raw_top_p = getattr(sampling_params, "top_p", None)
        top_p = 1.0 if raw_top_p is None else float(raw_top_p)
        if top_p < 1.0:
            logits = topp_mask(logits, jnp.asarray(top_p, dtype=jnp.bfloat16 if use_bf16 else jnp.float32), min_val)

        logits = logits.astype(jnp.float32)
        raw_temperature = getattr(sampling_params, "temperature", None)
        temperature = 1.0 if raw_temperature is None else float(raw_temperature)
        if temperature > 0.0 and temperature != 1.0:
            logits = logits / jnp.asarray(temperature, dtype=jnp.float32)

        raw_min_p = getattr(sampling_params, "min_p", None)
        min_p = 0.0 if raw_min_p is None else float(raw_min_p)
        if min_p > 0.0:
            # Min-p in PROBABILITY space (matches the production sampler's
            # `apply_min_p_mask`): keep tokens whose probability is
            # >= min_p * max_prob. Doing this on raw logits is a different,
            # wrong criterion; `min_p == 0` is gated out above so it stays a no-op.
            probs = jax.nn.softmax(logits, axis=-1)
            max_probs = jnp.max(probs, axis=-1, keepdims=True)
            logits = jnp.where(
                probs >= (jnp.asarray(min_p, dtype=jnp.float32) * max_probs),
                logits,
                jnp.full_like(logits, min_val),
            )

        return jax.nn.log_softmax(logits, axis=-1)

    def rng_split(self, n: int = 1) -> list[jax.Array]:
        """Advance the manager-owned RNG by ``n`` and return ``n`` fresh keys.

        Splits ``executor_manager.rng_key`` into ``n + 1`` subkeys, keeps
        the first as the new state, and hands out the remaining ``n``.

        Args:
            n: Number of fresh keys to return.

        Returns:
            List of ``n`` fresh ``jax.Array`` random keys.
        """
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
        """Return a per-request deterministic PRNG key when seeded, else split the engine key."""
        seed = getattr(getattr(req_state, "sampling_params", None), "seed", None) if req_state is not None else None
        if seed is None:
            return self.rng_split(1)[0]
        base_rng = self._runner.executor_manager.rng_key
        impl = jax.random.key_impl(base_rng)
        unsigned_seed = int(seed) & ((1 << 64) - 1)
        low = jnp.uint32(unsigned_seed & 0xFFFFFFFF)
        high = jnp.uint32(unsigned_seed >> 32)
        key = jax.random.PRNGKey(low, impl=impl)
        if jax.dtypes.issubdtype(base_rng.dtype, jax.dtypes.prng_key):
            key = jax.random.wrap_key_data(key, impl=impl)
        key = jax.random.fold_in(key, high)
        pos = int(req_state.num_tokens if position is None else position)
        key = jax.random.fold_in(key, jnp.int32(pos))
        if stream != 0:
            key = jax.random.fold_in(key, jnp.int32(int(stream)))
        return key

    def sample_distribution(
        self,
        log_probs: jax.Array,
        req_state: CachedRequestState,
        *,
        position: int | None = None,
    ) -> int:
        """Sample one token id from ``log_probs`` using the request's mode.

        Returns the argmax for greedy requests; otherwise draws a categorical
        sample with a deterministic seeded key (if configured) or a freshly
        split RNG key.

        Args:
            log_probs: Per-position log probabilities with vocabulary as the
                last axis.
            req_state: Cached request state used to detect the greedy path.
            position: Optional sequence position for per-request seeded keys.

        Returns:
            Sampled token id as a Python int.
        """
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
        """Apply the runner's supported sampling filters before log-softmax.

        Conditionally applies top-k masking, top-p (nucleus) masking, temperature
        scaling, and min-p masking using ``jax.lax.cond`` so the function stays
        jit-traceable with scalar gate values. Preserves bfloat16 through top-k
        and top-p masking to match the runner sampler before upcasting to float32.
        """
        use_bf16 = logits_or_log_probs.dtype == jnp.bfloat16
        logits = logits_or_log_probs if use_bf16 else logits_or_log_probs.astype(jnp.float32)
        topk_mask = apply_topk_mask_bf16 if use_bf16 else apply_topk_mask
        topp_mask = apply_topp_mask_bf16 if use_bf16 else apply_topp_mask
        top_p_val = top_p.astype(jnp.bfloat16 if use_bf16 else jnp.float32)
        min_val = -1e10

        logits = jax.lax.cond(
            top_k > 0,
            lambda legi: topk_mask(legi, top_k.astype(jnp.int32), min_val),
            lambda legi: legi,
            logits,
        )
        logits = jax.lax.cond(
            top_p < 1.0,
            lambda legi: topp_mask(legi, top_p_val, min_val),
            lambda legi: legi,
            logits,
        )
        logits = logits.astype(jnp.float32)
        logits = jax.lax.cond(
            temperature > 0.0,
            lambda legi: legi / temperature.astype(jnp.float32),
            lambda legi: legi,
            logits,
        )

        def _apply_min_p(legi):
            """Mask tokens whose probability is below ``min_p * max_prob``."""
            probs = jax.nn.softmax(legi, axis=-1)
            max_probs = jnp.max(probs, axis=-1, keepdims=True)
            return jnp.where(
                probs >= (min_p.astype(jnp.float32) * max_probs),
                legi,
                jnp.full_like(legi, min_val),
            )

        return jax.lax.cond(min_p > 0.0, _apply_min_p, lambda legi: legi, logits)

    def sampling_args(
        self,
        req_state: CachedRequestState,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Pack a request's sampling parameters into device scalars for spec kernels.

        Args:
            req_state: Cached request state to read sampling parameters from.

        Returns:
            Tuple of ``(temperature, top_p, top_k, min_p)`` device scalars in
            the dtypes expected by :meth:`filter_logits_for_sampling`.
        """
        sampling_params = req_state.sampling_params
        raw_temperature = getattr(sampling_params, "temperature", None)
        temperature = 1.0 if raw_temperature is None else float(raw_temperature)
        raw_top_p = getattr(sampling_params, "top_p", None)
        top_p = 1.0 if raw_top_p is None else float(raw_top_p)
        raw_top_k = getattr(sampling_params, "top_k", None)
        top_k = 0 if raw_top_k is None else int(raw_top_k)
        raw_min_p = getattr(sampling_params, "min_p", None)
        min_p = 0.0 if raw_min_p is None else float(raw_min_p)
        return (
            jnp.asarray(temperature, dtype=jnp.float32),
            jnp.asarray(top_p, dtype=jnp.float32),
            jnp.asarray(top_k, dtype=jnp.int32),
            jnp.asarray(min_p, dtype=jnp.float32),
        )

    def filter_and_sample_log_probs(
        self,
        logits_or_log_probs: jax.Array,
        req_state: CachedRequestState,
        *,
        position: int | None = None,
        stream: int = 1,
    ) -> tuple[jax.Array, jax.Array]:
        """Return sampled token IDs and filtered log-probs using one cached JIT.

        Looks up (or compiles and caches, keyed by shape+dtype) a jitted filter +
        categorical sampler, then runs it with the request's sampling scalars and
        a deterministic seeded key (when configured) or freshly split RNG key.
        """
        key = (tuple(logits_or_log_probs.shape), str(logits_or_log_probs.dtype))
        fn = self._filter_sample_fns.get(key)
        if fn is None:

            @jax.jit
            def _fn(logits, rng_key, temperature, top_p, top_k, min_p):
                """JIT-compiled filter + categorical sampler for spec drafts."""
                filtered = DrafterSpeculation.filter_logits_for_sampling(
                    logits,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                )
                log_probs = jax.nn.log_softmax(filtered, axis=-1)
                token_ids = jax.random.categorical(rng_key, log_probs).astype(jnp.int32)
                return token_ids, log_probs

            fn = _fn
            self._filter_sample_fns[key] = fn

        temperature, top_p, top_k, min_p = self.sampling_args(req_state)
        return fn(
            logits_or_log_probs,
            self.request_rng_key(req_state, position=position, stream=stream),
            temperature,
            top_p,
            top_k,
            min_p,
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
        """Compiled rejection sampler for one non-greedy spec window.

        Looks up (or compiles and caches by shape) a jitted program that filters
        the target window and runs :func:`spec_rejection_sample` on it: each draft
        is accepted with probability ``min(1, p_target / p_draft)`` up to the first
        rejection, which draws from the residual ``max(p_target - p_draft, 0)``;
        when every draft is accepted the bonus token is drawn from the target.
        """
        draft_token_arr = jnp.asarray(draft_tokens, dtype=jnp.int32)
        key = (
            tuple(target_logits.shape),
            str(target_logits.dtype),
            tuple(draft_log_probs.shape),
            str(draft_log_probs.dtype),
            tuple(draft_token_arr.shape),
        )
        fn = self._verify_sample_fns.get(key)
        if fn is None:

            @jax.jit
            def _fn(
                target_logits_i,
                draft_log_probs_i,
                draft_token_ids,
                rng_key,
                position,
                temperature,
                top_p,
                top_k,
                min_p,
            ):
                """Filter the target window, then run the batched rejection sampler on its single row."""
                target_filtered = DrafterSpeculation.filter_logits_for_sampling(
                    target_logits_i,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                )
                target_log_probs = jax.nn.log_softmax(target_filtered, axis=-1)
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

            fn = _fn
            self._verify_sample_fns[key] = fn

        temperature, top_p, top_k, min_p = self.sampling_args(req_state)
        rng_key = self.request_rng_key(req_state, position=int(start_position), stream=2)
        accepted, corrected = fn(
            target_logits,
            draft_log_probs,
            draft_token_arr,
            rng_key,
            jnp.asarray(int(start_position), dtype=jnp.int32),
            temperature,
            top_p,
            top_k,
            min_p,
        )
        return (
            int(np.asarray(accepted).reshape(-1)[0]),
            int(np.asarray(corrected).reshape(-1)[0]),
        )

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
        """Build target-logit/draft-token verification indices.

        A hidden/logit row for token position ``p`` predicts the token at
        ``p + 1``. For a spec window containing ``real_count`` real tokens
        followed by ``N`` drafts, target rows are the local rows for
        ``start + real_count - 1 + i`` and draft tokens are read from the
        materialized input buffer at ``start + real_count + i``.

        Args:
            request_id: Identifier of the request being verified.
            row_pos: Window-local row index of the request.
            req_idx: Sequence-buffer row index of the request.
            start_pos: Absolute sequence position of the first scheduled token.
            real_count: Number of confirmed real tokens before the drafts.
            scheduled_draft_tokens: Draft token ids the scheduler provided.
            token_ids_window_cpu: CPU token buffer for the active window, indexed
                by ``row_pos`` to recover the materialized draft tokens.
            token_offset: Flattened token offset of this row within the window
                (start of its hidden/logit rows).

        Returns:
            A :class:`_SpecVerifyMetadata` capturing the target/bonus local
            indices, draft token positions, and both the scheduled and the
            buffer-materialized draft tokens.
        """
        num_drafts = len(scheduled_draft_tokens)
        target_start = int(token_offset) + int(real_count) - 1
        target_local_indices = [target_start + i for i in range(num_drafts)]
        bonus_local_index = target_start + num_drafts
        draft_token_positions = [int(start_pos) + int(real_count) + i for i in range(num_drafts)]

        row_tokens = np.asarray(token_ids_window_cpu[int(row_pos)])
        buffer_draft_tokens: list[int] = []
        for i, pos in enumerate(draft_token_positions):
            if 0 <= pos < int(row_tokens.shape[0]):
                buffer_draft_tokens.append(int(row_tokens[pos]))
            else:
                buffer_draft_tokens.append(int(scheduled_draft_tokens[i]))

        return _SpecVerifyMetadata(
            request_id=str(request_id),
            row_pos=int(row_pos),
            req_idx=int(req_idx),
            start_pos=int(start_pos),
            real_count=int(real_count),
            target_local_indices=target_local_indices,
            bonus_local_index=int(bonus_local_index),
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
        """Record a small host trace for speculative acceptance diagnosis.

        No-op unless ``debug_max_traces`` is positive and the trace
        budget is not yet exhausted. Builds a per-draft diagnostic record
        (scheduler-vs-buffer token match, target argmax, and the draft token's
        rank under the target distribution) and appends it to
        ``debug_traces`` while logging it at WARNING.

        Args:
            meta: Verification metadata describing the window's draft tokens.
            logits_rows: Per-draft target logits (jax/numpy) used to compute
                argmax/rank diagnostics, or ``None`` to skip those fields.
            accepted: Number of accepted draft tokens for this window.
            corrected_token: Replacement or bonus token id chosen by verify.
            greedy: Whether the request used the greedy spec path.
            source: Tag identifying the verify code path (e.g. ``"full-hidden"``
                or ``"replay"``).
        """
        if self.debug_max_traces <= 0:
            return
        if len(self.debug_traces) >= self.debug_max_traces:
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
                target_argmax = int(np.argmax(row_logits))
                row["target_argmax"] = target_argmax
                if 0 <= draft_id < int(row_logits.shape[-1]):
                    draft_logit = float(row_logits[draft_id])
                    row["draft_rank_under_target"] = int(np.count_nonzero(row_logits > draft_logit) + 1)
                else:
                    row["draft_rank_under_target"] = None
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
        """Write scheduler-provided speculative tokens into the sequence buffer.

        For each request that has scheduled draft tokens this step, writes the
        prefix of confirmed real tokens followed by the draft tokens into the
        request's row in the sequence buffer. Updates ``num_tokens_no_spec`` so
        the runner remembers where verified tokens end and drafts begin.

        Args:
            scheduler_output: Scheduler decision carrying the per-request
                ``scheduled_spec_decode_tokens`` mapping.
        """
        if self.drafter is None:
            return
        self._release_finished_drafter_rows(scheduler_output)
        if not scheduler_output.scheduled_spec_decode_tokens:
            return
        for req_id, spec_tokens in scheduler_output.scheduled_spec_decode_tokens.items():
            if not spec_tokens:
                continue
            req_state = self._runner.requests.get(req_id)
            req_idx = self._runner.sequence_buffer.req_id_to_index.get(req_id)
            if req_state is None or req_idx is None:
                continue
            scheduled = int(scheduler_output.num_scheduled_tokens.get(req_id, 0))
            start = int(self._runner.sequence_buffer.num_computed_tokens[req_idx])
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
            self._runner.sequence_buffer.token_ids[req_idx, start:end] = np.asarray(full_tokens, dtype=np.int32)
            self._runner.sequence_buffer.num_tokens_no_spec[req_idx] = start + real_count
            self._runner.sequence_buffer.num_tokens[req_idx] = end

    def project_hidden_rows(self, hidden_rows: jax.Array) -> jax.Array:
        """Project arbitrary-row hidden states through the LM head for spec verify.

        The standard runner LM head is compiled for the active ``padded_num_reqs``
        bucket; speculative verification often inspects a different number of
        rows. This method looks up (or compiles on demand) an LM-head executable
        sized for the actual ``hidden_rows`` and returns the resulting logits.

        Args:
            hidden_rows: Hidden-state rows shaped ``[num_rows, hidden_dim]``.

        Returns:
            Vocabulary logits of shape ``[num_rows, vocab_size]``.
        """
        if bool(getattr(self.drafter, "needs_main_hidden", False)):
            # DSpark: model-step rows are ``last_hidden | main_hidden``; the LM head only sees the first part.
            hidden_rows = hidden_rows[..., : int(self._runner.model.config.get_text_config().hidden_size)]
        return self._runner.executor_manager.project_hidden_rows(hidden_rows)

    def cache_group_index_for_layer(self, layer_idx: int) -> int | None:
        """Resolve the eSurge page-table group that owns a target layer's K/V.

        Args:
            layer_idx: Zero-based transformer layer index to look up.

        Returns:
            The cache-group index whose ``layer_names`` contains
            ``"layer.{layer_idx}"`` (or ``0`` when there are no groups / a single
            unnamed group), or ``None`` when no group claims the layer.
        """
        if not self._runner.kv_cache_groups:
            return 0
        target = f"layer.{int(layer_idx)}"
        for group_idx, group in enumerate(self._runner.kv_cache_groups):
            layer_names = getattr(group, "layer_names", None)
            if layer_names is None and len(self._runner.kv_cache_groups) == 1:
                return group_idx
            if layer_names is not None and target in set(layer_names):
                return group_idx
        return None

    def gather_paged_kv_for_request(
        self,
        view: typing.Any,
        *,
        group_idx: int,
        req_idx: int,
        kv_len: int,
    ) -> tuple[jax.Array, jax.Array] | None:
        """Gather contiguous K/V slices from paged storage for one request.

        Reads the request's page-table row for ``group_idx``, then assembles
        a dense ``[1, kv_len, ...]`` key/value pair by indexing
        ``view.key_pages`` / ``view.value_pages`` with the request's logical
        token positions. Used by speculative drafters that need a contiguous
        target-side K/V cache view for cross-attention.

        Args:
            view: Cache view exposing ``key_pages`` and ``value_pages``.
            group_idx: KV cache page-table group index that owns the layer.
            req_idx: Request row index in the sequence buffer.
            kv_len: Number of K/V positions to gather (clamped to actual size).

        Returns:
            Tuple ``(keys, values)`` of arrays with a leading batch axis of 1,
            or ``None`` when the view lacks paged K/V or no pages exist.
        """
        page_table = self._runner.sequence_buffer.page_table[group_idx]
        page_table_cpu = page_table.get_cpu_tensor()
        page_size = int(
            getattr(getattr(view, "metadata", None), "page_size", self._runner.page_size) or self._runner.page_size
        )
        key_pages = getattr(view, "key_pages", None)
        value_pages = getattr(view, "value_pages", None)
        if key_pages is None or value_pages is None or int(page_table_cpu.shape[1]) == 0:
            return None
        return gather_paged_kv(
            key_pages,
            value_pages,
            page_table_cpu,
            batch_index=int(req_idx),
            kv_len=int(kv_len),
            page_size=page_size,
        )

    def target_kv_payload_for_drafter(
        self,
        *,
        req_id: str,
        seed_position: int,
    ) -> tuple[list[tuple[jax.Array, jax.Array] | None], jax.Array] | None:
        """Build target K/V pairs + static attention mask for an assistant drafter.

        Used by drafters that cross-attend to the target model's cache (e.g. the
        Gemma4 assistant). Maps each drafter layer to a target layer, gathers
        that layer's K/V (either directly from the view or by paging in from
        ragged storage), and builds a causal-style mask covering positions up to
        ``seed_position``.

        Args:
            req_id: Request identifier whose target K/V cache should be read.
            seed_position: Absolute position of the spec window's seed token,
                used to bound the visible context length.

        Returns:
            Tuple ``(pairs, attention_mask)`` where ``pairs`` is one
            ``(keys, values)`` tuple (or ``None``) per drafter layer and
            ``attention_mask`` is a ``[1, 1, 1, kv_len]`` additive float mask (or
            the drafter's ``build_target_attention_mask`` result, e.g. a dict of
            per-attention-type masks), or
            ``None`` when the drafter does not require a target K/V cache, the
            request is unknown, the cache has no views, or no layer yielded K/V.
        """
        if self.drafter is None or not bool(getattr(self.drafter, "requires_target_kv_cache", False)):
            return None

        req_idx = self._runner.sequence_buffer.req_id_to_index.get(req_id)
        if req_idx is None:
            return None
        target_cache = self._runner.executor_manager.kv_pages
        views = getattr(target_cache, "views", None)
        if views is None:
            return None

        resolver = getattr(self.drafter, "resolve_layer_mapping", None)
        if callable(resolver):
            layer_mapping = resolver(target_cache)
        else:
            layer_mapping = list(range(len(views)))
        kv_len = int(self._runner.max_model_len)
        target_context_len = max(1, min(kv_len, int(seed_position) + 1))

        layer_mapping = list(layer_mapping)
        layer_to_group: dict[int, int] = {}
        for layer in layer_mapping:
            if not 0 <= int(layer) < len(views):
                continue
            view = getattr(views[int(layer)], "transformer", views[int(layer)])
            if getattr(view, "key_pages", None) is not None:
                group = self.cache_group_index_for_layer(int(layer))
                if group is not None:
                    layer_to_group[int(layer)] = group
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
            # Per-attention-type masks (e.g. the Gemma4 assistant's sliding
            # layers only see the last ``sliding_window + 1`` positions).
            return pairs, mask_builder(kv_len=kv_len, context_len=target_context_len)
        mask_positions = jnp.arange(kv_len, dtype=jnp.int32)[None, None, None, :]
        attention_mask = jnp.where(
            mask_positions < jnp.asarray(target_context_len, dtype=jnp.int32),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(-1.0e10, dtype=jnp.float32),
        )
        return pairs, attention_mask

    def _mtp_persist_enabled(self) -> bool:
        """Whether the inline-MTP drafter should persist its KV across windows.

        Persist-with-rollback keeps the accepted-context K/V across verify
        windows and only rolls it back to the committed position each window
        (EAGLE / vLLM style), instead of a per-window full clear. It follows the
        drafter's ``persist_kv`` flag (default ``True`` for the inline MTP
        drafter - without it acceptance collapses with draft depth) and requires
        the drafter to expose ``rollback_to``. The ``EASYDEL_MTP_PERSIST_KV``
        env var overrides the flag in either direction: ``"1"`` forces
        persistence on, ``"0"`` forces the historical per-window clear.

        Returns:
            ``True`` when persistence should be used for the attached drafter.
        """
        if self.drafter is None:
            return False
        if not callable(getattr(self.drafter, "rollback_to", None)):
            return False
        override = flags.get_str(flags.EASYDEL_MTP_PERSIST_KV)
        if isinstance(override, str) and override.strip():
            return flags.get_bool(flags.EASYDEL_MTP_PERSIST_KV)
        return bool(getattr(self.drafter, "persist_kv", False))

    def _persisted_drafter_capacity(self, persist_on: bool) -> int | None:
        """Slots per row of the drafter cache that persisted rows must stay inside, or ``None`` when unbounded.

        Args:
            persist_on: Whether drafter rows persist across verify windows (:meth:`_mtp_persist_enabled`).

        Returns:
            The capacity, or ``None`` without persistence or without an allocated drafter cache.
        """
        if not persist_on:
            return None
        capacity_fn = getattr(self.drafter, "mtp_cache_capacity", None)
        capacity = capacity_fn() if callable(capacity_fn) else None
        return None if capacity is None else int(capacity)

    def _adaptive_conf_threshold(self) -> float:
        """Return the adaptive (early-exit) draft confidence threshold.

        Configured by ``adaptive_conf_threshold`` (a top-1 softmax-probability
        threshold). Zero means OFF: :meth:`draft_next` uses the fixed-K Python
        draft loop. A positive value routes greedy, non-prefix drafts through
        :meth:`Qwen3_5MTPDrafter.draft_adaptive`, whose on-device ``while_loop``
        stops early once confidence drops below this threshold.

        Returns:
            The configured threshold; zero disables early exit.
        """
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
        """Generate up to ``num_draft_tokens`` draft tokens for one request.

        Runs the attached drafter from ``seed_token`` / ``seed_hidden`` at
        ``seed_position``. When the drafter supports prefix drafting and a
        ``prefix_*`` set is provided, the prefix is fed in instead of the
        single seed token to stabilize generation.

        Args:
            req_id: Identifier of the request being drafted for.
            seed_token: Token id at ``seed_position`` (the spec window's seed).
            seed_position: Absolute position of ``seed_token`` in the sequence.
            seed_hidden: Hidden state at ``seed_position``.
            req_state: Cached request state used to look up sampling parameters
                and gate spec eligibility.
            prefix_input_ids: Optional prefix token ids for prefix-drafting.
            prefix_hidden_states: Optional prefix hidden states matching
                ``prefix_input_ids``.
            prefix_position_ids: Optional prefix position ids.
            row_pos: The request's stable KV-pool slot (the runner's ``req_idx``,
                which is constant for the request's lifetime - unlike the runner's
                window-local row index that aliases across windows). Used as the
                request's row in the shared inline-MTP cache when persist-with-
                rollback is enabled, so each concurrent request keeps its own MTP
                K/V across verify windows. Ignored when persistence is off.

        Returns:
            List of drafted token ids (length may be less than the maximum on
            drafter failure or backoff). The window drafts
            :attr:`live_num_draft_tokens` tokens (the per-step dynamic budget;
            equal to the static ``num_draft_tokens`` without a schedule) -
            a live budget of ``0`` returns ``[]`` without any drafter call.
        """
        k_live = int(self.live_num_draft_tokens)
        if self.drafter is None or not self.is_spec_request(req_state):
            return []
        if k_live <= 0:
            self._mtp_persist_checkpoint_skipped_window(str(req_id), int(seed_position))
            return []
        backoff = int(self._backoff_by_req.get(str(req_id), 0))
        if backoff > 0:
            self._backoff_by_req[str(req_id)] = backoff - 1
            self._mtp_persist_checkpoint_skipped_window(str(req_id), int(seed_position))
            return []
        if bool(getattr(self.drafter, "whole_block_draft", False)):
            return self._draft_next_whole_block(
                req_id=str(req_id),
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
        # Block drafters (DSpark / DFlash) predict the whole window from a FIXED
        # anchor + target context: every call gets the anchor followed by the
        # tokens drafted so far (the Markov head's previous tokens), the same
        # target seed hidden, and never its own hidden state fed back.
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
        target_kv_payload = self.target_kv_payload_for_drafter(
            req_id=req_id,
            seed_position=seed_position,
        )
        if bool(getattr(self.drafter, "requires_target_kv_cache", False)) and target_kv_payload is None:
            if not self._warned_missing_target_kv:
                self._warned_missing_target_kv = True
                logger.warning(
                    "Speculative assistant drafter got no target K/V payload (the mapped target layers own no "
                    "cache view - e.g. KV-shared layers - or the request is unknown); drafting is skipped. "
                    "Check the drafter's `layer_mapping`."
                )
            return []
        # Per-verify-window drafter cache boundary. Two policies:
        #
        # * Default (persist off, SP2): FULL clear each window via
        #   ``reset_request`` so a previous request's/window's K/V never pollutes
        #   this window's drafts - leaving it collapses acceptance. Stateless
        #   drafters expose no ``reset_request`` and are skipped.
        # * Persist-with-rollback (``EASYDEL_MTP_PERSIST_KV`` /
        #   drafter ``persist_kv=True``): KEEP the inline-MTP KV across windows
        #   within a request and only roll it back to the committed sequence
        #   position, dropping the previous window's rejected-draft K/V. Each
        #   window's MTP self-attention then sees the full accepted-sequence
        #   context (EAGLE / vLLM). This is now PER REQUEST: the MTP cache is
        #   sized to the request pool and each request owns its own row
        #   (``row_pos`` == the request's stable KV-pool slot), so interleaved
        #   ``draft_next`` calls for different concurrent requests never thrash
        #   each other's cache.
        reset_request = getattr(self.drafter, "reset_request", None)
        persist_on = self._mtp_persist_enabled()
        # ``row_pos`` (the runner's req_idx) is NOT stable across condense /
        # reorder row moves; use the strategy's lifetime-stable row instead so
        # the request's MTP context survives relocations (see __init__ note).
        row = self._stable_drafter_row(req_id, int(row_pos)) if persist_on else int(row_pos)
        if persist_on:
            # Size the pool cache to hold every concurrent request's row. This is
            # idempotent (allocates once, no-op thereafter) so a live request's
            # accumulated K/V is never wiped mid-generation.
            ensure = getattr(self.drafter, "ensure_batch_size", None)
            if callable(ensure):
                ensure(max(1, int(getattr(self._runner, "max_num_reqs", 1))))
            if self._mtp_persist_req_by_row.get(row) != str(req_id):
                # This row is newly assigned to this request - either a fresh
                # request or a slot reused by a different request. Drop only THIS
                # row's stale K/V (rollback to 0) and re-base its committed-origin
                # on the window's first written slot; other rows are untouched.
                # The first window has nothing to persist, so this matches the
                # per-window clear for that request.
                self._mtp_persist_req_by_row[row] = str(req_id)
                if use_prefix and prefix_position_ids is not None:
                    self._mtp_persist_base_pos_by_row[row] = int(np.asarray(prefix_position_ids).reshape(-1)[0])
                else:
                    self._mtp_persist_base_pos_by_row[row] = int(seed_position)
                self._mtp_persist_last_seed_by_row[row] = int(seed_position)
                self._mtp_persist_written_by_row[row] = 0
                self.drafter.rollback_to(0, row_pos=row)
                write_from = 0
            else:
                # Same request, later window: roll only this request's row back to
                # its committed position so the previous window's rejected-draft
                # K/V is dropped while the accepted context is retained.
                # ``seed_position`` advances with the accepted sequence; the
                # compacted committed length is its offset from that request's
                # (gap-adjusted) base, see ``_mtp_persist_committed_len``.
                committed_len = self._mtp_persist_committed_len(row, int(seed_position))
                self.drafter.rollback_to(committed_len, row_pos=row)
                write_from = int(committed_len)
            # Capacity: the persisted row is written from ``write_from`` on and must stay inside the drafter cache.
            # A full row restarts from this window (its history is dropped, as for a fresh row); a window whose own
            # writes do not fit drafts nothing (verification is unaffected).
            capacity = self._persisted_drafter_capacity(persist_on)
            if capacity is not None:
                window_slots = (int(np.asarray(prefix_position_ids).size) if use_prefix else 0) + int(k_live)
                if write_from > 0 and write_from + window_slots > capacity:
                    if use_prefix and prefix_position_ids is not None:
                        self._mtp_persist_base_pos_by_row[row] = int(np.asarray(prefix_position_ids).reshape(-1)[0])
                    else:
                        self._mtp_persist_base_pos_by_row[row] = int(seed_position)
                    self._mtp_persist_last_seed_by_row[row] = int(seed_position)
                    self._mtp_persist_written_by_row[row] = 0
                    self.drafter.rollback_to(0, row_pos=row)
                    write_from = 0
                if window_slots > capacity:
                    return []
        elif callable(reset_request):
            reset_request(request_id=str(req_id))
        # Adaptive (early-exit) draft length: run the whole K_max recursion as one
        # on-device ``while_loop`` that stops early when the MTP's confidence drops,
        # so K_max can be large without paying for low-value deep drafts. Only the
        # greedy, non-prefix inline-MTP path is eligible (the drafter exposes
        # ``draft_adaptive``); prefix/first-window drafts, sampled drafts, and
        # non-MTP drafters keep the fixed-K Python loop below. Persist-with-rollback
        # is preserved: the per-request ``row`` and the (already rolled-back) MTP
        # cache are threaded through the loop.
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
                    logit_bias=self._drafter_sampling_processors()[0],
                    allowed_token_ids_mask=self._drafter_sampling_processors()[1],
                    bad_words_token_ids=self._drafter_sampling_processors()[2],
                )
            except Exception:
                logger.warning(
                    "Adaptive speculative drafter failed; disabling drafts for this request.",
                    exc_info=True,
                )
                return []
            # ONE batched device->host readback of the padded drafts + the valid
            # count; slice the valid prefix on the host (variable-length window).
            drafts_host, valid_host = jax.device_get((drafts_dev, valid_count_dev))
            valid = max(0, int(np.asarray(valid_host).reshape(-1)[0]))
            if persist_on:
                # One MTP cache slot per executed loop iteration.
                self._mtp_persist_written_by_row[row] = valid
            drafted = [int(t) for t in np.asarray(drafts_host).reshape(-1)[:valid]]
            self._record_single_draft(
                str(req_id),
                int(self._runner.sequence_buffer.req_id_to_index.get(str(req_id), int(row))),
                int(seed_token),
                drafted,
            )
            self.num_drafts_generated += len(drafted)
            return drafted
        for draft_idx in range(k_live):
            position_ids = (
                jnp.asarray(prefix_position_ids, dtype=jnp.int32)
                if use_prefix and draft_idx == 0
                else jnp.asarray([[cur_position]], dtype=jnp.int32)
            )
            try:
                draft_kwargs = {
                    "input_ids": cur_token,
                    "target_hidden_states": seed_hidden_bsh,
                    "position_ids": position_ids,
                    "sample": False,
                    "rng_key": None,
                }
                if persist_on:
                    # Only the inline-MTP persist path understands per-request rows;
                    # other drafters keep their original single-row signature.
                    draft_kwargs["row_pos"] = row
                if not greedy and bool(getattr(self.drafter, "supports_return_full_log_probs", False)):
                    draft_kwargs["return_full_log_probs"] = True
                if target_kv_payload is not None:
                    target_kv_cache, attention_mask = target_kv_payload
                    draft_kwargs.update(
                        {
                            "target_kv_cache": target_kv_cache,
                            "attention_mask": attention_mask,
                        }
                    )
                step = self.drafter.draft(**draft_kwargs)
            except Exception:
                logger.warning("Speculative drafter failed; disabling drafts for this request.", exc_info=True)
                return []
            if persist_on:
                # Each chained draft call wrote one more slot at/after the seed slot
                # (the prefix call writes the prefix through the seed slot).
                self._mtp_persist_written_by_row[row] = draft_idx + 1
            if greedy:
                # Keep the drafted token on-device: the next chained MTP step
                # consumes it as a device array, so the K drafts pipeline back to
                # back without a blocking host round-trip each. The whole window is
                # read back to host once, after the loop (values are unchanged).
                tok_dev = step.token_ids.reshape(-1)[:1].astype(jnp.int32)
            else:
                if step.full_log_probs is None or req_state is None:
                    return []
                sampled_ids, filtered = self.filter_and_sample_log_probs(
                    step.full_log_probs,
                    req_state,
                    position=cur_position,
                    stream=1,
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
        # Single batched device->host transfer for the whole draft window (was one
        # blocking ``int(np.asarray(...))`` per draft token, which serialized the K
        # chained MTP forwards on the host). Argmax/sample values are unchanged.
        drafted = [int(t) for t in np.asarray(jnp.concatenate(drafted_dev, axis=0)).reshape(-1)]
        self._record_single_draft(
            str(req_id),
            int(self._runner.sequence_buffer.req_id_to_index.get(str(req_id), int(row))),
            int(seed_token),
            drafted,
        )
        self.num_drafts_generated += len(drafted)
        if not greedy and draft_fulls:
            self.draft_full_log_probs_by_req[str(req_id)] = jnp.stack(draft_fulls, axis=0)
        return drafted

    @property
    def rolls_back_cache(self) -> bool:
        """Whether rejected drafts need snapshot-restore-replay of the (non-paged) per-slot cache (DSpark)."""
        return bool(getattr(self.drafter, "rolls_back_cache", False))

    @property
    def acceptance_rate(self) -> float:
        """Fraction of proposed draft tokens the target accepted so far (``0.0`` before any draft)."""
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
        """Hand the hidden rows of the step just executed to a whole-block drafter (DSpark).

        Registers, for every greedy spec-eligible request of the window, where its rows sit in ``hidden_states`` and
        lets the drafter write the main K/V of its committed (real, non-draft) tokens into its rings.

        Args:
            hidden_states: Full step hidden rows ``[N, (1 + T) * D]`` (``None`` when unavailable).
            req_ids_window: Window-local request ids (``None`` for idle rows).
            scheduled_list: Scheduled tokens per window row (real + draft tokens).
            token_offsets: First hidden row of every window row.
            start_positions: Position of every window row's first scheduled token.
            scheduled_spec: Scheduler draft tokens per request id.
        """
        self._whole_block_hidden = hidden_states
        self._whole_block_window = {}
        if self.drafter is None:
            return
        self.drafter.ensure_batch_size(max(1, int(getattr(self._runner, "max_num_reqs", 1))))
        hidden_len = 0 if hidden_states is None else int(hidden_states.shape[0])
        entries: list[tuple[str, int, int, int, int, int]] = []
        for row_pos, rid in enumerate(req_ids_window):
            if rid is None:
                continue
            count = int(scheduled_list[row_pos])
            req_state = self._runner.requests.get(rid)
            if count <= 0 or req_state is None:
                continue
            if not self.is_spec_request(req_state) or not self.is_greedy_request(req_state):
                continue
            offset = int(token_offsets[row_pos])
            start = int(start_positions[row_pos])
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
        """Draft a whole window with a whole-block drafter from the hidden rows of the last observed step."""
        if not self.is_greedy_request(req_state):
            return []
        info = self._whole_block_window.get(req_id)
        hidden = self._whole_block_hidden
        if info is None or hidden is None:
            return []
        offset, start, count = info
        row = self._stable_drafter_row(req_id, row_pos)
        drafted = self.drafter.draft_window(
            req_id=req_id,
            row=row,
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
        """Whether whole-block drafts (DSpark) of a window can be collected and drafted in one batched call."""
        if self.drafter is None or self.num_draft_tokens <= 0:
            return False
        if flags.get_bool(flags.EASYDEL_DISABLE_BATCHED_DRAFT):
            return False
        return bool(getattr(self.drafter, "whole_block_draft", False)) and callable(
            getattr(self.drafter, "draft_windows", None)
        )

    def draft_whole_block_batched(
        self,
        seeds: list[tuple[str, int, int, CachedRequestState | None, int]],
    ) -> dict[str, list[int]]:
        """Draft many requests with a whole-block drafter in one call (``drafter.draft_windows``).

        Applies, per request and in the same order, the checks :meth:`draft_next` applies before its whole-block branch
        (live budget, spec eligibility, reject backoff) and :meth:`_draft_next_whole_block`'s (greedy, observed window).

        Args:
            seeds: ``(req_id, seed_token, seed_position, req_state, row_pos)`` per request (``row_pos`` is the stable
                sequence-buffer slot, as for :meth:`draft_next`).

        Returns:
            ``{req_id: drafted token ids}`` for every seed (``[]`` where no draft is proposed).
        """
        out: dict[str, list[int]] = {str(seed[0]): [] for seed in seeds}
        k_live = int(self.live_num_draft_tokens)
        draft_windows = getattr(self.drafter, "draft_windows", None)
        hidden = self._whole_block_hidden
        if self.drafter is None or k_live <= 0 or not callable(draft_windows) or hidden is None:
            return out
        entries: list[tuple[str, int, int, int, int, int, int, int]] = []
        for req_id, seed_token, seed_position, req_state, row_pos in seeds:
            rid = str(req_id)
            if not self.is_spec_request(req_state):
                continue
            backoff = int(self._backoff_by_req.get(rid, 0))
            if backoff > 0:
                self._backoff_by_req[rid] = backoff - 1
                self._mtp_persist_checkpoint_skipped_window(rid, int(seed_position))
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
        """Whether ``req_state`` can be drafted through the batched pool path.

        The batched drafter (:meth:`draft_next_batched`) runs the greedy inline-MTP
        recurrence for every spec-active request in a decode step together. A
        request is eligible only when the attached drafter exposes
        :meth:`~easydel.inference.speculative.Qwen3_5MTPDrafter.draft_batched`, the
        request is spec-eligible, and it is greedy (temperature ``<= 0``). Sampled
        requests and non-MTP drafters fall back to the per-request
        :meth:`draft_next` path.

        Args:
            req_state: The cached request state to inspect.

        Returns:
            ``True`` when the request should be collected for the post-loop batched
            draft; ``False`` when it must use the per-request fallback.
        """
        if self.drafter is None or self.num_draft_tokens <= 0:
            return False
        # Escape hatch to force the legacy per-request draft path (benchmark A/B and
        # debugging); the batched pool path is the default.
        if flags.get_bool(flags.EASYDEL_DISABLE_BATCHED_DRAFT):
            return False
        if not bool(getattr(self.drafter, "supports_batched_draft", False)):
            return False
        if not callable(getattr(self.drafter, "draft_batched", None)):
            return False
        if bool(getattr(self.drafter, "requires_target_kv_cache", False)):
            # Cross-model (assistant) drafters need per-request target K/V payloads;
            # the pooled batched path only handles the inline-MTP cache.
            return False
        if not self.is_spec_request(req_state):
            return False
        return self.is_greedy_request(req_state)

    def draft_next_batched(
        self,
        seeds: list[tuple[str, int, int, int, jax.Array]],
    ) -> dict[str, list[int]]:
        """Draft ``k`` tokens for a batch of requests in ONE pooled MTP pass.

        Synchronous composition of :meth:`begin_batched_draft` (dispatch) and
        :meth:`finish_batched_draft` (readback); see those for the mechanism.

        Args:
            seeds: One ``(req_id, row, seed_token, seed_position, seed_hidden)`` per
                collected request, where ``row`` is the request's stable KV-pool
                slot (the runner ``req_idx``) and ``seed_hidden`` is a ``(H,)`` (or
                ``(1, 1, H)``) device array.

        Returns:
            ``{req_id: [drafted token ids]}`` for every input seed (an empty list
            for a request whose draft was suppressed by the reject-backoff gate).
        """
        return self.finish_batched_draft(self.begin_batched_draft(seeds))

    def _record_single_draft(self, req_id: str, output_row: int, seed_token: int, drafted: list[int]) -> None:
        """Record a per-request draft in the packed layout consumed by an overlapped step."""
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
        record = getattr(self._runner, "record_spec_out", None)
        if callable(record):
            record(spec_out)

    def _drafter_cache_io(self):
        """Return the next-token MLA view and shortened ragged metadata for a drafter that writes draft KV."""
        if not getattr(self.drafter, "writes_draft_kv", False):
            return None, None
        manager = getattr(self._runner, "executor_manager", None)
        if manager is None:
            return None, None
        pages = getattr(manager, "kv_pages", None)
        if pages is None or not getattr(pages, "views", None):
            return None, None
        # Only a pool that really holds the draft layer's view (one past the target's layers) is shared; otherwise
        # the drafter keeps its own cache.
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
            position_ids=getattr(batch, "effective_position_ids", batch.position_ids_buf),
        )
        shorten = getattr(self._runner.model, "_nextn_metadata", None)
        if shorten is not None:
            metadata = shorten(metadata)
        return view, metadata

    def _drafter_sampling_processors(self):
        """Per-request constraints for the drafter and verify programs: none.

        Those programs index logits by pool or verify row, while a step's constraints are keyed by its window rows
        (``SamplingConstraints``), so they are not applied there. A drafted token only changes acceptance; a verified
        draft position is emitted without the request's logit bias, allow-list or banned tokens. The step's bonus
        token, drawn by the step sampler, applies them.
        """
        return None, None, None

    def begin_batched_draft(
        self,
        seeds: list[tuple[str, int, int, int, typing.Any]],
        *,
        seed_hidden_matrix: jax.Array | None = None,
    ) -> dict:
        """Dispatch a pooled batched MTP draft WITHOUT blocking on the result.

        Replaces per-request :meth:`draft_next` calls for the greedy inline-MTP
        path: all requests collected for a decode step are drafted together over
        the drafter's pooled cache. The seeds are scattered into full
        request-pool ``(N,)`` arrays (idle rows masked out and left untouched by
        the forward), the per-row EAGLE rollback target is computed exactly as
        :meth:`draft_next` does, and the drafter's ``k`` batched forwards are
        ENQUEUED on device. The caller reads the result back later with
        :meth:`finish_batched_draft`, so the drafter's device time overlaps
        whatever host work runs in between (the emission loop).

        Args:
            seeds: One ``(req_id, row, seed_token, seed_position, seed_hidden)``
                per collected request. ``seed_hidden`` is either a ``(H,)`` /
                ``(1, 1, H)`` device array, or - when ``seed_hidden_matrix`` is
                given - an INT row index into that matrix (all seed rows are then
                fetched with one fused gather instead of per-request slices).
            seed_hidden_matrix: Optional ``[rows, H]`` device matrix the int
                seed-hidden indices refer to (the batched-verify pre-pass's
                gathered hidden rows).

        Returns:
            An opaque handle dict for :meth:`finish_batched_draft`.
        """
        out: dict[str, list[int]] = {str(rid): [] for (rid, *_rest) in seeds}
        # Per-step dynamic budget: 0 means speculation is throttled OFF for
        # this step's concurrency - return the empty handle before any device
        # work so a K=0 step carries no drafter overhead at all.
        k_live = int(self.live_num_draft_tokens)
        if not seeds or self.drafter is None or not callable(getattr(self.drafter, "draft_batched", None)):
            return {"out": out, "drafts_dev": None, "active_reqs": []}
        if k_live <= 0:
            for rid, _row, _seed_token, seed_position, _seed_hidden in seeds:
                self._mtp_persist_checkpoint_skipped_window(str(rid), int(seed_position))
            return {"out": out, "drafts_dev": None, "active_reqs": []}

        n = max(1, int(getattr(self._runner, "max_num_reqs", 1)))
        persist_on = self._mtp_persist_enabled()
        ensure = getattr(self.drafter, "ensure_batch_size", None)
        if callable(ensure):
            ensure(n)

        capacity = self._persisted_drafter_capacity(persist_on)
        seed_tokens = np.zeros((n,), dtype=np.int32)
        seed_positions = np.zeros((n,), dtype=np.int32)
        committed_lens = np.zeros((n,), dtype=np.int32)
        collected_mask = np.zeros((n,), dtype=bool)
        seed_rows: list[tuple[int, typing.Any]] = []
        active_reqs: list[tuple[str, int]] = []
        output_rows = np.full((n,), -1, dtype=np.int32)

        for rid, row, seed_token, seed_position, seed_hidden in seeds:
            rid = str(rid)
            output_row = int(row)
            # Remap the runner's (unstable) req_idx to this request's
            # lifetime-stable drafter row (see __init__ note).
            row = self._stable_drafter_row(rid, int(row)) if persist_on else int(row)
            if not (0 <= row < n):
                continue
            backoff = int(self._backoff_by_req.get(rid, 0))
            if backoff > 0:
                # Reject-backoff: skip drafting this request this step (mirrors the
                # early-return branch of ``draft_next``).
                self._backoff_by_req[rid] = backoff - 1
                self._mtp_persist_checkpoint_skipped_window(rid, int(seed_position))
                continue
            if persist_on:
                if self._mtp_persist_req_by_row.get(row) != rid:
                    # Fresh request or a slot reused by a different request: re-base
                    # this row's committed origin and drop its stale K/V (roll to 0).
                    self._mtp_persist_req_by_row[row] = rid
                    self._mtp_persist_base_pos_by_row[row] = int(seed_position)
                    self._mtp_persist_last_seed_by_row[row] = int(seed_position)
                    committed = 0
                else:
                    committed = self._mtp_persist_committed_len(row, int(seed_position))
                    if capacity is not None and committed + k_live > capacity:
                        # The row is full: restart it from this window (its history is dropped) instead of
                        # writing past the drafter cache.
                        self._mtp_persist_base_pos_by_row[row] = int(seed_position)
                        committed = 0
                # ``draft_batched`` writes ``k_live`` slots for every collected row.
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

        # The seeds in request-pool order, gathered by one fixed-shape program (see ``pool_seed_hidden``).
        source_rows = np.zeros((n,), dtype=np.int32)
        if seed_hidden_matrix is not None and all(isinstance(seed, (int, np.integer)) for _row, seed in seed_rows):
            # Rows of the step's hidden matrix (the runner's pooled drafts).
            matrix = seed_hidden_matrix
            for row, seed in seed_rows:
                source_rows[row] = int(seed)
        else:
            # Per-request seed arrays (and, never from the runner, matrix rows mixed with them): stack them.
            stacked = []
            for i, (row, seed) in enumerate(seed_rows):
                if seed_hidden_matrix is not None and isinstance(seed, (int, np.integer)):
                    stacked.append(jnp.asarray(seed_hidden_matrix)[int(seed)].reshape(-1))
                else:
                    stacked.append(jnp.asarray(seed).reshape(-1))
                source_rows[row] = i
            matrix = jnp.stack(stacked, axis=0)
        hidden_full = pool_seed_hidden(matrix, source_rows, collected_mask)

        cache_view, cache_metadata = self._drafter_cache_io()
        drafts_dev = self.drafter.draft_batched(
            # Host arrays: the drafter shapes the seeds and picks its cache window on the host, without a device read.
            seed_tokens=seed_tokens,
            seed_hidden=hidden_full,
            seed_positions=seed_positions,
            committed_lens=committed_lens,
            collected_mask=collected_mask,
            # The drafter compile-keys on k (unrolled recurrence); a schedule
            # contributes one compile per distinct k, warmed by
            # ``eSurgeRunner.compile`` so serving never JITs mid-flight.
            num_draft_tokens=k_live,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            logit_bias=self._drafter_sampling_processors()[0],
            allowed_token_ids_mask=self._drafter_sampling_processors()[1],
            bad_words_token_ids=self._drafter_sampling_processors()[2],
        )
        spec_out = pack_pooled_drafts(
            jnp.asarray(seed_tokens, dtype=jnp.int32),
            drafts_dev,
            jnp.asarray(output_rows, dtype=jnp.int32),
            num_rows=n,
            num_draft_tokens=int(self.num_draft_tokens),
        )
        record = getattr(self._runner, "record_spec_out", None)
        if callable(record):
            record(spec_out)
        return {"out": out, "drafts_dev": drafts_dev, "spec_out": spec_out, "active_reqs": active_reqs}

    def finish_batched_draft(self, handle: dict) -> dict[str, list[int]]:
        """Read back a batched draft dispatched by :meth:`begin_batched_draft`.

        Blocks on the device drafts (the only synchronous part of the batched
        draft) and maps each pool row back to its request id.

        Args:
            handle: The dict returned by :meth:`begin_batched_draft`.

        Returns:
            ``{req_id: [drafted token ids]}`` for every input seed.
        """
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
        """Whether the fused DRAFT-IN-VERIFY program can serve this drafter.

        The fused path folds the greedy verify argmax, the acceptance compare,
        and the ``k`` recursive MTP draft forwards into ONE compiled program
        (:meth:`~easydel.inference.speculative.Qwen3_5MTPDrafter.verify_draft_batched`),
        removing the separate drafter dispatch and one host round-trip per
        decode step. It subsumes the batched-draft path, so it honors BOTH
        escape hatches: ``EASYDEL_DISABLE_DRAFT_IN_VERIFY`` (fall back to the
        two-dispatch flow) and ``EASYDEL_DISABLE_BATCHED_DRAFT`` (fall all the
        way back to per-request drafting).

        Returns:
            ``True`` when the attached drafter exposes the fused program and no
            escape hatch is set. Per-request/per-step gating (greedy, backoff,
            recurrent replay, dynamic-K transitions) stays with the runner.
        """
        if self.drafter is None or self.num_draft_tokens <= 0:
            return False
        if flags.get_bool(flags.EASYDEL_DISABLE_DRAFT_IN_VERIFY):
            return False
        if flags.get_bool(flags.EASYDEL_DISABLE_BATCHED_DRAFT):
            return False
        if not bool(getattr(self.drafter, "supports_draft_in_verify", False)):
            return False
        if not callable(getattr(self.drafter, "verify_draft_batched", None)):
            return False
        if bool(getattr(self.drafter, "requires_target_kv_cache", False)):
            return False
        # The default fused projection is the raw shared LM head. Use the
        # split executor's authoritative contract, including model-owned hooks,
        # rather than a second list of attributes that can miss transforms.
        # An explicit projection override owns its postprocessing and remains
        # eligible; a hook returning None declares an identity transformation.
        if self.draft_in_verify_project_fn() is None:
            model = getattr(self._runner, "model", None)
            if resolve_lm_logit_postprocess(model) is not None:
                return False
        return True

    def draft_in_verify_project_fn(self) -> typing.Callable | None:
        """Traceable verify-projection override for the fused program.

        ``None`` (the default) lets the drafter project the verify rows through
        the shared LM head inside the fused program - the same
        ``apply_lm_head`` math :meth:`project_hidden_rows` runs on the
        two-dispatch path. Tests override this to inject a deterministic
        batch-invariant projection into BOTH paths. The returned callable must
        be STABLE (its identity keys the drafter's compile cache).

        Returns:
            A traceable ``[R, H] -> [R, V]`` callable, or ``None``.
        """
        return None

    def begin_draft_in_verify(
        self,
        entries: list[tuple[_SpecVerifyMetadata, int, int]],
        *,
        gathered_hidden: jax.Array,
        k_pad: int,
    ) -> dict | None:
        """Dispatch the fused verify+draft program WITHOUT blocking on it.

        Replaces the two-dispatch flow (standalone argmax program -> blocking
        argmax readback -> host acceptance -> :meth:`begin_batched_draft`) for
        the greedy batched path: acceptance moves INTO the compiled program, so
        the ``k`` MTP draft forwards are enqueued in the same dispatch as the
        verify projection and the step's only host sync
        (:meth:`finish_draft_in_verify`) returns argmaxes AND next-window
        drafts together.

        Host persist bookkeeping is split around the dispatch: row claims
        (``_mtp_persist_req_by_row``) happen here because freshness does not
        depend on the acceptance result, while a fresh row's committed-origin
        (``_mtp_persist_base_pos_by_row``) is only known after the program
        computes the accepted count, so it is recorded in
        :meth:`finish_draft_in_verify` from the read-back seed position. A
        reused row's stale base is dropped at claim time so an abort between
        the two phases can never make a later fallback path misread it.

        Args:
            entries: One ``(verify_meta, offset, count)`` per collected greedy
                request, where ``offset``/``count`` locate the request's verify
                rows inside ``gathered_hidden`` (the runner pre-pass layout).
            gathered_hidden: ``[R, H]`` gathered verify-row hidden states.
            k_pad: Verify-window width the gather stripe was padded to. The
                fused program is only engaged at steady state
                (``k_pad == live_num_draft_tokens``); the runner gates
                transitions to the fallback flow.

        Returns:
            An opaque handle for :meth:`finish_draft_in_verify`, or ``None``
            when the fused path cannot serve this window (the caller falls back
            to the two-dispatch flow with no state disturbed).
        """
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

        # Validation pass (no state mutation): any ineligible row falls the
        # whole window back to the two-dispatch flow.
        rows_by_entry: list[int] = []
        for meta, _off, _cnt in entries:
            rid = str(meta.request_id)
            if int(self._backoff_by_req.get(rid, 0)) > 0:
                return None
            if len(meta.buffer_draft_tokens) > int(k_pad):
                return None
            row = self._stable_drafter_row(rid, int(meta.req_idx)) if persist_on else int(meta.req_idx)
            if not (0 <= row < n):
                return None
            rows_by_entry.append(row)

        ensure = getattr(self.drafter, "ensure_batch_size", None)
        if callable(ensure):
            ensure(n)
        capacity = self._persisted_drafter_capacity(persist_on)

        row_offsets = np.zeros((n,), dtype=np.int32)
        draft_tokens = np.zeros((n, int(k_pad)), dtype=np.int32)
        draft_indices = np.zeros((n, int(k_pad)), dtype=np.int32)
        draft_counts = np.zeros((n,), dtype=np.int32)
        seed_pos_base = np.zeros((n,), dtype=np.int32)
        committed_base = np.zeros((n,), dtype=np.int32)
        fresh_mask = np.zeros((n,), dtype=bool)
        collected_mask = np.zeros((n,), dtype=bool)
        output_rows = np.full((n,), -1, dtype=np.int32)
        delta_row_pos = np.full((n,), -1, dtype=np.int32)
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
                    # A row this window could write past the drafter cache restarts from the window, as a fresh row.
                    fresh = capacity is not None and int(committed_base[row]) + len(drafts_row) + k_live > capacity
                if fresh:
                    # Fresh request, a slot reused by a different request, or a
                    # full row: claim the row, drop any stale base (so a fallback
                    # after an abort computes committed == 0 too), and roll to 0
                    # in-program. The base is re-recorded post-readback.
                    self._mtp_persist_req_by_row[row] = rid
                    self._mtp_persist_base_pos_by_row.pop(row, None)
                    self._mtp_persist_last_seed_by_row.pop(row, None)
                    self._mtp_persist_written_by_row.pop(row, None)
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
                np.asarray(delta_row_pos, dtype=np.int32),
                last_delta,
                host_payloads_replicated=getattr(self._runner.executor_manager, "host_payloads_replicated", None),
            )
            spec_delta: typing.Any = _gather_spec_delta(last_delta, delta_row_pos_dev)
        else:
            spec_delta = np.zeros((n,), dtype=np.int32)

        cache_view, cache_metadata = self._drafter_cache_io()
        last_bm = getattr(getattr(self._runner, "executor_manager", None), "last_batch_metadata", None)
        step_input_ids = (
            last_bm.effective_input_ids
            if (
                last_bm is not None
                and last_bm.packed_step_i32 is not None
                and last_bm.step_i32_layout is not None
                and last_bm.step_i32_layout.includes_tokens
            )
            else getattr(self._runner, "input_ids_buf", None)
        )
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
            input_ids=fixed_width_ids(step_input_ids, getattr(self._runner, "max_num_tokens", None)),
            draft_indices=draft_indices,
            spec_delta=spec_delta,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            logit_bias=self._drafter_sampling_processors()[0],
            allowed_token_ids_mask=self._drafter_sampling_processors()[1],
            bad_words_token_ids=self._drafter_sampling_processors()[2],
            project_fn=self.draft_in_verify_project_fn(),
        )
        record = getattr(self._runner, "record_spec_out", None)
        if callable(record):
            record(spec_out, replace=True)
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
        """Read back a fused verify+draft dispatched by :meth:`begin_draft_in_verify`.

        The step's single host sync: one ``jax.device_get`` over the argmax
        stripes and the packed emitted/accepted/draft result. Also records a
        fresh row's persist base (its committed-origin) from the accepted count -
        the deferred half of the bookkeeping
        :meth:`begin_draft_in_verify` could not do before acceptance was known.

        Args:
            handle: The dict returned by :meth:`begin_draft_in_verify`.

        Returns:
            ``{req_id: {"argmaxes": [count ints], "accepted": int,
            "known_len": int, "drafts": [k ints]}}`` - ``argmaxes`` matches the
            two-dispatch pre-pass slice for the request (its ``count`` verify
            rows), and ``known_len`` is ``start + real + accepted + 1`` (the
            emitted-through length the runner writes drafts after).
        """
        arg_np, packed, seed_pos_np = jax.device_get((handle["arg_mat"], handle["spec_out"], handle["seed_positions"]))
        arg_np = np.asarray(arg_np)
        packed_np = np.asarray(packed)
        seed_pos_np = np.asarray(seed_pos_np)
        k_live = int(handle["k_live"])
        k_packed = max(0, (int(packed_np.shape[1]) - 2) // 2)
        emitted, accepted, drafts = split_packed(packed_np, k_packed)
        self.last_spec_emitted = emitted
        self.last_spec_accepted = accepted
        self.last_spec_drafts = drafts
        persist_on = bool(handle["persist_on"])
        fresh = handle["fresh"]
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
                    # The in-program rollback already clamped this window to the
                    # written extent; re-base for any fully-accepted gap so the
                    # NEXT window's ``committed_base`` stays exact.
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
        """Update the adaptive drafter stop-loss after a verify window.

        Hybrid recurrent decode can keep alternate states for speculative
        tokens. Without that cache layout, low-acceptance
        prompts can spend more wallclock on MTP + verification than they save.
        This small gate is intentionally drafter-only: after a full rejection,
        skip a configurable number of future drafter calls and let normal
        eSurge decode advance the sequence.

        Args:
            req_id: Request identifier the verify window belonged to.
            accepted: Number of draft tokens accepted this window.
            num_drafts: Number of draft tokens that were verified.
        """
        if self.reject_backoff_steps <= 0 or num_drafts <= 0:
            return
        key = str(req_id)
        if int(accepted) <= 0:
            self._backoff_by_req[key] = int(self.reject_backoff_steps)
        else:
            self._backoff_by_req.pop(key, None)

    def recurrent_candidate_count(self) -> int:
        """Return per-request speculative recurrent candidate rows, if present."""
        if not getattr(self._runner, "spec_decode_recurrent_candidates", False):
            return 0
        try:
            from easydel.caching import HybridCache, KDACacheView, ParallelHybridCacheView, RecurrentCacheView
        except Exception:
            return 0
        cache = self._runner.executor_manager.kv_pages
        if not isinstance(cache, HybridCache):
            return 0
        base_slots = max(1, int(self._runner.max_num_reqs))
        for view in cache.views:
            if isinstance(view, KDACacheView):
                state = view.recurrent_state
                n_slots = int(getattr(state, "shape", (0,))[0]) if state is not None else 0
                if n_slots > base_slots:
                    return max(0, (n_slots - base_slots) // base_slots)
                continue
            rec = None
            if isinstance(view, RecurrentCacheView):
                rec = view
            elif isinstance(view, ParallelHybridCacheView) and view.recurrent is not None:
                rec = view.recurrent
            if rec is None:
                continue
            state = rec.conv_state if rec.conv_state is not None else rec.recurrent_state
            if isinstance(state, tuple):
                state = state[0] if state else None
            if state is None:
                continue
            n_slots = int(getattr(state, "shape", (0,))[0])
            if n_slots > base_slots:
                return max(0, (n_slots - base_slots) // base_slots)
        return 0

    def cache_has_recurrent_state(self) -> bool:
        """Whether the current eSurge cache contains recurrent/SSM rows (generic recurrent or KDA views)."""
        try:
            from easydel.caching import HybridCache, KDACacheView, ParallelHybridCacheView, RecurrentCacheView
        except Exception:
            return False
        cache = self._runner.executor_manager.kv_pages
        if not isinstance(cache, HybridCache):
            return False
        for view in cache.views:
            if isinstance(view, KDACacheView):
                # KDA layers keep a rolling recurrent row and short-conv windows; with speculative candidate rows the
                # accepted prefix is committed by a row copy, otherwise by snapshot + replay.
                return True
            if isinstance(view, RecurrentCacheView):
                return view.conv_state is not None or view.recurrent_state is not None
            if isinstance(view, ParallelHybridCacheView) and view.recurrent is not None:
                rec = view.recurrent
                return rec.conv_state is not None or rec.recurrent_state is not None
        return False

    def cache_replay_required(self) -> bool:
        """Pure paged-attention caches can ignore stale rejected draft KV rows.

        A future step overwrites rejected draft positions before those positions
        are admitted by ``context_lens``. Recurrent layers are different: their
        state is a single rolling row, so they need either candidate
        rows or an explicit replay from the pre-verify snapshot.
        """
        if self.rolls_back_cache:
            return True
        if not self.cache_has_recurrent_state():
            return False
        if int(getattr(self._runner, "recurrent_slot_group_size", 1) or 1) > 1:
            # Slot groups: the next step reads the accepted prefix's state by index (slot g + accepted drafts).
            return False
        return self.recurrent_candidate_count() <= 0

    def commit_recurrent_candidate_state(self, row_pos: int, prefix_len: int) -> bool:
        """Copy a speculative recurrent candidate row into the live recurrent row.

        Hybrid recurrent caches keep extra candidate rows holding the per-step
        prefix states produced during a fused speculative window. After
        verification settles on an accepted ``prefix_len``, this copies the
        matching candidate row (conv and recurrent state) into the request's
        live row via a cached JIT so the next decode step continues from the
        same state as non-speculative generation.

        Args:
            row_pos: Live recurrent row index of the request.
            prefix_len: Number of accepted prefix tokens (1-based selector into
                the candidate rows); must be in ``[1, candidate_count]``.

        Returns:
            ``True`` if the commit was performed; ``False`` when there are no
            candidate rows, ``prefix_len`` is out of range, the cache is not a
            ``HybridCache``, or ``row_pos`` is out of bounds.
        """
        candidate_count = self.recurrent_candidate_count()
        if candidate_count <= 0 or prefix_len <= 0 or prefix_len > candidate_count:
            return False
        try:
            from easydel.caching import HybridCache, KDACacheView, ParallelHybridCacheView, RecurrentCacheView
        except Exception:
            return False
        cache = self._runner.executor_manager.kv_pages
        if not isinstance(cache, HybridCache):
            return False

        base_slots = max(1, int(self._runner.max_num_reqs))
        row_pos = int(row_pos)
        if row_pos < 0 or row_pos >= base_slots:
            return False

        commit_fn = self._recurrent_commit_fn
        if commit_fn is None or int(self._recurrent_commit_candidate_count) != int(candidate_count):

            def _copy_candidate_row(arr: jax.Array | None, row: jax.Array, prefix: jax.Array) -> jax.Array | None:
                """Copy one speculative candidate row into its live destination row."""
                if arr is None:
                    return None
                n_slots = int(arr.shape[0])
                # Prefix-major candidate layout: base + prefix * base_slots + slot.
                candidate_row = base_slots + (prefix - 1) * base_slots + row
                safe_dst = jnp.clip(row, 0, n_slots - 1)
                safe_src = jnp.clip(candidate_row, 0, n_slots - 1)
                valid = (row >= 0) & (row < n_slots) & (prefix > 0) & (prefix <= int(candidate_count))
                valid = valid & (candidate_row >= 0) & (candidate_row < n_slots)
                return jax.lax.cond(
                    valid,
                    lambda x: x.at[safe_dst].set(x[safe_src]),
                    lambda x: x,
                    arr,
                )

            @jax.jit
            def _commit(cache_in: HybridCache, row: jax.Array, prefix: jax.Array) -> HybridCache:
                """JIT-compiled commit copying candidate states across cache views."""
                new_views = list(cache_in.views)
                for idx, view in enumerate(new_views):
                    if isinstance(view, KDACacheView):
                        new_views[idx] = view.update_kda_states(
                            new_q_conv_state=_copy_candidate_row(view.q_conv_state, row, prefix),
                            new_k_conv_state=_copy_candidate_row(view.k_conv_state, row, prefix),
                            new_v_conv_state=_copy_candidate_row(view.v_conv_state, row, prefix),
                            new_recurrent_state=_copy_candidate_row(view.recurrent_state, row, prefix),
                        )
                        continue
                    rec = None
                    parallel_view = None
                    if isinstance(view, RecurrentCacheView):
                        rec = view
                    elif isinstance(view, ParallelHybridCacheView) and view.recurrent is not None:
                        rec = view.recurrent
                        parallel_view = view
                    if rec is None:
                        continue
                    new_conv = (
                        tuple(_copy_candidate_row(buf, row, prefix) for buf in rec.conv_state)
                        if isinstance(rec.conv_state, tuple)
                        else _copy_candidate_row(rec.conv_state, row, prefix)
                    )
                    new_rec = _copy_candidate_row(rec.recurrent_state, row, prefix)
                    updated_rec = rec.replace(conv_state=new_conv, recurrent_state=new_rec)
                    if parallel_view is not None:
                        new_views[idx] = parallel_view.replace(
                            recurrent=updated_rec,
                            conv_state=new_conv,
                            recurrent_state=new_rec,
                        )
                    else:
                        new_views[idx] = updated_rec
                return HybridCache(views=new_views)

            commit_fn = _commit
            self._recurrent_commit_fn = commit_fn
            self._recurrent_commit_candidate_count = int(candidate_count)

        row_arr = jnp.asarray(row_pos, dtype=jnp.int32)
        prefix_arr = jnp.asarray(int(prefix_len), dtype=jnp.int32)
        self._runner.executor_manager.kv_pages = commit_fn(cache, row_arr, prefix_arr)
        return True

    def queue_or_commit_recurrent_candidate_state(
        self,
        *,
        req_id: str,
        row_pos: int,
        prefix_len: int,
        defer: bool,
    ) -> bool:
        """Make the live recurrent row match the accepted speculative prefix.

        Qwen3.5/Next recurrent layers may execute a verify window through a
        fast multi-token ragged GDN path, while normal greedy decode advances
        the state one token at a time. The speculative candidate rows are the
        single-step prefix states; commit one after every verify window, not
        only on rejection, so the next decode step starts from the same state
        as non-speculative generation.

        Args:
            req_id: Request identifier the commit applies to.
            row_pos: Live recurrent row index of the request.
            prefix_len: Number of accepted prefix tokens (1-based candidate-row
                selector); must be in ``[1, candidate_count]``.
            defer: When True, queue the commit (applied inside the next compiled
                step via ``spec_recurrent_commit_cpu``); when False, commit
                immediately on the host.

        Returns:
            ``True`` if the commit was queued or performed; ``False`` when there
            are no candidate rows or ``prefix_len`` is out of range.
        """
        candidate_count = self.recurrent_candidate_count()
        prefix_len = int(prefix_len)
        if candidate_count <= 0 or prefix_len <= 0 or prefix_len > candidate_count:
            return False
        if defer:
            self._runner.queue_speculative_recurrent_commit(str(req_id), prefix_len)
            return True
        return self.commit_recurrent_candidate_state(
            row_pos=int(row_pos),
            prefix_len=prefix_len,
        )

    def _commit_compressed_window_without_replay(
        self,
        *,
        pre_step_kv_pages: typing.Any,
        commit_scheduled_list: list[int],
        recurrent_slot_indices_cpu: np.ndarray | None,
    ) -> bool:
        """Replay-free rollback of a traced compressed-window cache (DeepSeek-V4 / V4.1 DSpark).

        Rebuilds only the per-stream state (rejected ring slots, ``cache_position``, open-group compressor state)
        from the pre-verify snapshot and the verify-time projection traces, with no model forward. Returns ``False``
        (caller replays) unless the cache is traced and every window row fits the trace and the ring.
        """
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
        for row in range(len(commit_scheduled_list)):
            slot = int(recurrent_slot_indices_cpu[row])
            if 0 <= slot < batch:
                committed[slot] = int(commit_scheduled_list[row])
        pre = _restore_compressed_window(live, pre_step_kv_pages, copy=False)
        # Verify widths straight from the cache (every view, one fused reduction, one scalar readback): a rolled-back
        # row is exact only when its window fits the ring and the projection trace; otherwise the caller replays.
        live_positions = [lv.cache_position for lv in live.views if lv is not None]
        pre_positions = [pv.cache_position for pv in pre.views if pv is not None]
        committed_device = jnp.asarray(committed)
        if bool(_window_exceeds_limit(live_positions, pre_positions, committed_device, int(limit))):
            return False
        self._runner.executor_manager.kv_pages = commit_speculative_window(live, pre, committed_device)
        self.num_replay_free_commits += 1
        return True

    def commit_cache_replay(
        self,
        *,
        pre_step_kv_pages: typing.Any,
        commit_scheduled_list: list[int],
        window_row_indices: np.ndarray,
        recurrent_slot_indices_cpu: np.ndarray | None,
        num_tokens_static_original: int,
        padded_num_reqs: int,
        token_ids_window_cpu: np.ndarray,
        num_computed_tokens_window_cpu: np.ndarray,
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
    ) -> None:
        """Replay the executor step over the committed speculative prefix.

        Restores the pre-step KV pages snapshot and re-runs the model step with
        ``commit_scheduled_list`` token counts per row, which results in the
        cache being advanced exactly through the accepted speculative prefix.
        Used by the recurrent speculative path when the cache does not have
        candidate rows and must be replayed.

        Args:
            pre_step_kv_pages: KV pages snapshot taken before the speculative
                forward pass was launched.
            commit_scheduled_list: Per-row token counts to feed back into the
                replay step (length matches the active window).
            window_row_indices: Window-local row indices for the active rows.
            num_tokens_static_original: Token bucket size used on the original
                forward pass; bounds the replay bucket.
            padded_num_reqs: Request bucket size used on the original step.
            token_ids_window_cpu, num_computed_tokens_window_cpu: Token and
                compute-progress CPU buffers shaped for the window.
            temperature_window_cpu, top_p_window_cpu, top_k_window_cpu,
            min_p_window_cpu, frequency_penalties_window_cpu,
            presence_penalties_window_cpu, repetition_penalties_window_cpu:
                Per-row sampling parameter CPU buffers.
            page_table_window_cpu: KV-cache page-table block ids for the
                active window.
            page_table_window_version: Optional page-table cache version, or
                ``None`` for packed/sparse layouts that cannot be cached.
            mrope_position_ids_cpu, prefill_embeds_cpu, prefill_embeds_mask_cpu,
            visual_pos_masks_cpu, deepstack_visual_embeds_cpu: VLM helper
                buffers; passed through to the replay step.
        """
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
        if self.rolls_back_cache:
            # Per-slot compressed-window caches advance a slot's columns in blocks sized from the bucket (one slot's
            # share, ``ceil(bucket / slots)``). The verify bucket's share covers each row's 1 + k verify columns, so
            # it also covers every row's committed prefix and the replay runs one narrow block step. Re-bucketing to
            # the smallest fitting bucket shrinks the share below the longest committed row and forces the wide
            # bucket-wide block instead (measured on DeepSeek-V4-Flash cc=8: replay 205 ms in bucket 32 vs verify 117).
            num_tokens_static = int(num_tokens_static_original)
        else:
            idx = bisect_left(self._runner.num_tokens_paddings, total_commit)
            if idx >= len(self._runner.num_tokens_paddings):
                idx = len(self._runner.num_tokens_paddings) - 1
            num_tokens_static = int(self._runner.num_tokens_paddings[idx])
            if num_tokens_static > int(num_tokens_static_original):
                num_tokens_static = int(num_tokens_static_original)

        commit_scheduled_full_cpu = self._runner.scheduled_token_counts_cpu.copy()
        commit_scheduled_full_cpu.fill(0)
        commit_scheduled_full_cpu[: len(commit_scheduled_list)] = np.asarray(commit_scheduled_list, dtype=np.int32)

        commit_req_num_tokens = np.asarray(num_computed_tokens_window_cpu).copy()
        for i, n in enumerate(commit_scheduled_list):
            commit_req_num_tokens[i] = int(num_computed_tokens_window_cpu[i]) + int(n) + 1

        self._runner.executor_manager.execute(
            num_tokens=num_tokens_static,
            scheduled_full_cpu=commit_scheduled_full_cpu,
            cache_group_inputs=self._runner.cache_group_inputs_for_execute(
                window_row_indices_cpu=window_row_indices,
                num_computed_tokens_cpu=num_computed_tokens_window_cpu,
            ),
            model_side_inputs_cpu=self._runner.side_inputs_for_execute(
                token_ids_cpu=token_ids_window_cpu,
                num_computed_tokens_cpu=num_computed_tokens_window_cpu,
                scheduled_full_cpu=commit_scheduled_full_cpu,
                window_row_indices_cpu=window_row_indices,
                num_tokens_static=num_tokens_static,
            ),
            req_num_tokens_full_cpu=commit_req_num_tokens,
            active_mask_full_cpu=self._runner.active_request_mask_cpu,
            window_row_indices_cpu=window_row_indices,
            recurrent_slot_indices_cpu=recurrent_slot_indices_cpu,
            input_ids_buf=self._runner.input_ids_buf,
            position_ids_buf=self._runner.position_ids_buf,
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
            page_table_version=page_table_window_version,
            mrope_position_ids_cpu=mrope_position_ids_cpu,
            prefill_embeds_cpu=prefill_embeds_cpu,
            prefill_embeds_mask_cpu=prefill_embeds_mask_cpu,
            visual_pos_masks_cpu=visual_pos_masks_cpu,
            deepstack_visual_embeds_cpu=deepstack_visual_embeds_cpu,
            wait_for_outputs=True,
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
        token_ids_window_cpu,
        temperature_window_cpu,
        top_p_window_cpu,
        top_k_window_cpu,
        min_p_window_cpu,
        frequency_penalties_window_cpu,
        presence_penalties_window_cpu,
        repetition_penalties_window_cpu,
        page_table_window_cpu,
        page_table_window_version,
        mrope_position_ids_cpu,
        prefill_embeds_cpu,
        prefill_embeds_mask_cpu,
        visual_pos_masks_cpu,
        deepstack_visual_embeds_cpu,
    ) -> tuple[int, jax.Array]:
        """Execute a one-row suffix forward pass and return the sampled token + hidden row.

        Used by speculative decoding after a rejected prefix to re-sample
        the corrective token at the rejection boundary without touching
        any other window row.
        """
        suffix_timer_start = time.time()
        suffix_scheduled = self._runner.scheduled_token_counts_cpu.copy()
        suffix_scheduled.fill(0)
        suffix_scheduled[int(row_pos)] = int(suffix_len)

        suffix_active = self._runner.active_request_mask_cpu.copy()
        suffix_active.fill(False)
        suffix_active[int(row_pos)] = True

        suffix_num_computed = np.asarray(num_computed_tokens_window_cpu).copy()
        suffix_num_computed[int(row_pos)] = int(num_computed_tokens_window_cpu[int(row_pos)]) + int(start_len)

        suffix_req_num_tokens = np.asarray(num_computed_tokens_window_cpu).copy()
        suffix_req_num_tokens[int(row_pos)] = (
            int(num_computed_tokens_window_cpu[int(row_pos)]) + int(start_len) + int(suffix_len)
        )

        total_suffix = int(suffix_len)
        suffix_idx = bisect_left(self._runner.num_tokens_paddings, total_suffix)
        if suffix_idx >= len(self._runner.num_tokens_paddings):
            suffix_idx = len(self._runner.num_tokens_paddings) - 1
        suffix_num_tokens_static = int(self._runner.num_tokens_paddings[suffix_idx])

        out_tokens_suffix, _, _, _, hidden_suffix, _, _ = self._runner.executor_manager.execute(
            num_tokens=suffix_num_tokens_static,
            scheduled_full_cpu=suffix_scheduled,
            cache_group_inputs=self._runner.cache_group_inputs_for_execute(
                window_row_indices_cpu=window_row_indices_cpu,
                num_computed_tokens_cpu=suffix_num_computed,
            ),
            model_side_inputs_cpu=self._runner.side_inputs_for_execute(
                token_ids_cpu=token_ids_window_cpu,
                num_computed_tokens_cpu=suffix_num_computed,
                scheduled_full_cpu=suffix_scheduled,
                window_row_indices_cpu=window_row_indices_cpu,
                num_tokens_static=suffix_num_tokens_static,
            ),
            req_num_tokens_full_cpu=suffix_req_num_tokens,
            active_mask_full_cpu=suffix_active,
            window_row_indices_cpu=window_row_indices_cpu,
            recurrent_slot_indices_cpu=recurrent_slot_indices_cpu,
            input_ids_buf=self._runner.input_ids_buf,
            position_ids_buf=self._runner.position_ids_buf,
            padded_num_reqs=padded_num_reqs,
            token_ids_cpu=token_ids_window_cpu,
            num_computed_tokens_cpu=suffix_num_computed,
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
        suffix_token = int(np.asarray(out_tokens_suffix)[int(row_pos)])
        suffix_hidden = window_hidden_row(
            hidden_suffix,
            row_pos=int(row_pos),
            token_offset=0,
            token_index=max(0, int(suffix_len) - 1),
            total_window_tokens=int(suffix_len),
            padded_reqs=int(padded_num_reqs),
            output_layout=self._runner.executor_manager.hidden_state_layout(
                hidden_suffix, num_tokens=suffix_num_tokens_static, padded_num_reqs=int(padded_num_reqs)
            ),
        )
        self._runner.record_speculative_execution_time(suffix=time.time() - suffix_timer_start)
        return suffix_token, suffix_hidden

    def _slots_for_replay_row(self, row_pos: int, recurrent_slot_indices_cpu: typing.Any) -> list[int]:
        """Resolve the physical recurrent/compressed-window cache slot(s) owned by ``row_pos``."""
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
        token_ids_window_cpu,
        temperature_window_cpu,
        top_p_window_cpu,
        top_k_window_cpu,
        min_p_window_cpu,
        frequency_penalties_window_cpu,
        presence_penalties_window_cpu,
        repetition_penalties_window_cpu,
        page_table_window_cpu,
        page_table_window_version,
        mrope_position_ids_cpu,
        prefill_embeds_cpu,
        prefill_embeds_mask_cpu,
        visual_pos_masks_cpu,
        deepstack_visual_embeds_cpu,
        window_token_offsets,
        total_scheduled,
        rng_after_verify,
    ) -> tuple[int, jax.Array]:
        """Replay the accepted speculative prefix in one fused forward pass.

        Restores the pre-spec KV snapshot, then re-runs the row with
        ``prefix_len`` scheduled tokens so the cache is advanced exactly
        through the accepted positions before the next decode step.
        """
        replay_timer_start = time.time()
        if pre_step_kv_pages is None:
            raise RuntimeError("Speculative replay requires a pre-step KV snapshot.")
        replay_scheduled = self._runner.scheduled_token_counts_cpu.copy()
        replay_scheduled.fill(0)
        replay_scheduled[int(row_pos)] = int(prefix_len)

        replay_active = self._runner.active_request_mask_cpu.copy()
        replay_active.fill(False)
        replay_active[int(row_pos)] = True

        replay_req_num_tokens = np.asarray(num_computed_tokens_window_cpu).copy()
        replay_req_num_tokens[int(row_pos)] = int(num_computed_tokens_window_cpu[int(row_pos)]) + int(prefix_len)

        replay_slots = self._slots_for_replay_row(int(row_pos), recurrent_slot_indices_cpu)
        self._runner.executor_manager.kv_pages = _restore_recurrent_state_for_slots(
            self._runner.executor_manager.kv_pages,
            pre_step_kv_pages,
            replay_slots,
            host_payloads_replicated=getattr(self._runner.executor_manager, "host_payloads_replicated", None),
        )
        out_tokens_replay, _, _, _, hidden_replay, _, _ = self._runner.executor_manager.execute(
            num_tokens=num_tokens_static,
            scheduled_full_cpu=replay_scheduled,
            cache_group_inputs=self._runner.cache_group_inputs_for_execute(
                window_row_indices_cpu=window_row_indices_cpu,
                num_computed_tokens_cpu=num_computed_tokens_window_cpu,
            ),
            model_side_inputs_cpu=self._runner.side_inputs_for_execute(
                token_ids_cpu=token_ids_window_cpu,
                num_computed_tokens_cpu=num_computed_tokens_window_cpu,
                scheduled_full_cpu=replay_scheduled,
                window_row_indices_cpu=window_row_indices_cpu,
                num_tokens_static=num_tokens_static,
            ),
            req_num_tokens_full_cpu=replay_req_num_tokens,
            active_mask_full_cpu=replay_active,
            window_row_indices_cpu=window_row_indices_cpu,
            recurrent_slot_indices_cpu=recurrent_slot_indices_cpu,
            input_ids_buf=self._runner.input_ids_buf,
            position_ids_buf=self._runner.position_ids_buf,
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
            page_table_version=page_table_window_version,
            mrope_position_ids_cpu=mrope_position_ids_cpu,
            prefill_embeds_cpu=prefill_embeds_cpu,
            prefill_embeds_mask_cpu=prefill_embeds_mask_cpu,
            visual_pos_masks_cpu=visual_pos_masks_cpu,
            deepstack_visual_embeds_cpu=deepstack_visual_embeds_cpu,
            wait_for_outputs=True,
        )
        replay_token = int(np.asarray(out_tokens_replay)[int(row_pos)])
        # Only this row is active in the replay. Its prefix is packed from
        # token zero, not at its offset in the original multi-row verify window.
        replay_hidden = window_hidden_row(
            hidden_replay,
            row_pos=int(row_pos),
            token_offset=0,
            token_index=int(prefix_len) - 1,
            total_window_tokens=int(prefix_len),
            padded_reqs=int(padded_num_reqs),
            output_layout=self._runner.executor_manager.hidden_state_layout(
                hidden_replay, num_tokens=int(num_tokens_static), padded_num_reqs=int(padded_num_reqs)
            ),
        )
        if rng_after_verify is not None:
            self._runner.executor_manager.rng_key = rng_after_verify
        self._runner.record_speculative_execution_time(replay=time.time() - replay_timer_start)
        return replay_token, replay_hidden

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
        token_ids_window_cpu,
        temperature_window_cpu,
        top_p_window_cpu,
        top_k_window_cpu,
        min_p_window_cpu,
        frequency_penalties_window_cpu,
        presence_penalties_window_cpu,
        repetition_penalties_window_cpu,
        page_table_window_cpu,
        page_table_window_version,
        mrope_position_ids_cpu,
        prefill_embeds_cpu,
        prefill_embeds_mask_cpu,
        visual_pos_masks_cpu,
        deepstack_visual_embeds_cpu,
        rng_after_verify,
    ) -> tuple[int, jax.Array]:
        """Replay an accepted speculative prefix one token at a time.

        Used when the model has recurrent layers that cannot be replayed
        in a single fused window (no candidate-row cache available). Runs
        ``prefix_len`` single-token decode steps on top of the pre-spec
        KV snapshot to advance recurrent state exactly to the boundary.
        """
        replay_timer_start = time.time()
        if pre_step_kv_pages is None:
            raise RuntimeError("Speculative sequential replay requires a pre-step KV snapshot.")
        prefix_len = int(prefix_len)
        if prefix_len <= 0:
            raise ValueError("prefix_len must be positive for speculative sequential replay.")

        replay_slots = self._slots_for_replay_row(int(row_pos), recurrent_slot_indices_cpu)
        self._runner.executor_manager.kv_pages = _restore_recurrent_state_for_slots(
            self._runner.executor_manager.kv_pages,
            pre_step_kv_pages,
            replay_slots,
            host_payloads_replicated=getattr(self._runner.executor_manager, "host_payloads_replicated", None),
        )
        replay_scheduled = self._runner.scheduled_token_counts_cpu.copy()
        replay_active = self._runner.active_request_mask_cpu.copy()
        replay_num_computed = np.asarray(num_computed_tokens_window_cpu).copy()
        replay_req_num_tokens = np.asarray(num_computed_tokens_window_cpu).copy()
        one_token_idx = bisect_left(self._runner.num_tokens_paddings, 1)
        if one_token_idx >= len(self._runner.num_tokens_paddings):
            one_token_idx = len(self._runner.num_tokens_paddings) - 1
        one_token_static = int(self._runner.num_tokens_paddings[one_token_idx])

        replay_token = 0
        replay_hidden = None
        for step_idx in range(prefix_len):
            replay_scheduled.fill(0)
            replay_scheduled[int(row_pos)] = 1
            replay_active.fill(False)
            replay_active[int(row_pos)] = True
            replay_num_computed[int(row_pos)] = int(num_computed_tokens_window_cpu[int(row_pos)]) + int(step_idx)
            replay_req_num_tokens[int(row_pos)] = int(num_computed_tokens_window_cpu[int(row_pos)]) + int(step_idx) + 1

            out_tokens_replay, _, _, _, hidden_replay, _, _ = self._runner.executor_manager.execute(
                num_tokens=one_token_static,
                scheduled_full_cpu=replay_scheduled,
                cache_group_inputs=self._runner.cache_group_inputs_for_execute(
                    window_row_indices_cpu=window_row_indices_cpu,
                    num_computed_tokens_cpu=replay_num_computed,
                ),
                model_side_inputs_cpu=self._runner.side_inputs_for_execute(
                    token_ids_cpu=token_ids_window_cpu,
                    num_computed_tokens_cpu=replay_num_computed,
                    scheduled_full_cpu=replay_scheduled,
                    window_row_indices_cpu=window_row_indices_cpu,
                    num_tokens_static=one_token_static,
                ),
                req_num_tokens_full_cpu=replay_req_num_tokens,
                active_mask_full_cpu=replay_active,
                window_row_indices_cpu=window_row_indices_cpu,
                recurrent_slot_indices_cpu=recurrent_slot_indices_cpu,
                input_ids_buf=self._runner.input_ids_buf,
                position_ids_buf=self._runner.position_ids_buf,
                padded_num_reqs=padded_num_reqs,
                token_ids_cpu=token_ids_window_cpu,
                num_computed_tokens_cpu=replay_num_computed,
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
            replay_token = int(np.asarray(out_tokens_replay)[int(row_pos)])
            replay_hidden = window_hidden_row(
                hidden_replay,
                row_pos=int(row_pos),
                token_offset=0,
                token_index=0,
                total_window_tokens=1,
                padded_reqs=int(padded_num_reqs),
                output_layout=self._runner.executor_manager.hidden_state_layout(
                    hidden_replay, num_tokens=one_token_static, padded_num_reqs=int(padded_num_reqs)
                ),
            )

        if rng_after_verify is not None:
            self._runner.executor_manager.rng_key = rng_after_verify
        self._runner.record_speculative_execution_time(replay=time.time() - replay_timer_start)
        if replay_hidden is None:
            raise RuntimeError("Speculative sequential replay did not produce hidden state.")
        return replay_token, replay_hidden
