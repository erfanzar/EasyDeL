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

"""Residual short causal convolutions (static depthwise and dynamic per-head taps).

Provides reusable float32 short causal convolution modules with variance-scaled
residual connections, packed-sequence segment isolation, sequence-parallel
``lax.ppermute`` boundary halo exchange, and rolling cache-state updates across:

- Uncached training / prefill (``cache_view is None``) with length-preserving
  SP halo shifts.
- Native :class:`~easydel.caching.ParallelHybridCacheView` and
  :class:`~easydel.caching.RecurrentCacheView` in both dense ``generate()`` mode
  and eSurge packed continuous-batching mode (``RaggedPagesMetadata`` with
  per-slot state pooling via ``recurrent_state_indices``).
- Legacy :class:`~easydel.caching.ConvKVCacheView` (backward-compatible fallback).

Exports:
- :class:`ResidualShortConvolution`: static float32 depthwise causal 1-D
  convolution returning ``(conv(x) + x) / sqrt(K + 1)``.
- :class:`DynamicResidualShortConvolution`: combines static per-channel taps
  with input-conditioned per-head dynamic taps returning
  ``(conv(x) + x) / sqrt(2 * K + 1)``.
"""

from __future__ import annotations

import math
import typing as tp

import jax
import spectrax as spx
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from jaxtyping import Array, Bool, Float, Int
from spectrax import nn

from easydel.axis import resolve_attention_data_parallel_axis
from easydel.infra.sequence_packing import (
    causal_depthwise_conv1d_sp,
    exchange_sp_left_halo,
    resolve_sp_halo_context,
)
from easydel.infra.sharding import inference_mode_single_token_rows, mesh_axis_size

from ..linears import ColumnParallelLinear

if tp.TYPE_CHECKING:
    from easydel.caching import ConvKVCacheView, ParallelHybridCacheView, RaggedPagesMetadata, RecurrentCacheView
    from easydel.infra.base_config import EasyDeLBaseConfig

    ShortConvCacheView = ParallelHybridCacheView | RecurrentCacheView | ConvKVCacheView

__all__ = (
    "DynamicResidualShortConvolution",
    "ResidualShortConvolution",
)


def _create_ragged_conv_op(config: EasyDeLBaseConfig | None = None) -> tp.Any:
    """Instantiate the registered ``ragged_causal_conv1d`` operation without eager import cycles.

    Exposing this ``BaseOperation`` attribute on the short-conv modules lets
    ``operation_cache.py`` auto-discover ``RecurrentCacheView`` alongside the
    layer's attention op and allocate ``ParallelHybridCacheView`` automatically,
    while adding zero parameter/state leaves to ``GraphDef`` / ``State``.
    """
    from easydel.operations import OperationMetadata, OperationRegistry
    from easydel.operations.kernels import RaggedCausalConv1D  # noqa: F401

    if config is not None:
        metadata = OperationMetadata.from_config(config)
    else:
        mesh = spx.get_incontext_mesh(raise_error=False)
        if mesh is None:
            phys = jax.interpreters.pxla.thread_resources.env.physical_mesh
            mesh = None if getattr(phys, "empty", True) else phys
        metadata = OperationMetadata(runtime_dtype=jnp.float32, _stored_mesh=mesh)
    return OperationRegistry.create("ragged_causal_conv1d", metadata)


def _apply_conv_mask(hidden_states_fp32: Array, conv_mask: Array | None) -> Array:
    """Zero out padded token positions prior to causal convolution."""
    if conv_mask is None:
        return hidden_states_fp32
    return hidden_states_fp32 * conv_mask[:, :, None].astype(hidden_states_fp32.dtype)


def _extract_recurrent_view(cache_view: tp.Any) -> tp.Any:
    """Return the underlying ``RecurrentCacheView`` from a ``ParallelHybridCacheView`` or bare view."""
    if hasattr(cache_view, "recurrent") and hasattr(cache_view, "transformer"):
        return cache_view.recurrent
    return cache_view


def _resolve_conv_slice(rec_view: tp.Any, conv_idx: int, hidden_size: int, conv_state: Array) -> tuple[int, int]:
    """Resolve channel ``(start, end)`` inside ``rec_view.conv_state`` for ``conv_idx``."""
    rec_meta = getattr(rec_view, "metadata", None)
    conv_slices = getattr(rec_meta, "conv_slices", None)
    if conv_slices is not None:
        start, end = conv_slices[conv_idx]
        start_i, end_i = int(start), int(end)
        if end_i - start_i != hidden_size:
            raise ValueError(
                f"RecurrentCacheView conv_slices[{conv_idx}]=({start_i}, {end_i}) width ({end_i - start_i}) "
                f"does not match hidden_size ({hidden_size})."
            )
        return start_i, end_i
    if int(conv_state.shape[1]) == hidden_size and conv_idx == 0:
        return 0, hidden_size
    raise ValueError(
        f"RecurrentCacheView metadata missing `conv_slices` for conv_idx={conv_idx} "
        f"(conv_state.shape={tuple(conv_state.shape)}, hidden_size={hidden_size})."
    )


def _is_packed_ragged_mode(cache_view: tp.Any, cache_metadata: tp.Any, batch_size: int) -> bool:
    """Return ``True`` when executing eSurge packed continuous-batching mode."""
    if cache_metadata is None:
        return False
    query_start_loc = getattr(cache_metadata, "query_start_loc", None)
    if query_start_loc is None:
        return False
    if getattr(cache_view, "is_ragged", False):
        return True
    has_num_seqs = getattr(cache_metadata, "num_seqs", None) is not None
    has_dist = getattr(cache_metadata, "request_distribution", None) is not None
    rank_major = getattr(query_start_loc, "ndim", 0) == 2
    return (batch_size == 1 or rank_major) and (has_num_seqs or has_dist)


def _fix_query_start_loc(query_start_loc: Array, num_valid_seqs: Array) -> Array:
    """Clamp trailing padding entries of ``query_start_loc`` to ``query_start_loc[num_valid_seqs]``."""
    num_valid = jnp.clip(num_valid_seqs, 0, int(query_start_loc.shape[0]) - 1)
    last_valid_loc = query_start_loc[num_valid]
    valid_loc_mask = jnp.arange(int(query_start_loc.shape[0]), dtype=jnp.int32) <= num_valid
    return jnp.where(valid_loc_mask, query_start_loc, last_valid_loc)


def _unpack_packed_metadata_1d(
    query_start_loc: Array,
    num_seqs: Array | None,
    request_distribution: Array | None,
    recurrent_state_indices: Array | None,
) -> tuple[Array, Array, Array]:
    """Normalize 1-D packed metadata into ``(qsl, state_indices, distribution)``."""
    qsl = jnp.asarray(query_start_loc, dtype=jnp.int32).reshape(-1)
    max_reqs = int(qsl.shape[0]) - 1
    if request_distribution is not None:
        dist = jnp.asarray(request_distribution, dtype=jnp.int32).reshape(-1)[:3]
    elif num_seqs is not None:
        n_reqs = jnp.asarray(num_seqs, dtype=jnp.int32).reshape(-1)[0]
        dist = jnp.stack([jnp.int32(0), jnp.int32(0), n_reqs])
    else:
        dist = jnp.array([0, 0, max_reqs], dtype=jnp.int32)

    if recurrent_state_indices is not None:
        state_indices = jnp.asarray(recurrent_state_indices, dtype=jnp.int32).reshape(-1)[:max_reqs]
    else:
        state_indices = jnp.arange(max_reqs, dtype=jnp.int32)
    return qsl, state_indices, dist


def _update_packed_conv_state_pool(
    x_2d: Array,
    state_i: Array,
    gathered_state: Array,
    eff_qsl: Array,
    lengths: Array,
    state_indices: Array,
    num_valid_seqs: Array,
    k: int,
) -> Array:
    """Update active request slots in ``state_i`` ``[num_pool_slots, C_i, K]`` without touching inactive slots."""
    num_tokens, dim = x_2d.shape
    num_pool_slots = int(state_i.shape[0])
    max_reqs = int(state_indices.shape[0])

    q_end = eff_qsl[1:]
    r_grid = jnp.arange(max_reqs, dtype=jnp.int32)[:, None]
    j_grid = jnp.arange(k, dtype=jnp.int32)[None, :]
    is_from_old = (lengths[:, None] + j_grid) < k

    idx_old = jnp.where(is_from_old, lengths[:, None] + j_grid, 0)
    idx_x = jnp.clip(q_end[:, None] - k + j_grid, 0, max(int(num_tokens) - 1, 0))

    hist_part = gathered_state[r_grid, :, idx_old]  # (max_reqs, k, dim)
    x_part = x_2d[idx_x.reshape(-1)].reshape(max_reqs, k, dim)
    new_state = jnp.where(is_from_old[..., None], hist_part, x_part.astype(hist_part.dtype))
    new_state = new_state.transpose(0, 2, 1).astype(state_i.dtype)  # (max_reqs, dim, k)

    live_req = (
        (jnp.arange(max_reqs, dtype=jnp.int32) < num_valid_seqs)
        & (lengths > 0)
        & (state_indices >= 0)
        & (state_indices < num_pool_slots)
    )
    write_slots = jnp.where(live_req, state_indices, num_pool_slots)
    return state_i.at[write_slots].set(new_state, mode="drop", wrap_negative_indices=False)


def _dense_recurrent_conv_context(
    state_i: Array,
    masked_x: Array,
    k: int,
) -> tuple[Array, Array]:
    """Build dense ``context`` ``[B, K - 1 + L, C_i]`` and updated rolling ``new_state_i`` ``[B, C_i, K]``."""
    seq_len = int(masked_x.shape[1])
    if int(state_i.shape[-1]) != k:
        raise ValueError(
            f"RecurrentCacheView conv_state trailing width ({state_i.shape[-1]}) does not match conv_kernel_size ({k})."
        )
    history = state_i[:, :, 1:].transpose(0, 2, 1).astype(jnp.float32)  # (B, K - 1, C_i)
    context = jnp.concatenate([history, masked_x], axis=1)
    if seq_len >= k:
        new_state_i = masked_x[:, -k:, :].transpose(0, 2, 1)
    else:
        new_state_i = jnp.concatenate([state_i[:, :, seq_len:], masked_x.transpose(0, 2, 1)], axis=-1)
    return context, new_state_i.astype(state_i.dtype)


def _meshless_operation_metadata(metadata: tp.Any) -> tp.Any:
    """Return a meshless copy of ``OperationMetadata`` for calls executed inside ``shard_map``."""
    from easydel.operations import OperationMetadata

    return OperationMetadata(
        runtime_dtype=metadata.runtime_dtype,
        runtime_softmax_dtype=metadata.runtime_softmax_dtype,
        sequence_axis_name=metadata.sequence_axis_name,
        platform=metadata.platform,
        backend=metadata.backend,
        axis_policy=metadata.axis_policy,
        operation_configs=metadata.operation_configs,
        _stored_mesh=None,
    )


def _resolve_short_conv_decode_op(config: EasyDeLBaseConfig | None, *, meshless: bool = False) -> tp.Any | None:
    """Resolve the registered ``ragged_short_conv_decode`` op, or ``None`` if unavailable."""
    import easydel.operations.kernels  # noqa: F401
    from easydel.operations import OperationRegistry, resolve_operation

    if "ragged_short_conv_decode" not in OperationRegistry.list_implementations():
        return None
    op = resolve_operation("ragged_short_conv_decode", config, runtime_dtype=jnp.float32)
    if meshless and getattr(getattr(op, "metadata", None), "mesh", None) is not None:
        return OperationRegistry.create("ragged_short_conv_decode", _meshless_operation_metadata(op.metadata))
    return op


def _axis_names(entry: tp.Any) -> tuple[str, ...]:
    """Normalize a ``PartitionSpec`` axis entry into a tuple of mesh axis names."""
    if entry is None:
        return ()
    return (entry,) if isinstance(entry, str) else tuple(entry)


def _read_conv_buffer(
    rec_view: tp.Any,
    conv_idx: int,
    hidden_size: int,
    conv_state: Array | tuple[Array, ...],
) -> tuple[Array, tuple[int, int] | None]:
    """Extract buffer ``conv_idx`` from either a multi-buffer tuple or a legacy packed ``conv_state``."""
    if isinstance(conv_state, tuple):
        if conv_idx < 0 or conv_idx >= len(conv_state):
            raise IndexError(f"conv_idx={conv_idx} out of range for {len(conv_state)}-buffer conv_state tuple.")
        state_i = conv_state[conv_idx]
        if int(state_i.shape[1]) != hidden_size:
            raise ValueError(
                f"RecurrentCacheView conv_state[{conv_idx}] channel width ({state_i.shape[1]}) "
                f"does not match hidden_size ({hidden_size})."
            )
        return state_i, None
    start, end = _resolve_conv_slice(rec_view, conv_idx, hidden_size, conv_state)
    return conv_state[:, start:end, :], (start, end)


def _write_conv_buffer(
    cache_view: tp.Any,
    conv_state: Array | tuple[Array, ...],
    conv_idx: int,
    new_state_i: Array,
    slice_bounds: tuple[int, int] | None,
) -> tp.Any:
    """Write updated ``new_state_i`` back into a multi-buffer tuple or legacy packed ``conv_state``."""
    if isinstance(conv_state, tuple):
        updated = list(conv_state)
        updated[conv_idx] = new_state_i.astype(conv_state[conv_idx].dtype)
        return cache_view.replace(conv_state=tuple(updated))
    assert slice_bounds is not None
    start, end = slice_bounds
    updated_conv_state = conv_state.at[:, start:end, :].set(new_state_i.astype(conv_state.dtype))
    return cache_view.replace(conv_state=updated_conv_state)


def _build_decode_token_slots(
    qsl: Array,
    state_indices: Array,
    dist: Array,
    num_tokens: int,
    num_pool_slots: int,
) -> tuple[Array, Array]:
    """Build per-token ``token_slots`` ``[T]`` and ``valid_mask`` ``[T]`` for single-token decode rows."""
    max_reqs = int(qsl.shape[0]) - 1
    num_valid_seqs = jnp.clip(dist[2], 0, max_reqs)
    eff_qsl = _fix_query_start_loc(qsl, num_valid_seqs)
    starts = eff_qsl[:-1]
    lengths = eff_qsl[1:] - starts
    total_valid_tokens = eff_qsl[num_valid_seqs]
    valid_token_mask = jnp.arange(num_tokens, dtype=jnp.int32) < total_valid_tokens

    advance = (
        (jnp.arange(max_reqs, dtype=jnp.int32) < num_valid_seqs)
        & (lengths == 1)
        & (state_indices >= 0)
        & (state_indices < num_pool_slots)
    )
    tok_pos = jnp.where(advance, starts, num_tokens)
    token_slots = (
        jnp.full((num_tokens,), -1, dtype=jnp.int32)
        .at[tok_pos]
        .set(
            state_indices,
            mode="drop",
            wrap_negative_indices=False,
        )
    )
    return token_slots, valid_token_mask & (token_slots >= 0)


def _resolve_packed_shard_plan(
    config: EasyDeLBaseConfig | None,
    ragged_conv_op: tp.Any,
    rec_view: tp.Any,
    conv_idx: int,
    hidden_size: int,
    *,
    is_rank_major: bool,
    dp_size: int,
    num_heads: int | None = None,
    require_shard_map: bool = False,
) -> tuple[jax.sharding.Mesh | None, tp.Any, tp.Any]:
    """Resolve ``(mesh, dp_axis, head_axis)`` for packed short-conv ``shard_map``, or ``(None, None, None)``."""
    raw_mesh = getattr(config, "mesh", None) if config is not None else None
    if raw_mesh is None:
        raw_mesh = getattr(getattr(ragged_conv_op, "metadata", None), "mesh", None)
    if raw_mesh is None:
        raw_mesh = spx.get_incontext_mesh(raise_error=False)
    raw_mesh = getattr(raw_mesh, "jax_mesh", raw_mesh)
    if not isinstance(raw_mesh, jax.sharding.Mesh) or raw_mesh.empty or raw_mesh.size <= 1:
        return None, None, None

    ambient = jax.sharding.get_abstract_mesh()
    manual_axes = frozenset(ambient.manual_axes) if not ambient.empty and ambient.manual_axes else frozenset()

    dp_axis: tp.Any = None
    if is_rank_major and dp_size > 1:
        resolver = getattr(config, "runtime_sharding_resolver", None) if config is not None else None
        if resolver is None:
            resolver = getattr(getattr(ragged_conv_op, "metadata", None), "runtime_sharding_resolver", None)
        cand_dp = resolve_attention_data_parallel_axis(resolver) if resolver is not None else "dp"
        cand_dp_names = _axis_names(cand_dp)
        if not cand_dp_names or any(ax in manual_axes for ax in cand_dp_names):
            return None, None, None
        if mesh_axis_size(raw_mesh, cand_dp) != dp_size:
            return None, None, None
        dp_axis = cand_dp

    head_axis: tp.Any = None
    rec_meta = getattr(rec_view, "metadata", None)
    shard_flags = getattr(rec_meta, "conv_buffer_shard_head_axes", None)
    wants_head_shard = shard_flags is not None and 0 <= conv_idx < len(shard_flags) and bool(shard_flags[conv_idx])
    if wants_head_shard:
        paxis = getattr(rec_meta, "partition_axis", None)
        if paxis is not None:
            raw_head = getattr(paxis, "kv_head_axis", paxis.head_axis)
            excluded = set(_axis_names(dp_axis)) | set(manual_axes)
            kept = tuple(
                ax
                for ax in _axis_names(raw_head)
                if ax not in excluded and ax in raw_mesh.shape and int(raw_mesh.shape[ax]) > 1
            )
            if kept:
                cand_head: tp.Any = kept[0] if len(kept) == 1 else kept
                head_size = mesh_axis_size(raw_mesh, cand_head)
                if head_size > 1 and hidden_size % head_size == 0 and (num_heads is None or num_heads % head_size == 0):
                    head_axis = cand_head

    if dp_axis is None and head_axis is None:
        if not require_shard_map:
            return None, None, None
        has_auto_axis = any(ax not in manual_axes and int(size) > 1 for ax, size in raw_mesh.shape.items())
        if not has_auto_axis:
            return None, None, None
    return raw_mesh, dp_axis, head_axis


def _normalize_packed_metadata(
    cache_metadata: tp.Any,
    batch_size: int,
    num_slots: int,
) -> tuple[Array, Array, Array, bool]:
    """Normalize 1-D or rank-major 2-D packed metadata into ``(qsl_2d, slots_2d, dist_2d, is_rank_major)``."""
    raw_qsl = jnp.asarray(cache_metadata.query_start_loc, dtype=jnp.int32)
    raw_num_seqs = getattr(cache_metadata, "num_seqs", None)
    raw_dist = getattr(cache_metadata, "request_distribution", None)
    raw_slots = getattr(cache_metadata, "recurrent_state_indices", None)

    if raw_qsl.ndim == 1:
        qsl, state_indices, dist = _unpack_packed_metadata_1d(raw_qsl, raw_num_seqs, raw_dist, raw_slots)
        return qsl[None, :], state_indices[None, :], dist[None, :], False

    dp_size = int(raw_qsl.shape[0])
    rows_per_rank = int(raw_qsl.shape[1]) - 1
    if batch_size != dp_size or rows_per_rank < 1 or num_slots % dp_size != 0 or num_slots < dp_size * rows_per_rank:
        raise ValueError(
            f"Rank-major packed short conv expects batch_size={dp_size}, rows_per_rank >= 1, and "
            f"conv_state.shape[0] divisible by {dp_size} and >= {dp_size * rows_per_rank}, "
            f"got batch_size={batch_size} and num_slots={num_slots}."
        )

    if raw_slots is not None:
        slots_arr = jnp.asarray(raw_slots, dtype=jnp.int32)
        if slots_arr.ndim == 2 and int(slots_arr.shape[0]) == dp_size and int(slots_arr.shape[1]) >= rows_per_rank:
            slots_2d = slots_arr[:, :rows_per_rank]
        elif slots_arr.ndim == 1 and int(slots_arr.shape[0]) >= dp_size * rows_per_rank:
            slots_2d = slots_arr[: dp_size * rows_per_rank].reshape(dp_size, rows_per_rank)
        else:
            raise ValueError(
                f"Rank-major packed short conv received incompatible recurrent_state_indices shape "
                f"{tuple(slots_arr.shape)} for dp_size={dp_size}, rows_per_rank={rows_per_rank}."
            )
    else:
        slots_2d = jnp.broadcast_to(jnp.arange(rows_per_rank, dtype=jnp.int32)[None, :], (dp_size, rows_per_rank))

    has_rank_dist = raw_dist is not None and getattr(raw_dist, "ndim", 0) == 2 and int(raw_dist.shape[0]) == dp_size
    has_rank_num_seqs = (
        raw_num_seqs is not None and getattr(raw_num_seqs, "ndim", 0) >= 1 and int(raw_num_seqs.shape[0]) == dp_size
    )
    if has_rank_dist:
        dist_2d = jnp.asarray(raw_dist, dtype=jnp.int32)[:, :3]
    elif has_rank_num_seqs:
        n_reqs = jnp.asarray(raw_num_seqs, dtype=jnp.int32).reshape(dp_size, -1)[:, 0]
        zeros = jnp.zeros((dp_size,), dtype=jnp.int32)
        dist_2d = jnp.stack([zeros, zeros, n_reqs], axis=-1)
    else:
        row_ids = jnp.arange(1, rows_per_rank + 1, dtype=jnp.int32)[None, :]
        pos_diff = (raw_qsl[:, 1:] - raw_qsl[:, :-1]) > 0
        n_reqs = jnp.max(jnp.where(pos_diff, row_ids, 0), axis=-1)
        zeros = jnp.zeros((dp_size,), dtype=jnp.int32)
        dist_2d = jnp.stack([zeros, zeros, n_reqs], axis=-1)

    return raw_qsl, slots_2d, dist_2d, True


def _static_packed_conv_1d(
    ragged_conv_op: tp.Any,
    x_2d: Array,
    residual_2d: Array,
    state_i: Array,
    kernel_ck: Array,
    qsl: Array,
    state_indices: Array,
    dist: Array,
    *,
    k: int,
    out_scale: float,
    decode_op: tp.Any | None = None,
    use_decode_fast_path: bool = False,
) -> tuple[Array, Array]:
    """Run static packed continuous-batching conv on a single ``[num_tokens, C_i]`` stream."""
    num_tokens = int(x_2d.shape[0])
    if use_decode_fast_path and decode_op is not None and k > 1 and num_tokens > 0:
        token_slots, valid_mask = _build_decode_token_slots(qsl, state_indices, dist, num_tokens, int(state_i.shape[0]))
        conv_out_2d, new_state_i = decode_op(
            x_2d,
            state_i,
            token_slots,
            weight=kernel_ck,
            valid_mask=valid_mask,
        )
        out_2d = jnp.where(valid_mask[:, None], (conv_out_2d + residual_2d) * out_scale, 0.0)
        return out_2d, new_state_i

    max_reqs = int(qsl.shape[0]) - 1
    num_valid_seqs = jnp.clip(dist[2], 0, max_reqs)
    eff_qsl = _fix_query_start_loc(qsl, num_valid_seqs)
    total_valid_tokens = eff_qsl[num_valid_seqs]
    valid_token_mask = jnp.arange(num_tokens, dtype=jnp.int32) < total_valid_tokens

    if k == 1:
        lengths = eff_qsl[1:] - eff_qsl[:-1]
        num_pool_slots = int(state_i.shape[0])
        slot_ok = (state_indices >= 0) & (state_indices < num_pool_slots)
        safe_slots = jnp.clip(state_indices, 0, num_pool_slots - 1)
        gathered_state = jnp.where(slot_ok[:, None, None], state_i[safe_slots], 0.0)
        conv_out_2d = x_2d * kernel_ck[:, 0][None, :]
        new_state_i = _update_packed_conv_state_pool(
            x_2d, state_i, gathered_state, eff_qsl, lengths, state_indices, num_valid_seqs, k
        )
    else:
        conv_out_2d, new_state_i = ragged_conv_op(
            x_2d,
            state_i,
            kernel_ck,
            qsl,
            state_indices,
            dist,
            d_conv=k,
            apply_silu=False,
        )

    out_2d = jnp.where(valid_token_mask[:, None], (conv_out_2d + residual_2d) * out_scale, 0.0)
    return out_2d, new_state_i


def _dynamic_packed_conv_1d(
    x_2d: Array,
    residual_2d: Array,
    dyn_w_2d: Array,
    static_w: Array,
    state_i: Array,
    qsl: Array,
    state_indices: Array,
    dist: Array,
    *,
    num_heads: int,
    head_dim: int,
    k: int,
    out_scale: float,
    decode_op: tp.Any | None = None,
    use_decode_fast_path: bool = False,
) -> tuple[Array, Array]:
    """Run dynamic + static packed continuous-batching conv on a single ``[num_tokens, C_i]`` stream.

    Uses a 4-D flat pass over all tokens followed by an exact ``[max_reqs, K - 1]`` boundary fixup
    reading ``state_i[slot, :, 1:]`` and an isolated per-slot rolling-state update. Never
    materializes 5-D ``[T, Hkv, Dh, K]`` windows or weights.
    """
    num_tokens, hidden_size = int(x_2d.shape[0]), int(x_2d.shape[1])
    num_pool_slots = int(state_i.shape[0])
    if use_decode_fast_path and decode_op is not None and k > 1 and num_tokens > 0:
        token_slots, valid_mask = _build_decode_token_slots(qsl, state_indices, dist, num_tokens, num_pool_slots)
        # Convert lag-ordered taps (tap 0 = current) to chronological conv_state order (tap K-1 = current).
        static_w_ck = static_w[::-1].reshape(k, hidden_size).T
        dyn_w_chrono = dyn_w_2d[..., ::-1]
        conv_out_2d, new_state_i = decode_op(
            x_2d,
            state_i,
            token_slots,
            weight=static_w_ck,
            dynamic_weight=dyn_w_chrono,
            valid_mask=valid_mask,
        )
        out_2d = jnp.where(valid_mask[:, None], (conv_out_2d + residual_2d) * out_scale, 0.0)
        return out_2d, new_state_i

    max_reqs = int(qsl.shape[0]) - 1

    num_valid_seqs = jnp.clip(dist[2], 0, max_reqs)
    eff_qsl = _fix_query_start_loc(qsl, num_valid_seqs)
    starts = eff_qsl[:-1]
    lengths = eff_qsl[1:] - starts

    slot_ok = (state_indices >= 0) & (state_indices < num_pool_slots)
    safe_slots = jnp.clip(state_indices, 0, num_pool_slots - 1)
    gathered_state = jnp.where(slot_ok[:, None, None], state_i[safe_slots], 0.0)  # (max_reqs, C_i, K)

    # Flat causal pass over packed tokens (exact for interior tokens with local_pos >= k - 1).
    x_3d = x_2d.reshape(num_tokens, num_heads, head_dim)
    acc = x_3d * (static_w[0][None, :, :] + dyn_w_2d[:, :, 0:1])
    for lag in range(1, min(k, num_tokens)):
        shifted_x = jnp.pad(x_2d[: num_tokens - lag, :], ((lag, 0), (0, 0))).reshape(num_tokens, num_heads, head_dim)
        acc = acc + shifted_x * (static_w[lag][None, :, :] + dyn_w_2d[:, :, lag : lag + 1])
    conv_out_2d = acc.reshape(num_tokens, hidden_size)

    # Exact boundary fixup for the first (k - 1) tokens of every active request using slot history.
    if k > 1:
        valid_req = jnp.arange(max_reqs, dtype=jnp.int32) < num_valid_seqs
        safe_starts = jnp.where(valid_req & (lengths > 0), starts, 0)[:, None]
        k_range = jnp.arange(k - 1, dtype=jnp.int32)[None, :]
        safe_lens = jnp.maximum(lengths, 1)[:, None]
        gather_idx = jnp.clip(safe_starts + jnp.minimum(k_range, safe_lens - 1), 0, max(num_tokens - 1, 0))
        scatter_idx = jnp.where(
            (k_range < lengths[:, None]) & valid_req[:, None],
            starts[:, None] + k_range,
            -1,
        )

        x_first = x_2d[gather_idx]  # (max_reqs, k - 1, C_i)
        dyn_first = dyn_w_2d[gather_idx]  # (max_reqs, k - 1, num_heads, k)
        history = gathered_state[:, :, 1:].transpose(0, 2, 1).astype(jnp.float32)  # (max_reqs, k - 1, C_i)
        combined = jnp.concatenate([history, x_first], axis=1)  # (max_reqs, 2 * (k - 1), C_i)

        b_acc = combined[:, k - 1 : 2 * (k - 1), :].reshape(max_reqs, k - 1, num_heads, head_dim) * (
            static_w[0][None, None, :, :] + dyn_first[:, :, :, 0:1]
        )
        for lag in range(1, k):
            start_c = (k - 1) - lag
            tok_lag = combined[:, start_c : start_c + (k - 1), :].reshape(max_reqs, k - 1, num_heads, head_dim)
            b_acc = b_acc + tok_lag * (static_w[lag][None, None, :, :] + dyn_first[:, :, :, lag : lag + 1])
        boundary_out = b_acc.reshape(max_reqs * (k - 1), hidden_size)
        conv_out_2d = conv_out_2d.at[scatter_idx.reshape(-1)].set(
            boundary_out,
            mode="drop",
            wrap_negative_indices=False,
        )

    total_valid_tokens = eff_qsl[num_valid_seqs]
    valid_token_mask = jnp.arange(num_tokens, dtype=jnp.int32) < total_valid_tokens
    out_2d = jnp.where(valid_token_mask[:, None], (conv_out_2d + residual_2d) * out_scale, 0.0)

    new_state_i = _update_packed_conv_state_pool(
        x_2d, state_i, gathered_state, eff_qsl, lengths, state_indices, num_valid_seqs, k
    )
    return out_2d, new_state_i


def _run_packed_static(
    ragged_conv_op: tp.Any,
    masked_x: Array,
    residual: Array,
    state_i: Array,
    kernel_ck: Array,
    cache_metadata: tp.Any,
    *,
    config: EasyDeLBaseConfig | None,
    rec_view: tp.Any,
    conv_idx: int,
    k: int,
    out_scale: float,
    conv_mask_present: bool,
) -> tuple[Array, Array]:
    """Dispatch single-rank or rank-major DP static packed conv, using ``shard_map`` when sharded."""
    batch_size = int(masked_x.shape[0])
    hidden_size = int(masked_x.shape[-1])
    num_slots = int(state_i.shape[0])
    qsl_2d, slots_2d, dist_2d, is_rank_major = _normalize_packed_metadata(cache_metadata, batch_size, num_slots)
    dp_size = int(qsl_2d.shape[0]) if is_rank_major else 1

    want_decode_fast_path = (not conv_mask_present) and k > 1 and inference_mode_single_token_rows()
    shard_mesh, dp_axis, head_axis = _resolve_packed_shard_plan(
        config,
        ragged_conv_op,
        rec_view,
        conv_idx,
        hidden_size,
        is_rank_major=is_rank_major,
        dp_size=dp_size,
        require_shard_map=want_decode_fast_path,
    )
    use_shard_map = shard_mesh is not None
    decode_op = _resolve_short_conv_decode_op(config, meshless=use_shard_map) if want_decode_fast_path else None
    use_decode_fast_path = decode_op is not None and want_decode_fast_path

    if use_shard_map:
        stream_spec = PartitionSpec(dp_axis, None, head_axis)
        state_spec = PartitionSpec(dp_axis, head_axis, None)
        kernel_spec = PartitionSpec(head_axis, None)
        meta_spec = PartitionSpec(dp_axis, None)

        def _body(x_b, res_b, st_b, kern_b, qsl_b, slots_b, dist_b):
            out_2d, new_st = _static_packed_conv_1d(
                ragged_conv_op,
                x_b[0],
                res_b[0],
                st_b,
                kern_b,
                qsl_b[0],
                slots_b[0],
                dist_b[0],
                k=k,
                out_scale=out_scale,
                decode_op=decode_op,
                use_decode_fast_path=use_decode_fast_path,
            )
            return out_2d[None, ...], new_st

        return jax.shard_map(
            _body,
            mesh=shard_mesh,
            in_specs=(stream_spec, stream_spec, state_spec, kernel_spec, meta_spec, meta_spec, meta_spec),
            out_specs=(stream_spec, state_spec),
            check_vma=False,
        )(masked_x, residual, state_i, kernel_ck, qsl_2d, slots_2d, dist_2d)

    if not is_rank_major:
        out_2d, new_state_i = _static_packed_conv_1d(
            ragged_conv_op,
            masked_x[0],
            residual[0],
            state_i,
            kernel_ck,
            qsl_2d[0],
            slots_2d[0],
            dist_2d[0],
            k=k,
            out_scale=out_scale,
            decode_op=decode_op,
            use_decode_fast_path=use_decode_fast_path,
        )
        return out_2d[None, ...], new_state_i

    slots_per_rank = num_slots // dp_size
    state_by_rank = state_i.reshape(dp_size, slots_per_rank, *state_i.shape[1:])
    rank_outs: list[Array] = []
    rank_states: list[Array] = []
    for r in range(dp_size):
        out_r, st_r = _static_packed_conv_1d(
            ragged_conv_op,
            masked_x[r],
            residual[r],
            state_by_rank[r],
            kernel_ck,
            qsl_2d[r],
            slots_2d[r],
            dist_2d[r],
            k=k,
            out_scale=out_scale,
            decode_op=decode_op,
            use_decode_fast_path=use_decode_fast_path,
        )
        rank_outs.append(out_r)
        rank_states.append(st_r)
    new_state_i = jnp.stack(rank_states, axis=0).reshape(num_slots, *state_i.shape[1:])
    return jnp.stack(rank_outs, axis=0), new_state_i


def _run_packed_dynamic(
    ragged_conv_op: tp.Any,
    masked_x: Array,
    residual: Array,
    dynamic_weights: Array,
    static_w: Array,
    state_i: Array,
    cache_metadata: tp.Any,
    *,
    config: EasyDeLBaseConfig | None,
    rec_view: tp.Any,
    conv_idx: int,
    num_heads: int,
    head_dim: int,
    k: int,
    out_scale: float,
    conv_mask_present: bool,
) -> tuple[Array, Array]:
    """Dispatch single-rank or rank-major DP dynamic packed conv, using ``shard_map`` when sharded."""
    batch_size = int(masked_x.shape[0])
    hidden_size = int(masked_x.shape[-1])
    num_slots = int(state_i.shape[0])
    qsl_2d, slots_2d, dist_2d, is_rank_major = _normalize_packed_metadata(cache_metadata, batch_size, num_slots)
    dp_size = int(qsl_2d.shape[0]) if is_rank_major else 1

    want_decode_fast_path = (not conv_mask_present) and k > 1 and inference_mode_single_token_rows()
    shard_mesh, dp_axis, head_axis = _resolve_packed_shard_plan(
        config,
        ragged_conv_op,
        rec_view,
        conv_idx,
        hidden_size,
        is_rank_major=is_rank_major,
        dp_size=dp_size,
        num_heads=num_heads,
        require_shard_map=want_decode_fast_path,
    )
    use_shard_map = shard_mesh is not None
    decode_op = _resolve_short_conv_decode_op(config, meshless=use_shard_map) if want_decode_fast_path else None
    use_decode_fast_path = decode_op is not None and want_decode_fast_path

    if use_shard_map:
        stream_spec = PartitionSpec(dp_axis, None, head_axis)
        dyn_spec = PartitionSpec(dp_axis, None, head_axis, None)
        static_spec = PartitionSpec(None, head_axis, None)
        state_spec = PartitionSpec(dp_axis, head_axis, None)
        meta_spec = PartitionSpec(dp_axis, None)

        def _body(x_b, res_b, dyn_b, static_b, st_b, qsl_b, slots_b, dist_b):
            local_heads = int(dyn_b.shape[2])
            out_2d, new_st = _dynamic_packed_conv_1d(
                x_b[0],
                res_b[0],
                dyn_b[0],
                static_b,
                st_b,
                qsl_b[0],
                slots_b[0],
                dist_b[0],
                num_heads=local_heads,
                head_dim=head_dim,
                k=k,
                out_scale=out_scale,
                decode_op=decode_op,
                use_decode_fast_path=use_decode_fast_path,
            )
            return out_2d[None, ...], new_st

        return jax.shard_map(
            _body,
            mesh=shard_mesh,
            in_specs=(stream_spec, stream_spec, dyn_spec, static_spec, state_spec, meta_spec, meta_spec, meta_spec),
            out_specs=(stream_spec, state_spec),
            check_vma=False,
        )(masked_x, residual, dynamic_weights, static_w, state_i, qsl_2d, slots_2d, dist_2d)

    if not is_rank_major:
        out_2d, new_state_i = _dynamic_packed_conv_1d(
            masked_x[0],
            residual[0],
            dynamic_weights[0],
            static_w,
            state_i,
            qsl_2d[0],
            slots_2d[0],
            dist_2d[0],
            num_heads=num_heads,
            head_dim=head_dim,
            k=k,
            out_scale=out_scale,
            decode_op=decode_op,
            use_decode_fast_path=use_decode_fast_path,
        )
        return out_2d[None, ...], new_state_i

    slots_per_rank = num_slots // dp_size
    state_by_rank = state_i.reshape(dp_size, slots_per_rank, *state_i.shape[1:])
    rank_outs: list[Array] = []
    rank_states: list[Array] = []
    for r in range(dp_size):
        out_r, st_r = _dynamic_packed_conv_1d(
            masked_x[r],
            residual[r],
            dynamic_weights[r],
            static_w,
            state_by_rank[r],
            qsl_2d[r],
            slots_2d[r],
            dist_2d[r],
            num_heads=num_heads,
            head_dim=head_dim,
            k=k,
            out_scale=out_scale,
            decode_op=decode_op,
            use_decode_fast_path=use_decode_fast_path,
        )
        rank_outs.append(out_r)
        rank_states.append(st_r)
    new_state_i = jnp.stack(rank_states, axis=0).reshape(num_slots, *state_i.shape[1:])
    return jnp.stack(rank_outs, axis=0), new_state_i


def _lagged_slice(
    local_x: Array,
    local_seq_idx: Array | None,
    *,
    lag: int,
    halo_x: Array | None = None,
    halo_seq: Array | None = None,
) -> Array:
    """Shift ``local_x`` causally by ``lag`` steps while preserving exact sequence length."""
    seq_len = int(local_x.shape[1])
    zero = jnp.zeros((), dtype=local_x.dtype)
    if halo_x is not None:
        shifted = jnp.concatenate([halo_x[:, -lag:, :], local_x[:, : seq_len - lag, :]], axis=1)
        if local_seq_idx is not None and halo_seq is not None:
            shifted_seq = jnp.concatenate([halo_seq[:, -lag:], local_seq_idx[:, : seq_len - lag]], axis=1)
            shifted = jnp.where((shifted_seq == local_seq_idx)[:, :, None], shifted, zero)
        return shifted

    shifted = jnp.pad(local_x[:, : seq_len - lag, :], ((0, 0), (lag, 0), (0, 0)))
    if local_seq_idx is not None:
        same_seg = jnp.pad(
            local_seq_idx[:, : seq_len - lag] == local_seq_idx[:, lag:],
            ((0, 0), (lag, 0)),
            constant_values=False,
        )
        shifted = jnp.where(same_seg[:, :, None], shifted, zero)
    return shifted


def _dynamic_causal_conv(
    local_x: Array,
    local_dyn: Array,
    static_w: Array,
    local_seq_idx: Array | None,
    *,
    num_heads: int,
    head_dim: int,
    sp_axis: str | None = None,
    sp_size: int = 1,
) -> Array:
    """Length-preserving 4-D dynamic + static causal conv without 5-D window/weight stacks."""
    batch_size, seq_len, hidden_size = local_x.shape
    k = int(static_w.shape[0])
    acc = local_x.astype(jnp.float32).reshape(batch_size, seq_len, num_heads, head_dim) * (
        static_w[0] + local_dyn[:, :, :, 0:1]
    )
    if k <= 1:
        return acc.reshape(batch_size, seq_len, hidden_size)

    if sp_axis is not None:
        halo_x = exchange_sp_left_halo(
            local_x,
            halo_len=k - 1,
            sp_axis=sp_axis,
            sp_size=sp_size,
            seq_dim=1,
            fill_value=0,
        )
        halo_seq = (
            exchange_sp_left_halo(
                local_seq_idx,
                halo_len=k - 1,
                sp_axis=sp_axis,
                sp_size=sp_size,
                seq_dim=1,
                fill_value=-2,
            )
            if local_seq_idx is not None
            else None
        )
        for lag in range(1, k):
            shifted = _lagged_slice(local_x, local_seq_idx, lag=lag, halo_x=halo_x, halo_seq=halo_seq)
            shifted_4d = shifted.astype(jnp.float32).reshape(batch_size, seq_len, num_heads, head_dim)
            acc = acc + shifted_4d * (static_w[lag] + local_dyn[:, :, :, lag : lag + 1])
        return acc.reshape(batch_size, seq_len, hidden_size)

    for lag in range(1, min(k, int(seq_len))):
        shifted = _lagged_slice(local_x, local_seq_idx, lag=lag)
        shifted_4d = shifted.astype(jnp.float32).reshape(batch_size, seq_len, num_heads, head_dim)
        acc = acc + shifted_4d * (static_w[lag] + local_dyn[:, :, :, lag : lag + 1])
    return acc.reshape(batch_size, seq_len, hidden_size)


class ResidualShortConvolution(spx.Module):
    """Static float32 depthwise causal short convolution with scaled residual ``(conv + x) / sqrt(K + 1)``."""

    esurge_recurrent_slot_contract: tp.ClassVar[str] = "slots"

    def __init__(
        self,
        hidden_size: int,
        conv_kernel_size: int,
        layer_idx: int,
        conv_idx: int,
        *,
        config: EasyDeLBaseConfig | None = None,
        sequence_axis_name: str = "sp",
        rngs: spx.Rngs,
    ) -> None:
        """Initialize the static depthwise short convolution.

        Args:
            hidden_size: Channel count (one depthwise filter per channel).
            conv_kernel_size: Causal kernel width ``K``.
            layer_idx: Owning decoder layer index.
            conv_idx: Index of this convolution's buffer inside ``cache_view``.
            config: Optional model configuration used to build ``OperationMetadata``
                for ``self.ragged_conv_op`` and resolve ``sequence_axis_name``.
            sequence_axis_name: Sequence-parallel mesh axis name used for boundary halo
                exchange when ``sp > 1``.
            rngs: Random number generator container.
        """
        self.config = config
        self.hidden_size = int(hidden_size)
        self.conv_kernel_size = int(conv_kernel_size)
        self.layer_idx = int(layer_idx)
        self.conv_idx = int(conv_idx)
        if config is not None and sequence_axis_name == "sp":
            sequence_axis_name = str(getattr(config, "sequence_axis_name", sequence_axis_name))
        self.sequence_axis_name = str(sequence_axis_name)
        self._out_scale = 1.0 / math.sqrt(self.conv_kernel_size + 1)
        # Depthwise causal Conv1d stored in float32; weight layout is (K, 1, C).
        self.conv1d = nn.Conv1d(
            in_channels=self.hidden_size,
            out_channels=self.hidden_size,
            kernel_size=self.conv_kernel_size,
            groups=self.hidden_size,
            padding="VALID",
            precision=jax.lax.Precision.HIGHEST,
            use_bias=False,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            rngs=rngs,
        )
        self.ragged_conv_op = _create_ragged_conv_op(config)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len dim"],
        dynamic_input: Array | None = None,
        cache_view: ShortConvCacheView | None = None,
        conv_mask: Bool[Array, "batch seq_len"] | None = None,
        seq_idx: Int[Array, "batch seq_len"] | None = None,
        cache_metadata: RaggedPagesMetadata | tp.Any | None = None,
        *,
        output_dtype: jnp.dtype | None = None,
    ) -> tuple[Array, ShortConvCacheView | None]:
        """Run the causal short convolution and optionally update ``cache_view``."""
        del dynamic_input
        input_dtype = hidden_states.dtype
        target_dtype = input_dtype if output_dtype is None else output_dtype
        batch_size = int(hidden_states.shape[0])

        if cache_view is not None:
            x = hidden_states.astype(jnp.float32)
            residual = x
            masked_x = _apply_conv_mask(x, conv_mask)
            if hasattr(cache_view, "update_conv_state"):
                # Legacy ConvKVCacheView backward-compatibility path.
                context, cache_view = cache_view.update_conv_state(self.conv_idx, masked_x)
                conv_out = self.conv1d(context)
                out = (conv_out + residual) * self._out_scale
                return out.astype(target_dtype), cache_view

            rec_view = _extract_recurrent_view(cache_view)
            conv_state = getattr(rec_view, "conv_state", None)
            if conv_state is None:
                raise ValueError(
                    f"ResidualShortConvolution (layer={self.layer_idx}, conv_idx={self.conv_idx}) "
                    f"received cache_view {type(cache_view).__name__} with conv_state=None."
                )
            state_i, slice_bounds = _read_conv_buffer(rec_view, self.conv_idx, self.hidden_size, conv_state)
            k = self.conv_kernel_size

            if _is_packed_ragged_mode(cache_view, cache_metadata, batch_size):
                kernel_ck = self.conv1d.weight.value.astype(jnp.float32)[:, 0, :].T  # (C_i, K)
                out, new_state_i = _run_packed_static(
                    self.ragged_conv_op,
                    masked_x,
                    residual,
                    state_i,
                    kernel_ck,
                    cache_metadata,
                    config=self.config,
                    rec_view=rec_view,
                    conv_idx=self.conv_idx,
                    k=k,
                    out_scale=self._out_scale,
                    conv_mask_present=conv_mask is not None,
                )
                cache_view = _write_conv_buffer(cache_view, conv_state, self.conv_idx, new_state_i, slice_bounds)
                return out.astype(target_dtype), cache_view

            # Dense generate() path on ParallelHybridCacheView / RecurrentCacheView.
            context, new_state_i = _dense_recurrent_conv_context(state_i, masked_x, k)
            conv_out = self.conv1d(context)
            cache_view = _write_conv_buffer(cache_view, conv_state, self.conv_idx, new_state_i, slice_bounds)
            out = (conv_out + residual) * self._out_scale
            return out.astype(target_dtype), cache_view

        # Uncached training/prefill path: mask, pad/shift, and exchange SP halos in native input_dtype
        # (bit-exact for {0, 1} boolean conv_mask), widening per tap into float32 inside the conv.
        masked_in = _apply_conv_mask(hidden_states, conv_mask)
        conv_out = causal_depthwise_conv1d_sp(
            masked_in,
            self.conv1d.weight.value,
            seq_dim=1,
            segment_ids=seq_idx,
            compute_dtype=jnp.float32,
            accum_dtype=jnp.float32,
            output_dtype=jnp.float32,
            sp_axis=self.sequence_axis_name,
        )
        out = (conv_out + hidden_states.astype(jnp.float32)) * self._out_scale
        return out.astype(target_dtype), cache_view


class DynamicResidualShortConvolution(spx.Module):
    """Short causal convolution with static per-channel taps plus dynamic per-head taps.

    Tap index ``0`` weights the current token (backward distance ``lag``). The
    output includes a variance-normalized residual ``(conv + x) / sqrt(2K + 1)``.
    """

    esurge_recurrent_slot_contract: tp.ClassVar[str] = "slots"

    def __init__(
        self,
        hidden_size: int,
        input_size: int,
        num_heads: int,
        conv_kernel_size: int,
        layer_idx: int,
        conv_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        initializer_range: float = 0.02,
        *,
        config: EasyDeLBaseConfig | None = None,
        sequence_axis_name: str = "sp",
        rngs: spx.Rngs,
    ) -> None:
        """Initialize the dynamic + static short convolution.

        Args:
            hidden_size: Total feature width ``num_heads * head_dim`` being convolved.
            input_size: Width of ``dynamic_input`` conditioning the per-head taps.
            num_heads: Number of heads sharing dynamic taps.
            conv_kernel_size: Causal kernel width ``K``.
            layer_idx: Owning decoder layer index.
            conv_idx: Index of this convolution's buffer inside ``cache_view``.
            dtype: Activation dtype for ``weight_proj``.
            param_dtype: Parameter storage dtype.
            precision: Matmul precision for ``weight_proj``.
            initializer_range: Standard deviation for ``weight_proj`` init.
            config: Optional model configuration used to build ``OperationMetadata``
                for ``self.ragged_conv_op`` and resolve ``sequence_axis_name``.
            sequence_axis_name: Sequence-parallel mesh axis name used for boundary halo
                exchange when ``sp > 1``.
            rngs: Random number generator container.
        """
        from easydel.infra.utils import ArrayParam

        self.config = config
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.conv_kernel_size = int(conv_kernel_size)
        self.layer_idx = int(layer_idx)
        self.conv_idx = int(conv_idx)
        if config is not None and sequence_axis_name == "sp":
            sequence_axis_name = str(getattr(config, "sequence_axis_name", sequence_axis_name))
        self.sequence_axis_name = str(sequence_axis_name)
        self._out_scale = 1.0 / math.sqrt(2 * self.conv_kernel_size + 1)

        self.static_weight = ArrayParam.bound(
            shape=(self.conv_kernel_size, self.hidden_size),
            dtype=param_dtype,
            init_method="zeros",
            key=rngs.param,
        )
        self.weight_proj = ColumnParallelLinear(
            input_size,
            self.num_heads * self.conv_kernel_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(initializer_range),
            precision=precision,
            rngs=rngs,
        )
        self.ragged_conv_op = _create_ragged_conv_op(config)

    @property
    def reform_param(self) -> dict[str, tp.Any]:
        """Protect 2-D ``static_weight`` from generic linear-weight transposition on load/export."""
        return {
            "static_weight$": {
                "splits": [{"name": "static_weight", "spliter": lambda x: x}],
                "inverse_spliter": lambda x: x,
            }
        }

    def _accumulate_from_context(
        self,
        context: Array,
        dynamic_weights: Array,
        static_w: Array,
        batch_size: int,
        seq_len: int,
        hidden_size: int,
    ) -> Array:
        """Accumulate 4-D dynamic + static taps over ``context`` ``[B, K - 1 + L, C_i]``."""
        k = self.conv_kernel_size
        acc = context[:, k - 1 : k - 1 + seq_len, :].reshape(batch_size, seq_len, self.num_heads, self.head_dim) * (
            static_w[0] + dynamic_weights[:, :, :, 0:1]
        )
        for lag in range(1, k):
            start = (k - 1) - lag
            shifted = context[:, start : start + seq_len, :].reshape(batch_size, seq_len, self.num_heads, self.head_dim)
            acc = acc + shifted * (static_w[lag] + dynamic_weights[:, :, :, lag : lag + 1])
        return acc.reshape(batch_size, seq_len, hidden_size)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len dim"],
        dynamic_input: Float[Array, "batch seq_len input_dim"],
        cache_view: ShortConvCacheView | None = None,
        conv_mask: Bool[Array, "batch seq_len"] | None = None,
        seq_idx: Int[Array, "batch seq_len"] | None = None,
        cache_metadata: RaggedPagesMetadata | tp.Any | None = None,
    ) -> tuple[Array, ShortConvCacheView | None]:
        """Run the dynamic + static causal short convolution and optionally update ``cache_view``."""
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        k = self.conv_kernel_size

        dynamic_weights = self.weight_proj(dynamic_input).astype(jnp.float32)
        dynamic_weights = dynamic_weights.reshape(batch_size, seq_len, self.num_heads, k)
        static_w = self.static_weight.value.astype(jnp.float32).reshape(k, self.num_heads, self.head_dim)

        if cache_view is not None:
            x = hidden_states.astype(jnp.float32)
            residual = x
            masked_x = _apply_conv_mask(x, conv_mask)
            if hasattr(cache_view, "update_conv_state"):
                # Legacy ConvKVCacheView backward-compatibility path.
                context, cache_view = cache_view.update_conv_state(self.conv_idx, masked_x)
                conv_out = self._accumulate_from_context(
                    context, dynamic_weights, static_w, batch_size, seq_len, hidden_size
                )
                out = (conv_out + residual) * self._out_scale
                return out.astype(input_dtype), cache_view

            rec_view = _extract_recurrent_view(cache_view)
            conv_state = getattr(rec_view, "conv_state", None)
            if conv_state is None:
                raise ValueError(
                    f"DynamicResidualShortConvolution (layer={self.layer_idx}, conv_idx={self.conv_idx}) "
                    f"received cache_view {type(cache_view).__name__} with conv_state=None."
                )
            state_i, slice_bounds = _read_conv_buffer(rec_view, self.conv_idx, self.hidden_size, conv_state)

            if _is_packed_ragged_mode(cache_view, cache_metadata, batch_size):
                out, new_state_i = _run_packed_dynamic(
                    self.ragged_conv_op,
                    masked_x,
                    residual,
                    dynamic_weights,
                    static_w,
                    state_i,
                    cache_metadata,
                    config=self.config,
                    rec_view=rec_view,
                    conv_idx=self.conv_idx,
                    num_heads=self.num_heads,
                    head_dim=self.head_dim,
                    k=k,
                    out_scale=self._out_scale,
                    conv_mask_present=conv_mask is not None,
                )
                cache_view = _write_conv_buffer(cache_view, conv_state, self.conv_idx, new_state_i, slice_bounds)
                return out.astype(input_dtype), cache_view

            # Dense generate() path on ParallelHybridCacheView / RecurrentCacheView.
            context, new_state_i = _dense_recurrent_conv_context(state_i, masked_x, k)
            conv_out = self._accumulate_from_context(
                context, dynamic_weights, static_w, batch_size, seq_len, hidden_size
            )
            cache_view = _write_conv_buffer(cache_view, conv_state, self.conv_idx, new_state_i, slice_bounds)
            out = (conv_out + residual) * self._out_scale
            return out.astype(input_dtype), cache_view

        # Uncached training/prefill path: mask, pad/shift, and exchange SP halos in native input_dtype,
        # widening per tap into float32 inside _dynamic_causal_conv.
        masked_x = _apply_conv_mask(hidden_states, conv_mask)
        residual = hidden_states.astype(jnp.float32)

        mesh, sp_axis, sp_size, already_manual = resolve_sp_halo_context(
            masked_x,
            int(seq_len),
            k - 1,
            seq_dim=1,
            sp_axis=self.sequence_axis_name,
            extra_seq_arrays=(dynamic_weights, seq_idx),
        )
        num_heads = self.num_heads
        head_dim = self.head_dim
        if sp_axis is None:
            conv_out = _dynamic_causal_conv(
                masked_x,
                dynamic_weights,
                static_w,
                seq_idx,
                num_heads=num_heads,
                head_dim=head_dim,
            )
        elif already_manual:
            conv_out = _dynamic_causal_conv(
                masked_x,
                dynamic_weights,
                static_w,
                seq_idx,
                num_heads=num_heads,
                head_dim=head_dim,
                sp_axis=sp_axis,
                sp_size=sp_size,
            )
        elif seq_idx is None:

            def _sp_dyn_no_seq(local_x: Array, local_dyn: Array, local_static_w: Array) -> Array:
                return _dynamic_causal_conv(
                    local_x,
                    local_dyn,
                    local_static_w,
                    None,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    sp_axis=sp_axis,
                    sp_size=sp_size,
                )

            conv_out = jax.shard_map(
                _sp_dyn_no_seq,
                mesh=mesh,
                in_specs=(
                    PartitionSpec(None, sp_axis, None),
                    PartitionSpec(None, sp_axis, None, None),
                    PartitionSpec(),
                ),
                out_specs=PartitionSpec(None, sp_axis, None),
                axis_names=frozenset({sp_axis}),
                check_vma=False,
            )(masked_x, dynamic_weights, static_w)
        else:

            def _sp_dyn_with_seq(
                local_x: Array,
                local_dyn: Array,
                local_static_w: Array,
                local_seq: Array,
            ) -> Array:
                return _dynamic_causal_conv(
                    local_x,
                    local_dyn,
                    local_static_w,
                    local_seq,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    sp_axis=sp_axis,
                    sp_size=sp_size,
                )

            conv_out = jax.shard_map(
                _sp_dyn_with_seq,
                mesh=mesh,
                in_specs=(
                    PartitionSpec(None, sp_axis, None),
                    PartitionSpec(None, sp_axis, None, None),
                    PartitionSpec(),
                    PartitionSpec(None, sp_axis),
                ),
                out_specs=PartitionSpec(None, sp_axis, None),
                axis_names=frozenset({sp_axis}),
                check_vma=False,
            )(masked_x, dynamic_weights, static_w, seq_idx)

        out = (conv_out + residual) * self._out_scale
        return out.astype(input_dtype), cache_view
