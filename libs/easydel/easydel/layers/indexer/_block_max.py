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

"""Per-group token-score max pooling with a fixed block-selection budget."""

from __future__ import annotations

import math
import typing as tp
from dataclasses import dataclass
from functools import partial

import jax
import spectrax as spx
from jax import numpy as jnp
from jax.sharding import AxisType, NamedSharding, PartitionSpec
from jaxtyping import Array, Bool, Float, Int

from easydel.layers.linears import ColumnParallelLinear

from ._selection import BaseIndexer, IndexerSelection, SelectionSpec

__all__ = ("BlockMaxIndexer", "BlockMaxIndexerConfig", "block_sparse_attention")


def _is_batch_or_jvp_tracer(*arrays: object) -> bool:
    """Return True when any operand is inside ``vmap`` or forward-mode ``jvp``."""
    from jax._src.interpreters import ad, batching

    return any(isinstance(arr, (batching.BatchTracer, ad.JVPTracer)) for arr in arrays if arr is not None)


def _array_named_sharding(arr: object) -> NamedSharding | None:
    sharding = getattr(arr, "sharding", None)
    if isinstance(sharding, NamedSharding) and not sharding.mesh.empty:
        return sharding
    aval = getattr(arr, "aval", None)
    aval_sharding = getattr(aval, "sharding", None)
    if isinstance(aval_sharding, NamedSharding) and not aval_sharding.mesh.empty:
        return aval_sharding
    return None


def _spec_axis_size(mesh: jax.sharding.Mesh, entry: tp.Any) -> int:
    if entry is None:
        return 1
    names = entry if isinstance(entry, tuple) else (entry,)
    size = 1
    for name in names:
        if name in mesh.shape:
            size *= int(mesh.shape[name])
    return size


def _normalize_spec(spec: PartitionSpec, ndim: int) -> tuple[tp.Any, ...]:
    raw = tuple(spec)
    return raw[:ndim] + (None,) * max(0, ndim - len(raw))


def _resolve_gpu_mesh(ref_arr: Array):
    """Return ``(can_run, mesh_or_None)`` for a TileLang custom call.

    When ``can_run`` is ``True`` and ``mesh`` is ``None``, invoke TileLang
    directly (single device or inside an active all-manual ``shard_map``).
    When ``mesh`` is returned, wrap the call in ``shard_map`` over ``mesh``.
    """
    ambient = jax.sharding.get_abstract_mesh()
    if not ambient.empty and ambient.manual_axes:
        has_live_auto = any(int(ambient.shape[nm]) > 1 for nm in ambient.axis_names if nm not in ambient.manual_axes)
        return (not has_live_auto), None

    incontext_mesh = spx.get_current_stage_mesh(spx.get_incontext_mesh(raise_error=False), raise_error=False)
    jax_mesh = getattr(incontext_mesh, "jax_mesh", incontext_mesh) if incontext_mesh is not None else None
    arr_sharding = _array_named_sharding(ref_arr)
    arr_mesh = arr_sharding.mesh if arr_sharding is not None else None

    active_mesh = None
    for candidate in (jax_mesh, arr_mesh, ambient if not ambient.empty else None):
        if candidate is not None and int(getattr(candidate, "size", 1)) > 1:
            active_mesh = candidate
            break

    if active_mesh is None:
        if jax.device_count() > 1:
            return False, None
        return True, None
    return True, active_mesh


def _try_gpu_tilelang_block_sparse_attention(
    query_states: Array,
    key_states: Array,
    value_states: Array,
    block_starts: Array,
    *,
    block_size: int,
    softmax_scale: float,
    selected_block_scores: Array | None,
    tail_indices: Array | None,
    causal: bool,
    q_positions: Array | None,
    kv_positions: Array | None,
    q_phys_indices: Array | None,
    key_valid: Array | None,
    q_segment_ids: Array | None,
    kv_segment_ids: Array | None,
    softmax_dtype: jnp.dtype,
    precision: jax.lax.PrecisionLike,
) -> Array | None:
    """Dispatch ``block_sparse_attention`` to differentiable TileLang GPU kernels when eligible."""
    from easydel.utils.helpers import check_bool_flag

    if jax.default_backend() not in ("gpu", "cuda") or check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return None
    if _is_batch_or_jvp_tracer(
        query_states,
        key_states,
        value_states,
        block_starts,
        selected_block_scores,
        tail_indices,
        q_positions,
        kv_positions,
        q_phys_indices,
        key_valid,
        q_segment_ids,
        kv_segment_ids,
    ):
        return None

    batch, q_len, num_heads, head_dim = (int(x) for x in query_states.shape)
    _, kv_len, num_kv_heads, _ = (int(x) for x in key_states.shape)
    value_dim = int(value_states.shape[-1])
    idx_heads = int(block_starts.shape[1])
    if (
        batch == 0
        or q_len == 0
        or kv_len == 0
        or head_dim <= 0
        or head_dim > 256
        or value_dim <= 0
        or value_dim > 256
        or query_states.dtype not in (jnp.bfloat16, jnp.float16, jnp.float32)
        or key_states.dtype != query_states.dtype
        or value_states.dtype != query_states.dtype
    ):
        return None

    try:
        from ejkernel.callib import has_tilelang_ffi_support
    except Exception:
        return None
    if not has_tilelang_ffi_support():
        return None

    can_run, active_mesh = _resolve_gpu_mesh(query_states)
    if not can_run:
        return None

    from ejkernel.modules.operations.qsa_block_sparse_attention import qsa_block_sparse_attention

    eff_kv_seg = q_segment_ids if (q_segment_ids is not None and kv_segment_ids is None) else kv_segment_ids
    eff_q_phys = q_phys_indices

    shard_kwargs: dict[str, tp.Any] = {}
    if active_mesh is not None:
        mesh_shape = dict(active_mesh.shape)
        axis_types = getattr(active_mesh, "axis_types", None)
        axis_names = getattr(active_mesh, "axis_names", ())
        all_explicit = bool(
            axis_types is not None
            and all(
                at in (AxisType.Explicit, AxisType.Manual)
                for nm, at in zip(axis_names, axis_types, strict=True)
                if int(mesh_shape.get(nm, 1)) > 1
            )
        )
        q_sharding = _array_named_sharding(query_states)
        k_sharding = _array_named_sharding(key_states)
        is_concrete_named = (
            isinstance(query_states, jax.Array)
            and not isinstance(query_states, jax.core.Tracer)
            and isinstance(q_sharding, NamedSharding)
        )

        b_ax: tp.Any = None
        q_ax: tp.Any = None
        h_ax: tp.Any = None
        kv_h_ax: tp.Any = None
        idx_h_ax: tp.Any = None

        if isinstance(q_sharding, NamedSharding) and (all_explicit or is_concrete_named):
            q_spec = _normalize_spec(q_sharding.spec, 4)
            k_spec = _normalize_spec(k_sharding.spec, 4) if isinstance(k_sharding, NamedSharding) else (None,) * 4
            if q_spec[3] is not None or k_spec[1] is not None or k_spec[3] is not None:
                return None
            b_ax = q_spec[0]
            if k_spec[0] not in (None, b_ax):
                return None
            q_ax = q_spec[1]
            h_ax = q_spec[2]
            if h_ax is not None:
                h_sz = _spec_axis_size(active_mesh, h_ax)
                if (
                    k_spec[2] != h_ax
                    or num_heads % h_sz != 0
                    or num_kv_heads % h_sz != 0
                    or (num_heads // h_sz) % (num_kv_heads // h_sz) != 0
                ):
                    return None
                kv_h_ax = h_ax
                if idx_heads == 1:
                    idx_h_ax = None
                elif idx_heads % h_sz == 0:
                    idx_h_ax = h_ax
                else:
                    return None
            elif k_spec[2] is not None:
                return None
            b_sz = _spec_axis_size(active_mesh, b_ax)
            q_sz = _spec_axis_size(active_mesh, q_ax)
            if batch % b_sz != 0 or q_len % q_sz != 0:
                return None
        else:
            dp_fsdp = tuple(nm for nm in ("dp", "fsdp") if int(mesh_shape.get(nm, 1)) > 1)
            b_prod = math.prod(int(mesh_shape[nm]) for nm in dp_fsdp) if dp_fsdp else 1
            if dp_fsdp and batch % b_prod == 0:
                b_ax = dp_fsdp[0] if len(dp_fsdp) == 1 else dp_fsdp
            elif int(mesh_shape.get("dp", 1)) > 1 and batch % int(mesh_shape["dp"]) == 0:
                b_ax = "dp"
            elif int(mesh_shape.get("fsdp", 1)) > 1 and batch % int(mesh_shape["fsdp"]) == 0:
                b_ax = "fsdp"

            tp_sz = int(mesh_shape.get("tp", 1))
            if tp_sz > 1:
                if (
                    num_heads % tp_sz == 0
                    and num_kv_heads % tp_sz == 0
                    and (num_heads // tp_sz) % (num_kv_heads // tp_sz) == 0
                    and (idx_heads == 1 or idx_heads % tp_sz == 0)
                ):
                    h_ax = "tp"
                    kv_h_ax = "tp"
                    idx_h_ax = None if idx_heads == 1 else "tp"
                else:
                    return None

            sp_sz = int(mesh_shape.get("sp", 1))
            if sp_sz > 1 and q_len % sp_sz == 0:
                q_ax = "sp"

        if q_ax is not None and causal and eff_q_phys is None and q_positions is None:
            eff_q_phys = jnp.broadcast_to(jnp.arange(q_len, dtype=jnp.int32)[None, :], (batch, q_len))

        in_specs = (
            PartitionSpec(b_ax, q_ax, h_ax, None),  # query
            PartitionSpec(b_ax, None, kv_h_ax, None),  # key
            PartitionSpec(b_ax, None, kv_h_ax, None),  # value
            PartitionSpec(b_ax, idx_h_ax, q_ax, None),  # block_starts
            PartitionSpec(b_ax, idx_h_ax, q_ax, None),  # selected_block_scores
            PartitionSpec(b_ax, idx_h_ax, q_ax, None),  # tail_indices
            PartitionSpec(b_ax, q_ax),  # q_positions
            PartitionSpec(b_ax, None),  # kv_positions
            PartitionSpec(b_ax, q_ax),  # q_phys_indices
            PartitionSpec(b_ax, None),  # key_valid
            PartitionSpec(b_ax, q_ax),  # q_segment_ids
            PartitionSpec(b_ax, None),  # kv_segment_ids
        )
        shard_kwargs = dict(
            mesh=active_mesh,
            in_specs=in_specs,
            out_specs=PartitionSpec(b_ax, q_ax, h_ax, None),
        )

    return qsa_block_sparse_attention(
        query_states,
        key_states,
        value_states,
        block_starts,
        selected_block_scores,
        tail_indices,
        q_positions,
        kv_positions,
        eff_q_phys,
        key_valid,
        q_segment_ids,
        eff_kv_seg,
        block_size=int(block_size),
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        softmax_dtype=softmax_dtype,
        precision=precision,
        platform="tilelang",
        **shard_kwargs,
    )


def block_sparse_attention(
    query_states: Float[Array, "batch q_len num_heads head_dim"],
    key_states: Float[Array, "batch kv_len num_kv_heads head_dim"],
    value_states: Float[Array, "batch kv_len num_kv_heads value_dim"],
    block_starts: Int[Array, "batch idx_heads q_len k_blocks"],
    *,
    block_size: int,
    softmax_scale: float,
    selected_block_scores: Float[Array, "batch idx_heads q_len k_blocks"] | None = None,
    tail_indices: Int[Array, "batch idx_heads q_len tail_width"] | None = None,
    causal: bool = True,
    q_positions: Int[Array, "batch q_len"] | None = None,
    kv_positions: Int[Array, "batch kv_len"] | None = None,
    q_phys_indices: Int[Array, "batch q_len"] | None = None,
    key_valid: Bool[Array, "batch kv_len"] | None = None,
    q_segment_ids: Int[Array, "batch q_len"] | None = None,
    kv_segment_ids: Int[Array, "batch kv_len"] | None = None,
    softmax_dtype: jnp.dtype = jnp.float32,
    precision: jax.lax.PrecisionLike = None,
    q_chunk_size: int = 64,
    kv_token_chunk_size: int = 256,
) -> Float[Array, "batch q_len num_heads value_dim"]:
    """Q-tiled, block-gathered sparse attention with online float32 softmax.

    Avoids materializing ``[batch, heads, q_len, kv_len]`` dense score or bias
    tensors by tiling queries in ``q_chunk_size`` chunks and streaming gathered
    key/value blocks in ``kv_token_chunk_size`` slices inside a rematerialized
    ``jax.lax.scan``. Supports grouped indexer heads (``idx_heads`` dividing
    ``num_heads``), optional straight-through per-block scores
    (``selected_block_scores``), optional trailing incomplete-block tokens
    (``tail_indices``), and packed-sequence ``segment_ids``.

    Args:
        query_states: Queries ``[batch, q_len, num_heads, head_dim]``.
        key_states: Keys ``[batch, kv_len, num_kv_heads, head_dim]``.
        value_states: Values ``[batch, kv_len, num_kv_heads, value_dim]``.
        block_starts: Starting KV token indices of selected blocks
            ``[batch, idx_heads, q_len, k_blocks]``, with ``-1`` for empty slots.
        block_size: Number of consecutive tokens in each selected block.
        softmax_scale: Multiplicative logit scale (typically ``head_dim**-0.5``).
        selected_block_scores: Optional float32 block scores
            ``[batch, idx_heads, q_len, k_blocks]`` attached as a zero-primal
            straight-through additive logit bias so LM loss trains the indexer.
        tail_indices: Optional trailing token indices
            ``[batch, idx_heads, q_len, tail_width]`` (``-1``-padded) attended
            with zero STE bias.
        causal: Whether to enforce causal visibility.
        q_positions: Optional query positions ``[batch, q_len]``.
        kv_positions: Optional key positions ``[batch, kv_len]``. When omitted
            and ``q_positions`` is provided, causal comparison compares physical
            KV indices against ``q_positions``.
        q_phys_indices: Optional physical KV-aligned query offsets
            ``[batch, q_len]``.
        key_valid: Optional boolean padding mask ``[batch, kv_len]``.
        q_segment_ids: Optional packed query segment IDs ``[batch, q_len]``
            (``-1`` for padding).
        kv_segment_ids: Optional packed key segment IDs ``[batch, kv_len]``
            (defaults to ``q_segment_ids`` when omitted).
        softmax_dtype: Accumulation dtype for softmax (always promoted to at
            least ``float32``).
        precision: Optional JAX matmul precision.
        q_chunk_size: Query tile size for the outer rematerialized scan.
        kv_token_chunk_size: Target KV token tile size for the inner online
            softmax scan.

    Returns:
        Attention outputs of shape ``[batch, q_len, num_heads, value_dim]`` in
        ``query_states.dtype``.
    """
    batch, q_len, num_heads, head_dim = query_states.shape
    _, kv_len, num_kv_heads, _ = key_states.shape
    value_dim = value_states.shape[-1]
    _, idx_heads, _, k_blocks = block_starts.shape
    if num_heads % num_kv_heads != 0:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads}).")
    if num_heads % idx_heads != 0:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by idx_heads ({idx_heads}).")
    if block_size < 1:
        raise ValueError(f"block_size must be positive, got {block_size}.")
    if q_len == 0 or kv_len == 0:
        return jnp.zeros((batch, q_len, num_heads, value_dim), dtype=query_states.dtype)

    gpu_out = _try_gpu_tilelang_block_sparse_attention(
        query_states,
        key_states,
        value_states,
        block_starts,
        block_size=int(block_size),
        softmax_scale=float(softmax_scale),
        selected_block_scores=selected_block_scores,
        tail_indices=tail_indices,
        causal=bool(causal),
        q_positions=q_positions,
        kv_positions=kv_positions,
        q_phys_indices=q_phys_indices,
        key_valid=key_valid,
        q_segment_ids=q_segment_ids,
        kv_segment_ids=kv_segment_ids,
        softmax_dtype=softmax_dtype,
        precision=precision,
    )
    if gpu_out is not None:
        return gpu_out

    acc_dtype = jnp.promote_types(softmax_dtype, jnp.float32)
    eff_precision = jax.lax.Precision.HIGHEST if (precision is None and query_states.dtype == jnp.float32) else precision
    num_groups = math.lcm(idx_heads, num_kv_heads)
    q_per_group = num_heads // num_groups
    kv_repeat = num_groups // num_kv_heads
    idx_repeat = num_groups // idx_heads
    has_g = 1 if idx_heads == 1 else num_groups
    kv_group_idx = jnp.arange(num_groups, dtype=jnp.int32) // kv_repeat
    idx_group_idx = jnp.arange(num_groups, dtype=jnp.int32) // idx_repeat

    ste_scores = None
    if selected_block_scores is not None:
        s_f32 = selected_block_scores.astype(acc_dtype)
        ste_scores = s_f32 - jax.lax.stop_gradient(s_f32)

    eff_kv_seg = q_segment_ids if (q_segment_ids is not None and kv_segment_ids is None) else kv_segment_ids
    bq = min(max(1, int(q_chunk_size)), q_len)
    q_pad = (-q_len) % bq
    num_q_chunks = (q_len + q_pad) // bq

    if q_pad > 0:
        q_padded = jnp.pad(query_states, ((0, 0), (0, q_pad), (0, 0), (0, 0)))
        blk_padded = jnp.pad(block_starts, ((0, 0), (0, 0), (0, q_pad), (0, 0)), constant_values=-1)
        ste_padded = (
            jnp.pad(ste_scores, ((0, 0), (0, 0), (0, q_pad), (0, 0)), constant_values=0.0)
            if ste_scores is not None
            else None
        )
        tail_padded = (
            jnp.pad(tail_indices, ((0, 0), (0, 0), (0, q_pad), (0, 0)), constant_values=-1)
            if tail_indices is not None
            else None
        )
        q_pos_padded = jnp.pad(q_positions, ((0, 0), (0, q_pad)), constant_values=0) if q_positions is not None else None
        q_phys_padded = (
            jnp.pad(q_phys_indices, ((0, 0), (0, q_pad)), constant_values=-1) if q_phys_indices is not None else None
        )
        q_seg_padded = (
            jnp.pad(q_segment_ids, ((0, 0), (0, q_pad)), constant_values=-1) if q_segment_ids is not None else None
        )
    else:
        q_padded = query_states
        blk_padded = block_starts
        ste_padded = ste_scores
        tail_padded = tail_indices
        q_pos_padded = q_positions
        q_phys_padded = q_phys_indices
        q_seg_padded = q_segment_ids

    b_idx = jnp.arange(batch, dtype=jnp.int32)
    h_kv_idx = jnp.arange(num_kv_heads, dtype=jnp.int32)
    block_offsets = jnp.arange(block_size, dtype=jnp.int32)
    m_blk = max(1, min(k_blocks, max(1, int(kv_token_chunk_size) // block_size))) if k_blocks > 0 else 1
    k_blk_pad = (-k_blocks) % m_blk if k_blocks > 0 else 0
    num_m_chunks = (k_blocks + k_blk_pad) // m_blk if k_blocks > 0 else 0

    @jax.checkpoint
    def _run_q_chunk(chunk_idx: Array) -> Array:
        q_start = chunk_idx * bq
        q_tile = jax.lax.dynamic_slice_in_dim(q_padded, q_start, bq, axis=1)
        q_tile = jnp.transpose(q_tile.reshape(batch, bq, num_groups, q_per_group, head_dim), (0, 2, 3, 1, 4))
        blk_tile = jax.lax.dynamic_slice_in_dim(blk_padded, q_start, bq, axis=2)
        ste_tile = jax.lax.dynamic_slice_in_dim(ste_padded, q_start, bq, axis=2) if ste_padded is not None else None
        tail_tile = jax.lax.dynamic_slice_in_dim(tail_padded, q_start, bq, axis=2) if tail_padded is not None else None
        q_pos_tile = (
            jax.lax.dynamic_slice_in_dim(q_pos_padded, q_start, bq, axis=1) if q_pos_padded is not None else None
        )
        q_phys_tile = (
            jax.lax.dynamic_slice_in_dim(q_phys_padded, q_start, bq, axis=1) if q_phys_padded is not None else None
        )
        q_seg_tile = (
            jax.lax.dynamic_slice_in_dim(q_seg_padded, q_start, bq, axis=1) if q_seg_padded is not None else None
        )
        default_q_phys = (q_start + jnp.arange(bq, dtype=jnp.int32))[None, :]

        def _update_online(carry, tok_idx: Array, slot_valid: Array, ste_tok: Array | None):
            has_prev, m_prev, l_prev, acc = carry
            valid = slot_valid & (tok_idx >= 0) & (tok_idx < kv_len)
            safe_idx = jnp.clip(tok_idx, 0, kv_len - 1)

            if key_valid is not None:
                valid = valid & key_valid[b_idx[:, None, None, None], safe_idx]
            if q_seg_tile is not None and eff_kv_seg is not None:
                kv_seg = eff_kv_seg[b_idx[:, None, None, None], safe_idx]
                q_seg_b = q_seg_tile[:, None, :, None]
                valid = valid & (kv_seg == q_seg_b) & (kv_seg >= 0) & (q_seg_b >= 0)
            if causal:
                if q_phys_tile is not None:
                    valid = valid & (tok_idx <= q_phys_tile[:, None, :, None])
                if q_pos_tile is not None:
                    if kv_positions is not None:
                        kv_pos = kv_positions[b_idx[:, None, None, None], safe_idx]
                        valid = valid & (kv_pos <= q_pos_tile[:, None, :, None])
                    else:
                        valid = valid & (tok_idx <= q_pos_tile[:, None, :, None])
                elif q_phys_tile is None:
                    valid = valid & (tok_idx <= default_q_phys[:, None, :, None])

            if idx_heads == 1:
                idx_flat = safe_idx[:, 0]
                k_tile = jnp.moveaxis(key_states[b_idx[:, None, None], idx_flat], 3, 1)
                v_tile = jnp.moveaxis(value_states[b_idx[:, None, None], idx_flat], 3, 1)
                valid_g = valid[:, :, None, :, :]
                ste_g = ste_tok[:, :, None, :, :] if ste_tok is not None else None
            elif idx_heads == num_kv_heads:
                k_tile = key_states[b_idx[:, None, None, None], safe_idx, h_kv_idx[None, :, None, None]]
                v_tile = value_states[b_idx[:, None, None, None], safe_idx, h_kv_idx[None, :, None, None]]
                valid_g = valid[:, :, None, :, :]
                ste_g = ste_tok[:, :, None, :, :] if ste_tok is not None else None
            else:
                safe_idx_g = safe_idx[:, idx_group_idx, :, :]
                k_tile = key_states[b_idx[:, None, None, None], safe_idx_g, kv_group_idx[None, :, None, None]]
                v_tile = value_states[b_idx[:, None, None, None], safe_idx_g, kv_group_idx[None, :, None, None]]
                valid_g = valid[:, idx_group_idx, None, :, :]
                ste_g = ste_tok[:, idx_group_idx, None, :, :] if ste_tok is not None else None

            logits = (
                jnp.einsum(
                    "bgqtd,bgtmd->bgqtm",
                    q_tile,
                    k_tile,
                    precision=eff_precision,
                    preferred_element_type=acc_dtype,
                ).astype(acc_dtype)
                * softmax_scale
            )
            if ste_g is not None:
                logits = logits + ste_g

            chunk_has_any = jnp.any(valid_g, axis=-1)
            safe_logits = jnp.where(valid_g, logits, -1e9)
            chunk_max = jnp.where(chunk_has_any, jnp.max(safe_logits, axis=-1), 0.0)
            both_valid = has_prev & chunk_has_any
            m_new = jnp.where(
                both_valid,
                jnp.maximum(m_prev, chunk_max),
                jnp.where(chunk_has_any, chunk_max, m_prev),
            )
            alpha = jnp.where(has_prev, jnp.exp(jnp.where(has_prev, m_prev - m_new, 0.0)), 0.0)
            exp_logits = jnp.where(valid_g, jnp.exp(jnp.where(valid_g, safe_logits - m_new[..., None], -1e9)), 0.0)
            l_new = l_prev * alpha + jnp.sum(exp_logits, axis=-1)
            pv = jnp.einsum(
                "bgqtm,bgtmd->bgqtd",
                exp_logits,
                v_tile.astype(acc_dtype),
                precision=eff_precision,
                preferred_element_type=acc_dtype,
            )
            acc_new = acc * alpha[..., None] + pv
            has_new = has_prev | chunk_has_any
            return (has_new, m_new, l_new, acc_new)

        init_carry = (
            jnp.zeros((batch, has_g, 1, bq), dtype=jnp.bool_),
            jnp.zeros((batch, num_groups, q_per_group, bq), dtype=acc_dtype),
            jnp.zeros((batch, num_groups, q_per_group, bq), dtype=acc_dtype),
            jnp.zeros((batch, num_groups, q_per_group, bq, value_dim), dtype=acc_dtype),
        )
        carry = init_carry

        if k_blocks > 0:
            if k_blk_pad > 0:
                blk_m = jnp.pad(blk_tile, ((0, 0), (0, 0), (0, 0), (0, k_blk_pad)), constant_values=-1)
                ste_m = (
                    jnp.pad(ste_tile, ((0, 0), (0, 0), (0, 0), (0, k_blk_pad)), constant_values=0.0)
                    if ste_tile is not None
                    else None
                )
            else:
                blk_m = blk_tile
                ste_m = ste_tile

            def _m_step(inner_carry, m_idx: Array):
                m_start = m_idx * m_blk
                starts = jax.lax.dynamic_slice_in_dim(blk_m, m_start, m_blk, axis=3)
                slot_ok = jnp.broadcast_to(starts[..., None] >= 0, (batch, idx_heads, bq, m_blk, block_size)).reshape(
                    batch, idx_heads, bq, m_blk * block_size
                )
                tok_idx = (starts[..., None] + block_offsets).reshape(batch, idx_heads, bq, m_blk * block_size)
                if ste_m is not None:
                    s_chunk = jax.lax.dynamic_slice_in_dim(ste_m, m_start, m_blk, axis=3)
                    ste_tok = jnp.repeat(s_chunk, block_size, axis=-1)
                else:
                    ste_tok = None
                return _update_online(inner_carry, tok_idx, slot_ok, ste_tok), None

            if num_m_chunks == 1:
                carry, _ = _m_step(carry, jnp.int32(0))
            else:
                carry, _ = jax.lax.scan(_m_step, carry, jnp.arange(num_m_chunks, dtype=jnp.int32))

        if tail_tile is not None and tail_tile.shape[-1] > 0:
            carry = _update_online(carry, tail_tile, tail_tile >= 0, None)

        has_final, _m_final, l_final, acc_final = carry
        out_tile = jnp.where(
            has_final[..., None],
            acc_final / jnp.where(has_final[..., None], l_final[..., None], 1.0),
            0.0,
        )
        return (
            jnp.transpose(out_tile, (0, 3, 1, 2, 4)).reshape(batch, bq, num_heads, value_dim).astype(query_states.dtype)
        )

    if num_q_chunks == 1:
        out = _run_q_chunk(jnp.int32(0))
    else:
        _, out_chunks = jax.lax.scan(
            lambda _, idx: (None, _run_q_chunk(idx)),
            None,
            jnp.arange(num_q_chunks, dtype=jnp.int32),
        )
        out = jnp.transpose(out_chunks, (1, 0, 2, 3, 4)).reshape(batch, q_len + q_pad, num_heads, value_dim)
    return out[:, :q_len, :, :]


@dataclass(frozen=True)
class BlockMaxIndexerConfig:
    """Projection dimensions and stateless block-selection policy.

    Local blocks receive infinite scores *inside* ``topk_blocks``; they are
    not appended to the selected budget. Each indexer head selects separately.
    """

    hidden_size: int
    num_heads: int
    head_dim: int
    block_size: int
    topk_blocks: int
    local_blocks: int = 0
    initializer_range: float = 0.02

    def __post_init__(self):
        if min(self.hidden_size, self.num_heads, self.head_dim, self.block_size, self.topk_blocks) < 1:
            raise ValueError("Projection dimensions, block_size and topk_blocks must be positive.")
        if self.local_blocks < 0:
            raise ValueError("local_blocks must be nonnegative.")


class BlockMaxIndexer(BaseIndexer):
    """Project, normalize, rotate and max-pool token scores independently per head.

    Norm factories and rotary callbacks allow families to retain their exact
    norm parameterization and frequency-table layout without importing models.
    Parameters live directly under ``q_proj``, ``k_proj``, ``q_norm``, ``k_norm``.
    """

    selection_spec = SelectionSpec(candidate_unit="block", output_unit="token", grouped=True)

    def __init__(
        self,
        config: BlockMaxIndexerConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        norm_factory: tp.Callable[[], spx.Module],
        gather_cos_sin: tp.Callable,
        apply_rotary: tp.Callable,
    ):
        """Build projections and family-supplied normalizers and rotary transforms."""
        self.indexer_config = config
        self.dtype, self.param_dtype, self.precision = dtype, param_dtype, precision
        self.head_dim, self.num_heads = config.head_dim, config.num_heads
        self.block_size, self.topk_blocks, self.local_blocks = config.block_size, config.topk_blocks, config.local_blocks
        self.gather_cos_sin, self.apply_rotary = gather_cos_sin, apply_rotary
        linear = partial(
            ColumnParallelLinear,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            rngs=rngs,
        )
        self.q_proj = linear(config.hidden_size, config.num_heads * config.head_dim)
        self.k_proj = linear(config.hidden_size, config.head_dim)
        self.q_norm = norm_factory()
        self.k_norm = norm_factory()

    def select_blocks(
        self,
        hidden_states,
        position_ids,
        frequencies,
        *,
        cache_view=None,
        segment_ids=None,
        q_chunk_size: int = 64,
        kv_block_chunk_size: int = 64,
    ) -> IndexerSelection:
        """Return selected causal block IDs ``[B, index_heads, Q, min(topk_blocks, num_blocks)]``.

        Scores queries against key blocks in ``(q_chunk_size, kv_block_chunk_size)``
        tiles via ``jax.lax.scan`` so no ``[B, index_heads, L, L]`` token score
        tensor is ever materialized.

        Args:
            hidden_states: Input hidden states ``[batch, seq_len, hidden_size]``.
            position_ids: Per-token positions ``[batch, seq_len]``.
            frequencies: Rotary frequency cache consumed by ``gather_cos_sin``.
            cache_view: Must be ``None`` (stateless selection only).
            segment_ids: Optional packed-sequence segment IDs ``[batch, seq_len]``
                where ``-1`` marks padding. When provided, token scores and
                ``local_blocks`` promotions are strictly confined to the query's
                own segment.
            q_chunk_size: Query tile size for the outer scan.
            kv_block_chunk_size: KV-block tile size for the inner max-pool scan.

        Returns:
            :class:`IndexerSelection` whose ``indices`` hold ``int32`` block IDs
            in ``[0, num_blocks)`` with ``-1`` for empty/ineligible slots.
        """
        if cache_view is not None:
            raise NotImplementedError(
                "BlockMaxIndexer supports stateless selection only; KV-cache decoding is unsupported."
            )
        batch, seq_len, _ = hidden_states.shape
        if seq_len == 0:
            return IndexerSelection(jnp.zeros((batch, self.num_heads, 0, 0), dtype=jnp.int32))
        idx_q = self.q_norm(self.q_proj(hidden_states).reshape(batch, seq_len, self.num_heads, self.head_dim))
        idx_k = self.k_norm(self.k_proj(hidden_states).reshape(batch, seq_len, 1, self.head_dim))
        cos, sin = self.gather_cos_sin(frequencies, position_ids, width=self.head_dim)
        cos, sin = cos[:, :, None, :].astype(idx_q.dtype), sin[:, :, None, :].astype(idx_q.dtype)
        idx_q, idx_k = self.apply_rotary(idx_q, cos, sin), self.apply_rotary(idx_k, cos, sin)
        idx_k = idx_k[:, :, 0, :]  # [B, L, D]

        bs = self.block_size
        k_pad = (-seq_len) % bs
        num_blocks = (seq_len + k_pad) // bs
        k_select = min(self.topk_blocks, num_blocks)
        k_phys = jnp.arange(seq_len + k_pad, dtype=jnp.int32).reshape(num_blocks, bs)

        if k_pad > 0:
            k_blocks = jnp.pad(idx_k, ((0, 0), (0, k_pad), (0, 0))).reshape(batch, num_blocks, bs, self.head_dim)
            k_pos_blocks = (
                jnp.pad(position_ids, ((0, 0), (0, k_pad)), constant_values=0).reshape(batch, num_blocks, bs)
                if segment_ids is not None
                else None
            )
            k_seg_blocks = (
                jnp.pad(segment_ids, ((0, 0), (0, k_pad)), constant_values=-1).reshape(batch, num_blocks, bs)
                if segment_ids is not None
                else None
            )
        else:
            k_blocks = idx_k.reshape(batch, num_blocks, bs, self.head_dim)
            k_pos_blocks = position_ids.reshape(batch, num_blocks, bs) if segment_ids is not None else None
            k_seg_blocks = segment_ids.reshape(batch, num_blocks, bs) if segment_ids is not None else None

        bk = min(max(1, int(kv_block_chunk_size)), num_blocks)
        blk_pad = (-num_blocks) % bk
        num_kv_chunks = (num_blocks + blk_pad) // bk
        if blk_pad > 0:
            k_blocks_pad = jnp.pad(k_blocks, ((0, 0), (0, blk_pad), (0, 0), (0, 0)))
            k_phys_pad = jnp.pad(k_phys, ((0, blk_pad), (0, 0)), constant_values=seq_len)
            k_pos_pad = (
                jnp.pad(k_pos_blocks, ((0, 0), (0, blk_pad), (0, 0)), constant_values=0)
                if k_pos_blocks is not None
                else None
            )
            k_seg_pad = (
                jnp.pad(k_seg_blocks, ((0, 0), (0, blk_pad), (0, 0)), constant_values=-1)
                if k_seg_blocks is not None
                else None
            )
        else:
            k_blocks_pad = k_blocks
            k_phys_pad = k_phys
            k_pos_pad = k_pos_blocks
            k_seg_pad = k_seg_blocks

        bq = min(max(1, int(q_chunk_size)), seq_len)
        q_pad = (-seq_len) % bq
        num_q_chunks = (seq_len + q_pad) // bq
        if q_pad > 0:
            q_padded = jnp.pad(idx_q, ((0, 0), (0, q_pad), (0, 0), (0, 0)))
            q_pos_padded = jnp.pad(position_ids, ((0, 0), (0, q_pad)), constant_values=0)
            q_seg_padded = (
                jnp.pad(segment_ids, ((0, 0), (0, q_pad)), constant_values=-1) if segment_ids is not None else None
            )
        else:
            q_padded = idx_q
            q_pos_padded = position_ids
            q_seg_padded = segment_ids

        local_offsets = jnp.arange(self.local_blocks, dtype=jnp.int32)[None, None, :] if self.local_blocks > 0 else None

        @jax.checkpoint
        def _score_and_pick_q_chunk(q_chunk_idx: Array) -> Array:
            q_start = q_chunk_idx * bq
            q_tile = jax.lax.dynamic_slice_in_dim(q_padded, q_start, bq, axis=1).astype(jnp.float32)
            q_pos_tile = jax.lax.dynamic_slice_in_dim(q_pos_padded, q_start, bq, axis=1)
            q_phys_tile = q_start + jnp.arange(bq, dtype=jnp.int32)
            q_seg_tile = (
                jax.lax.dynamic_slice_in_dim(q_seg_padded, q_start, bq, axis=1) if q_seg_padded is not None else None
            )

            def _kv_block_step(_, kv_chunk_idx: Array):
                kb_start = kv_chunk_idx * bk
                kb_tile = jax.lax.dynamic_slice_in_dim(k_blocks_pad, kb_start, bk, axis=1).astype(jnp.float32)
                kp_tile = jax.lax.dynamic_slice_in_dim(k_phys_pad, kb_start, bk, axis=0)
                tok_scores = jnp.einsum("bqhd,bkmd->bhqkm", q_tile, kb_tile, precision=self.precision)
                valid = kp_tile[None, None, :, :] < seq_len
                if q_seg_tile is None:
                    valid = valid & (kp_tile[None, None, :, :] <= q_pos_tile[:, :, None, None])
                else:
                    kpos_tile = jax.lax.dynamic_slice_in_dim(k_pos_pad, kb_start, bk, axis=1)
                    kseg_tile = jax.lax.dynamic_slice_in_dim(k_seg_pad, kb_start, bk, axis=1)
                    valid = (
                        valid
                        & (kp_tile[None, None, :, :] <= q_phys_tile[None, :, None, None])
                        & (kpos_tile[:, None, :, :] <= q_pos_tile[:, :, None, None])
                        & (kseg_tile[:, None, :, :] == q_seg_tile[:, :, None, None])
                        & (kseg_tile[:, None, :, :] >= 0)
                        & (q_seg_tile[:, :, None, None] >= 0)
                    )
                tok_scores = jnp.where(valid[:, None, :, :, :], tok_scores, -jnp.inf)
                return None, jnp.max(tok_scores, axis=-1)

            if num_kv_chunks == 1:
                _, blk_scores_q = _kv_block_step(None, jnp.int32(0))
            else:
                _, blk_chunks = jax.lax.scan(_kv_block_step, None, jnp.arange(num_kv_chunks, dtype=jnp.int32))
                blk_scores_q = jnp.transpose(blk_chunks, (1, 2, 3, 0, 4)).reshape(
                    batch, self.num_heads, bq, num_blocks + blk_pad
                )
            blk_scores_q = blk_scores_q[:, :, :, :num_blocks]

            if self.local_blocks > 0:
                if q_seg_tile is None:
                    local_idx = jnp.clip(q_pos_tile[:, :, None] // bs - local_offsets, 0, num_blocks - 1)
                    local_idx = jnp.broadcast_to(
                        local_idx[:, None, :, :], (batch, self.num_heads, bq, self.local_blocks)
                    )
                    blk_scores_q = jnp.put_along_axis(blk_scores_q, local_idx, jnp.inf, axis=-1, inplace=False)
                else:
                    local_idx = jnp.clip(q_phys_tile[None, :, None] // bs - local_offsets, 0, num_blocks - 1)
                    local_idx = jnp.broadcast_to(
                        local_idx[:, None, :, :], (batch, self.num_heads, bq, self.local_blocks)
                    )
                    existing = jnp.take_along_axis(blk_scores_q, local_idx, axis=-1)
                    promote_vals = jnp.where(existing > -jnp.inf, jnp.inf, -jnp.inf)
                    blk_scores_q = jnp.put_along_axis(blk_scores_q, local_idx, promote_vals, axis=-1, inplace=False)

            picked = self.select_candidates(blk_scores_q, k_select, mesh_source=self.mesh_source)
            return picked.indices

        if num_q_chunks == 1:
            selected_blocks = _score_and_pick_q_chunk(jnp.int32(0))
        else:
            _, picked_chunks = jax.lax.scan(
                lambda _, idx: (None, _score_and_pick_q_chunk(idx)),
                None,
                jnp.arange(num_q_chunks, dtype=jnp.int32),
            )
            selected_blocks = jnp.transpose(picked_chunks, (1, 2, 0, 3, 4)).reshape(
                batch, self.num_heads, seq_len + q_pad, k_select
            )
        selected_blocks = selected_blocks[:, :, :seq_len, :]
        return IndexerSelection(selected_blocks)

    def select(self, hidden_states, position_ids, frequencies, *, cache_view=None, segment_ids=None) -> IndexerSelection:
        """Return causal token IDs ``[B, index_heads, Q, topk_blocks * block_size]``.

        Padding, future members and empty blocks have ID ``-1``. The indexer is
        stateless: supplying a cache is an error, not a silent cache bypass.
        """
        selected = self.select_blocks(
            hidden_states,
            position_ids,
            frequencies,
            cache_view=cache_view,
            segment_ids=segment_ids,
        )
        batch, seq_len = hidden_states.shape[:2]
        indices = selected.indices[..., None] * self.block_size + jnp.arange(self.block_size, dtype=jnp.int32)
        valid = (selected.indices[..., None] >= 0) & (indices < seq_len)
        if segment_ids is None:
            valid = valid & (indices <= position_ids[:, None, :, None, None])
        else:
            safe_idx = jnp.clip(indices, 0, seq_len - 1)
            b_idx = jnp.arange(batch, dtype=jnp.int32)[:, None, None, None, None]
            k_pos = position_ids[b_idx, safe_idx]
            k_seg = segment_ids[b_idx, safe_idx]
            q_phys = jnp.arange(seq_len, dtype=jnp.int32)[None, None, :, None, None]
            valid = (
                valid
                & (indices <= q_phys)
                & (k_pos <= position_ids[:, None, :, None, None])
                & (k_seg == segment_ids[:, None, :, None, None])
                & (k_seg >= 0)
                & (segment_ids[:, None, :, None, None] >= 0)
            )
        indices = jnp.where(valid, indices, -1).reshape(batch, self.num_heads, seq_len, -1)
        return IndexerSelection(indices)

    def forward(
        self, hidden_states, position_ids, frequencies, *, cache_view=None, segment_ids=None
    ) -> IndexerSelection:
        """Standard selection entry point; see :meth:`select`."""
        return self.select(
            hidden_states,
            position_ids,
            frequencies,
            cache_view=cache_view,
            segment_ids=segment_ids,
        )

    def compute_block_bias(
        self,
        hidden_states,
        position_ids,
        frequencies,
        num_attention_heads,
        bias_dtype,
        *,
        segment_ids=None,
    ):
        """Expand grouped selection to GQA heads with the legacy dtype-min bias."""
        if num_attention_heads % self.num_heads:
            raise ValueError("num_attention_heads must be divisible by the indexer head count.")
        selection = self.select(hidden_states, position_ids, frequencies, segment_ids=segment_ids)
        bias = selection.to_bias(hidden_states.shape[1], bias_dtype, mask_value=jnp.finfo(bias_dtype).min)
        return jnp.repeat(bias, num_attention_heads // self.num_heads, axis=1)
