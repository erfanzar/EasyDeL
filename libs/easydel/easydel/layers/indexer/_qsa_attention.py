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

"""Shared QSA (Qwen Sparse Attention) selection, paged KV write, and gather attention helpers.

Provides model-agnostic sparse-attention routines consumed by both ``qwen4_exp``
and ``qwen4_moe``:

- :func:`qsa_prepare_cached_attention`: Pre-QKV selection routing across paged
  QSA, cached single-token decode, stateless block-sparse, and dense-bias modes.
- :func:`qsa_paged_indexer_select`, :func:`qsa_indexer_select`,
  :func:`qsa_indexer_select_block_sparse`, :func:`qsa_indexer_bias`: Indexer
  state updates and selection helpers.
- :func:`qsa_indexer_distillation_loss`: Auxiliary KL distillation over complete
  candidate blocks.
- :func:`qsa_write_v3_paged_kv`: Paged v3 KV cache writer prior to gathered attention.
- :func:`qsa_gather_attention_constraints`, :func:`qsa_paged_gather_attention`,
  :func:`qsa_decode_gather_attention`: Bounded-window sparse gather attention
  without materializing ``O(L^2)`` attention tables.
"""

from __future__ import annotations

import inspect
import math
import typing as tp

import jax
from eformer.jaximus import ImplicitArray
from ejkernel.types import MaskInfo
from jax import numpy as jnp
from jaxtyping import Array
from spectrax import common_types

from ._block_topk import BlockTopKIndexer, BlockTopKLazyScores, BlockTopKSelection, apply_partial_rope
from ._distill import indexer_distillation_loss
from ._paged_block_topk import paged_block_topk
from ._primitives import ste_score_proxy

if tp.TYPE_CHECKING:
    from easydel.caching import OperationsMetadata, RaggedPagesMetadata
    from easydel.caching.qsa import PagedQSACacheView

__all__ = (
    "QSAPagedContext",
    "QSASelectionState",
    "qsa_decode_gather_attention",
    "qsa_gather_attention_constraints",
    "qsa_indexer_bias",
    "qsa_indexer_distillation_loss",
    "qsa_indexer_select",
    "qsa_indexer_select_block_sparse",
    "qsa_paged_block_gather_attention",
    "qsa_paged_gather_attention",
    "qsa_paged_indexer_select",
    "qsa_paged_indexer_update",
    "qsa_paged_v3_attention",
    "qsa_prepare_cached_attention",
    "qsa_write_v3_paged_kv",
)


class QSAPagedContext(tp.NamedTuple):
    """Deferred paged-QSA selection state allowing under-budget steps to run dense paged attention.

    Attributes:
        all_within_budget: Scalar bool tracer, ``True`` when every live token's
            context fits inside ``indexer.token_budget`` (so QSA selects the
            entire causal prefix, equivalent to dense causal paged attention).
        q: Pre-RoPE normalized indexer queries ``[1, total_tokens, n_heads, index_dim]``.
        rows: Per-token 3-row mRoPE positions ``[total_tokens, 3]``.
        tables: Request page table ``[max_reqs, pages_per_req]``.
        req: Request index for each packed token ``[total_tokens]``.
        logical: Zero-indexed logical token offset for each packed token ``[total_tokens]``.
        valid: Live-token mask ``[total_tokens]``.
    """

    all_within_budget: Array
    q: Array
    rows: Array
    tables: Array
    req: Array
    logical: Array
    valid: Array


class QSASelectionState(tp.NamedTuple):
    """Selection outputs produced prior to QKV projection in QSA attention.

    Attributes:
        selected: Dense-cache selected token indices ``[B, 1, W]`` on pure decode,
            else ``None``.
        paged_selected: Paged-cache selected logical token indices ``[1, T, W]``,
            else ``None``.
        block_selection: Compact :class:`BlockTopKSelection` on the stateless
            block-sparse path, else ``None``.
        indexer_bias: Additive selection bias ``[B, H, Q, K]`` on the dense
            fallback path, else ``None``.
        score_proxy: Lazy or 4-D score proxy for optional indexer distillation loss.
        cache_view: Updated cache view (or ``None`` on stateless paths).
        indexer_aux_active: Whether auxiliary indexer distillation loss is active.
        paged_context: Deferred :class:`QSAPagedContext` for v3 paged attention
            routing (dense ``ragged_page_attention_v3`` when all live tokens fit
            in budget, block-aligned sparse gather otherwise), else ``None``.
    """

    selected: Array | None
    paged_selected: Array | None
    block_selection: BlockTopKSelection | None
    indexer_bias: Array | None
    score_proxy: Array | BlockTopKLazyScores | None
    cache_view: tp.Any
    indexer_aux_active: bool
    paged_context: QSAPagedContext | None = None


def _constrain_like(arr: Array, template: Array) -> Array:
    """Keep an updated cache buffer on its allocation ``NamedSharding`` so XLA donates it in place."""
    sharding = getattr(template, "sharding", None)
    if isinstance(sharding, jax.sharding.NamedSharding) and not sharding.mesh.empty:
        try:
            return jax.lax.with_sharding_constraint(arr, sharding)
        except Exception:
            return arr
    return arr


def _packed_row_of_token_fast(
    query_start_loc: Array,
    token_index: Array,
    *,
    max_row: int | Array | None = None,
) -> Array:
    """Map packed token indices to request rows without ``jax.lax.while_loop`` ``WhileThunk`` stalls.

    Bitwise identical to :func:`easydel.layers.compressed_window.packed_row_of_token`,
    using ``compare_all`` on small products and ``scan_unrolled`` (``O(log R)`` unrolled
    elementwise compares) on larger steps.
    """
    qsl = query_start_loc.astype(jnp.int32).reshape(-1)
    upper = qsl.shape[0] - 2 if max_row is None else max_row
    method = "compare_all" if int(token_index.shape[0]) * int(qsl.shape[0]) <= 16384 else "scan_unrolled"
    rows = jnp.searchsorted(qsl, token_index, side="right", method=method).astype(jnp.int32) - 1
    return jnp.clip(rows, 0, upper)


def _paged_qsa_token_map_fast(
    cache_metadata: RaggedPagesMetadata,
    total_tokens: int,
    num_pages: int,
) -> tuple[Array, Array, Array, Array, Array]:
    """Map packed current tokens to ``(row, logical, physical_page, page_offset, valid)`` without ``while_loop``."""
    if cache_metadata.query_start_loc.ndim > 1:
        raise NotImplementedError(
            "Rank-major SPMD DP (query_start_loc.ndim > 1) is not yet supported for paged QSA caches."
        )
    qsl = cache_metadata.query_start_loc.astype(jnp.int32).reshape(-1)
    num_rows = qsl.shape[0] - 1
    token_idx = jnp.arange(total_tokens, dtype=jnp.int32)
    row = _packed_row_of_token_fast(qsl, token_idx)
    live_rows = jnp.clip(cache_metadata.num_seqs.reshape(-1)[0].astype(jnp.int32), 0, num_rows)
    valid = token_idx < jnp.take(qsl, live_rows)
    old_len = cache_metadata.context_lens.astype(jnp.int32)[:num_rows] - (qsl[1:] - qsl[:-1])
    logical = jnp.take(old_len, row) + token_idx - jnp.take(qsl, row)
    page_size = int(cache_metadata.page_size)
    tables = cache_metadata.pages_tables.reshape(num_rows, -1)
    physical_page = jnp.where(valid, tables[row, jnp.clip(logical // page_size, 0, tables.shape[1] - 1)], num_pages)
    return row, logical, physical_page, logical % page_size, valid


def _is_statically_within_budget(tables: Array, page_size: int, token_budget: int) -> bool:
    """Return ``True`` when the page table capacity itself fits within ``token_budget``."""
    return int(tables.shape[1]) * int(page_size) <= int(token_budget)


# Below this packed token count on GPU inference, bypassing the per-layer
# ``all_within_budget`` ``jax.lax.cond`` avoids 10-12 ConditionalThunk D2H
# cuStreamSynchronize stalls per decode step while TileLang ``paged_pool_topk`` +
# ``qsa_paged_attention`` handles in-budget sequences identically. At or above
# this threshold (prefill buckets), the single ``lax.cond`` (<0.1 ms) lets
# in-budget steps take ``_dense_rpa_branch`` (Q-tiled pipelined
# ``ragged_page_attention_v3``) and skip ``paged_block_topk`` completely.
_GPU_TILELANG_QSA_DIRECT_MAX_TOKENS: tp.Final[int] = 256


def _gpu_tilelang_qsa_direct_enabled() -> bool:
    """Return ``True`` when GPU inference should bypass the per-layer ``all_within_budget`` ``lax.cond``."""
    from easydel.utils.helpers import check_bool_flag
    from easydel.utils.inference_mode import is_inference_mode

    if (
        not is_inference_mode()
        or jax.default_backend() not in ("gpu", "cuda")
        or check_bool_flag("FORCE_NATIVE_RUNTIME", False)
    ):
        return False
    try:
        from ejkernel.callib import has_tilelang_ffi_support
    except Exception:
        return False
    return bool(has_tilelang_ffi_support())


def _array_named_sharding(arr: Array) -> jax.sharding.NamedSharding | None:
    """Return an array or tracer's ``NamedSharding`` when available."""
    sharding = getattr(arr, "sharding", None)
    if isinstance(sharding, jax.sharding.NamedSharding) and not sharding.mesh.empty:
        return sharding
    aval = getattr(arr, "aval", None)
    aval_sharding = getattr(aval, "sharding", None)
    if isinstance(aval_sharding, jax.sharding.NamedSharding) and not aval_sharding.mesh.empty:
        return aval_sharding
    return None


def _spec_axis_size(mesh: jax.sharding.Mesh, axis: tp.Any) -> int:
    """Return total shard factor for one PartitionSpec entry on ``mesh``."""
    if axis is None:
        return 1
    names = axis if isinstance(axis, tuple) else (axis,)
    size = 1
    for name in names:
        if name in mesh.shape:
            size *= int(mesh.shape[name])
    return size


def _try_qsa_paged_attention_tilelang(
    *,
    queries: Array,
    kv_pages: Array,
    tables: Array,
    block_ids: Array,
    req: Array,
    logical: Array,
    valid: Array,
    compress_ratio: int,
    softmax_scale: float,
    pair_in_head_dim: bool,
    k_headdim: int,
    kv_heads: int,
    precision: jax.lax.PrecisionLike,
) -> Array | None:
    """Dispatch QSA block-aligned paged gather attention to TileLang on NVIDIA GPU when safe.

    Returns ``None`` on non-GPU backends, when TileLang FFI is unavailable, or when
    multi-device sharding is incompatible with zero-communication ``shard_map``.
    """
    from easydel.utils.helpers import check_bool_flag

    if jax.default_backend() not in ("gpu", "cuda") or check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return None
    if kv_pages.ndim not in (4, 5):
        return None
    if queries.dtype not in (jnp.bfloat16, jnp.float16, jnp.float32):
        return None
    if kv_pages.dtype not in (jnp.bfloat16, jnp.float16, jnp.float32):
        return None
    num_q_heads = int(queries.shape[1])
    head_dim = int(queries.shape[2])
    max_d = 512 if jnp.dtype(kv_pages.dtype) == jnp.dtype(jnp.float32) else 256
    if head_dim <= 0 or head_dim > max_d or kv_heads <= 0 or num_q_heads % kv_heads != 0:
        return None

    from ejkernel.callib import has_tilelang_ffi_support

    if not has_tilelang_ffi_support():
        return None

    from ejkernel.modules.operations.qsa_paged_attention import qsa_paged_attention

    call_kwargs: dict[str, tp.Any] = dict(
        compress_ratio=int(compress_ratio),
        softmax_scale=float(softmax_scale),
        pair_in_head_dim=bool(pair_in_head_dim),
        k_headdim=int(k_headdim),
        precision=precision,
        platform="tilelang",
    )

    ambient = jax.sharding.get_abstract_mesh()
    if not ambient.empty and ambient.manual_axes:
        auto = [n for n in ambient.axis_names if n not in ambient.manual_axes and ambient.shape[n] > 1]
        if auto:
            return None
        return qsa_paged_attention(queries, kv_pages, tables, block_ids, req, logical, valid, **call_kwargs)

    if jax.device_count() == 1:
        return qsa_paged_attention(queries, kv_pages, tables, block_ids, req, logical, valid, **call_kwargs)

    kv_sharding = _array_named_sharding(kv_pages)
    q_sharding = _array_named_sharding(queries)
    mesh = kv_sharding.mesh if kv_sharding is not None else (q_sharding.mesh if q_sharding is not None else None)
    if mesh is None:
        return None
    if int(mesh.size) == 1:
        return qsa_paged_attention(queries, kv_pages, tables, block_ids, req, logical, valid, **call_kwargs)

    kv_spec = (
        tuple(kv_sharding.spec) + (None,) * (kv_pages.ndim - len(kv_sharding.spec))
        if kv_sharding is not None
        else (None,) * kv_pages.ndim
    )
    q_spec = (
        tuple(q_sharding.spec) + (None,) * (3 - len(q_sharding.spec)) if q_sharding is not None else (None, None, None)
    )
    if (
        _spec_axis_size(mesh, kv_spec[0]) > 1
        or _spec_axis_size(mesh, kv_spec[1]) > 1
        or any(_spec_axis_size(mesh, ax) > 1 for ax in kv_spec[3:])
        or _spec_axis_size(mesh, q_spec[2]) > 1
    ):
        return None

    kv_head_ax = kv_spec[2] if _spec_axis_size(mesh, kv_spec[2]) > 1 else None
    q_head_ax = q_spec[1] if _spec_axis_size(mesh, q_spec[1]) > 1 else None
    rep = jax.sharding.PartitionSpec()

    if kv_head_ax is not None and q_head_ax == kv_head_ax and _spec_axis_size(mesh, q_spec[0]) == 1:
        shard_sz = _spec_axis_size(mesh, kv_head_ax)
        kv_group_dim = int(kv_pages.shape[2])
        if (
            num_q_heads % shard_sz == 0
            and kv_group_dim % shard_sz == 0
            and kv_heads % shard_sz == 0
            and (num_q_heads // shard_sz) % (kv_heads // shard_sz) == 0
        ):
            q_ps = jax.sharding.PartitionSpec(None, q_head_ax, None)
            kv_ps = jax.sharding.PartitionSpec(None, None, kv_head_ax, *([None] * (kv_pages.ndim - 3)))
            return qsa_paged_attention(
                queries,
                kv_pages,
                tables,
                block_ids,
                req,
                logical,
                valid,
                mesh=mesh,
                in_specs=(q_ps, kv_ps, rep, rep, rep, rep, rep),
                out_specs=q_ps,
                **call_kwargs,
            )
        return None

    if kv_head_ax is None and q_head_ax is None:
        if int(queries.shape[0]) % int(mesh.size) == 0:
            row = jax.sharding.PartitionSpec(tuple(mesh.axis_names))
            return qsa_paged_attention(
                queries,
                kv_pages,
                tables,
                block_ids,
                req,
                logical,
                valid,
                mesh=mesh,
                in_specs=(row, rep, rep, row, row, row, row),
                out_specs=row,
                **call_kwargs,
            )
        return qsa_paged_attention(
            queries,
            kv_pages,
            tables,
            block_ids,
            req,
            logical,
            valid,
            mesh=mesh,
            in_specs=(rep,) * 7,
            out_specs=rep,
            **call_kwargs,
        )
    return None


def _qsa_indexer_kernel_mesh(indexer: tp.Any, block_pages: Array) -> jax.sharding.Mesh | None:
    """Return a stage ``jax.sharding.Mesh`` for Pallas ``paged_pool_topk`` when ``block_pages`` is replicated on it."""
    mesh_source = getattr(indexer, "mesh_source", None)
    if mesh_source is None:
        return None
    raw_mesh = getattr(mesh_source, "mesh", mesh_source)
    if raw_mesh is None:
        return None
    from easydel.infra.sharding import resolve_stage_mesh

    stage_mesh = resolve_stage_mesh(raw_mesh, arr=block_pages) or raw_mesh
    jax_mesh = getattr(stage_mesh, "jax_mesh", stage_mesh)
    if not isinstance(jax_mesh, jax.sharding.Mesh) or jax_mesh.size <= 1:
        return None
    sharding = getattr(block_pages, "sharding", None)
    if isinstance(sharding, jax.sharding.NamedSharding):
        for axis in sharding.spec:
            if axis is None:
                continue
            names = axis if isinstance(axis, tuple) else (axis,)
            for name in names:
                if name in jax_mesh.shape and int(jax_mesh.shape[name]) > 1:
                    return None
    return jax_mesh


def _has_custom_paged_constraints(mask_info: MaskInfo | None, bias: Array | None = None) -> bool:
    """Return ``True`` when explicit masks, segments, or additive biases disallow the dense v3 fast path."""
    if bias is not None:
        return True
    if mask_info is None:
        return False
    mask = getattr(mask_info, "_attention_mask", None)
    if mask is not None and not getattr(mask_info, "padding_only", False):
        return True
    has_baked_mask = (
        bool(getattr(mask_info, "sliding_window_baked_in", False))
        or bool(getattr(mask_info, "chunked_mask_baked_in", False))
        or bool(getattr(mask_info, "token_type_ids_baked_in", False))
    )
    if has_baked_mask:
        return True
    if getattr(mask_info, "all_valid", False):
        return False
    if (
        getattr(mask_info, "_q_segment_ids", None) is not None
        and getattr(mask_info, "_kv_segment_ids", None) is not None
    ):
        return True
    return False


def _is_paged_qsa_view(cache_view: tp.Any) -> bool:
    """Return ``True`` when ``cache_view`` is a paged QSA cache view."""
    if cache_view is None:
        return False
    from easydel.caching import RaggedPagesCacheView
    from easydel.caching.qsa import PagedQSACacheView

    return isinstance(cache_view, PagedQSACacheView) or (
        isinstance(cache_view, RaggedPagesCacheView) and getattr(cache_view, "indexer_key_pages", None) is not None
    )


def _compute_rotary_cos_sin(
    rotary: tp.Any,
    rows: Array,
    *,
    dtype: jnp.dtype = jnp.float32,
) -> tuple[Array, Array]:
    """Compute full-width ``(cos, sin)`` from either mRoPE or plain RoPE."""
    if hasattr(rotary, "mrope_section") or "dtype" in inspect.signature(rotary.compute_cos_sin).parameters:
        return rotary.compute_cos_sin(rows, dtype=dtype)
    pos_2d = rows[0] if rows.ndim == 3 else rows
    cos_half, sin_half = rotary.compute_cos_sin(pos_2d)
    cos_full = jnp.concatenate([cos_half, cos_half], axis=-1).astype(dtype)
    sin_full = jnp.concatenate([sin_half, sin_half], axis=-1).astype(dtype)
    return cos_full, sin_full


def qsa_paged_indexer_update(
    indexer: BlockTopKIndexer,
    rotary: tp.Any,
    hidden_states: Array,
    position_ids: Array,
    cache_view: PagedQSACacheView,
    cache_metadata: RaggedPagesMetadata | OperationsMetadata,
) -> tuple[QSAPagedContext, PagedQSACacheView]:
    """Update physical-page QSA indexer sidecars in place and return deferred selection context.

    Updates ``indexer_key_pages``, ``mrope_position_pages``, and ``indexer_block_pages``
    directly with ``mode="drop"`` scatters (no sentinel-page pad/slice copies) so XLA
    donates all three sidecar buffers in place.

    Args:
        indexer: :class:`BlockTopKIndexer` module owning projections and selection params.
        rotary: Rotary embedding helper exposing ``compute_cos_sin(rows, dtype=...)``.
        hidden_states: Packed input hidden states ``[1, total_tokens, hidden_dim]``.
        position_ids: Token position IDs ``[1, total_tokens]`` or ``[3, 1, total_tokens]``.
        cache_view: Paged QSA cache view holding key, position, and block sidecar pages.
        cache_metadata: Runtime ragged-page metadata (or :class:`OperationsMetadata` wrapper).

    Returns:
        Tuple ``(paged_context, updated_cache_view)``.

    Raises:
        ValueError: If ``page_size`` is not divisible by ``indexer.compress_ratio``.
    """
    meta = getattr(cache_metadata, "ragged", None) or cache_metadata
    ratio = indexer.compress_ratio
    page_size = int(meta.page_size)
    if page_size % ratio:
        raise ValueError("Paged QSA requires page_size divisible by indexer_compress_ratio")
    total = hidden_states.shape[1]
    key_pages = cache_view.indexer_key_pages
    pos_pages = cache_view.mrope_position_pages
    block_pages = cache_view.indexer_block_pages
    num_pages = key_pages.shape[0]

    req, logical, physical, offset, valid = _paged_qsa_token_map_fast(meta, total, num_pages)
    q, raw_k = indexer.project(hidden_states)
    raw_k = raw_k.reshape(total, -1)
    rows = position_ids
    if rows.ndim == 2:
        rows = jnp.broadcast_to(rows[None], (3, *rows.shape))
    rows = rows.transpose(1, 2, 0).reshape(total, 3)

    # Direct in-place scatters with out-of-bounds sentinel ``num_pages`` dropped by
    # ``mode="drop"`` avoid padding/slicing full-cache copies and preserve XLA donation.
    target_physical = jnp.where(valid, physical, num_pages)
    safe_physical = jnp.where(valid, physical, 0)
    key_pages = _constrain_like(
        key_pages.at[target_physical, offset].set(raw_k.astype(key_pages.dtype), mode="drop"),
        key_pages,
    )
    pos_pages = _constrain_like(
        pos_pages.at[target_physical, offset].set(rows.astype(jnp.int32), mode="drop"),
        pos_pages,
    )

    group_offset = (offset // ratio) * ratio
    member_offsets = group_offset[:, None] + jnp.arange(ratio, dtype=jnp.int32)[None]
    member_keys = key_pages[safe_physical[:, None], member_offsets]
    pooled = jnp.mean(member_keys.astype(jnp.float32), axis=1).astype(raw_k.dtype)
    pooled = indexer.k_layernorm(pooled)
    block_rows = pos_pages[safe_physical, group_offset]
    block_cos, block_sin = _compute_rotary_cos_sin(rotary, block_rows.T[:, :, None], dtype=jnp.float32)
    pooled_rope = apply_partial_rope(pooled[:, None, :], block_cos, block_sin)[:, 0]

    complete = valid & ((logical + 1) % ratio == 0)
    block_in_page = group_offset // ratio
    block_page = jnp.where(complete, physical, num_pages)
    block_pages = _constrain_like(
        block_pages.at[block_page, block_in_page].set(pooled_rope.astype(block_pages.dtype), mode="drop"),
        block_pages,
    )
    cache_view = cache_view.replace(
        indexer_key_pages=key_pages,
        mrope_position_pages=pos_pages,
        indexer_block_pages=block_pages,
    )

    tables = meta.pages_tables.reshape(meta.query_start_loc.shape[0] - 1, -1)
    all_within_budget = jnp.all((logical + 1 <= indexer.token_budget) | ~valid)
    paged_context = QSAPagedContext(
        all_within_budget=all_within_budget,
        q=q,
        rows=rows,
        tables=tables,
        req=req,
        logical=logical,
        valid=valid,
    )
    return paged_context, cache_view


def qsa_paged_indexer_select(
    indexer: BlockTopKIndexer,
    rotary: tp.Any,
    hidden_states: Array,
    position_ids: Array,
    cache_view: PagedQSACacheView,
    cache_metadata: RaggedPagesMetadata | OperationsMetadata,
) -> tuple[Array, PagedQSACacheView]:
    """Update physical-page QSA history and select logical token offsets.

    Args:
        indexer: :class:`BlockTopKIndexer` module owning projections and selection params.
        rotary: Rotary embedding helper exposing ``compute_cos_sin(rows, dtype=...)``.
        hidden_states: Packed input hidden states ``[1, total_tokens, hidden_dim]``.
        position_ids: Token position IDs ``[1, total_tokens]`` or ``[3, 1, total_tokens]``.
        cache_view: Paged QSA cache view holding key, position, and block sidecar pages.
        cache_metadata: Runtime ragged-page metadata (or :class:`OperationsMetadata` wrapper).

    Returns:
        Tuple ``(selected, updated_cache_view)`` where ``selected`` has shape
        ``[1, total_tokens, budget + ratio - 1]``.

    Raises:
        ValueError: If ``page_size`` is not divisible by ``indexer.compress_ratio``.
    """
    ctx, cache_view = qsa_paged_indexer_update(
        indexer,
        rotary,
        hidden_states,
        position_ids,
        cache_view,
        cache_metadata,
    )
    total = hidden_states.shape[1]
    ratio = indexer.compress_ratio
    block_pages = cache_view.indexer_block_pages
    kernel_mesh = _qsa_indexer_kernel_mesh(indexer, block_pages)

    def _select_all(_):
        return indexer.select_prefix(ctx.logical).indices

    def _rank_blocks(_):
        q_cos, q_sin = _compute_rotary_cos_sin(rotary, ctx.rows.transpose(1, 0)[:, :, None], dtype=jnp.float32)
        q_flat = apply_partial_rope(ctx.q.reshape(total, indexer.index_n_heads, -1), q_cos, q_sin)
        block_ids = paged_block_topk(
            q_flat,
            block_pages,
            ctx.tables,
            ctx.req,
            jnp.maximum(ctx.logical + 1, 0) // ratio,
            indexer.block_topk,
            precision=indexer.precision,
            kernel_mesh=kernel_mesh,
        )
        expanded = indexer.expand_selection(
            block_ids[:, None],
            block_ids[:, None] >= 0,
            jnp.zeros((1,), jnp.int32),
            ctx.logical[:, None],
            ctx.valid[:, None],
        )
        return expanded[:, 0]

    meta = getattr(cache_metadata, "ragged", None) or cache_metadata
    if _is_statically_within_budget(ctx.tables, int(meta.page_size), indexer.token_budget):
        selected = _select_all(None)
    else:
        selected = jax.lax.cond(
            ctx.all_within_budget,
            _select_all,
            _rank_blocks,
            operand=None,
        )
    return selected[None], cache_view


def qsa_indexer_select(
    indexer: BlockTopKIndexer,
    rotary: tp.Any,
    hidden_states: Array,
    mask_info: MaskInfo | None,
    position_ids: Array,
    cache_view: tp.Any | None,
) -> tuple[Array | None, Array | None, Array | None, tp.Any]:
    """Update QSA indexer state and select visible token indices or boolean mask.

    Args:
        indexer: :class:`BlockTopKIndexer` module.
        rotary: Rotary embedding helper exposing ``compute_cos_sin(rows, dtype=...)``.
        hidden_states: Input hidden states ``[B, Q, hidden_dim]``.
        mask_info: Optional attention mask/segment metadata.
        position_ids: Token position IDs ``[B, Q]`` or ``[3, B, Q]``.
        cache_view: Optional :class:`QSACacheView` carrying raw indexer history.

    Returns:
        Tuple ``(selected, mask_sel, score_proxy, cache_view)`` where ``selected``
        holds selected token indices ``[B, Q, budget + ratio - 1]`` on the cached
        path and ``mask_sel`` is a boolean mask ``[B, 1, Q, S]`` on the state-free
        path; exactly one of them is ``None``.
    """
    from easydel.layers.linear_attention import dynamic_update_rows

    batch, seq_len = hidden_states.shape[:2]
    # ``dynamic_init`` represents ordinary padding masks with derived segment IDs
    # *and* a materialized attention mask. Only a caller-built segment-only
    # MaskInfo denotes packed documents; forwarding derived padding segments
    # would incorrectly route normal training into packed-QSA paths.
    explicit_packed_segments = (
        mask_info is not None
        and not getattr(mask_info, "all_valid", False)
        and not getattr(mask_info, "padding_only", False)
        and getattr(mask_info, "_q_segment_ids", None) is not None
    )
    rows_current = position_ids
    if rows_current.ndim == 2:
        rows_current = jnp.broadcast_to(rows_current[None], (3, *rows_current.shape))

    has_state = cache_view is not None and getattr(cache_view, "indexer_key", None) is not None
    if has_state:
        key_buffer = cache_view.indexer_key
        rows_buffer = cache_view.mrope_positions
        visible_buffer = cache_view.indexer_visible
        write_at = cache_view.indexes.astype(jnp.int32)
    else:
        key_buffer = None
        rows_buffer = None
        visible_buffer = None
        write_at = jnp.zeros((batch,), jnp.int32)

    visible_current = None
    if mask_info is not None:
        try:
            q_segment_ids, _ = mask_info.get_or_compute_segment_ids()
        except ValueError:
            q_segment_ids = None
        if q_segment_ids is not None and q_segment_ids.ndim == 3:
            q_segment_ids = q_segment_ids[:, 0, :]
        if q_segment_ids is not None and q_segment_ids.ndim == 2:
            visible_current = q_segment_ids[:, -seq_len:] >= 0
    if visible_current is None:
        visible_current = jnp.ones((batch, seq_len), jnp.bool_)

    # mRoPE tables over the full position history. The buffer is
    # batch-major [B, 3, S]; the runtime rows are [3, B, T].
    if rows_buffer is not None:
        rows_buffer = dynamic_update_rows(
            rows_buffer,
            rows_current.transpose(1, 0, 2).astype(rows_buffer.dtype),
            write_at,
            axis=1,
        )
        full_rows = rows_buffer.transpose(1, 0, 2)
    else:
        full_rows = rows_current
    cos_q, sin_q = _compute_rotary_cos_sin(rotary, rows_current, dtype=jnp.float32)

    if visible_buffer is not None:
        visible_buffer = dynamic_update_rows(visible_buffer, visible_current.astype(jnp.bool_), write_at)
        visible = visible_buffer
    else:
        visible = visible_current

    q_indices = write_at[:, None] + jnp.arange(seq_len, dtype=jnp.int32)[None, :]

    if key_buffer is not None:
        q, raw_k_new = indexer.project(hidden_states)
        key_buffer = dynamic_update_rows(key_buffer, raw_k_new.astype(key_buffer.dtype), write_at)
        if seq_len == 1 and cache_view.indexer_block_keys is not None:
            ratio = indexer.compress_ratio
            first_visible = jnp.argmax(visible.astype(jnp.int32), axis=1)
            first_visible = jnp.where(visible.any(axis=1), first_visible, 0)
            b_open = jnp.maximum(write_at - first_visible, 0) // ratio
            open_start = first_visible + b_open * ratio
            open_rows = jnp.take_along_axis(rows_buffer, open_start[:, None, None], axis=2)
            open_cos, open_sin = _compute_rotary_cos_sin(rotary, open_rows.transpose(1, 0, 2), dtype=jnp.float32)
            selected, block_keys, blocks_complete = indexer.select_step(
                q,
                q_cos=cos_q,
                q_sin=sin_q,
                key_buffer=key_buffer,
                block_keys=cache_view.indexer_block_keys,
                blocks_complete=cache_view.indexer_blocks_complete,
                visible=visible,
                open_cos=open_cos,
                open_sin=open_sin,
                write_at=write_at,
            )
            cache_view = cache_view.replace(
                indexer_key=key_buffer,
                indexer_visible=visible_buffer,
                mrope_positions=rows_buffer,
                indexer_block_keys=block_keys,
                indexer_blocks_complete=blocks_complete,
            )
            return selected, None, None, cache_view
        cos_full, sin_full = _compute_rotary_cos_sin(rotary, full_rows, dtype=jnp.float32)
        selected, seed_keys, seed_complete = indexer.select(
            q,
            key_buffer,
            q_cos=cos_q,
            q_sin=sin_q,
            k_cos=cos_full,
            k_sin=sin_full,
            visible=visible,
            q_indices=q_indices,
            return_blocks=True,
        )
        cache_view = cache_view.replace(
            indexer_key=key_buffer,
            indexer_visible=visible_buffer,
            mrope_positions=rows_buffer,
            indexer_block_keys=seed_keys.astype(cache_view.indexer_block_keys.dtype),
            indexer_blocks_complete=seed_complete,
        )
        return selected, None, None, cache_view

    cos_full, sin_full = _compute_rotary_cos_sin(rotary, full_rows, dtype=jnp.float32)
    q_segment_ids = getattr(mask_info, "_q_segment_ids", None) if explicit_packed_segments else None
    kv_segment_ids = getattr(mask_info, "_kv_segment_ids", None) if explicit_packed_segments else None
    if q_segment_ids is not None and q_segment_ids.ndim == 3:
        q_segment_ids = q_segment_ids[:, 0, :]
    if kv_segment_ids is not None and kv_segment_ids.ndim == 3:
        kv_segment_ids = kv_segment_ids[:, 0, :]
    mask_sel, _, score_proxy = indexer(
        hidden_states,
        q_cos=cos_q,
        q_sin=sin_q,
        k_cos=cos_full,
        k_sin=sin_full,
        cached_raw_k=None,
        visible=visible,
        q_indices=q_indices,
        q_segment_ids=q_segment_ids,
        kv_segment_ids=kv_segment_ids,
        return_score_proxy=True,
    )
    return None, mask_sel, score_proxy, cache_view


def qsa_indexer_select_block_sparse(
    indexer: BlockTopKIndexer,
    rotary: tp.Any,
    hidden_states: Array,
    mask_info: MaskInfo | None,
    position_ids: Array,
) -> BlockTopKSelection:
    """Select compact top-k blocks, STE scores, and tails without ``[B, H, Q, K]`` buffers.

    Args:
        indexer: :class:`BlockTopKIndexer` module.
        rotary: Rotary embedding helper exposing ``compute_cos_sin(rows, dtype=...)``.
        hidden_states: Input hidden states ``[B, Q, hidden_dim]``.
        mask_info: Optional attention mask/segment metadata.
        position_ids: Token position IDs ``[B, Q]`` or ``[3, B, Q]``.

    Returns:
        :class:`BlockTopKSelection` consumed by :func:`block_sparse_attention`.
    """
    batch, seq_len = hidden_states.shape[:2]
    explicit_packed_segments = (
        mask_info is not None
        and not getattr(mask_info, "all_valid", False)
        and not getattr(mask_info, "padding_only", False)
        and getattr(mask_info, "_q_segment_ids", None) is not None
    )
    rows_current = position_ids
    if rows_current.ndim == 2:
        rows_current = jnp.broadcast_to(rows_current[None], (3, *rows_current.shape))

    visible = None
    if mask_info is not None:
        try:
            q_seg_vis, _ = mask_info.get_or_compute_segment_ids()
        except ValueError:
            q_seg_vis = None
        if q_seg_vis is not None and q_seg_vis.ndim == 3:
            q_seg_vis = q_seg_vis[:, 0, :]
        if q_seg_vis is not None and q_seg_vis.ndim == 2:
            visible = q_seg_vis[:, -seq_len:] >= 0
    if visible is None:
        visible = jnp.ones((batch, seq_len), jnp.bool_)

    cos_full, sin_full = _compute_rotary_cos_sin(rotary, rows_current, dtype=jnp.float32)
    q_indices = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None, :], (batch, seq_len))
    q_segment_ids = getattr(mask_info, "_q_segment_ids", None) if explicit_packed_segments else None
    kv_segment_ids = getattr(mask_info, "_kv_segment_ids", None) if explicit_packed_segments else None
    if q_segment_ids is not None and q_segment_ids.ndim == 3:
        q_segment_ids = q_segment_ids[:, 0, :]
    if kv_segment_ids is not None and kv_segment_ids.ndim == 3:
        kv_segment_ids = kv_segment_ids[:, 0, :]
    return indexer.select_block_sparse(
        hidden_states,
        q_cos=cos_full,
        q_sin=sin_full,
        k_cos=cos_full,
        k_sin=sin_full,
        cached_raw_k=None,
        visible=visible,
        q_indices=q_indices,
        q_segment_ids=q_segment_ids,
        kv_segment_ids=kv_segment_ids,
    )


def qsa_indexer_bias(
    indexer: BlockTopKIndexer,
    rotary: tp.Any,
    num_heads: int,
    hidden_states: Array,
    mask_info: MaskInfo | None,
    position_ids: Array,
    cache_view: tp.Any | None,
) -> tuple[Array | None, Array | None, tp.Any]:
    """Compute the additive QSA selection bias ``[B, num_heads, Q, K]``.

    Dense fallback path used when ``output_attentions=True``, a dense KV cache
    prefill, or a custom 4-D mask is supplied.

    Args:
        indexer: :class:`BlockTopKIndexer` module.
        rotary: Rotary embedding helper exposing ``compute_cos_sin(rows, dtype=...)``.
        num_heads: Query head count to broadcast the bias over.
        hidden_states: Input hidden states ``[B, Q, hidden_dim]``.
        mask_info: Optional attention mask/segment metadata.
        position_ids: Token position IDs ``[B, Q]`` or ``[3, B, Q]``.
        cache_view: Optional :class:`QSACacheView`.

    Returns:
        Tuple ``(bias, score_proxy, cache_view)``.
    """
    batch = hidden_states.shape[0]
    selected, mask_sel, score_proxy, cache_view = qsa_indexer_select(
        indexer, rotary, hidden_states, mask_info, position_ids, cache_view
    )
    if mask_sel is None:
        mask_sel = indexer.build_mask(selected, cache_view.indexer_key.shape[1])

    # Broadcast to the full head count: the attention kernel's jaxtyping binds
    # num_heads from the bias, and a singleton head axis would clash with
    # returned per-head attention weights.
    bias = jnp.where(mask_sel, 0.0, -jnp.inf).astype(jnp.float32)
    if score_proxy is not None:
        # Zero in the primal, identity in the tangent: preserve exact hard QSA
        # attention while allowing LM gradients into indexer scores.
        bias = bias + ste_score_proxy(score_proxy, mask_sel)
    bias = jnp.broadcast_to(bias, (batch, num_heads, *bias.shape[-2:]))
    return bias, score_proxy, cache_view


def qsa_indexer_distillation_loss(
    indexer: BlockTopKIndexer,
    query_states: Array,
    key_states: Array,
    score_proxy: Array | BlockTopKLazyScores,
    mask_info: MaskInfo | None,
    *,
    softmax_scale: float,
    sinks: Array | None = None,
    precision: jax.lax.PrecisionLike = None,
) -> Array:
    """Distil attention mass over the QSA indexer's complete candidate blocks.

    Accepts either a lazy :class:`BlockTopKLazyScores` (zero ``[B, Q, K]`` and
    zero ``[B, Q, max_blocks]`` materialization, supporting both unsegmented
    padding and packed documents) or a legacy 4-D token-expanded ``score_proxy``.

    Args:
        indexer: :class:`BlockTopKIndexer` module.
        query_states: Post-RoPE queries ``[B, Q, H, D]``.
        key_states: Post-RoPE keys ``[B, Q, H_kv, D]``.
        score_proxy: Lazy or dense score proxy emitted by selection.
        mask_info: Optional attention mask/segment metadata.
        softmax_scale: Attention score scale (typically ``head_dim**-0.5``).
        sinks: Optional attention sink logits.
        precision: Matrix multiplication precision hint.

    Returns:
        Scalar unscaled distillation loss.
    """
    batch, seq = query_states.shape[:2]
    ratio = indexer.compress_ratio
    segments = None
    if mask_info is not None:
        try:
            segments, _ = mask_info.get_or_compute_segment_ids()
        except ValueError:
            pass
    if segments is not None and segments.ndim == 3:
        segments = segments[:, 0, :]
    q_positions = jnp.broadcast_to(jnp.arange(seq, dtype=jnp.int32)[None, :], (batch, seq))

    if isinstance(score_proxy, BlockTopKLazyScores):
        num_blocks = score_proxy.start_pos.shape[1]
        block_tok_offsets = (
            score_proxy.start_pos[:, :, None] + jnp.arange(ratio, dtype=jnp.int32)[None, None, :]
        ).reshape(batch, num_blocks * ratio)
        safe_offsets = jnp.clip(block_tok_offsets, 0, seq - 1)
        entry_valid = jnp.repeat(score_proxy.complete, ratio, axis=1) & (block_tok_offsets < seq)
        if segments is not None:
            entry_segments = jnp.take_along_axis(segments, safe_offsets, axis=1)
            entry_valid = entry_valid & (entry_segments >= 0)
        else:
            entry_segments = None
        keys = jnp.take_along_axis(key_states, safe_offsets[:, :, None, None], axis=1).transpose(0, 2, 1, 3)
        keys = jnp.repeat(keys, query_states.shape[2] // key_states.shape[2], axis=1)
        return indexer_distillation_loss(
            query_states.transpose(0, 2, 1, 3),
            keys,
            score_proxy,
            scaling=softmax_scale,
            sinks=sinks,
            precision=precision,
            entry_group=ratio,
            entry_valid=entry_valid,
            q_positions=q_positions,
            entry_positions=block_tok_offsets,
            q_segment_ids=segments,
            entry_segment_ids=entry_segments,
        )

    num_blocks = (seq + ratio - 1) // ratio
    visible = jnp.ones((batch, seq), jnp.bool_) if segments is None else segments >= 0
    first_visible = jnp.argmax(visible.astype(jnp.int32), axis=1)
    offsets = first_visible[:, None] + jnp.arange(seq, dtype=jnp.int32)[None, :]
    safe_offsets = jnp.minimum(offsets, seq - 1)
    entry_valid = (offsets < seq) & jnp.take_along_axis(visible, safe_offsets, axis=1)
    counts = jnp.pad(entry_valid, ((0, 0), (0, num_blocks * ratio - seq))).reshape(batch, num_blocks, ratio)
    complete = jnp.sum(counts, axis=-1) == ratio
    block_start = first_visible[:, None] + jnp.arange(num_blocks, dtype=jnp.int32)[None, :] * ratio
    block_scores = jnp.take_along_axis(score_proxy[:, 0], jnp.minimum(block_start, seq - 1)[:, None, :], axis=2)
    reachable = complete[:, None, :] & (block_start[:, None, :] + ratio - 1 <= q_positions[..., None])
    block_scores = jnp.where(reachable & visible[..., None], block_scores, -jnp.inf)
    keys = jnp.take_along_axis(key_states, safe_offsets[:, :, None, None], axis=1).transpose(0, 2, 1, 3)
    keys = jnp.repeat(keys, query_states.shape[2] // key_states.shape[2], axis=1)
    entry_segments = None if segments is None else jnp.take_along_axis(segments, safe_offsets, axis=1)
    return indexer_distillation_loss(
        query_states.transpose(0, 2, 1, 3),
        keys,
        block_scores,
        scaling=softmax_scale,
        sinks=sinks,
        precision=precision,
        entry_group=ratio,
        entry_valid=entry_valid,
        q_positions=q_positions,
        entry_positions=offsets,
        q_segment_ids=segments,
        entry_segment_ids=entry_segments,
    )


def qsa_write_v3_paged_kv(
    key_states: Array,
    value_states: Array,
    cache_view: PagedQSACacheView,
    cache_metadata: RaggedPagesMetadata | OperationsMetadata,
) -> PagedQSACacheView:
    """Write current KV tokens into ragged-page v3 storage in place before gathered attention.

    Packs only the current step's ``total`` tokens into ``cache_view.kv_pages``'s exact
    trailing layout and performs a single ``mode="drop"`` scatter directly onto
    ``kv_pages`` so XLA donates the buffer in place without copying the full KV cache.

    Args:
        key_states: Current post-RoPE keys ``[B, T, H_kv, D]``.
        value_states: Current values ``[B, T, H_kv, D]``.
        cache_view: Paged QSA cache view whose ``kv_pages`` buffer is updated.
        cache_metadata: Runtime ragged-page metadata (or :class:`OperationsMetadata` wrapper).

    Returns:
        Updated :class:`PagedQSACacheView` (unchanged for non-v3 metadata).

    Raises:
        NotImplementedError: If ``cache_view.kv_pages`` is an :class:`ImplicitArray`.
        ValueError: If storage KV-head or head-dim widths cannot accommodate the input.
    """
    from easydel.caching.ragged_page.cache import kv_pair_shares_head_dim_axis

    meta = getattr(cache_metadata, "ragged", None) or cache_metadata
    if meta.version != "v3":
        return cache_view
    kv_pages = cache_view.kv_pages
    if isinstance(kv_pages, ImplicitArray):
        raise NotImplementedError(
            "Paged-QSA v3 cannot update an implicit quantized KV cache "
            "without preserving its scales; use a concrete narrow dtype or v2"
        )
    total = key_states.shape[0] * key_states.shape[1]
    num_pages = kv_pages.shape[0]
    _, _, physical, offset, valid = _paged_qsa_token_map_fast(meta, total, cache_view.indexer_key_pages.shape[0])
    target_page = jnp.where(valid, physical, num_pages)
    key_flat = key_states.reshape(total, key_states.shape[2], key_states.shape[3])
    value_flat = value_states.reshape(total, value_states.shape[2], value_states.shape[3])

    orig_shape = kv_pages.shape
    trailing_shape = orig_shape[2:]
    pair_in_head_dim = kv_pair_shares_head_dim_axis(getattr(getattr(cache_view, "metadata", None), "k_headdim", -1))
    flat_head_slots = math.prod(trailing_shape[:-1])
    stored_kv_heads = flat_head_slots if pair_in_head_dim else flat_head_slots // 2

    if key_flat.shape[1] != stored_kv_heads:
        if stored_kv_heads % key_flat.shape[1] != 0:
            raise ValueError("v3 cache KV-head width must be a multiple of the logical width")
        repeats = stored_kv_heads // key_flat.shape[1]
        key_flat = jnp.repeat(key_flat, repeats, axis=1)
        value_flat = jnp.repeat(value_flat, repeats, axis=1)

    if pair_in_head_dim:
        stored_k_dim = int(cache_view.metadata.k_headdim)
        stored_v_dim = int(cache_view.metadata.v_headdim)
        if key_flat.shape[-1] > stored_k_dim or value_flat.shape[-1] > stored_v_dim:
            raise ValueError("v3 cache head dimension is smaller than the projected KV width")
        if key_flat.shape[-1] < stored_k_dim:
            key_flat = jnp.pad(key_flat, ((0, 0), (0, 0), (0, stored_k_dim - key_flat.shape[-1])))
        if value_flat.shape[-1] < stored_v_dim:
            value_flat = jnp.pad(value_flat, ((0, 0), (0, 0), (0, stored_v_dim - value_flat.shape[-1])))
        kv_flat = jnp.concatenate((key_flat, value_flat), axis=-1)
        if kv_flat.shape[-1] < trailing_shape[-1]:
            kv_flat = jnp.pad(kv_flat, ((0, 0), (0, 0), (0, trailing_shape[-1] - kv_flat.shape[-1])))
        kv_packed = kv_flat.reshape((total, *trailing_shape))
    else:
        stored_dim = trailing_shape[-1]
        if key_flat.shape[-1] > stored_dim or value_flat.shape[-1] > stored_dim:
            raise ValueError("v3 cache head dimension is smaller than the projected KV width")
        if key_flat.shape[-1] < stored_dim:
            key_flat = jnp.pad(key_flat, ((0, 0), (0, 0), (0, stored_dim - key_flat.shape[-1])))
        if value_flat.shape[-1] < stored_dim:
            value_flat = jnp.pad(value_flat, ((0, 0), (0, 0), (0, stored_dim - value_flat.shape[-1])))
        kv_packed = jnp.stack((key_flat, value_flat), axis=2).reshape((total, *trailing_shape))

    kv_pages = _constrain_like(
        kv_pages.at[target_page, offset].set(kv_packed.astype(kv_pages.dtype), mode="drop"),
        kv_pages,
    )
    return cache_view.replace(kv_pages=kv_pages)


def qsa_gather_attention_constraints(
    selected: Array,
    mask_info: MaskInfo | None = None,
    bias: Array | None = None,
    cache_metadata: RaggedPagesMetadata | OperationsMetadata | None = None,
) -> tuple[Array, Array | None]:
    """Gather request mask and additive-bias constraints in selected-KV coordinates.

    Segment-only masks are gathered without materializing a full Q-by-K mask.
    Explicit pairwise/per-head masks and additive biases retain their head
    dimension. Negative/out-of-range selected slots remain invalid.

    Args:
        selected: Selected logical token indices ``[B, Q, W]``, ``-1``-padded.
        mask_info: Optional effective post-concatenation mask/segment metadata.
        bias: Optional additive attention bias ``[B, H_or_1, Q, K]``.
        cache_metadata: Optional ragged-page metadata for packed-coordinate mapping.

    Returns:
        Tuple ``(valid_mask, gathered_bias)`` where ``valid_mask`` has shape
        ``[B, H_or_1, Q, W]`` and ``gathered_bias`` is ``None`` or float32
        ``[B, H_or_1, Q, W]``.
    """
    batch, queries, width = selected.shape
    valid = (selected >= 0)[:, None]
    rows = jnp.arange(batch)[:, None, None, None]
    query_rows = jnp.arange(queries)[None, None, :, None]

    packed_columns = None
    meta = None
    request_rows = None
    if cache_metadata is not None:
        meta = getattr(cache_metadata, "ragged", None) or cache_metadata
        starts = meta.query_start_loc
        request_rows = _packed_row_of_token_fast(starts, jnp.arange(queries, dtype=jnp.int32))
        old_lengths = meta.context_lens[: starts.shape[0] - 1] - (starts[1:] - starts[:-1])
        packed_columns = selected + (starts[request_rows] - old_lengths[request_rows])[None, :, None]

    def columns(length: int) -> tuple[Array, Array]:
        # Paged masks over scheduled tokens use packed coordinates; full-context
        # masks use each request's logical KV coordinates.
        if packed_columns is not None and meta is not None and request_rows is not None and length == queries:
            return packed_columns, packed_columns < meta.query_start_loc[request_rows][None, :, None]
        return selected, jnp.zeros_like(selected, dtype=jnp.bool_)

    def gather(table: Array, history_value: tp.Any) -> tuple[Array, Array, Array]:
        indices, history = columns(table.shape[-1])
        heads = jnp.arange(table.shape[1])[None, :, None, None]
        gathered = table[
            jnp.minimum(rows, table.shape[0] - 1),
            heads,
            jnp.minimum(query_rows, table.shape[2] - 1),
            jnp.clip(indices[:, None], 0, table.shape[3] - 1),
        ]
        return jnp.where(history[:, None], history_value, gathered), indices, history

    if mask_info is not None:
        mask = getattr(mask_info, "_attention_mask", None)
        if mask is not None:
            gathered, indices, history = gather(mask, True)
            valid = valid & (history | (indices < mask.shape[-1]))[:, None] & gathered.astype(jnp.bool_)
        q_segments = getattr(mask_info, "_q_segment_ids", None)
        kv_segments = getattr(mask_info, "_kv_segment_ids", None)
        if q_segments is not None and kv_segments is not None:
            indices, history = columns(kv_segments.shape[-1])
            within = history | ((indices >= 0) & (indices < kv_segments.shape[-1]))
            if getattr(mask_info, "all_valid", False):
                valid = valid & within[:, None]
            else:
                kv = jnp.take_along_axis(
                    kv_segments[:, None, :], jnp.clip(indices, 0, kv_segments.shape[-1] - 1), axis=-1
                )
                q = q_segments[:, :queries, None]
                valid = valid & (within & (q >= 0) & (history | (q == kv)))[:, None]
    gathered_bias = None if bias is None else gather(bias, 0.0)[0].astype(jnp.float32)
    if gathered_bias is not None:
        # Bias-only callers can exclude entire rows. Such a row must yield zero
        # rather than a uniform average over forbidden values.
        valid = valid & jnp.isfinite(gathered_bias)
    return jnp.broadcast_to(valid, (batch, valid.shape[1], queries, width)), gathered_bias


def _resolve_raw_kv_pages(cache_view: tp.Any) -> Array:
    """Return concrete KV page storage from ``kv_pages`` (zero-copy) or ``flattened_kv_pages()``."""
    raw_kv_pages = getattr(cache_view, "kv_pages", None)
    if raw_kv_pages is None:
        raw_kv_pages = cache_view.flattened_kv_pages()
    if isinstance(raw_kv_pages, ImplicitArray):
        raw_kv_pages = raw_kv_pages.materialize()
    return tp.cast(Array, raw_kv_pages)


def _extract_kv_from_gathered_pages(
    kv_sel: Array,
    *,
    cache_view: PagedQSACacheView,
    pair_in_head_dim: bool,
    resolved_head_dim: int,
    kv_heads: int,
) -> tuple[Array, Array]:
    """Split a gathered ``kv_pages`` slice into ``(key_sel, value_sel)`` of shape ``(..., kv_heads, head_dim)``."""
    lead_shape = kv_sel.shape[:2]
    if pair_in_head_dim:
        stored_key_width = int(cache_view.metadata.k_headdim)
        kv_flat = kv_sel.reshape((*lead_shape, kv_heads, kv_sel.shape[-1]))
        return kv_flat[..., :resolved_head_dim], kv_flat[..., stored_key_width : stored_key_width + resolved_head_dim]
    if kv_sel.ndim == 5 and kv_sel.shape[3] == 2:
        # Standard v3 layout ``[..., kv_groups, 2, stored_dim]``: direct K/V slice avoids striding.
        return kv_sel[:, :, :, 0, :resolved_head_dim], kv_sel[:, :, :, 1, :resolved_head_dim]
    kv_flat = kv_sel.reshape((*lead_shape, kv_heads * 2, kv_sel.shape[-1]))
    return kv_flat[:, :, 0::2, :resolved_head_dim], kv_flat[:, :, 1::2, :resolved_head_dim]


def qsa_paged_gather_attention(
    query_states: Array,
    cache_view: PagedQSACacheView,
    cache_metadata: RaggedPagesMetadata | OperationsMetadata,
    selected: Array,
    *,
    head_dim: int | None = None,
    num_heads: int | None = None,
    softmax_scale: float | None = None,
    mask_info: MaskInfo | None = None,
    bias: Array | None = None,
    precision: jax.lax.PrecisionLike = None,
    chunk_size: int = 64,
) -> Array:
    """Gather QSA-selected paged KV entries and attend in bounded query chunks.

    Args:
        query_states: Packed post-RoPE queries ``[1, total_tokens, H, D]``.
        cache_view: Paged QSA cache view containing updated ``kv_pages``.
        cache_metadata: Runtime ragged-page metadata (or :class:`OperationsMetadata` wrapper).
        selected: Selected logical token indices ``[1, total_tokens, W]``.
        head_dim: Per-head width (defaults to ``query_states.shape[-1]``).
        num_heads: Total query head count (defaults to ``query_states.shape[2]``).
        softmax_scale: Attention scale factor (defaults to ``head_dim**-0.5``).
        mask_info: Optional effective attention mask/segment constraints.
        bias: Optional additive attention bias.
        precision: Matrix multiplication precision hint.
        chunk_size: Maximum queries attended per loop chunk. Defaults to ``64``.

    Returns:
        Attention outputs of shape ``[1, total_tokens, H, D]``.
    """
    from easydel.caching.ragged_page.cache import kv_pair_shares_head_dim_axis

    meta = getattr(cache_metadata, "ragged", None) or cache_metadata
    total = query_states.shape[1]
    resolved_head_dim = int(query_states.shape[-1] if head_dim is None else head_dim)
    resolved_num_heads = int(query_states.shape[2] if num_heads is None else num_heads)
    scale = resolved_head_dim**-0.5 if softmax_scale is None else float(softmax_scale)
    kv_pages = _resolve_raw_kv_pages(cache_view)
    if total == 0:
        return jnp.zeros((1, 0, resolved_num_heads, resolved_head_dim), dtype=kv_pages.dtype)

    req, _, _, _, current_valid = _paged_qsa_token_map_fast(meta, total, cache_view.indexer_key_pages.shape[0])
    tables = meta.pages_tables.reshape(meta.query_start_loc.shape[0] - 1, -1)
    sel = selected[0]
    width = sel.shape[1]
    pair_in_head_dim = kv_pair_shares_head_dim_axis(getattr(getattr(cache_view, "metadata", None), "k_headdim", -1))
    flat_head_slots = math.prod(kv_pages.shape[2:-1])
    kv_heads = flat_head_slots if pair_in_head_dim else flat_head_slots // 2
    groups = resolved_num_heads // kv_heads
    keep, selected_bias = qsa_gather_attention_constraints(selected, mask_info, bias, cache_metadata)
    # Retain a singleton mask head until inside each chunk. Broadcasting across
    # all query heads here would create an unnecessary H*Q*W table.
    keep = keep[0].transpose(1, 0, 2)
    has_bias = selected_bias is not None
    if selected_bias is not None:
        selected_bias = selected_bias[0].transpose(1, 0, 2)
    chunk = min(int(chunk_size), total)
    padded = ((total + chunk - 1) // chunk) * chunk
    num_chunks = padded // chunk
    q = query_states[0].reshape(total, kv_heads, groups, resolved_head_dim)
    if padded != total:
        q = jnp.pad(q, ((0, padded - total), (0, 0), (0, 0), (0, 0)))
        req = jnp.pad(req, (0, padded - total))
        current_valid = jnp.pad(current_valid, (0, padded - total), constant_values=False)
        sel = jnp.pad(sel, ((0, padded - total), (0, 0)), constant_values=-1)
        keep = jnp.pad(keep, ((0, padded - total), (0, 0), (0, 0)), constant_values=False)
        if selected_bias is not None:
            selected_bias = jnp.pad(selected_bias, ((0, padded - total), (0, 0), (0, 0)))
    output = jnp.zeros((padded, kv_heads, groups, resolved_head_dim), dtype=kv_pages.dtype)

    def _compute_chunk(start: Array, output_buf: Array) -> Array:
        q_chunk = jax.lax.dynamic_slice(q, (start, 0, 0, 0), (chunk, kv_heads, groups, resolved_head_dim))
        req_chunk = jax.lax.dynamic_slice(req, (start,), (chunk,))
        valid_current = jax.lax.dynamic_slice(current_valid, (start,), (chunk,))
        sel_chunk = jax.lax.dynamic_slice(sel, (start, 0), (chunk, width))
        valid = (sel_chunk >= 0) & valid_current[:, None]
        safe = jnp.maximum(sel_chunk, 0)
        logical_page = safe // int(meta.page_size)
        page_offset = safe % int(meta.page_size)
        physical = tables[req_chunk[:, None], jnp.clip(logical_page, 0, tables.shape[1] - 1)]
        physical = jnp.clip(physical, 0, kv_pages.shape[0] - 1)
        kv_sel = kv_pages[physical, page_offset]
        key_sel, value_sel = _extract_kv_from_gathered_pages(
            kv_sel,
            cache_view=cache_view,
            pair_in_head_dim=pair_in_head_dim,
            resolved_head_dim=resolved_head_dim,
            kv_heads=kv_heads,
        )
        # Keep bf16/fp16 operands in native dtype with fp32 accumulation (exact for bf16 products,
        # 4-8x faster on TPU MXU than casting both operands to fp32).
        dot_dtype = key_sel.dtype
        scores = (
            jnp.einsum(
                "thgd,twhd->thgw",
                q_chunk.astype(dot_dtype),
                key_sel,
                precision=precision,
                preferred_element_type=jnp.float32,
            )
            * scale
        )
        chunk_keep = jax.lax.dynamic_slice(keep, (start, 0, 0), (chunk, keep.shape[1], width))
        chunk_keep = jnp.broadcast_to(chunk_keep, (chunk, resolved_num_heads, width))
        chunk_keep = chunk_keep.reshape(chunk, kv_heads, groups, width) & valid[:, None, None, :]
        if has_bias and selected_bias is not None:
            chunk_bias = jax.lax.dynamic_slice(selected_bias, (start, 0, 0), (chunk, selected_bias.shape[1], width))
            chunk_bias = jnp.broadcast_to(chunk_bias, (chunk, resolved_num_heads, width)).reshape(scores.shape)
            scores = scores + chunk_bias
        scores = jnp.where(chunk_keep, scores, -1e30)
        probs = jnp.where(chunk_keep, jax.nn.softmax(scores, axis=-1), 0.0)
        out = jnp.einsum(
            "thgw,twhd->thgd",
            probs.astype(value_sel.dtype),
            value_sel,
            precision=precision,
            preferred_element_type=jnp.float32,
        ).astype(output_buf.dtype)
        return jax.lax.dynamic_update_slice(output_buf, out, (start, 0, 0, 0))

    is_gpu = jax.default_backend() in ("gpu", "cuda")

    def _attend_chunk(index: Array, output_buf: Array) -> Array:
        start = index * chunk
        if is_gpu:
            # Avoid per-chunk ConditionalThunk D2H cuStreamSynchronize stalls on GPU.
            return _compute_chunk(start, output_buf)
        valid_current = jax.lax.dynamic_slice(current_valid, (start,), (chunk,))
        return jax.lax.cond(
            jnp.any(valid_current),
            lambda buf: _compute_chunk(start, buf),
            lambda buf: buf,
            output_buf,
        )

    if num_chunks == 1:
        output = _attend_chunk(jnp.int32(0), output)
    else:
        output = jax.lax.fori_loop(0, num_chunks, _attend_chunk, output)
    return output[:total].reshape(1, total, -1, resolved_head_dim)


def qsa_paged_block_gather_attention(
    query_states: Array,
    cache_view: PagedQSACacheView,
    cache_metadata: RaggedPagesMetadata | OperationsMetadata,
    block_ids: Array,
    *,
    req: Array,
    logical: Array,
    valid: Array,
    compress_ratio: int,
    head_dim: int | None = None,
    num_heads: int | None = None,
    softmax_scale: float | None = None,
    precision: jax.lax.PrecisionLike = None,
    chunk_size: int = 64,
) -> Array:
    """Gather QSA-selected contiguous KV blocks directly from paged storage and attend.

    Because QSA selects complete blocks of ``compress_ratio`` consecutive tokens (plus
    at most one incomplete tail block) and ``page_size % compress_ratio == 0``, every
    selected block lives contiguously inside one physical page. Gathering ``K_blocks + 1``
    contiguous blocks instead of ``K_blocks * compress_ratio + (compress_ratio - 1)``
    scalar token offsets cuts random gather descriptors by ``compress_ratio`` (4x for Qwen4).

    Args:
        query_states: Packed post-RoPE queries ``[1, total_tokens, H, D]``.
        cache_view: Paged QSA cache view containing updated ``kv_pages``.
        cache_metadata: Runtime ragged-page metadata (or :class:`OperationsMetadata` wrapper).
        block_ids: Top-k complete logical block IDs ``[total_tokens, block_topk]``, ``-1``-padded.
        req: Request index for each packed token ``[total_tokens]``.
        logical: Zero-indexed logical token offset for each packed token ``[total_tokens]``.
        valid: Live-token mask ``[total_tokens]``.
        compress_ratio: Consecutive tokens per QSA block.
        head_dim: Per-head width (defaults to ``query_states.shape[-1]``).
        num_heads: Total query head count (defaults to ``query_states.shape[2]``).
        softmax_scale: Attention scale factor (defaults to ``head_dim**-0.5``).
        precision: Matrix multiplication precision hint.
        chunk_size: Maximum queries attended per loop chunk. Defaults to ``64``.

    Returns:
        Attention outputs of shape ``[1, total_tokens, H, D]``.
    """
    from easydel.caching.ragged_page.cache import kv_pair_shares_head_dim_axis

    meta = getattr(cache_metadata, "ragged", None) or cache_metadata
    total = query_states.shape[1]
    resolved_head_dim = int(query_states.shape[-1] if head_dim is None else head_dim)
    resolved_num_heads = int(query_states.shape[2] if num_heads is None else num_heads)
    scale = resolved_head_dim**-0.5 if softmax_scale is None else float(softmax_scale)
    kv_pages = _resolve_raw_kv_pages(cache_view)
    if total == 0:
        return jnp.zeros((1, 0, resolved_num_heads, resolved_head_dim), dtype=kv_pages.dtype)

    ratio = int(compress_ratio)
    page_size = int(meta.page_size)
    blocks_per_page = page_size // ratio
    num_pages = kv_pages.shape[0]
    tables = meta.pages_tables.reshape(meta.query_start_loc.shape[0] - 1, -1)

    pair_in_head_dim = kv_pair_shares_head_dim_axis(getattr(getattr(cache_view, "metadata", None), "k_headdim", -1))
    flat_head_slots = math.prod(kv_pages.shape[2:-1])
    kv_heads = flat_head_slots if pair_in_head_dim else flat_head_slots // 2
    groups = resolved_num_heads // kv_heads
    stored_k_dim = (
        int(cache_view.metadata.k_headdim)
        if pair_in_head_dim and getattr(cache_view, "metadata", None) is not None
        else resolved_head_dim
    )

    tl_out = _try_qsa_paged_attention_tilelang(
        queries=query_states[0],
        kv_pages=kv_pages,
        tables=tables,
        block_ids=block_ids,
        req=req,
        logical=logical,
        valid=valid,
        compress_ratio=ratio,
        softmax_scale=scale,
        pair_in_head_dim=pair_in_head_dim,
        k_headdim=stored_k_dim,
        kv_heads=kv_heads,
        precision=precision,
    )
    if tl_out is not None:
        return tl_out[None]

    # Pure zero-copy reshape exposing contiguous blocks of ``ratio`` tokens inside each page.
    kv_blocks = kv_pages.reshape((num_pages, blocks_per_page, ratio, *kv_pages.shape[2:]))

    # Append each token's incomplete tail block as the final block slot. Complete blocks
    # satisfy ``block < (logical + 1) // ratio`` so the tail block is strictly disjoint.
    tail_len = (logical + 1) % ratio
    has_tail = valid & (tail_len != 0)
    tail_block = jnp.where(has_tail, (logical + 1) // ratio, -1)
    all_blocks = jnp.concatenate([block_ids, tail_block[:, None]], axis=1)  # [total, B_sel]
    num_sel_blocks = all_blocks.shape[1]
    width = num_sel_blocks * ratio
    k_blocks = block_ids.shape[1]

    chunk = min(int(chunk_size), total)
    padded = ((total + chunk - 1) // chunk) * chunk
    num_chunks = padded // chunk
    q = query_states[0].reshape(total, kv_heads, groups, resolved_head_dim)
    if padded != total:
        q = jnp.pad(q, ((0, padded - total), (0, 0), (0, 0), (0, 0)))
        req = jnp.pad(req, (0, padded - total))
        valid = jnp.pad(valid, (0, padded - total), constant_values=False)
        tail_len = jnp.pad(tail_len, (0, padded - total))
        all_blocks = jnp.pad(all_blocks, ((0, padded - total), (0, 0)), constant_values=-1)
    output = jnp.zeros((padded, kv_heads, groups, resolved_head_dim), dtype=kv_pages.dtype)
    intra_offsets = jnp.arange(ratio, dtype=jnp.int32)[None, :]  # [1, ratio]

    def _compute_chunk(start: Array, output_buf: Array) -> Array:
        q_chunk = jax.lax.dynamic_slice(q, (start, 0, 0, 0), (chunk, kv_heads, groups, resolved_head_dim))
        req_chunk = jax.lax.dynamic_slice(req, (start,), (chunk,))
        valid_chunk = jax.lax.dynamic_slice(valid, (start,), (chunk,))
        tail_chunk = jax.lax.dynamic_slice(tail_len, (start,), (chunk,))
        blk_chunk = jax.lax.dynamic_slice(all_blocks, (start, 0), (chunk, num_sel_blocks))

        safe_blk = jnp.maximum(blk_chunk, 0)
        logical_page = safe_blk // blocks_per_page
        block_in_page = safe_blk % blocks_per_page
        physical = tables[req_chunk[:, None], jnp.clip(logical_page, 0, tables.shape[1] - 1)]
        physical = jnp.clip(physical, 0, num_pages - 1)

        # Gather contiguous 4-token blocks: [chunk, num_sel_blocks, ratio, *kv_pages.shape[2:]]
        kv_sel = kv_blocks[physical, block_in_page]
        kv_sel = kv_sel.reshape((chunk, width, *kv_pages.shape[2:]))
        key_sel, value_sel = _extract_kv_from_gathered_pages(
            kv_sel,
            cache_view=cache_view,
            pair_in_head_dim=pair_in_head_dim,
            resolved_head_dim=resolved_head_dim,
            kv_heads=kv_heads,
        )

        # Token validity mask: full ratio tokens for valid complete blocks, ``< tail_len`` for tail block.
        complete_valid = (blk_chunk[:, :k_blocks] >= 0) & valid_chunk[:, None]
        complete_tok_valid = jnp.broadcast_to(complete_valid[:, :, None], (chunk, k_blocks, ratio))
        tail_tok_valid = (blk_chunk[:, k_blocks:] >= 0) & valid_chunk[:, None] & (intra_offsets < tail_chunk[:, None])
        tok_valid = jnp.concatenate([complete_tok_valid.reshape(chunk, k_blocks * ratio), tail_tok_valid], axis=1)

        dot_dtype = key_sel.dtype
        scores = (
            jnp.einsum(
                "thgd,twhd->thgw",
                q_chunk.astype(dot_dtype),
                key_sel,
                precision=precision,
                preferred_element_type=jnp.float32,
            )
            * scale
        )
        keep_mask = tok_valid[:, None, None, :]
        scores = jnp.where(keep_mask, scores, -1e30)
        probs = jnp.where(keep_mask, jax.nn.softmax(scores, axis=-1), 0.0)
        out = jnp.einsum(
            "thgw,twhd->thgd",
            probs.astype(value_sel.dtype),
            value_sel,
            precision=precision,
            preferred_element_type=jnp.float32,
        ).astype(output_buf.dtype)
        return jax.lax.dynamic_update_slice(output_buf, out, (start, 0, 0, 0))

    is_gpu = jax.default_backend() in ("gpu", "cuda")

    def _attend_chunk(index: Array, output_buf: Array) -> Array:
        start = index * chunk
        if is_gpu:
            # Avoid per-chunk ConditionalThunk D2H cuStreamSynchronize stalls on GPU.
            return _compute_chunk(start, output_buf)
        valid_chunk = jax.lax.dynamic_slice(valid, (start,), (chunk,))
        return jax.lax.cond(
            jnp.any(valid_chunk),
            lambda buf: _compute_chunk(start, buf),
            lambda buf: buf,
            output_buf,
        )

    if num_chunks == 1:
        output = _attend_chunk(jnp.int32(0), output)
    else:
        output = jax.lax.fori_loop(0, num_chunks, _attend_chunk, output)
    return output[:total].reshape(1, total, -1, resolved_head_dim)


def qsa_paged_v3_attention(
    *,
    indexer: BlockTopKIndexer,
    rotary: tp.Any,
    attention_performer: tp.Any,
    query_states: Array,
    key_states: Array,
    value_states: Array,
    mode: tp.Any,
    cache_view: PagedQSACacheView,
    cache_metadata: RaggedPagesMetadata | OperationsMetadata,
    paged_context: QSAPagedContext,
    head_dim: int,
    num_heads: int,
    softmax_scale: float | None = None,
    mask_info: MaskInfo | None = None,
    causal: bool = True,
    sliding_window: int | None = None,
    softmax_aux: Array | None = None,
    precision: jax.lax.PrecisionLike = None,
    chunk_size: int = 64,
) -> tuple[Array, PagedQSACacheView]:
    """Run v3 paged QSA attention with a dense ``ragged_page_attention_v3`` fast path under budget.

    When every live token's context is within ``indexer.token_budget`` (``all_within_budget``),
    QSA selects the full causal prefix, which is mathematically identical to dense causal
    paged attention; this branch executes ``attention_performer.forward`` (``ragged_page_attention_v3``)
    directly without allocating selection indices or running gather attention. On GPU prefill
    buckets where only tokens inside the leading ``prefix_cap = min(total, max_num_seqs)`` window
    exceed ``token_budget`` (mixed continuous-batching decode + in-budget prefill), a 3-way
    ``jax.lax.switch`` runs dense ``ragged_page_attention_v3`` once for the full batch (updating
    ``kv_pages`` once) and runs ``paged_block_topk`` + read-only ``qsa_paged_block_gather_attention``
    solely on the ``[:prefix_cap]`` slice, overwriting only over-budget prefix tokens. When any
    token at or past ``prefix_cap`` exceeds budget, it runs the full sparse QSA branch.
    """
    out_dtype = query_states.dtype
    total = query_states.shape[1]
    ratio = indexer.compress_ratio
    kernel_mesh = _qsa_indexer_kernel_mesh(indexer, cache_view.indexer_block_pages)

    def _dense_rpa_branch(operand):
        q_b, k_b, v_b, kv_pages_b, _block_pages_b, _q_idx_b, _rows_b, _tables_b, _req_b, _logical_b, _valid_b = operand
        branch_view = cache_view.replace(kv_pages=kv_pages_b)
        attentions = attention_performer.forward(
            query_states=q_b,
            key_states=k_b,
            value_states=v_b,
            mode=mode,
            bias=None,
            cache_metadata=cache_metadata,
            cache_view=branch_view,
            init_bias=None,
            mask_info=mask_info,
            causal=causal,
            sliding_window=sliding_window,
            softmax_aux=softmax_aux,
            precision=precision,
        )
        updated_kv = kv_pages_b if attentions.cache_view is None else attentions.cache_view.kv_pages
        return attentions.attention_outputs.astype(out_dtype), updated_kv

    def _sparse_qsa_branch(operand):
        q_b, k_b, v_b, kv_pages_b, block_pages_b, q_idx_b, rows_b, tables_b, req_b, logical_b, valid_b = operand
        q_cos, q_sin = _compute_rotary_cos_sin(rotary, rows_b.transpose(1, 0)[:, :, None], dtype=jnp.float32)
        q_flat = apply_partial_rope(q_idx_b.reshape(total, indexer.index_n_heads, -1), q_cos, q_sin)
        block_ids = paged_block_topk(
            q_flat,
            block_pages_b,
            tables_b,
            req_b,
            jnp.maximum(logical_b + 1, 0) // ratio,
            indexer.block_topk,
            precision=indexer.precision,
            kernel_mesh=kernel_mesh,
        )
        branch_view = qsa_write_v3_paged_kv(k_b, v_b, cache_view.replace(kv_pages=kv_pages_b), cache_metadata)
        attn_out = qsa_paged_block_gather_attention(
            q_b,
            branch_view,
            cache_metadata,
            block_ids,
            req=req_b,
            logical=logical_b,
            valid=valid_b,
            compress_ratio=ratio,
            head_dim=head_dim,
            num_heads=num_heads,
            softmax_scale=softmax_scale,
            precision=precision,
            chunk_size=chunk_size,
        )
        return attn_out.astype(out_dtype), branch_view.kv_pages

    operand = (
        query_states,
        key_states,
        value_states,
        cache_view.kv_pages,
        cache_view.indexer_block_pages,
        paged_context.q,
        paged_context.rows,
        paged_context.tables,
        paged_context.req,
        paged_context.logical,
        paged_context.valid,
    )
    meta = getattr(cache_metadata, "ragged", None) or cache_metadata
    qsl = getattr(meta, "query_start_loc", None)
    qsl_is_1d = qsl is not None and getattr(qsl, "ndim", 0) == 1
    prefix_cap = min(int(total), int(paged_context.tables.shape[0]))
    gpu_direct = _gpu_tilelang_qsa_direct_enabled()
    use_prefix_switch = (
        gpu_direct and int(total) >= _GPU_TILELANG_QSA_DIRECT_MAX_TOKENS and qsl_is_1d and 0 < prefix_cap < int(total)
    )

    def _prefix_sparse_rpa_branch(operand):
        q_b, _k_b, _v_b, _kv_pages_b, block_pages_b, q_idx_b, rows_b, tables_b, req_b, logical_b, valid_b = operand
        dense_out, updated_kv = _dense_rpa_branch(operand)

        rows_p = rows_b[:prefix_cap]
        req_p = req_b[:prefix_cap]
        logical_p = logical_b[:prefix_cap]
        valid_p = valid_b[:prefix_cap]
        over_p = valid_p & (logical_p + 1 > indexer.token_budget)

        q_cos_p, q_sin_p = _compute_rotary_cos_sin(rotary, rows_p.transpose(1, 0)[:, :, None], dtype=jnp.float32)
        q_flat_p = apply_partial_rope(
            q_idx_b.reshape(total, indexer.index_n_heads, -1)[:prefix_cap],
            q_cos_p,
            q_sin_p,
        )
        # Skip block scoring and KV gathers on in-budget/invalid prefix slots.
        reachable_p = jnp.where(over_p, jnp.maximum(logical_p + 1, 0) // ratio, jnp.int32(0))
        block_ids_p = paged_block_topk(
            q_flat_p,
            block_pages_b,
            tables_b,
            req_p,
            reachable_p,
            indexer.block_topk,
            precision=indexer.precision,
            kernel_mesh=kernel_mesh,
        )
        # Read-only gather on already-updated kv_pages (no duplicate KV write).
        updated_view = cache_view.replace(kv_pages=updated_kv)
        sparse_prefix_out = qsa_paged_block_gather_attention(
            q_b[:, :prefix_cap],
            updated_view,
            cache_metadata,
            block_ids_p,
            req=req_p,
            logical=logical_p,
            valid=over_p,
            compress_ratio=ratio,
            head_dim=head_dim,
            num_heads=num_heads,
            softmax_scale=softmax_scale,
            precision=precision,
            chunk_size=chunk_size,
        ).astype(out_dtype)

        merged_prefix = jnp.where(over_p[None, :, None, None], sparse_prefix_out, dense_out[:, :prefix_cap])
        # Concatenate instead of dynamic-update-slice (.at[:, :prefix_cap].set): XLA's
        # DynamicSliceFusion rejects a DUS targeting an in-place aliased TVM-FFI output.
        merged_out = jnp.concatenate([merged_prefix, dense_out[:, prefix_cap:]], axis=1)
        return merged_out.astype(out_dtype), updated_kv

    if _is_statically_within_budget(paged_context.tables, int(meta.page_size), indexer.token_budget):
        attn_output, updated_kv_pages = _dense_rpa_branch(operand)
    elif gpu_direct and int(total) < _GPU_TILELANG_QSA_DIRECT_MAX_TOKENS:
        # Avoid per-layer ConditionalThunk D2H cuStreamSynchronize stalls on GPU
        # decode/small-batch steps (10-12 stalls/step); _sparse_qsa_branch handles
        # seq_len <= token_budget identically via TileLang paged_pool_topk +
        # qsa_paged_attention.
        attn_output, updated_kv_pages = _sparse_qsa_branch(operand)
    elif use_prefix_switch:
        # Single 3-way switch (1 D2H sync, identical to 2-way cond):
        #   0: all live tokens within budget -> full dense RPA v3
        #   1: over-budget tokens strictly inside [:prefix_cap] (mixed decode +
        #      in-budget prefill) -> dense RPA v3 once + sparse QSA on [:prefix_cap]
        #   2: over-budget prefill tokens at >= prefix_cap -> full sparse QSA
        over_budget = paged_context.valid & (paged_context.logical + 1 > indexer.token_budget)
        tail_within_budget = ~jnp.any(over_budget[prefix_cap:])
        branch_idx = jnp.where(
            paged_context.all_within_budget,
            jnp.int32(0),
            jnp.where(tail_within_budget, jnp.int32(1), jnp.int32(2)),
        )
        attn_output, updated_kv_pages = jax.lax.switch(
            branch_idx,
            (_dense_rpa_branch, _prefix_sparse_rpa_branch, _sparse_qsa_branch),
            operand,
        )
    else:
        attn_output, updated_kv_pages = jax.lax.cond(
            paged_context.all_within_budget,
            _dense_rpa_branch,
            _sparse_qsa_branch,
            operand,
        )
    return attn_output, cache_view.replace(kv_pages=updated_kv_pages)


def qsa_decode_gather_attention(
    query_states: Array,
    key_states: Array,
    value_states: Array,
    selected: Array,
    *,
    head_dim: int | None = None,
    num_heads: int | None = None,
    softmax_scale: float | None = None,
    mask_info: MaskInfo | None = None,
    bias: Array | None = None,
    precision: jax.lax.PrecisionLike = None,
) -> Array:
    """Attend only the QSA-selected tokens for a single-token decode step.

    Gathering the bounded ``token_budget + tail`` positions avoids scanning the
    entire dense KV cache or materializing a ``[B, H, 1, S]`` float32 bias.

    Args:
        query_states: Post-RoPE queries ``[B, 1, H, D]``.
        key_states: Full dense key buffer (post-concat) ``[B, S, H_kv, D]``.
        value_states: Full dense value buffer (post-concat) ``[B, S, H_kv, D]``.
        selected: Selected token indices ``[B, 1, W]``, ``-1``-padded.
        head_dim: Per-head width (defaults to ``query_states.shape[-1]``).
        num_heads: Total query head count (defaults to ``query_states.shape[2]``).
        softmax_scale: Attention scale factor (defaults to ``head_dim**-0.5``).
        mask_info: Optional effective post-concatenation mask/segment constraints.
        bias: Optional effective additive bias gathered with selected KV rows.
        precision: Matrix multiplication precision hint.

    Returns:
        Attention output ``[B, 1, H, D]``.
    """
    batch = query_states.shape[0]
    resolved_head_dim = int(query_states.shape[-1] if head_dim is None else head_dim)
    resolved_num_heads = int(query_states.shape[2] if num_heads is None else num_heads)
    scale = resolved_head_dim**-0.5 if softmax_scale is None else float(softmax_scale)

    sel = selected[:, 0, :]  # [B, W] - decode carries one query per row
    valid = sel >= 0
    safe = jnp.where(valid, sel, 0)
    rows = jnp.arange(batch, dtype=jnp.int32)[:, None]
    key_sel = key_states[rows, safe]  # [B, W, H_kv, D]
    value_sel = value_states[rows, safe]

    kv_heads = key_sel.shape[2]
    groups = resolved_num_heads // kv_heads
    q = query_states[:, 0].reshape(batch, kv_heads, groups, resolved_head_dim)
    scores = jnp.einsum(
        "bhgd,bwhd->bhgw",
        q.astype(jnp.float32),
        key_sel.astype(jnp.float32),
        precision=precision,
    )
    scores = scores * scale
    keep, selected_bias = qsa_gather_attention_constraints(selected, mask_info, bias)
    keep = jnp.broadcast_to(keep, (batch, resolved_num_heads, 1, sel.shape[-1]))
    keep = keep.reshape(batch, kv_heads, groups, sel.shape[-1])
    keep = keep & (sel < key_states.shape[1])[:, None, None]
    if selected_bias is not None:
        selected_bias = jnp.broadcast_to(selected_bias, (batch, resolved_num_heads, 1, sel.shape[-1]))
        scores = scores + selected_bias.reshape(scores.shape)
    scores = jnp.where(keep, scores, -1e30)
    probs = jnp.where(keep, jax.nn.softmax(scores, axis=-1), 0.0)
    out = jnp.einsum("bhgw,bwhd->bhgd", probs.astype(value_sel.dtype), value_sel, precision=precision)
    return out.reshape(batch, 1, -1, resolved_head_dim)


def qsa_prepare_cached_attention(
    indexer: BlockTopKIndexer | None,
    rotary: tp.Any,
    num_heads: int,
    hidden_states: Array,
    mask_info: MaskInfo | None,
    position_ids: Array,
    *,
    mode: tp.Any = None,
    cache_view: tp.Any | None = None,
    cache_metadata: tp.Any | None = None,
    output_attentions: bool = False,
    softmax_aux: Array | None = None,
    sliding_window: int | None = None,
    dropout_prob: float = 0.0,
    indexer_aux_loss_coef: float = 0.0,
    causal: bool = True,
) -> QSASelectionState:
    """Route pre-QKV QSA selection across paged, cached-decode, block-sparse, and bias paths.

    Args:
        indexer: :class:`BlockTopKIndexer` module, or ``None`` when QSA is disabled.
        rotary: Rotary embedding helper exposing ``compute_cos_sin(rows, dtype=...)``.
        num_heads: Query head count for the attention layer.
        hidden_states: Layer input hidden states ``[B, T, hidden_dim]``.
        mask_info: Optional attention mask/segment metadata.
        position_ids: Token position IDs ``[B, T]`` or ``[3, B, T]``.
        mode: Runtime execution mode (``MODE_TRAIN``, ``MODE_PREFILL``, ``MODE_DECODE``).
        cache_view: Optional KV/QSA cache view (dense or paged).
        cache_metadata: Optional runtime cache metadata.
        output_attentions: Whether attention weights were requested.
        softmax_aux: Optional attention sink logits.
        sliding_window: Optional sliding-window size.
        dropout_prob: Attention dropout probability.
        indexer_aux_loss_coef: Non-negative indexer distillation loss weight.

    Returns:
        :class:`QSASelectionState` bundling selection artifacts and the updated cache view.

    Raises:
        ValueError: If training with a cache is requested while ``indexer`` is enabled,
            or if paged QSA is invoked without ``cache_metadata``.
        NotImplementedError: If ``output_attentions=True`` is requested with paged QSA.
    """
    sequence_length = hidden_states.shape[1]
    if mode == common_types.MODE_TRAIN and cache_view is not None and indexer is not None:
        raise ValueError(
            "QSA training with a cache is unsupported because hard cached selection "
            "does not carry the indexer score-gradient surrogate; use stateless training"
        )
    is_paged_qsa = _is_paged_qsa_view(cache_view)
    if output_attentions and is_paged_qsa:
        raise NotImplementedError("output_attentions=True is not supported by paged QSA; use a dense cache/backend")

    if indexer is None:
        return QSASelectionState(
            selected=None,
            paged_selected=None,
            block_selection=None,
            indexer_bias=None,
            score_proxy=None,
            cache_view=cache_view,
            indexer_aux_active=False,
        )

    indexer_aux_active = cache_view is None and cache_metadata is None and float(indexer_aux_loss_coef) > 0.0
    has_custom_4d_mask = (
        mask_info is not None
        and getattr(mask_info, "_attention_mask", None) is not None
        and not getattr(mask_info, "padding_only", False)
    )
    use_block_sparse_path = (
        cache_view is None
        and not output_attentions
        and softmax_aux is None
        and sliding_window is None
        and not has_custom_4d_mask
        and float(dropout_prob) == 0.0
    )

    selected = None
    paged_selected = None
    paged_context = None
    block_selection = None
    indexer_bias = None
    score_proxy = None

    if is_paged_qsa:
        if cache_metadata is None:
            raise ValueError("Paged QSA requires RaggedPagesMetadata")
        meta = getattr(cache_metadata, "ragged", None) or cache_metadata
        use_deferred_v3 = (
            getattr(meta, "version", None) == "v3"
            and getattr(meta, "request_distribution", None) is not None
            and softmax_aux is None
            and sliding_window is None
            and causal
            and not _has_custom_paged_constraints(mask_info)
            and not isinstance(getattr(cache_view, "kv_pages", None), ImplicitArray)
        )
        if use_deferred_v3:
            paged_context, cache_view = qsa_paged_indexer_update(
                indexer, rotary, hidden_states, position_ids, cache_view, cache_metadata
            )
        else:
            paged_selected, cache_view = qsa_paged_indexer_select(
                indexer, rotary, hidden_states, position_ids, cache_view, cache_metadata
            )
    elif (
        sequence_length == 1
        and cache_view is not None
        and getattr(cache_view, "indexer_key", None) is not None
        and getattr(cache_view, "indexer_block_keys", None) is not None
        and not output_attentions
    ):
        # Pure decode step: select indices only; the gathered path attends them
        # directly without materializing a full-width bias.
        selected, _, _, cache_view = qsa_indexer_select(
            indexer, rotary, hidden_states, mask_info, position_ids, cache_view
        )
    elif use_block_sparse_path:
        indexer_inputs = jax.lax.stop_gradient(hidden_states) if indexer_aux_active else hidden_states
        block_selection = qsa_indexer_select_block_sparse(indexer, rotary, indexer_inputs, mask_info, position_ids)
        score_proxy = block_selection.lazy_scores
    else:
        indexer_inputs = jax.lax.stop_gradient(hidden_states) if indexer_aux_active else hidden_states
        indexer_bias, score_proxy, cache_view = qsa_indexer_bias(
            indexer, rotary, num_heads, indexer_inputs, mask_info, position_ids, cache_view
        )

    return QSASelectionState(
        selected=selected,
        paged_selected=paged_selected,
        block_selection=block_selection,
        indexer_bias=indexer_bias,
        score_proxy=score_proxy,
        cache_view=cache_view,
        indexer_aux_active=indexer_aux_active,
        paged_context=paged_context,
    )
