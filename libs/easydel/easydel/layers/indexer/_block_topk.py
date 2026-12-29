# Copyright 2026 The EasyDeL Author @erfanzar (Erfan Zare Chavoshi).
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

"""Block-granular budgeted top-k token indexer (Qwen4-Exp QSA).

Reference semantics (HF ``Qwen4ExpTextQSAIndexer``), restated vectorized:

1. A fused ``index_qk_proj`` maps hidden states to indexer queries
   (``n_heads`` heads) and one raw key per token (``kv_heads == 1``).
2. Queries are per-head RMSNormed and RoPEd at their *own* positions; raw keys
   are cached **unnormed and unroped** -- compression happens at read time.
3. For each query, the visible prefix (causal + padding) is grouped into
   complete blocks of ``compress_ratio`` consecutive visible tokens; each block
   is mean-pooled, RMSNormed, and RoPEd at the block's *start* position.
4. Scores are ``sum_h relu(q_h . k_block) / sqrt(head_dim)``; the top
   ``budget // compress_ratio`` blocks are expanded back to their member
   tokens, and the trailing incomplete block is always appended.
5. The result is a boolean mask ``[batch, 1, q_len, kv_len]`` the attention
   layer ANDs with its causal mask.

The vectorization assumes the visible set per row is a contiguous prefix
(positions ``first_visible..q``), which is exactly what causal masking with
optional padding produces. Everything is fixed-shape and jit-safe; invalid
selections are ``-1``-padded and scattered to a drop slot, matching the
reference.

Weight layout matches the checkpoint: ``index_qk_proj.weight``
``[(n_heads + kv_heads) * head_dim, hidden]`` (EasyDeL stores the transpose),
``q_layernorm.weight`` / ``k_layernorm.weight`` ``[head_dim]`` with the
zero-centred ``(1 + w)`` convention.
"""

from __future__ import annotations

import math
import typing as tp

import jax
import spectrax as spx
from jax import numpy as jnp
from jax.sharding import AxisType, NamedSharding, PartitionSpec
from jaxtyping import Array, Bool, Float, Int

from ..linears import ColumnParallelLinear
from ..norms import RMSNorm
from ..rotary import apply_rope_split_half
from ._block_max import (
    _array_named_sharding,
    _is_batch_or_jvp_tracer,
    _normalize_spec,
    _resolve_gpu_mesh,
    _spec_axis_size,
)
from ._selection import BaseIndexer, IndexerSelection, SelectionSpec

__all__ = ("BlockTopKIndexer", "BlockTopKLazyScores", "BlockTopKSelection", "apply_partial_rope")


def _try_gpu_tilelang_block_topk_select(
    *,
    q_roped: Array,
    block_keys: Array,
    complete: Array,
    block_end: Array,
    q_idx: Array,
    q_valid: Array,
    block_seg: Array | None,
    q_seg: Array | None,
    k_pick: int,
    precision: jax.lax.PrecisionLike,
) -> tuple[Array, Array] | None:
    """Dispatch ``BlockTopKIndexer.select_block_sparse`` scoring + top-k to TileLang GPU when eligible."""
    from easydel.utils.helpers import check_bool_flag

    if jax.default_backend() not in ("gpu", "cuda") or check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return None
    if _is_batch_or_jvp_tracer(q_roped, block_keys, complete, block_end, q_idx, q_valid, block_seg, q_seg):
        return None

    batch, q_len, num_heads, head_dim = (int(x) for x in q_roped.shape)
    num_blocks = int(block_keys.shape[1])
    k_int = int(k_pick)
    if (
        batch == 0
        or q_len == 0
        or num_blocks == 0
        or k_int <= 0
        or k_int > 1024
        or num_heads <= 0
        or num_heads > 32
        or head_dim <= 0
        or head_dim > 256
        or q_roped.dtype not in (jnp.bfloat16, jnp.float16, jnp.float32)
        or block_keys.dtype not in (jnp.bfloat16, jnp.float16, jnp.float32)
    ):
        return None

    try:
        from ejkernel.callib import has_tilelang_ffi_support
    except Exception:
        return None
    if not has_tilelang_ffi_support():
        return None

    can_run, active_mesh = _resolve_gpu_mesh(q_roped)
    if not can_run:
        return None

    from ejkernel.modules.operations.qsa_block_topk_select import qsa_block_topk_select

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
        q_sharding = _array_named_sharding(q_roped)
        k_sharding = _array_named_sharding(block_keys)
        is_concrete_named = (
            isinstance(q_roped, jax.Array)
            and not isinstance(q_roped, jax.core.Tracer)
            and isinstance(q_sharding, NamedSharding)
        )

        b_ax: tp.Any = None
        q_ax: tp.Any = None
        if isinstance(q_sharding, NamedSharding) and (all_explicit or is_concrete_named):
            q_spec = _normalize_spec(q_sharding.spec, 4)
            k_spec = _normalize_spec(k_sharding.spec, 3) if isinstance(k_sharding, NamedSharding) else (None,) * 3
            if q_spec[2] is not None or q_spec[3] is not None or k_spec[1] is not None or k_spec[2] is not None:
                return None
            b_ax = q_spec[0]
            if k_spec[0] not in (None, b_ax):
                return None
            q_ax = q_spec[1]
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

            sp_sz = int(mesh_shape.get("sp", 1))
            if sp_sz > 1 and q_len % sp_sz == 0:
                q_ax = "sp"

        in_specs = (
            PartitionSpec(b_ax, q_ax, None, None),  # q_roped
            PartitionSpec(b_ax, None, None),  # block_keys
            PartitionSpec(b_ax, None),  # complete
            PartitionSpec(b_ax, None),  # block_end
            PartitionSpec(b_ax, q_ax),  # q_idx
            PartitionSpec(b_ax, q_ax),  # q_valid
            PartitionSpec(b_ax, None),  # block_seg
            PartitionSpec(b_ax, q_ax),  # q_seg
        )
        out_ps = PartitionSpec(b_ax, q_ax, None)
        shard_kwargs = dict(
            mesh=active_mesh,
            in_specs=in_specs,
            out_specs=(out_ps, out_ps),
        )

    return qsa_block_topk_select(
        q_roped,
        block_keys,
        complete,
        block_end,
        q_idx,
        q_valid,
        block_seg,
        q_seg,
        k_pick=k_int,
        sm_scale=1.0 / math.sqrt(head_dim),
        precision=precision,
        platform="tilelang",
        **shard_kwargs,
    )


class BlockTopKLazyScores(tp.NamedTuple):
    """Lazy Q-tiled block scores for :class:`BlockTopKIndexer` satisfying :class:`LazyIndexerScores`.

    Evaluates ``[batch, size, max_blocks]`` block scores one query tile at a
    time without materializing ``[batch, q_len, kv_len]`` or
    ``[batch, q_len, max_blocks]`` score tensors.
    """

    q_roped: Array
    block_keys: Array
    complete: Array
    start_pos: Array
    block_end: Array
    q_idx: Array
    q_valid: Array
    block_seg: Array | None = None
    q_seg: Array | None = None
    precision: tp.Any = None

    def pad_rows(self, pad: int) -> BlockTopKLazyScores:
        """Append ``pad`` unreachable query rows for query-tile scans."""
        if pad <= 0:
            return self
        return self._replace(
            q_roped=jnp.pad(self.q_roped, ((0, 0), (0, pad), (0, 0), (0, 0))),
            q_idx=jnp.pad(self.q_idx.astype(jnp.int32), ((0, 0), (0, pad)), constant_values=-1),
            q_valid=jnp.pad(self.q_valid, ((0, 0), (0, pad)), constant_values=False),
            q_seg=(
                jnp.pad(self.q_seg.astype(jnp.int32), ((0, 0), (0, pad)), constant_values=-1)
                if self.q_seg is not None
                else None
            ),
        )

    def score_rows(self, start: Array, size: int) -> Array:
        """Return ``[batch, size, max_blocks]`` fp32 block scores for ``start .. start + size``."""
        q_slice = jax.lax.dynamic_slice_in_dim(self.q_roped, start, size, axis=1)
        q_idx_slice = jax.lax.dynamic_slice_in_dim(self.q_idx, start, size, axis=1)
        q_valid_slice = jax.lax.dynamic_slice_in_dim(self.q_valid, start, size, axis=1)
        scores = jnp.einsum(
            "bqhd,bld->bqhl",
            q_slice.astype(jnp.float32),
            self.block_keys.astype(jnp.float32),
            precision=self.precision,
        )
        scores = jnp.sum(jax.nn.relu(scores), axis=2) / math.sqrt(q_slice.shape[-1])
        open_mask = self.complete[:, None, :] & (self.block_end[:, None, :] <= q_idx_slice[..., None])
        open_mask = open_mask & q_valid_slice[..., None]
        if self.block_seg is not None and self.q_seg is not None:
            q_seg_slice = jax.lax.dynamic_slice_in_dim(self.q_seg, start, size, axis=1)
            open_mask = (
                open_mask & (self.block_seg[:, None, :] == q_seg_slice[..., None]) & (q_seg_slice[..., None] >= 0)
            )
        return jnp.where(open_mask, scores, -jnp.inf)


class BlockTopKSelection(tp.NamedTuple):
    """Compact block-granular QSA selection without dense ``[B, Q, K]`` buffers.

    Attributes:
        block_starts: Physical start KV indices of selected blocks
            ``[batch, 1, q_len, k_pick]`` (``-1`` for empty slots).
        selected_scores: Float32 scores for the selected blocks
            ``[batch, 1, q_len, k_pick]`` carrying straight-through gradients.
        tail_indices: Trailing incomplete-block token indices
            ``[batch, 1, q_len, compress_ratio - 1]`` (``-1``-padded).
        lazy_scores: :class:`BlockTopKLazyScores` for lazy KL distillation.
        q_indices: Physical KV-aligned query offsets ``[batch, q_len]``.
        visible: Boolean key visibility mask ``[batch, kv_len]``.
        q_segment_ids: Packed query segment IDs ``[batch, q_len]`` or ``None``.
        kv_segment_ids: Packed key segment IDs ``[batch, kv_len]`` or ``None``.
    """

    block_starts: Array
    selected_scores: Array
    tail_indices: Array
    lazy_scores: BlockTopKLazyScores
    q_indices: Array
    visible: Array
    q_segment_ids: Array | None = None
    kv_segment_ids: Array | None = None


def apply_partial_rope(
    x: Float[Array, "... dim"],
    cos: Float[Array, "... rotary"],
    sin: Float[Array, "... rotary"],
) -> Float[Array, "... dim"]:
    """Apply NeoX-style (split-half) RoPE to the leading ``cos.shape[-1]`` channels.

    The trailing channels past the rotary width pass through unchanged. This is
    the ``apply_rotary_pos_emb`` of the reference: ``rotate_half`` pairs
    channel ``i`` with ``i + rotary/2`` inside the rotated prefix only.

    Args:
        x: Tensor whose trailing axis carries the rotated prefix.
        cos: Cosines, broadcastable to ``x[..., :rotary_dim]``.
        sin: Sines, same shape rules as ``cos``.

    Returns:
        Rotated tensor with the same shape as ``x``.
    """
    return apply_rope_split_half(x, cos, sin, unsqueeze_dim=None, compute_dtype=None)


class BlockTopKIndexer(BaseIndexer):
    """Qwen4-Exp QSA indexer: block top-k token selection for sparse attention.

    Attributes:
        index_qk_proj: Fused projection to indexer queries + raw token keys.
        q_layernorm: Per-head RMSNorm on queries (before RoPE).
        k_layernorm: RMSNorm on pooled block keys (before RoPE).
    """

    selection_spec = SelectionSpec(candidate_unit="block", output_unit="token")

    def __init__(
        self,
        hidden_size: int,
        index_n_heads: int,
        index_kv_heads: int,
        index_head_dim: int,
        indexer_budget: int,
        indexer_compress_ratio: int,
        eps: float = 1e-6,
        *,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        rngs: spx.Rngs,
    ) -> None:
        """Build the indexer.

        Args:
            hidden_size: Model hidden width (input width of ``index_qk_proj``).
            index_n_heads: Number of indexer query heads.
            index_kv_heads: Number of indexer key heads; QSA requires ``1``.
            index_head_dim: Per-head indexer width.
            indexer_budget: Maximum number of tokens selected from complete
                blocks per query; must divide by ``indexer_compress_ratio``.
            indexer_compress_ratio: Tokens mean-pooled into one block key.
            eps: RMSNorm epsilon.
            dtype: Activation dtype.
            param_dtype: Parameter storage dtype.
            precision: Matmul precision.
            rngs: Random number generators.

        Raises:
            ValueError: On the same invariants the reference config validates.
        """
        if index_kv_heads != 1:
            raise ValueError(f"BlockTopKIndexer requires indexer_kv_heads=1, got {index_kv_heads}.")
        if indexer_budget % indexer_compress_ratio:
            raise ValueError("indexer_budget must be divisible by indexer_compress_ratio.")
        self.hidden_size = hidden_size
        self.index_n_heads = index_n_heads
        self.index_kv_heads = index_kv_heads
        self.index_head_dim = index_head_dim
        self.token_budget = indexer_budget
        self.compress_ratio = indexer_compress_ratio
        self.block_topk = indexer_budget // indexer_compress_ratio
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        self.index_qk_proj = ColumnParallelLinear(
            hidden_size,
            (index_n_heads + index_kv_heads) * index_head_dim,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(0.02),
            rngs=rngs,
        )
        norm_kwargs = dict(
            eps=eps,
            dtype=jnp.float32,
            param_dtype=param_dtype,
            scale_offset=1.0,
            kernel_init=jax.nn.initializers.zeros,
            rngs=rngs,
        )
        self.q_layernorm = RMSNorm(index_head_dim, **norm_kwargs)
        self.k_layernorm = RMSNorm(index_head_dim, **norm_kwargs)

    def project(self, hidden_states: Float[Array, "batch seq hidden"]) -> tuple[Array, Array]:
        """Project hidden states to indexer queries and raw token keys.

        Args:
            hidden_states: ``[batch, seq, hidden]`` (the current tokens only).

        Returns:
            ``(q, raw_k)``: queries ``[batch, seq, n_heads, head_dim]``
            (normed, not yet roped) and raw keys ``[batch, seq, head_dim]``
            (neither normed nor roped -- cache these verbatim).
        """
        batch, seq = hidden_states.shape[:2]
        qk = self.index_qk_proj(hidden_states)
        # Split on the head axis, not the lane axis: slicing the lane axis
        # before the f32 norm aborts XLA:TPU compilation (jax 0.11.2, libtpu
        # 0.0.48) for bf16 inputs at seq >= 4096. The values are identical.
        qk = qk.reshape(batch, seq, self.index_n_heads + 1, self.index_head_dim)
        q = self.q_layernorm(qk[:, :, : self.index_n_heads])
        return q, qk[:, :, self.index_n_heads]

    def score_blocks(self, q: Array, block_keys: Array) -> Array:
        """Score dense roped blocks, preserving the dense head-reduction order.

        Args:
            q: Roped queries ``[batch, queries, heads, dim]``.
            block_keys: Normed, roped keys ``[batch, blocks, dim]``.

        Returns:
            Float32 block scores ``[batch, queries, blocks]``.
        """
        scores = jnp.einsum(
            "bqhd,bld->bqhl",
            q.astype(jnp.float32),
            block_keys.astype(jnp.float32),
            # Older serialized GraphDefs predate the scorer precision field.
            precision=getattr(self, "precision", None),
        )
        return jnp.sum(jax.nn.relu(scores), axis=2) / math.sqrt(self.index_head_dim)

    def score_paged_blocks(self, q: Array, physical_keys: Array, physical_block: Array) -> Array:
        """Score mapped physical blocks without a token-by-head-by-page tensor.

        Args:
            q: Roped queries ``[tokens, heads, dim]``.
            physical_keys: Normed, roped keys ``[physical_blocks, dim]``.
            physical_block: Logical-to-physical block map ``[tokens, blocks]``.

        Returns:
            Float32 scores in logical block order ``[tokens, blocks]``.

        Heads accumulate sequentially on TPU to avoid ``[tokens, heads, physical_blocks]``
        memory blowups; on GPU, vectorized head chunks (capped at 32 MiB fp32) avoid
        ``fori_loop`` ``WhileThunk`` D2H host syncs while preserving exact fp32 math.
        """
        q_score = q.astype(jnp.float32)
        k_score = physical_keys.astype(jnp.float32)
        precision = getattr(self, "precision", None)

        if jax.default_backend() == "gpu" and self.index_n_heads <= 64:
            tokens = int(q.shape[0])
            heads = int(self.index_n_heads)
            phys_blocks = int(physical_keys.shape[0])
            max_elems = 8_388_608
            per_head_elems = max(1, tokens * phys_blocks)
            head_chunk = max(1, min(heads, max_elems // per_head_elems))
            if head_chunk >= heads:
                head_scores = jnp.einsum("thd,pd->thp", q_score, k_score, precision=precision)
                physical_scores = jnp.sum(jax.nn.relu(head_scores), axis=1)
            else:
                physical_scores = jnp.zeros((tokens, phys_blocks), dtype=jnp.float32)
                for h0 in range(0, heads, head_chunk):
                    h1 = min(h0 + head_chunk, heads)
                    if h1 - h0 == 1:
                        chunk_scores = jnp.einsum("td,pd->tp", q_score[:, h0], k_score, precision=precision)
                        physical_scores = physical_scores + jax.nn.relu(chunk_scores)
                    else:
                        chunk_scores = jnp.einsum("thd,pd->thp", q_score[:, h0:h1, :], k_score, precision=precision)
                        physical_scores = physical_scores + jnp.sum(jax.nn.relu(chunk_scores), axis=1)
        else:

            def score_head(head, accum):
                head_scores = jnp.einsum("td,pd->tp", q_score[:, head], k_score, precision=precision)
                return accum + jax.nn.relu(head_scores)

            physical_scores = jax.lax.fori_loop(
                0,
                self.index_n_heads,
                score_head,
                jnp.zeros((q.shape[0], physical_keys.shape[0]), dtype=jnp.float32),
            )
        scores = jnp.take_along_axis(physical_scores, physical_block, axis=1)
        return scores / math.sqrt(self.index_head_dim)

    def select_blocks(
        self,
        scores: Array,
        *,
        first_visible: Array,
        q_indices: Array,
        q_live: Array,
        kv_len: int | None = None,
    ) -> IndexerSelection:
        """Rank masked block scores and expand them to tokens plus the tail.

        Args:
            scores: ``[batch, queries, blocks]``; invalid blocks are ``-inf``.
            first_visible: First compact visible offset per batch row.
            q_indices: Compact query offsets ``[batch, queries]``.
            q_live: Whether each query has a visible prefix.
            kv_len: When given (``blocks * ratio >= kv_len``), also return the
                selection as a dense ``[batch, queries, kv_len]`` mask.

        Returns:
            Token selection with fixed width ``token_budget + ratio - 1``.
            Positive infinity is a valid score; negative infinity is not.
        """
        picked = self.select_candidates(scores, min(self.block_topk, scores.shape[-1]), mesh_source=self.mesh_source)
        selected = self.expand_selection(picked.indices, picked.indices >= 0, first_visible, q_indices, q_live)
        if kv_len is None or picked.mask is None:
            return IndexerSelection(selected)
        mask = self._expand_selection_mask(picked.mask, first_visible, q_indices, q_live, kv_len)
        return IndexerSelection(selected, mask=mask)

    def select_paged(
        self, q: Array, physical_keys: Array, physical_block: Array, q_indices: Array, valid: Array
    ) -> IndexerSelection:
        """Select logical token offsets from already prepared paged block keys.

        Physical page writes, mapping and RoPE preparation belong to the model;
        scoring, causal block eligibility, ranking and expansion belong here.

        Args:
            q: Roped queries ``[tokens, heads, dim]``.
            physical_keys: Normed, roped physical block keys.
            physical_block: Physical block id for each logical block per query.
            q_indices: Logical query token offsets ``[tokens]``.
            valid: Live query flags ``[tokens]``.

        Returns:
            Logical token indices ``[tokens, token_budget + ratio - 1]``.
        """
        scores = self.score_paged_blocks(q, physical_keys, physical_block)
        block = jnp.arange(scores.shape[-1], dtype=jnp.int32)[None, :]
        complete = block * self.compress_ratio + self.compress_ratio - 1 <= q_indices[:, None]
        scores = jnp.where(complete & valid[:, None], scores, -jnp.inf)
        selection = self.select_blocks(
            scores[:, None, :],
            first_visible=jnp.zeros_like(q_indices),
            q_indices=q_indices[:, None],
            q_live=(q_indices >= 0)[:, None],
        )
        return IndexerSelection(selection.indices[:, 0])

    def select_prefix(self, q_indices: Array) -> IndexerSelection:
        """Return every logical prefix token when all queries are within budget.

        Args:
            q_indices: Logical query offsets of any leading shape.

        Returns:
            Prefix tokens with a fixed trailing width and ``-1`` padding.
        """
        token = jnp.arange(self.token_budget + self.compress_ratio - 1, dtype=jnp.int32)
        return IndexerSelection(jnp.where(token <= q_indices[..., None], token, -1))

    def _prepare_blocks(
        self,
        q: Float[Array, "batch qseq heads dim"],
        raw_k: Float[Array, "batch kv dim"],
        *,
        q_cos: Float[Array, "batch qseq rotary"],
        q_sin: Float[Array, "batch qseq rotary"],
        k_cos: Float[Array, "batch kv rotary"],
        k_sin: Float[Array, "batch kv rotary"],
        visible: Bool[Array, "batch kv"] | None = None,
        q_indices: Int[Array, "batch qseq"] | None = None,
        q_segment_ids: Int[Array, "batch qseq"] | None = None,
        kv_segment_ids: Int[Array, "batch kv"] | None = None,
    ) -> dict[str, tp.Any]:
        """Pool complete blocks (unsegmented or segment-local) and rope Q / block keys."""
        batch, q_len, _n_heads, _head_dim = q.shape
        kv_len = raw_k.shape[1]
        ratio = self.compress_ratio
        max_blocks = max(1, (kv_len + ratio - 1) // ratio)

        q_roped = apply_partial_rope(q, q_cos[:, :, None, :], q_sin[:, :, None, :])

        if visible is None:
            visible = jnp.ones((batch, kv_len), jnp.bool_)
        else:
            visible = visible.astype(jnp.bool_)
        if q_indices is None:
            q_indices = jnp.arange(q_len, dtype=jnp.int32)[None, :] + (kv_len - q_len)
        q_idx = jnp.broadcast_to(q_indices.astype(jnp.int32), (batch, q_len))

        segmented = q_segment_ids is not None or kv_segment_ids is not None
        if segmented and (q_segment_ids is None or kv_segment_ids is None):
            raise ValueError("q_segment_ids and kv_segment_ids must be provided together")

        batch_idx = jnp.arange(batch, dtype=jnp.int32)[:, None]
        if segmented:
            q_seg = q_segment_ids.astype(jnp.int32)
            kv_seg = kv_segment_ids.astype(jnp.int32)
            valid_tok = visible & (kv_seg >= 0)
            eff_seg = jnp.where(valid_tok, kv_seg, -1)
            pos_k = jnp.broadcast_to(jnp.arange(kv_len, dtype=jnp.int32)[None, :], (batch, kv_len))
            is_run_start = jnp.concatenate(
                [jnp.ones((batch, 1), jnp.bool_), eff_seg[:, 1:] != eff_seg[:, :-1]],
                axis=1,
            )
            run_start = jax.lax.associative_scan(jnp.maximum, jnp.where(is_run_start, pos_k, 0), axis=1)
            is_run_end = jnp.concatenate(
                [eff_seg[:, :-1] != eff_seg[:, 1:], jnp.ones((batch, 1), jnp.bool_)],
                axis=1,
            )
            run_end = jax.lax.associative_scan(
                jnp.minimum,
                jnp.where(is_run_end, pos_k, kv_len - 1),
                axis=1,
                reverse=True,
            )
            run_len = run_end - run_start + 1
            local_offset = pos_k - run_start
            in_complete_block = valid_tok & (((local_offset // ratio) + 1) * ratio <= run_len)
            is_complete_start = in_complete_block & ((local_offset % ratio) == 0)
            block_id = jnp.where(in_complete_block, jnp.cumsum(is_complete_start.astype(jnp.int32), axis=1) - 1, -1)
            member = in_complete_block
            safe_block_id = jnp.clip(block_id, 0, max_blocks - 1)

            block_sum = jnp.zeros((batch, max_blocks, raw_k.shape[-1]), jnp.float32)
            block_sum = block_sum.at[batch_idx, safe_block_id].add(
                jnp.where(member[..., None], raw_k.astype(jnp.float32), 0.0)
            )
            block_cnt = jnp.zeros((batch, max_blocks), jnp.float32)
            block_cnt = block_cnt.at[batch_idx, safe_block_id].add(member.astype(jnp.float32))
            pooled = block_sum / jnp.maximum(block_cnt, 1.0)[..., None]
            pooled = self.k_layernorm(pooled.astype(raw_k.dtype))
            complete = block_cnt >= ratio

            start_pos = jnp.zeros((batch, max_blocks), jnp.int32)
            start_pos = start_pos.at[batch_idx, safe_block_id].add(jnp.where(is_complete_start, pos_k, 0))
            block_seg_plus1 = jnp.zeros((batch, max_blocks), jnp.int32)
            block_seg_plus1 = block_seg_plus1.at[batch_idx, safe_block_id].add(
                jnp.where(is_complete_start, kv_seg + 1, 0)
            )
            block_seg = block_seg_plus1 - 1

            safe_q_idx = jnp.clip(q_idx, 0, kv_len - 1)
            q_seg_start = jnp.take_along_axis(run_start, safe_q_idx, axis=1)
            q_kv_seg = jnp.take_along_axis(eff_seg, safe_q_idx, axis=1)
            q_live = (q_seg >= 0) & (q_idx >= 0) & (q_idx < kv_len) & (q_kv_seg == q_seg)
            q_valid = q_live
            first_visible = None
        else:
            q_seg = None
            kv_seg = None
            block_seg = None
            compact_positions = jnp.arange(kv_len, dtype=jnp.int32)[None, :]
            first_visible = jnp.argmax(visible.astype(jnp.int32), axis=1)
            has_visible = visible.any(axis=1)
            first_visible = jnp.where(has_visible, first_visible, 0)

            rel = compact_positions - first_visible[:, None]
            block_id = jnp.where(rel >= 0, rel // ratio, -1)
            member = (block_id >= 0) & visible
            safe_block_id = jnp.clip(block_id, 0, max_blocks - 1)

            block_sum = jnp.zeros((batch, max_blocks, raw_k.shape[-1]), jnp.float32)
            block_sum = block_sum.at[batch_idx, safe_block_id].add(
                jnp.where(member[..., None], raw_k.astype(jnp.float32), 0.0)
            )
            block_cnt = jnp.zeros((batch, max_blocks), jnp.float32)
            block_cnt = block_cnt.at[batch_idx, safe_block_id].add(member.astype(jnp.float32))
            pooled = block_sum / jnp.maximum(block_cnt, 1.0)[..., None]
            pooled = self.k_layernorm(pooled.astype(raw_k.dtype))
            complete = block_cnt >= ratio

            start_pos = first_visible[:, None] + jnp.arange(max_blocks, dtype=jnp.int32)[None, :] * ratio
            start_pos = jnp.clip(start_pos, 0, kv_len - 1)
            q_seg_start = jnp.broadcast_to(first_visible[:, None], (batch, q_len))
            q_live = (q_idx - first_visible[:, None]) >= 0
            safe_q_idx = jnp.clip(q_idx, 0, kv_len - 1)
            q_valid = (q_idx >= 0) & (q_idx < kv_len) & jnp.take_along_axis(visible, safe_q_idx, axis=1)

        safe_start_pos = jnp.clip(start_pos, 0, kv_len - 1)
        blk_cos = jnp.take_along_axis(k_cos, safe_start_pos[..., None], axis=1)
        blk_sin = jnp.take_along_axis(k_sin, safe_start_pos[..., None], axis=1)
        block_keys = apply_partial_rope(pooled, blk_cos, blk_sin)
        block_end = start_pos + (ratio - 1)

        return {
            "q_roped": q_roped,
            "block_keys": block_keys,
            "complete": complete,
            "start_pos": start_pos,
            "block_end": block_end,
            "block_seg": block_seg,
            "block_id": block_id,
            "safe_block_id": safe_block_id,
            "member": member,
            "first_visible": first_visible,
            "q_seg_start": q_seg_start,
            "q_idx": q_idx,
            "q_live": q_live,
            "q_valid": q_valid,
            "q_seg": q_seg,
            "kv_seg": kv_seg,
            "visible": visible,
            "segmented": segmented,
            "max_blocks": max_blocks,
        }

    def select_block_sparse(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        *,
        q_cos: Float[Array, "batch seq rotary"],
        q_sin: Float[Array, "batch seq rotary"],
        k_cos: Float[Array, "batch kv rotary"],
        k_sin: Float[Array, "batch kv rotary"],
        cached_raw_k: Float[Array, "batch prefix dim"] | None = None,
        visible: Bool[Array, "batch kv"] | None = None,
        q_indices: Int[Array, "batch seq"] | None = None,
        q_segment_ids: Int[Array, "batch seq"] | None = None,
        kv_segment_ids: Int[Array, "batch kv"] | None = None,
        q_chunk_size: int = 64,
    ) -> BlockTopKSelection:
        """Select compact top-k block starts, STE block scores, and tail indices.

        Tiles scoring and top-k selection over ``q_chunk_size`` queries via
        ``jax.lax.scan`` so neither ``[B, Q, K]`` masks/proxies nor
        ``[B, Q, max_blocks]`` dense block-score matrices are materialized.
        """
        q, raw_k = self.project(hidden_states)
        raw_k_full = jnp.concatenate([cached_raw_k, raw_k], axis=1) if cached_raw_k is not None else raw_k
        batch, q_len = q.shape[:2]
        ratio = self.compress_ratio
        info = self._prepare_blocks(
            q,
            raw_k_full,
            q_cos=q_cos,
            q_sin=q_sin,
            k_cos=k_cos,
            k_sin=k_sin,
            visible=visible,
            q_indices=q_indices,
            q_segment_ids=q_segment_ids,
            kv_segment_ids=kv_segment_ids,
        )
        max_blocks = info["max_blocks"]
        k_pick = min(self.block_topk, max_blocks)
        lazy_scores = BlockTopKLazyScores(
            q_roped=info["q_roped"],
            block_keys=info["block_keys"],
            complete=info["complete"],
            start_pos=info["start_pos"],
            block_end=info["block_end"],
            q_idx=info["q_idx"],
            q_valid=info["q_valid"],
            block_seg=info["block_seg"],
            q_seg=info["q_seg"],
            precision=getattr(self, "precision", None),
        )
        if q_len == 0:
            return BlockTopKSelection(
                block_starts=jnp.zeros((batch, 1, 0, k_pick), jnp.int32),
                selected_scores=jnp.zeros((batch, 1, 0, k_pick), jnp.float32),
                tail_indices=jnp.zeros((batch, 1, 0, max(ratio - 1, 0)), jnp.int32),
                lazy_scores=lazy_scores,
                q_indices=info["q_idx"],
                visible=info["visible"],
                q_segment_ids=info["q_seg"],
                kv_segment_ids=info["kv_seg"],
            )

        gpu_picked = _try_gpu_tilelang_block_topk_select(
            q_roped=info["q_roped"],
            block_keys=info["block_keys"],
            complete=info["complete"],
            block_end=info["block_end"],
            q_idx=info["q_idx"],
            q_valid=info["q_valid"],
            block_seg=info["block_seg"],
            q_seg=info["q_seg"],
            k_pick=k_pick,
            precision=getattr(self, "precision", None),
        )
        if gpu_picked is not None:
            picked_idx, blk_scores = gpu_picked
            picked_idx = jax.ad_checkpoint.checkpoint_name(picked_idx, "attn_fwd_out")
            blk_scores = jax.ad_checkpoint.checkpoint_name(blk_scores, "attn_fwd_out")
            picked_valid = picked_idx >= 0
            safe_picked = jnp.clip(picked_idx, 0, max_blocks - 1)
            blk_starts = jnp.where(
                picked_valid,
                jnp.take_along_axis(info["start_pos"][:, None, :], safe_picked, axis=2),
                -1,
            )
            q_idx_arr = info["q_idx"]
            q_seg_start = info["q_seg_start"]
            q_live_valid = info["q_live"] & info["q_valid"]
            rel_q = q_idx_arr - q_seg_start
            n_complete = jnp.where(q_live_valid, (rel_q + 1) // ratio, 0)
            tail_start = q_seg_start + n_complete * ratio
            tail_offsets = jnp.arange(max(ratio - 1, 0), dtype=jnp.int32)
            tails = tail_start[..., None] + tail_offsets
            tail_valid = (tails <= q_idx_arr[..., None]) & q_live_valid[..., None]
            tails = jnp.where(tail_valid, tails, -1)
            return BlockTopKSelection(
                block_starts=blk_starts[:, None, :, :],
                selected_scores=blk_scores[:, None, :, :],
                tail_indices=tails[:, None, :, :],
                lazy_scores=lazy_scores,
                q_indices=info["q_idx"],
                visible=info["visible"],
                q_segment_ids=info["q_seg"],
                kv_segment_ids=info["kv_seg"],
            )

        bq = min(max(1, int(q_chunk_size)), q_len)
        q_pad = (-q_len) % bq
        num_q_chunks = (q_len + q_pad) // bq
        padded_lazy = lazy_scores.pad_rows(q_pad)
        q_seg_start_pad = (
            jnp.pad(info["q_seg_start"], ((0, 0), (0, q_pad)), constant_values=0) if q_pad > 0 else info["q_seg_start"]
        )
        q_live_pad = (
            jnp.pad(info["q_live"] & info["q_valid"], ((0, 0), (0, q_pad)), constant_values=False)
            if q_pad > 0
            else (info["q_live"] & info["q_valid"])
        )
        tail_offsets = jnp.arange(max(ratio - 1, 0), dtype=jnp.int32)
        start_pos = info["start_pos"]

        @jax.checkpoint
        def _pick_chunk(chunk_idx: Array) -> tuple[Array, Array, Array]:
            q_start = chunk_idx * bq
            scores_q = padded_lazy.score_rows(q_start, bq)
            picked = self.select_candidates(scores_q, k_pick, mesh_source=self.mesh_source)
            picked_idx = picked.indices
            picked_valid = picked_idx >= 0
            safe_picked = jnp.clip(picked_idx, 0, max_blocks - 1)
            blk_starts_q = jnp.where(
                picked_valid,
                jnp.take_along_axis(start_pos[:, None, :], safe_picked, axis=2),
                -1,
            )
            safe_scores_q = jnp.where(jnp.isfinite(scores_q), scores_q, 0.0)
            blk_scores_q = jnp.where(
                picked_valid,
                jnp.take_along_axis(safe_scores_q, safe_picked, axis=2),
                0.0,
            )
            q_idx_q = jax.lax.dynamic_slice_in_dim(padded_lazy.q_idx, q_start, bq, axis=1)
            q_seg_start_q = jax.lax.dynamic_slice_in_dim(q_seg_start_pad, q_start, bq, axis=1)
            q_live_q = jax.lax.dynamic_slice_in_dim(q_live_pad, q_start, bq, axis=1)
            rel_q = q_idx_q - q_seg_start_q
            n_complete = jnp.where(q_live_q, (rel_q + 1) // ratio, 0)
            tail_start = q_seg_start_q + n_complete * ratio
            tail_q = tail_start[..., None] + tail_offsets
            tail_valid = (tail_q <= q_idx_q[..., None]) & q_live_q[..., None]
            tail_q = jnp.where(tail_valid, tail_q, -1)
            return blk_starts_q, blk_scores_q, tail_q

        if num_q_chunks == 1:
            blk_starts, blk_scores, tails = _pick_chunk(jnp.int32(0))
        else:
            _, (blk_starts_c, blk_scores_c, tails_c) = jax.lax.scan(
                lambda _, idx: (None, _pick_chunk(idx)),
                None,
                jnp.arange(num_q_chunks, dtype=jnp.int32),
            )
            blk_starts = jnp.transpose(blk_starts_c, (1, 0, 2, 3)).reshape(batch, q_len + q_pad, k_pick)
            blk_scores = jnp.transpose(blk_scores_c, (1, 0, 2, 3)).reshape(batch, q_len + q_pad, k_pick)
            tails = jnp.transpose(tails_c, (1, 0, 2, 3)).reshape(batch, q_len + q_pad, max(ratio - 1, 0))

        return BlockTopKSelection(
            block_starts=blk_starts[:, :q_len, :][:, None, :, :],
            selected_scores=blk_scores[:, :q_len, :][:, None, :, :],
            tail_indices=tails[:, :q_len, :][:, None, :, :],
            lazy_scores=lazy_scores,
            q_indices=info["q_idx"],
            visible=info["visible"],
            q_segment_ids=info["q_seg"],
            kv_segment_ids=info["kv_seg"],
        )

    def select(
        self,
        q: Float[Array, "batch qseq heads dim"],
        raw_k: Float[Array, "batch kv dim"],
        *,
        q_cos: Float[Array, "batch qseq rotary"],
        q_sin: Float[Array, "batch qseq rotary"],
        k_cos: Float[Array, "batch kv rotary"],
        k_sin: Float[Array, "batch kv rotary"],
        visible: Bool[Array, "batch kv"] | None = None,
        kv_positions: Int[Array, "batch kv"] | None = None,
        q_indices: Int[Array, "batch qseq"] | None = None,
        q_segment_ids: Int[Array, "batch qseq"] | None = None,
        kv_segment_ids: Int[Array, "batch kv"] | None = None,
        return_blocks: bool = False,
        return_score_proxy: bool = False,
        return_selection: bool = False,
    ) -> Int[Array, "batch qseq budget+ratio-1"]:
        """Select up to ``token_budget`` visible tokens per query.

        Args:
            q: Indexer queries (normed, unroped), current tokens only.
            raw_k: Raw indexer keys for the *full* prefix (cached + current).
            q_cos, q_sin: RoPE tables at the current query positions.
            k_cos, k_sin: RoPE tables at every prefix position.
            visible: Boolean prefix visibility (padding); ``None`` means all
                positions visible. Causality is handled here from positions, so
                pass the padding mask only.
            kv_positions: Accepted for API compatibility; block membership uses
                compact buffer indices, not RoPE positions.
            q_indices: Absolute sequence index of each query (defaults to the
                trailing ``q_len`` positions, i.e. an unpadded prefill). Pass
                explicitly when decoding into a pre-sized buffer.
            q_segment_ids: Optional packed query segment IDs ``[batch, qseq]``
                (``-1`` for padding). Must be paired with ``kv_segment_ids``.
            kv_segment_ids: Optional packed KV segment IDs ``[batch, kv]``.
            return_selection: Return an :class:`IndexerSelection` that also
                carries the dense ``[batch, qseq, kv]`` mask in place of the
                bare indices.

        Returns:
            Token indices ``[batch, qseq, token_budget + compress_ratio - 1]``,
            ``-1``-padded, reference-compatible.
        """
        del kv_positions
        batch, q_len = q.shape[:2]
        kv_len = raw_k.shape[1]
        ratio = self.compress_ratio
        info = self._prepare_blocks(
            q,
            raw_k,
            q_cos=q_cos,
            q_sin=q_sin,
            k_cos=k_cos,
            k_sin=k_sin,
            visible=visible,
            q_indices=q_indices,
            q_segment_ids=q_segment_ids,
            kv_segment_ids=kv_segment_ids,
        )

        block_keys = info["block_keys"]
        complete = info["complete"]
        start_pos = info["start_pos"]
        block_end = info["block_end"]
        q_idx = info["q_idx"]
        q_live = info["q_live"]
        member = info["member"]

        scores = self.score_blocks(info["q_roped"], block_keys)
        open_mask = complete[:, None, :] & (block_end[:, None, :] <= q_idx[..., None])
        if info["segmented"]:
            q_seg = info["q_seg"]
            block_seg = info["block_seg"]
            open_mask = (
                open_mask & (block_seg[:, None, :] == q_seg[..., None]) & (q_seg[..., None] >= 0) & q_live[..., None]
            )
        scores = jnp.where(open_mask, scores, -jnp.inf)

        if not info["segmented"]:
            first_visible = info["first_visible"]
            selection = self.select_blocks(
                scores,
                first_visible=first_visible,
                q_indices=q_idx,
                q_live=q_live,
                kv_len=kv_len if return_selection else None,
            )
            selected = selection if return_selection else selection.indices
            if return_blocks:
                return selected, block_keys, complete
            if return_score_proxy:
                token_scores = self._blocks_to_tokens(scores, first_visible, kv_len)
                token_scores = jnp.where(member[:, None, :] & jnp.isfinite(token_scores), token_scores, 0.0)
                return selected, token_scores
            return selected

        max_blocks = info["max_blocks"]
        k_pick = min(self.block_topk, max_blocks)
        picked = self.select_candidates(scores, k_pick, mesh_source=self.mesh_source)
        picked_valid = picked.indices >= 0
        safe_picked = jnp.clip(picked.indices, 0, max_blocks - 1)
        picked_start = jnp.take_along_axis(start_pos[:, None, :], safe_picked, axis=2)
        members = picked_start[..., None] + jnp.arange(ratio, dtype=jnp.int32)
        members = jnp.where(picked_valid[..., None], members, -1).reshape(batch, q_len, k_pick * ratio)

        q_seg_start = info["q_seg_start"]
        rel_q = q_idx - q_seg_start
        n_complete = jnp.where(q_live, (rel_q + 1) // ratio, 0)
        tail_start = q_seg_start + n_complete * ratio
        tail = tail_start[..., None] + jnp.arange(ratio - 1, dtype=jnp.int32)
        tail_valid = (tail <= q_idx[..., None]) & q_live[..., None]
        tail = jnp.where(tail_valid, tail, -1)

        selected_indices = jnp.concatenate([members, tail], axis=-1)
        width = self.token_budget + ratio - 1
        if selected_indices.shape[-1] > width:
            selected_indices = selected_indices[..., :width]
        elif selected_indices.shape[-1] < width:
            selected_indices = jnp.pad(
                selected_indices,
                ((0, 0), (0, 0), (0, width - selected_indices.shape[-1])),
                constant_values=-1,
            )
        selected_indices = selected_indices.astype(jnp.int32)

        if return_selection:
            safe_bid = info["safe_block_id"]
            if picked.mask is not None:
                members_mask = jnp.where(
                    member[:, None, :],
                    jnp.take_along_axis(picked.mask, safe_bid[:, None, :], axis=2),
                    False,
                )
                pos_iota = jax.lax.broadcasted_iota(jnp.int32, (batch, q_len, kv_len), 2)
                tail_mask = (
                    (pos_iota >= tail_start[..., None])
                    & (pos_iota < tail_start[..., None] + ratio - 1)
                    & (pos_iota <= q_idx[..., None])
                    & q_live[..., None]
                )
                selection = IndexerSelection(selected_indices, mask=members_mask | tail_mask)
            else:
                selection = IndexerSelection(selected_indices)
            selected = selection
        else:
            selected = selected_indices

        if return_blocks:
            return selected, block_keys, complete
        if return_score_proxy:
            safe_bid = info["safe_block_id"]
            token_scores = jnp.where(
                member[:, None, :],
                jnp.take_along_axis(scores, safe_bid[:, None, :], axis=2),
                0.0,
            )
            token_scores = jnp.where(jnp.isfinite(token_scores), token_scores, 0.0)
            return selected, token_scores
        return selected

    def expand_selection(
        self,
        top_blocks: Int[Array, "batch qseq k"],
        picked_valid: Bool[Array, "batch qseq k"],
        first_visible: Int[Array, "batch"],  # noqa: F821
        q_idx: Int[Array, "batch qseq"],
        q_live: Bool[Array, "batch qseq"],
    ) -> Int[Array, "batch qseq budget+ratio-1"]:
        """Expand picked block ids to member token indices plus the live tail.

        Block members are disjoint by construction and the incomplete tail
        block is always fully visible to its query, so the returned indices
        are duplicate-free, ``-1``-padded to ``token_budget + ratio - 1``.
        Ranking may come from dense scores or a bounded paged top-k kernel;
        this method only expands the existing picks without rescoring keys.

        Args:
            top_blocks: Selected logical block indices, relative to each
                row's first visible token. Valid picks must be distinct,
                complete blocks visible to their query.
            picked_valid: Whether each selected block contributes members.
            first_visible: Absolute first-visible token offset per row.
            q_idx: Absolute token offset of each query.
            q_live: Whether each query belongs to the visible sequence.

        Returns:
            Logical token offsets, with invalid block members and tail
            lanes set to ``-1`` and fixed width ``token_budget + ratio - 1``.
        """
        batch, q_len, k_pick = top_blocks.shape
        ratio = self.compress_ratio
        picked_start = first_visible[:, None, None] + top_blocks * ratio  # [B, Q, k]
        members = picked_start[..., None] + jnp.arange(ratio, dtype=jnp.int32)  # [B, Q, k, R]
        members = jnp.where(picked_valid[..., None], members, -1)
        members = members.reshape(batch, q_len, k_pick * ratio)

        rel_q = q_idx - first_visible[:, None]  # [B, Q]
        n_complete = jnp.where(q_live, (rel_q + 1) // ratio, 0)
        tail_start = first_visible[:, None] + n_complete * ratio  # [B, Q]
        tail = tail_start[..., None] + jnp.arange(ratio - 1, dtype=jnp.int32)  # [B, Q, R-1]
        tail_valid = (tail <= q_idx[..., None]) & q_live[..., None]
        tail = jnp.where(tail_valid, tail, -1)

        selected = jnp.concatenate([members, tail], axis=-1)  # [B, Q, k*R + R-1]
        width = self.token_budget + ratio - 1
        if selected.shape[-1] > width:
            selected = selected[..., :width]
        elif selected.shape[-1] < width:
            selected = jnp.pad(selected, ((0, 0), (0, 0), (0, width - selected.shape[-1])), constant_values=-1)
        return selected.astype(jnp.int32)

    # Keep the original name and parameter names for existing model adapters.
    _expand_selection = expand_selection

    def _expand_selection_mask(
        self,
        block_mask: Bool[Array, "batch qseq blocks"],
        first_visible: Int[Array, "batch"],  # noqa: F821
        q_idx: Int[Array, "batch qseq"],
        q_live: Bool[Array, "batch qseq"],
        kv_len: int,
    ) -> Bool[Array, "batch qseq kv"]:
        """Dense form of :meth:`_expand_selection`, without scattering indices.

        Block ``b`` covers tokens ``first_visible + b*ratio + [0, ratio)``, so
        the block mask is repeated over its members and shifted by
        ``first_visible``; the tail is a range compare. This avoids scattering
        ``token_budget`` indices per query, which is slow on TPU.
        """
        ratio = self.compress_ratio
        members = self._blocks_to_tokens(block_mask, first_visible, kv_len)
        rel_q = q_idx - first_visible[:, None]
        n_complete = jnp.where(q_live, (rel_q + 1) // ratio, 0)
        tail_start = (first_visible[:, None] + n_complete * ratio)[..., None]
        position = jax.lax.broadcasted_iota(jnp.int32, members.shape, 2)
        tail = (position >= tail_start) & (position < tail_start + ratio - 1) & (position <= q_idx[..., None])
        return members | (tail & q_live[..., None])

    def _blocks_to_tokens(self, per_block: Array, first_visible: Array, kv_len: int) -> Array:
        """Spread ``[batch, q, blocks]`` values to ``[batch, q, kv_len]`` tokens.

        Token ``t >= first_visible`` takes its block's value
        ``per_block[..., (t - first_visible) // ratio]``; earlier tokens get
        zero. Repeat-and-shift avoids an element gather (and, in reverse mode,
        a scatter-add), both slow on TPU.
        ``blocks * ratio >= kv_len`` is required.
        """
        tokens = jnp.repeat(per_block, self.compress_ratio, axis=-1)
        tokens = jnp.pad(tokens, ((0, 0), (0, 0), (kv_len, 0)))
        return jax.vmap(lambda row, start: jax.lax.dynamic_slice_in_dim(row, start, kv_len, axis=-1))(
            tokens, kv_len - first_visible
        )

    def select_step(
        self,
        q: Float[Array, "batch 1 heads dim"],
        *,
        q_cos: Float[Array, "batch 1 rotary"],
        q_sin: Float[Array, "batch 1 rotary"],
        key_buffer: Float[Array, "batch kv dim"],
        block_keys: Float[Array, "batch blocks dim"],
        blocks_complete: Bool[Array, "batch blocks"],
        visible: Bool[Array, "batch kv"],
        open_cos: Float[Array, "batch 1 rotary"],
        open_sin: Float[Array, "batch 1 rotary"],
        write_at: Int[Array, "batch"],  # noqa: F821
    ) -> tuple[
        Int[Array, "batch 1 budget+ratio-1"],
        Float[Array, "batch blocks dim"],
        Bool[Array, "batch blocks"],
    ]:
        """Single-token decode selection with incremental block pooling.

        Only the block the current token lands in is re-pooled (its ``<=
        ratio`` raw members are re-meant exactly as the full path pools them);
        every earlier block keeps its frozen roped key. This is O(ratio) work
        per step instead of re-pooling the full buffer; the block-score
        ranking over the pooled-key buffer is unchanged.

        Args:
            q: Indexer queries for the current token (normed, unroped).
            q_cos, q_sin: RoPE tables at the current position.
            key_buffer: Raw indexer-key buffer (current token already written).
            block_keys: Roped pooled keys per block (state, updated here).
            blocks_complete: Closed-block flags (state, updated here).
            visible: Padding-visibility history.
            open_cos, open_sin: RoPE tables at the open block's start position.
            write_at: Absolute sequence index of the current token per row.

        Returns:
            ``(selected, block_keys, blocks_complete)`` - selected token
            indices ``[B, 1, budget + ratio - 1]`` and the updated state.
        """
        batch = q.shape[0]
        ratio = self.compress_ratio
        max_blocks = block_keys.shape[1]

        q_roped = apply_partial_rope(q, q_cos[:, :, None, :], q_sin[:, :, None, :])

        first_visible = jnp.argmax(visible.astype(jnp.int32), axis=1)
        has_visible = visible.any(axis=1)
        first_visible = jnp.where(has_visible, first_visible, 0)

        rel = write_at.astype(jnp.int32) - first_visible  # [B]
        q_live = rel >= 0
        b_open = jnp.where(q_live, rel // ratio, 0)
        open_start = first_visible + b_open * ratio
        cnt = jnp.where(q_live, rel - b_open * ratio + 1, 0)  # members incl. current

        # Re-pool the open block from its raw members (same fp32 mean as the
        # full path).
        member_pos = open_start[:, None] + jnp.arange(ratio, dtype=jnp.int32)[None, :]  # [B, R]
        member_keys = jnp.take_along_axis(key_buffer, member_pos[..., None], axis=1)  # [B, R, D]
        member_vis = jnp.take_along_axis(visible, member_pos, axis=1)  # [B, R]
        member_valid = (jnp.arange(ratio, dtype=jnp.int32)[None, :] < cnt[:, None]) & member_vis
        pooled = (
            jnp.sum(member_keys.astype(jnp.float32) * member_valid[..., None], axis=1) / jnp.maximum(cnt, 1)[:, None]
        )
        pooled = self.k_layernorm(pooled.astype(key_buffer.dtype))
        pooled_roped = apply_partial_rope(pooled[:, None, :], open_cos, open_sin)[:, 0]

        rows = jnp.arange(batch, dtype=jnp.int32)
        block_keys = block_keys.at[rows, b_open].set(pooled_roped.astype(block_keys.dtype))
        closing = q_live & (cnt == ratio)
        blocks_complete = blocks_complete.at[rows, b_open].set(blocks_complete[rows, b_open] | closing)

        k_pick = min(self.block_topk, max_blocks)
        block_end = first_visible[:, None] + jnp.arange(max_blocks, dtype=jnp.int32)[None, :] * ratio + (ratio - 1)

        def select_all_blocks(_):
            top_blocks = jnp.broadcast_to(
                jnp.arange(k_pick, dtype=jnp.int32)[None, None, :],
                (batch, 1, k_pick),
            )
            picked_valid = blocks_complete[:, None, :k_pick] & (
                block_end[:, None, :k_pick] <= write_at.astype(jnp.int32)[:, None, None]
            )
            picked_valid = picked_valid & q_live[:, None, None]
            return self.expand_selection(
                top_blocks,
                picked_valid,
                first_visible,
                write_at[:, None].astype(jnp.int32),
                q_live[:, None],
            )

        def rank_blocks(_):
            # Rank blocks exactly as the full path: sum_h relu(q . k) / sqrt(d), fp32.
            scores = self.score_blocks(q_roped, block_keys)
            open_mask = blocks_complete[:, None, :] & (
                block_end[:, None, :] <= write_at.astype(jnp.int32)[:, None, None]
            )
            scores = jnp.where(open_mask & q_live[:, None, None], scores, -jnp.inf)
            return self.select_blocks(
                scores,
                first_visible=first_visible,
                q_indices=write_at[:, None].astype(jnp.int32),
                q_live=q_live[:, None],
            ).indices

        # Before the live prefix exceeds the token budget, QSA selection is
        # vacuous: every complete block plus the open tail is retained. Avoid
        # scoring and top-k ranking the full max-context block buffer. When the
        # allocated key buffer itself fits within token_budget, bypass lax.cond
        # statically to avoid GPU ConditionalThunk D2H syncs.
        if int(key_buffer.shape[1]) <= int(self.token_budget):
            selected = select_all_blocks(None)
        else:
            all_within_budget = jnp.all(jnp.maximum(rel + 1, 0) <= self.token_budget)
            selected = jax.lax.cond(all_within_budget, select_all_blocks, rank_blocks, operand=None)
        return selected, block_keys, blocks_complete

    def build_mask(
        self,
        selected: Int[Array, "batch qseq width"],
        kv_len: int,
    ) -> Bool[Array, "batch 1 qseq kv"]:
        """Scatter selected token indices into a boolean attention mask.

        ``-1`` padding is absorbed into a drop slot one past the vocabulary of
        positions and sliced away, so no ``[batch, qseq, width, kv]`` one-hot
        is ever materialized.

        Args:
            selected: Output of :meth:`select`.
            kv_len: Prefix length the mask spans.

        Returns:
            Boolean mask ``[batch, 1, qseq, kv_len]``; ``True`` = attendable.
        """
        return IndexerSelection(selected).to_mask(kv_len)[:, None, :, :]

    def forward(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        *,
        q_cos: Array,
        q_sin: Array,
        k_cos: Array,
        k_sin: Array,
        cached_raw_k: Float[Array, "batch prefix dim"] | None = None,
        visible: Bool[Array, "batch kv"] | None = None,
        kv_positions: Int[Array, "batch kv"] | None = None,
        q_indices: Int[Array, "batch seq"] | None = None,
        q_segment_ids: Int[Array, "batch seq"] | None = None,
        kv_segment_ids: Int[Array, "batch kv"] | None = None,
        return_score_proxy: bool = False,
    ) -> tuple[Bool[Array, "batch 1 qseq kv"], Array] | tuple[Bool[Array, "batch 1 qseq kv"], Array, Array]:
        """Project, select, and build the sparse attention mask.

        Args:
            hidden_states: Current tokens ``[batch, seq, hidden]``.
            q_cos, q_sin: RoPE tables at the current positions.
            k_cos, k_sin: RoPE tables at every prefix position.
            cached_raw_k: Raw indexer keys from the cache (unnormed, unroped);
                the current tokens' keys are appended to them.
            visible: Padding visibility over the full prefix.
            kv_positions: Position ids over the full prefix.
            q_indices: Absolute sequence indices of the current queries.

        Returns:
            ``(mask, raw_k_full)``: boolean mask ``[batch, 1, seq, kv]`` and
            the full raw-key sequence (for the caller to write back to cache).
        """
        q, raw_k = self.project(hidden_states)
        if cached_raw_k is not None:
            raw_k_full = jnp.concatenate([cached_raw_k, raw_k], axis=1)
        else:
            raw_k_full = raw_k
        kv_len = raw_k_full.shape[1]
        selected_out = self.select(
            q,
            raw_k_full,
            q_cos=q_cos,
            q_sin=q_sin,
            k_cos=k_cos,
            k_sin=k_sin,
            visible=visible,
            kv_positions=kv_positions,
            q_indices=q_indices,
            q_segment_ids=q_segment_ids,
            kv_segment_ids=kv_segment_ids,
            return_score_proxy=return_score_proxy,
            return_selection=True,
        )
        if return_score_proxy:
            selection, score_proxy = selected_out
            return selection.to_mask(kv_len)[:, None, :, :], raw_k_full, score_proxy[:, None, :, :]
        return selected_out.to_mask(kv_len)[:, None, :, :], raw_k_full
