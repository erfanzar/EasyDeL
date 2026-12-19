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

"""Block-granular budgeted top-k token indexer (Qwen4-Exp QSA)."""

from __future__ import annotations

import math
import typing as tp

import jax
import spectrax as spx
from jax import numpy as jnp
from jaxtyping import Array, Bool, Float, Int

from ..linears import ColumnParallelLinear
from ..norms import RMSNorm
from ..rotary import apply_rope_split_half
from ._primitives import (
    chunk_bounds,
    compute_tail_indices,
    default_positions,
    pad_axis,
    pad_selection_width,
    run_chunk_scan,
    score_head_dots,
    slice_dim,
)
from ._selection import BaseIndexer, IndexerSelection, SelectionSpec

__all__ = ("BlockTopKIndexer", "BlockTopKLazyScores", "BlockTopKSelection", "apply_partial_rope")


class BlockTopKLazyScores(tp.NamedTuple):
    """Lazy Q-tiled block scores for :class:`BlockTopKIndexer` satisfying :class:`LazyIndexerScores`."""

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
            q_roped=pad_axis(self.q_roped, pad),
            q_idx=pad_axis(self.q_idx.astype(jnp.int32), pad, constant_values=-1),
            q_valid=pad_axis(self.q_valid, pad, constant_values=False),
            q_seg=pad_axis(self.q_seg.astype(jnp.int32), pad, constant_values=-1) if self.q_seg is not None else None,
        )

    def score_rows(self, start: Array, size: int) -> Array:
        """Return ``[batch, size, max_blocks]`` fp32 block scores for ``start .. start + size``."""
        q_slice = slice_dim(self.q_roped, start, size)
        scores = score_head_dots(
            q_slice,
            self.block_keys,
            scale=1.0 / math.sqrt(q_slice.shape[-1]),
            scale_after_relu=True,
            precision=self.precision,
        )
        open_mask = (
            self.complete[:, None, :]
            & (self.block_end[:, None, :] <= slice_dim(self.q_idx, start, size)[..., None])
            & slice_dim(self.q_valid, start, size)[..., None]
        )
        if self.block_seg is not None and self.q_seg is not None:
            q_seg_slice = slice_dim(self.q_seg, start, size)[..., None]
            open_mask = open_mask & (self.block_seg[:, None, :] == q_seg_slice) & (q_seg_slice >= 0)
        return jnp.where(open_mask, scores, -jnp.inf)


class BlockTopKSelection(tp.NamedTuple):
    """Compact block-granular QSA selection without dense ``[B, Q, K]`` buffers."""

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
    """Apply NeoX-style (split-half) RoPE to the leading ``cos.shape[-1]`` channels."""
    return apply_rope_split_half(x, cos, sin, unsqueeze_dim=None, compute_dtype=None)


class BlockTopKIndexer(BaseIndexer):
    """Qwen4-Exp QSA indexer: block top-k token selection for sparse attention."""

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
        self.dtype, self.param_dtype, self.precision = dtype, param_dtype, precision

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
        """Project hidden states to normed queries ``[B, S, H, D]`` and raw unnormed keys ``[B, S, D]``."""
        batch, seq = hidden_states.shape[:2]
        qk = self.index_qk_proj(hidden_states).reshape(batch, seq, self.index_n_heads + 1, self.index_head_dim)
        return self.q_layernorm(qk[:, :, : self.index_n_heads]), qk[:, :, self.index_n_heads]

    def score_blocks(self, q: Array, block_keys: Array) -> Array:
        """Score dense roped blocks, preserving the dense head-reduction order."""
        return score_head_dots(
            q,
            block_keys,
            scale=1.0 / math.sqrt(self.index_head_dim),
            scale_after_relu=True,
            precision=getattr(self, "precision", None),
        )

    def score_paged_blocks(self, q: Array, physical_keys: Array, physical_block: Array) -> Array:
        """Score mapped physical blocks sequentially over heads without a token-by-head-by-page tensor."""
        q_score, k_score = q.astype(jnp.float32), physical_keys.astype(jnp.float32)
        prec = getattr(self, "precision", None)
        physical_scores = jax.lax.fori_loop(
            0,
            self.index_n_heads,
            lambda h, acc: acc + jax.nn.relu(jnp.einsum("td,pd->tp", q_score[:, h], k_score, precision=prec)),
            jnp.zeros((q.shape[0], physical_keys.shape[0]), dtype=jnp.float32),
        )
        return jnp.take_along_axis(physical_scores, physical_block, axis=1) / math.sqrt(self.index_head_dim)

    def select_blocks(
        self,
        scores: Array,
        *,
        first_visible: Array,
        q_indices: Array,
        q_live: Array,
        kv_len: int | None = None,
    ) -> IndexerSelection:
        """Rank masked block scores and expand them to tokens plus the tail."""
        picked = self.select_candidates(scores, min(self.block_topk, scores.shape[-1]), mesh_source=self.mesh_source)
        selected = self.expand_selection(picked.indices, picked.indices >= 0, first_visible, q_indices, q_live)
        if kv_len is None or picked.mask is None:
            return IndexerSelection(selected)
        return IndexerSelection(
            selected, mask=self._expand_selection_mask(picked.mask, first_visible, q_indices, q_live, kv_len)
        )

    def select_paged(
        self, q: Array, physical_keys: Array, physical_block: Array, q_indices: Array, valid: Array
    ) -> IndexerSelection:
        """Select logical token offsets from already prepared paged block keys."""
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
        """Return every logical prefix token when all queries are within budget."""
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
        batch, q_len = q.shape[:2]
        kv_len = raw_k.shape[1]
        ratio = self.compress_ratio
        max_blocks = max(1, (kv_len + ratio - 1) // ratio)
        q_roped = apply_partial_rope(q, q_cos[:, :, None, :], q_sin[:, :, None, :])
        visible = jnp.ones((batch, kv_len), jnp.bool_) if visible is None else visible.astype(jnp.bool_)
        if q_indices is None:
            q_indices = jnp.arange(q_len, dtype=jnp.int32)[None, :] + (kv_len - q_len)
        q_idx = jnp.broadcast_to(q_indices.astype(jnp.int32), (batch, q_len))
        segmented = q_segment_ids is not None or kv_segment_ids is not None
        if segmented and (q_segment_ids is None or kv_segment_ids is None):
            raise ValueError("q_segment_ids and kv_segment_ids must be provided together")

        batch_idx = jnp.arange(batch, dtype=jnp.int32)[:, None]
        safe_q_idx = jnp.clip(q_idx, 0, kv_len - 1)
        if segmented:
            q_seg, kv_seg = q_segment_ids.astype(jnp.int32), kv_segment_ids.astype(jnp.int32)
            valid_tok = visible & (kv_seg >= 0)
            eff_seg = jnp.where(valid_tok, kv_seg, -1)
            pos_k = default_positions(batch, kv_len)
            is_start = jnp.concatenate([jnp.ones((batch, 1), jnp.bool_), eff_seg[:, 1:] != eff_seg[:, :-1]], axis=1)
            run_start = jax.lax.associative_scan(jnp.maximum, jnp.where(is_start, pos_k, 0), axis=1)
            is_end = jnp.concatenate([eff_seg[:, :-1] != eff_seg[:, 1:], jnp.ones((batch, 1), jnp.bool_)], axis=1)
            run_end = jax.lax.associative_scan(jnp.minimum, jnp.where(is_end, pos_k, kv_len - 1), axis=1, reverse=True)
            local_offset = pos_k - run_start
            member = valid_tok & (((local_offset // ratio) + 1) * ratio <= (run_end - run_start + 1))
            is_complete_start = member & ((local_offset % ratio) == 0)
            block_id = jnp.where(member, jnp.cumsum(is_complete_start.astype(jnp.int32), axis=1) - 1, -1)
            safe_block_id = jnp.clip(block_id, 0, max_blocks - 1)
            start_pos = (
                jnp.zeros((batch, max_blocks), jnp.int32)
                .at[batch_idx, safe_block_id]
                .add(jnp.where(is_complete_start, pos_k, 0))
            )
            block_seg = (
                jnp.zeros((batch, max_blocks), jnp.int32)
                .at[batch_idx, safe_block_id]
                .add(jnp.where(is_complete_start, kv_seg + 1, 0))
                - 1
            )
            q_seg_start = jnp.take_along_axis(run_start, safe_q_idx, axis=1)
            q_live = (
                (q_seg >= 0)
                & (q_idx >= 0)
                & (q_idx < kv_len)
                & (jnp.take_along_axis(eff_seg, safe_q_idx, axis=1) == q_seg)
            )
            q_valid, first_visible = q_live, None
        else:
            q_seg = kv_seg = block_seg = None
            first_visible = jnp.where(visible.any(axis=1), jnp.argmax(visible.astype(jnp.int32), axis=1), 0)
            rel = jnp.arange(kv_len, dtype=jnp.int32)[None, :] - first_visible[:, None]
            block_id = jnp.where(rel >= 0, rel // ratio, -1)
            member = (block_id >= 0) & visible
            safe_block_id = jnp.clip(block_id, 0, max_blocks - 1)
            start_pos = jnp.clip(
                first_visible[:, None] + jnp.arange(max_blocks, dtype=jnp.int32)[None, :] * ratio, 0, kv_len - 1
            )
            q_seg_start = jnp.broadcast_to(first_visible[:, None], (batch, q_len))
            q_live = (q_idx - first_visible[:, None]) >= 0
            q_valid = (q_idx >= 0) & (q_idx < kv_len) & jnp.take_along_axis(visible, safe_q_idx, axis=1)

        block_sum = (
            jnp.zeros((batch, max_blocks, raw_k.shape[-1]), jnp.float32)
            .at[batch_idx, safe_block_id]
            .add(jnp.where(member[..., None], raw_k.astype(jnp.float32), 0.0))
        )
        block_cnt = (
            jnp.zeros((batch, max_blocks), jnp.float32).at[batch_idx, safe_block_id].add(member.astype(jnp.float32))
        )
        pooled = self.k_layernorm((block_sum / jnp.maximum(block_cnt, 1.0)[..., None]).astype(raw_k.dtype))
        safe_start_pos = jnp.clip(start_pos, 0, kv_len - 1)
        block_keys = apply_partial_rope(
            pooled,
            jnp.take_along_axis(k_cos, safe_start_pos[..., None], axis=1),
            jnp.take_along_axis(k_sin, safe_start_pos[..., None], axis=1),
        )
        return {
            "q_roped": q_roped,
            "block_keys": block_keys,
            "complete": block_cnt >= ratio,
            "start_pos": start_pos,
            "block_end": start_pos + (ratio - 1),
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
        """Select compact top-k block starts, STE block scores, and tail indices via chunked scan."""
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

        bq, q_pad, num_q_chunks = chunk_bounds(q_len, q_chunk_size)
        padded_lazy = lazy_scores.pad_rows(q_pad)
        q_seg_start_pad = pad_axis(info["q_seg_start"], q_pad)
        q_live_pad = pad_axis(info["q_live"] & info["q_valid"], q_pad, constant_values=False)
        start_pos = info["start_pos"]

        @jax.checkpoint
        def _pick_chunk(chunk_idx: Array) -> tuple[Array, Array, Array]:
            q_start = chunk_idx * bq
            scores_q = padded_lazy.score_rows(q_start, bq)
            picked_idx = self.select_candidates(scores_q, k_pick, mesh_source=self.mesh_source).indices
            picked_valid = picked_idx >= 0
            safe_picked = jnp.clip(picked_idx, 0, max_blocks - 1)
            blk_starts_q = jnp.where(picked_valid, jnp.take_along_axis(start_pos[:, None, :], safe_picked, axis=2), -1)
            safe_scores_q = jnp.where(jnp.isfinite(scores_q), scores_q, 0.0)
            blk_scores_q = jnp.where(picked_valid, jnp.take_along_axis(safe_scores_q, safe_picked, axis=2), 0.0)
            tail_q, _ = compute_tail_indices(
                slice_dim(padded_lazy.q_idx, q_start, bq),
                slice_dim(q_seg_start_pad, q_start, bq),
                slice_dim(q_live_pad, q_start, bq),
                ratio,
            )
            return blk_starts_q, blk_scores_q, tail_q

        (blk_starts, blk_scores, tails), scanned = run_chunk_scan(num_q_chunks, _pick_chunk)
        if scanned:
            blk_starts = jnp.transpose(blk_starts, (1, 0, 2, 3)).reshape(batch, q_len + q_pad, k_pick)
            blk_scores = jnp.transpose(blk_scores, (1, 0, 2, 3)).reshape(batch, q_len + q_pad, k_pick)
            tails = jnp.transpose(tails, (1, 0, 2, 3)).reshape(batch, q_len + q_pad, max(ratio - 1, 0))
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
        """Select up to ``token_budget`` visible tokens per query."""
        del kv_positions
        batch, q_len = q.shape[:2]
        kv_len, ratio = raw_k.shape[1], self.compress_ratio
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
        block_keys, complete, start_pos, block_end = (
            info["block_keys"],
            info["complete"],
            info["start_pos"],
            info["block_end"],
        )
        q_idx, q_live, member = info["q_idx"], info["q_live"], info["member"]

        scores = self.score_blocks(info["q_roped"], block_keys)
        open_mask = complete[:, None, :] & (block_end[:, None, :] <= q_idx[..., None])
        if info["segmented"]:
            q_seg = info["q_seg"]
            open_mask = (
                open_mask
                & (info["block_seg"][:, None, :] == q_seg[..., None])
                & (q_seg[..., None] >= 0)
                & q_live[..., None]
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
        else:
            max_blocks = info["max_blocks"]
            k_pick = min(self.block_topk, max_blocks)
            picked = self.select_candidates(scores, k_pick, mesh_source=self.mesh_source)
            picked_start = jnp.take_along_axis(
                start_pos[:, None, :], jnp.clip(picked.indices, 0, max_blocks - 1), axis=2
            )
            members = jnp.where(
                picked.indices[..., None] >= 0, picked_start[..., None] + jnp.arange(ratio, dtype=jnp.int32), -1
            ).reshape(batch, q_len, k_pick * ratio)
            tail, tail_start = compute_tail_indices(q_idx, info["q_seg_start"], q_live, ratio)
            selected_indices = pad_selection_width(
                jnp.concatenate([members, tail], axis=-1), self.token_budget + ratio - 1
            )
            if return_selection:
                mask = (
                    jnp.where(
                        member[:, None, :],
                        jnp.take_along_axis(picked.mask, info["safe_block_id"][:, None, :], axis=2),
                        False,
                    )
                    | self._tail_range_mask(tail_start, q_idx, q_live, (batch, q_len, kv_len))
                    if picked.mask is not None
                    else None
                )
                selected = IndexerSelection(selected_indices, mask=mask)
            else:
                selected = selected_indices
        if return_blocks:
            return selected, block_keys, complete
        if return_score_proxy:
            token_scores = (
                jnp.where(
                    member[:, None, :], jnp.take_along_axis(scores, info["safe_block_id"][:, None, :], axis=2), 0.0
                )
                if info["segmented"]
                else self._blocks_to_tokens(scores, info["first_visible"], kv_len)
            )
            return selected, jnp.where(member[:, None, :] & jnp.isfinite(token_scores), token_scores, 0.0)
        return selected

    def _tail_range_mask(self, tail_start: Array, q_idx: Array, q_live: Array, shape: tuple[int, int, int]) -> Array:
        pos = jax.lax.broadcasted_iota(jnp.int32, shape, 2)
        ts = tail_start[..., None]
        return (pos >= ts) & (pos < ts + self.compress_ratio - 1) & (pos <= q_idx[..., None]) & q_live[..., None]

    def expand_selection(
        self,
        top_blocks: Int[Array, "batch qseq k"],
        picked_valid: Bool[Array, "batch qseq k"],
        first_visible: Int[Array, "batch"],  # noqa: F821
        q_idx: Int[Array, "batch qseq"],
        q_live: Bool[Array, "batch qseq"],
    ) -> Int[Array, "batch qseq budget+ratio-1"]:
        """Expand picked block ids to member token indices plus the live tail."""
        batch, q_len, k_pick = top_blocks.shape
        ratio = self.compress_ratio
        picked_start = first_visible[:, None, None] + top_blocks * ratio
        members = jnp.where(picked_valid[..., None], picked_start[..., None] + jnp.arange(ratio, dtype=jnp.int32), -1)
        members = members.reshape(batch, q_len, k_pick * ratio)
        tail, _ = compute_tail_indices(q_idx, first_visible[:, None], q_live, ratio)
        return pad_selection_width(jnp.concatenate([members, tail], axis=-1), self.token_budget + ratio - 1)

    _expand_selection = expand_selection

    def _expand_selection_mask(
        self,
        block_mask: Bool[Array, "batch qseq blocks"],
        first_visible: Int[Array, "batch"],  # noqa: F821
        q_idx: Int[Array, "batch qseq"],
        q_live: Bool[Array, "batch qseq"],
        kv_len: int,
    ) -> Bool[Array, "batch qseq kv"]:
        ratio = self.compress_ratio
        members = self._blocks_to_tokens(block_mask, first_visible, kv_len)
        tail_start = first_visible[:, None] + jnp.where(q_live, (q_idx - first_visible[:, None] + 1) // ratio, 0) * ratio
        return members | self._tail_range_mask(tail_start, q_idx, q_live, members.shape)

    def _blocks_to_tokens(self, per_block: Array, first_visible: Array, kv_len: int) -> Array:
        tokens = jnp.pad(jnp.repeat(per_block, self.compress_ratio, axis=-1), ((0, 0), (0, 0), (kv_len, 0)))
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
    ) -> tuple[Int[Array, "batch 1 budget+ratio-1"], Float[Array, "batch blocks dim"], Bool[Array, "batch blocks"]]:
        """Single-token decode selection with incremental O(ratio) open-block pooling."""
        batch, ratio, max_blocks = q.shape[0], self.compress_ratio, block_keys.shape[1]
        q_roped = apply_partial_rope(q, q_cos[:, :, None, :], q_sin[:, :, None, :])
        first_visible = jnp.where(visible.any(axis=1), jnp.argmax(visible.astype(jnp.int32), axis=1), 0)
        rel = write_at.astype(jnp.int32) - first_visible
        q_live = rel >= 0
        b_open = jnp.where(q_live, rel // ratio, 0)
        open_start = first_visible + b_open * ratio
        cnt = jnp.where(q_live, rel - b_open * ratio + 1, 0)

        member_pos = open_start[:, None] + jnp.arange(ratio, dtype=jnp.int32)[None, :]
        member_valid = (jnp.arange(ratio, dtype=jnp.int32)[None, :] < cnt[:, None]) & jnp.take_along_axis(
            visible, member_pos, axis=1
        )
        member_keys = jnp.take_along_axis(key_buffer, member_pos[..., None], axis=1)
        pooled = (
            jnp.sum(member_keys.astype(jnp.float32) * member_valid[..., None], axis=1) / jnp.maximum(cnt, 1)[:, None]
        )
        pooled_roped = apply_partial_rope(
            self.k_layernorm(pooled.astype(key_buffer.dtype))[:, None, :], open_cos, open_sin
        )[:, 0]

        rows = jnp.arange(batch, dtype=jnp.int32)
        block_keys = block_keys.at[rows, b_open].set(pooled_roped.astype(block_keys.dtype))
        blocks_complete = blocks_complete.at[rows, b_open].set(blocks_complete[rows, b_open] | (q_live & (cnt == ratio)))

        k_pick = min(self.block_topk, max_blocks)
        block_end = first_visible[:, None] + jnp.arange(max_blocks, dtype=jnp.int32)[None, :] * ratio + (ratio - 1)
        write_i32 = write_at.astype(jnp.int32)
        open_mask = (
            blocks_complete[:, None, :] & (block_end[:, None, :] <= write_i32[:, None, None]) & q_live[:, None, None]
        )

        def select_all_blocks(_):
            top_blocks = jnp.broadcast_to(jnp.arange(k_pick, dtype=jnp.int32)[None, None, :], (batch, 1, k_pick))
            return self.expand_selection(
                top_blocks, open_mask[:, :, :k_pick], first_visible, write_i32[:, None], q_live[:, None]
            )

        def rank_blocks(_):
            return self.select_blocks(
                jnp.where(open_mask, self.score_blocks(q_roped, block_keys), -jnp.inf),
                first_visible=first_visible,
                q_indices=write_i32[:, None],
                q_live=q_live[:, None],
            ).indices

        selected = jax.lax.cond(
            jnp.all(jnp.maximum(rel + 1, 0) <= self.token_budget), select_all_blocks, rank_blocks, operand=None
        )
        return selected, block_keys, blocks_complete

    def build_mask(self, selected: Int[Array, "batch qseq width"], kv_len: int) -> Bool[Array, "batch 1 qseq kv"]:
        """Scatter selected token indices into a boolean attention mask ``[B, 1, Q, kv_len]``."""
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
        """Project, select, and build the sparse attention mask."""
        q, raw_k = self.project(hidden_states)
        raw_k_full = jnp.concatenate([cached_raw_k, raw_k], axis=1) if cached_raw_k is not None else raw_k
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
