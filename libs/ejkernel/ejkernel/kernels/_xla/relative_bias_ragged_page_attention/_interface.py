# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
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

"""XLA registry interface for Ragged Paged Attention with Relative Bias and Per-Token Sinks."""

from __future__ import annotations

import jaxtyping
from beartype import beartype
from jaxtyping import Array, Float, Int32

from ..._registry import Backend, Platform, kernel_registry
from ._xla_impl_fwd import relative_bias_ragged_page_attention_xla


@kernel_registry.register("relative_bias_ragged_page_attention", Platform.XLA, Backend.ANY, priority=0)
@jaxtyping.jaxtyped(typechecker=beartype)
def relative_bias_ragged_page_attention(
    queries: Float[Array, "total_tokens num_q_heads head_dim"],
    keys: Float[Array, "total_tokens num_kv_heads head_dim"],
    values: Float[Array, "total_tokens num_kv_heads head_dim"],
    kv_cache: Float[Array, "num_pages page_size num_kv_heads_x2_per_kv_packing kv_packing head_dim_padded"],
    kv_lens: Int32[Array, "max_num_seqs"],
    block_tables: Int32[Array, "max_num_seqs_times_pages_per_seq"],
    query_start_loc: Int32[Array, "max_num_seqs_plus_1"],
    distribution: Int32[Array, "3"],
    rel_states: Float[Array, "total_tokens num_q_heads d_rel"] | None = None,
    rel_proj: Float[Array, "d_rel rel_extent"] | None = None,
    softmax_aux: Float[Array, "..."] | None = None,
    *,
    softmax_scale: float | None = None,
    sliding_window: int | None = None,
    logits_soft_cap: float | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    chunk_prefill_size: int | None = None,
    num_kv_pages_per_block: int | None = None,
    num_queries_per_block: int | None = None,
    vmem_limit_bytes: int | None = None,
) -> tuple[
    Float[Array, "total_tokens num_q_heads head_dim"],
    Float[Array, "num_pages page_size num_kv_heads_x2_per_kv_packing kv_packing head_dim_padded"],
]:
    """Compute ragged paged attention with bounded relative bias, per-token sinks, and fused KV write.

    Args:
        queries: Packed query tokens ``[total_tokens, num_q_heads, head_dim]``.
        keys: Packed key tokens ``[total_tokens, num_kv_heads, head_dim]``.
        values: Packed value tokens ``[total_tokens, num_kv_heads, head_dim]``.
        kv_cache: 5-D packed paged KV cache (donated).
        kv_lens: Context lengths per sequence including newly written tokens ``[max_num_seqs]``.
        block_tables: Flattened page table ``[max_num_seqs * pages_per_seq]``.
        query_start_loc: Cumulative query offsets ``[max_num_seqs + 1]``.
        distribution: Batch distribution ``[decode_end, prefill_end, total_seqs]``.
        rel_states: Optional per-token low-rank relative-bias states ``[total_tokens, num_q_heads, d_rel]``.
        rel_proj: Optional distance projection matrix ``[d_rel, rel_extent]``.
        softmax_aux: Optional attention sink logits: per-token ``[total_tokens, num_q_heads]``
            or ``[total_tokens, num_q_heads, S]``, or static ``[num_q_heads]`` / ``[num_q_heads, S]``.
        softmax_scale: Logit scale (defaults to ``head_dim ** -0.5``).
        sliding_window: Optional causal sliding-window size ``W`` (attends ``0 <= q_pos - k_pos < W``).
        logits_soft_cap: Optional tanh logit soft cap.
        q_scale: Optional query quantization scale.
        k_scale: Optional key quantization scale.
        v_scale: Optional value quantization scale.
        chunk_prefill_size: Optional prefill chunk size (accepted for Pallas parity).
        num_kv_pages_per_block: Optional KV pages per attention block.
        num_queries_per_block: Optional query tokens per attention block.
        vmem_limit_bytes: Optional TPU VMEM limit (accepted for Pallas parity).

    Returns:
        Tuple ``(attention_output, updated_kv_cache)``.
    """
    return relative_bias_ragged_page_attention_xla(
        queries,
        keys,
        values,
        kv_cache,
        kv_lens,
        block_tables,
        query_start_loc,
        distribution,
        rel_states,
        rel_proj,
        softmax_aux,
        softmax_scale=softmax_scale,
        sliding_window=sliding_window,
        logits_soft_cap=logits_soft_cap,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        chunk_prefill_size=chunk_prefill_size,
        num_kv_pages_per_block=num_kv_pages_per_block,
        num_queries_per_block=num_queries_per_block,
        vmem_limit_bytes=vmem_limit_bytes,
    )
