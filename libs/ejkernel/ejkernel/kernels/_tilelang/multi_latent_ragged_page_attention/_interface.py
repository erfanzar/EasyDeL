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

"""TileLang multi-latent ragged paged attention (v1 public interface).

Registers ``multi_latent_ragged_page_attention`` for ``Platform.TILELANG /
Backend.GPU`` and delegates execution to the FlashMLA runner in ``._impl``.
"""

from __future__ import annotations

import jaxtyping
from beartype import beartype
from jaxtyping import Array, Float, Int32

from ..._registry import Backend, Platform, kernel_registry
from ._impl import (
    DEFAULT_MASK_VALUE,
    _run_multi_latent_ragged_page_attention_native,
)


@kernel_registry.register("multi_latent_ragged_page_attention", Platform.TILELANG, Backend.GPU, priority=200)
@jaxtyping.jaxtyped(typechecker=beartype)
def multi_latent_ragged_page_attention(
    queries_nope: Float[Array, "total_tokens num_q_heads kv_latent_dim"],
    queries_pe: Float[Array, "total_tokens num_q_heads qk_pe_dim"],
    keys_values: Float[Array, "total_tokens kv_latent_dim"],
    keys_pe: Float[Array, "total_tokens qk_pe_dim"],
    kv_cache: Float[Array, "num_pages page_size_per_kv_packing kv_packing kv_dim_padded"],
    kv_lens: Int32[Array, "max_num_seqs"],
    block_tables: Int32[Array, "max_num_seqs_times_pages_per_seq"],
    query_start_loc: Int32[Array, "max_num_seqs_plus_1"],
    distribution: Int32[Array, "3"],
    *,
    softmax_scale: float | None = None,
    sliding_window: int | None = None,
    logits_soft_cap: float | None = None,
    mask_value: float | None = DEFAULT_MASK_VALUE,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    chunk_prefill_size: int | None = None,
    num_kv_pages_per_block: int | None = None,
    num_queries_per_block: int | None = None,
    vmem_limit_bytes: int | None = None,
    debug_mode: bool = False,
    write_kv_cache: bool = True,
) -> tuple[
    Float[Array, "total_tokens num_q_heads kv_latent_dim"],
    Float[Array, "num_pages page_size_per_kv_packing kv_packing kv_dim_padded"],
]:
    """Run FlashMLA ragged paged attention and in-place KV-cache update (v1).

    Args:
        queries_nope: ``[total_tokens, num_q_heads, kv_latent_dim]`` NoPE queries.
        queries_pe: ``[total_tokens, num_q_heads, qk_pe_dim]`` RoPE queries.
        keys_values: ``[total_tokens, kv_latent_dim]`` NoPE key/value latents for the
            current chunk.
        keys_pe: ``[total_tokens, qk_pe_dim]`` RoPE key values for the current chunk.
        kv_cache: ``[num_pages, page_size_per_kv_packing, kv_packing, kv_dim_padded]``
            paged KV cache.
        kv_lens: ``[max_num_seqs]`` int32 KV context lengths.
        block_tables: ``[max_num_seqs_times_pages_per_seq]`` int32 physical page map.
        query_start_loc: ``[max_num_seqs_plus_1]`` int32 query token offsets.
        distribution: ``[3]`` int32 runtime metadata; element 2 is active-seq count.
        softmax_scale: Attention temperature; defaults to
            ``1 / sqrt(kv_latent_dim + qk_pe_dim)``.
        sliding_window: Sliding-window size; ``None`` disables.
        logits_soft_cap: Logit soft-cap; ``None`` disables.
        mask_value: Masked-position fill; defaults to ``DEFAULT_MASK_VALUE``.
        q_scale: Query quantisation scale (default 1.0).
        k_scale: Key quantisation scale (default 1.0).
        v_scale: Value quantisation scale applied to the output (default 1.0).
        chunk_prefill_size: Accepted for API compatibility.
        num_kv_pages_per_block: KV pages per CTA tile hint.
        num_queries_per_block: Accepted for API compatibility.
        vmem_limit_bytes: Accepted for API compatibility.
        debug_mode: Accepted for API compatibility.

    Returns:
        ``(O, KVOut)`` - attention output
        ``[total_tokens, num_q_heads, kv_latent_dim]`` and updated KV cache
        ``[num_pages, page_size_per_kv_packing, kv_packing, kv_dim_padded]``.
    """
    return _run_multi_latent_ragged_page_attention_native(
        queries_nope,
        queries_pe,
        keys_values,
        keys_pe,
        kv_cache,
        kv_lens,
        block_tables,
        query_start_loc,
        distribution,
        softmax_scale=softmax_scale,
        sliding_window=sliding_window,
        logits_soft_cap=logits_soft_cap,
        mask_value=mask_value,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        chunk_prefill_size=chunk_prefill_size,
        num_kv_pages_per_block=num_kv_pages_per_block,
        num_queries_per_block=num_queries_per_block,
        vmem_limit_bytes=vmem_limit_bytes,
        debug_mode=debug_mode,
        write_kv_cache=write_kv_cache,
    )


__all__ = (
    "DEFAULT_MASK_VALUE",
    "_run_multi_latent_ragged_page_attention_native",
    "multi_latent_ragged_page_attention",
)
