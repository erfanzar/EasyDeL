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

"""TileLang GPU public interface for sparse (token- and pool-selected) paged MLA."""

from __future__ import annotations

import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Float, Int32

from ....callib._tilelang_ffi import has_tilelang_ffi_support
from ..._registry import Backend, Platform, kernel_registry
from ..._xla.sparse_multi_latent_ragged_page_attention._xla_impl_fwd import (
    DEFAULT_MASK_VALUE,
    validate_inputs,
)
from ._impl import _run_sparse_mla_tilelang_native

_OP = "sparse_multi_latent_ragged_page_attention"


@kernel_registry.register(_OP, Platform.TILELANG, Backend.GPU, priority=200)
@jaxtyping.jaxtyped(typechecker=beartype)
def sparse_multi_latent_ragged_page_attention(
    queries_nope: Float[Array, "total_tokens num_q_heads kv_latent_dim"],
    queries_pe: Float[Array, "total_tokens num_q_heads qk_pe_dim"],
    keys_values: Float[Array, "total_tokens kv_latent_dim"],
    keys_pe: Float[Array, "total_tokens qk_pe_dim"],
    kv_cache: Float[Array, "num_pages page_size_per_kv_packing kv_packing kv_dim_padded"],
    kv_lens: Int32[Array, "max_num_seqs"],
    block_tables: Int32[Array, "max_num_seqs_times_pages_per_seq"],
    query_start_loc: Int32[Array, "max_num_seqs_plus_1"],
    distribution: Int32[Array, "3"],
    selected: Int32[Array, "total_tokens num_selected"],
    *,
    chunk_size: int = 1,
    softmax_scale: float | None = None,
    sliding_window: int | None = None,
    logits_soft_cap: float | None = None,
    mask_value: float | None = DEFAULT_MASK_VALUE,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    num_queries_per_block: int | None = None,
    num_chunks_per_block: int | None = None,
    vmem_limit_bytes: int | None = None,
    write_kv_cache: bool = True,
) -> tuple[
    Float[Array, "total_tokens num_q_heads kv_latent_dim"],
    Float[Array, "num_pages page_size_per_kv_packing kv_packing kv_dim_padded"],
]:
    """Run native TileLang sparse MLA (both token-level and pooled), falling back to XLA for unaligned/fp32 shapes."""
    args = (
        queries_nope,
        queries_pe,
        keys_values,
        keys_pe,
        kv_cache,
        kv_lens,
        block_tables,
        query_start_loc,
        distribution,
        selected,
    )
    validate_inputs(*args, chunk_size=chunk_size, sliding_window=sliding_window, logits_soft_cap=logits_soft_cap)
    total_tokens, num_q_heads, nope_dim = queries_nope.shape
    pe_dim = queries_pe.shape[-1]
    num_pages, page_size_per_pack, kv_packing, _ = kv_cache.shape
    page_size = page_size_per_pack * kv_packing
    pages_per_seq = block_tables.size // kv_lens.size
    _ = num_chunks_per_block, vmem_limit_bytes

    supported_dtype = jnp.dtype(queries_nope.dtype) in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))
    same_dtype = all(jnp.dtype(x.dtype) == jnp.dtype(queries_nope.dtype) for x in args[:5])
    if not (
        total_tokens > 0
        and num_q_heads > 0
        and num_pages > 0
        and page_size > 0
        and pages_per_seq > 0
        and block_tables.size < 2**31
        and nope_dim >= 16
        and (nope_dim % 16) == 0
        and (pe_dim == 0 or (pe_dim >= 16 and (pe_dim % 16) == 0))
        and supported_dtype
        and same_dtype
        and has_tilelang_ffi_support()
    ):
        reference = kernel_registry.get(_OP, platform=Platform.XLA, backend=Backend.ANY)
        return reference(
            *args,
            chunk_size=chunk_size,
            softmax_scale=softmax_scale,
            sliding_window=sliding_window,
            logits_soft_cap=logits_soft_cap,
            mask_value=mask_value,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            num_queries_per_block=num_queries_per_block,
            write_kv_cache=write_kv_cache,
        )

    return _run_sparse_mla_tilelang_native(
        queries_nope,
        queries_pe,
        keys_values,
        keys_pe,
        kv_cache,
        kv_lens,
        block_tables,
        query_start_loc,
        distribution,
        selected,
        chunk_size=int(chunk_size),
        softmax_scale=softmax_scale,
        sliding_window=sliding_window,
        logits_soft_cap=logits_soft_cap,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        write_kv_cache=write_kv_cache,
    )


__all__ = ("sparse_multi_latent_ragged_page_attention",)
