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

"""Triton GPU backend for DeepSeek V3.2/V4, GLM-5 token-level and GLM-5.3-Flash pooled sparse MLA."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Float, Int32

from ejkernel.callib import cdiv, triton_call

from ..._registry import Backend, Platform, kernel_registry
from ..._xla.sparse_multi_latent_ragged_page_attention._xla_impl_fwd import (
    DEFAULT_MASK_VALUE,
    token_layout,
    validate_inputs,
    write_tokens_to_cache,
)
from ._triton_impl_fwd import _paged_mla, _paged_mla_reduce

_LOG2E = 1.4426950408889634


def _select_launch_params(
    tokens: int,
    heads: int,
    width: int,
    chunk_size: int,
    page_size: int,
) -> tuple[int, int, int, int, bool]:
    """Choose head tile, key tile, split-K count, warp count, and pooled fast-path flag.

    With L=512 split into two 256-D halves (``acc_lo``, ``acc_hi``, ``q_lo``, ``q_hi``),
    ``BH=32`` with ``num_warps=8`` keeps per-CTA registers safely under Blackwell's
    65,536-register limit while cutting shared-latent HBM reads 2x vs BH=16.
    """
    bh = 32 if (heads >= 32 and heads % 32 == 0) else 16

    groups = heads // bh
    fast_pooled = chunk_size > 1 and chunk_size == page_size and page_size in (16, 32)
    bk = page_size if fast_pooled else 32
    total_selected = width * chunk_size
    max_work_splits = cdiv(total_selected, 64)
    if tokens <= 4:
        cap = 16 if tokens == 1 else 8
        splits = min(cap, max_work_splits, cdiv(128, tokens * groups))
    elif tokens < 128:
        splits = min(4, max_work_splits, cdiv(256, tokens * groups))
    else:
        splits = 1
    splits = max(1, splits)
    num_warps = 8
    return bh, bk, splits, num_warps, fast_pooled


@kernel_registry.register("sparse_multi_latent_ragged_page_attention", Platform.TRITON, Backend.GPU)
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
    """Use direct paged Triton loads for BF16/FP16 sparse MLA; delegate other contracts before any cache write."""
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
    t, heads, latent = queries_nope.shape
    rope = queries_pe.shape[-1]
    pages, packed, pack, stride = kv_cache.shape
    page_size = packed * pack
    pages_per_seq = block_tables.size // kv_lens.size
    width = selected.shape[1]
    # Pallas-only tuning hints have no meaning here or on the reference path.
    _ = num_chunks_per_block, vmem_limit_bytes

    supported_dtype = jnp.dtype(queries_nope.dtype) in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))
    same_dtype = all(jnp.dtype(x.dtype) == jnp.dtype(queries_nope.dtype) for x in args[:5])
    if not (
        min(t, pages, packed, pages_per_seq) > 0
        and heads >= 16
        and heads % 16 == 0
        and latent in (128, 256, 512)
        and rope in (32, 64, 128)
        and supported_dtype
        and same_dtype
    ):
        reference = kernel_registry.get(
            "sparse_multi_latent_ragged_page_attention", platform=Platform.XLA, backend=Backend.ANY
        )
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

    seq, pos, valid = token_layout(kv_lens, query_start_loc, distribution, t)
    updated = (
        write_tokens_to_cache(kv_cache, keys_values, keys_pe, block_tables, seq, pos, valid, pages_per_seq=pages_per_seq)
        if write_kv_cache
        else kv_cache
    )

    bh, bk, splits, num_warps, fast_pooled = _select_launch_params(t, heads, width, int(chunk_size), page_size)
    groups = heads // bh
    base_scale = (latent + rope) ** -0.5 if softmax_scale is None else float(softmax_scale)
    q_mul = 1.0 if q_scale is None else float(q_scale)
    k_mul = 1.0 if k_scale is None else float(k_scale)
    v_mul = 1.0 if v_scale is None else float(v_scale)
    scale_raw = base_scale * q_mul * k_mul
    scale_log2e = scale_raw * _LOG2E
    use_window = sliding_window is not None
    window = int(sliding_window) if use_window else 0
    use_soft_cap = logits_soft_cap is not None
    soft_cap = float(logits_soft_cap) if use_soft_cap else 1.0
    is_bf16 = jnp.dtype(queries_nope.dtype) == jnp.dtype(jnp.bfloat16)

    if splits == 1:
        output_spec = jax.ShapeDtypeStruct((t, heads, latent), queries_nope.dtype)
        stat_spec = jax.ShapeDtypeStruct((1,), jnp.float32)
    else:
        output_spec = jax.ShapeDtypeStruct((t, heads, splits, latent), jnp.float32)
        stat_spec = jax.ShapeDtypeStruct((t, heads, splits), jnp.float32)

    numerator, peak, denom = jax.named_call(triton_call, name="ejk_sparse_paged_mla")(
        queries_nope,
        queries_pe,
        updated,
        block_tables,
        seq,
        jnp.where(valid, pos, -1),
        selected,
        kernel=_paged_mla,
        out_shape=(output_spec, stat_spec, stat_spec),
        grid=(t, groups, splits),
        name="ejkernel::triton::sparse_paged_mla",
        num_warps=num_warps,
        num_stages=2,
        H=heads,
        L=latent,
        L_HALF=latent // 2,
        R=rope,
        WIDTH=width,
        CHUNK=int(chunk_size),
        PAGE=page_size,
        NUM_PAGES=pages,
        TABLE_WIDTH=pages_per_seq,
        STRIDE=stride,
        SCALE_RAW=scale_raw,
        SCALE_LOG2E=scale_log2e,
        USE_WINDOW=use_window,
        WINDOW=window,
        USE_SOFT_CAP=use_soft_cap,
        SOFT_CAP=soft_cap,
        OUT_SCALE=v_mul,
        IS_BF16=is_bf16,
        BH=bh,
        BK=bk,
        SPLITS=splits,
        FAST_POOLED=fast_pooled,
    )
    if splits == 1:
        return numerator, updated

    splits_pad = 1 << (splits - 1).bit_length()
    out = jax.named_call(triton_call, name="ejk_sparse_paged_mla_reduce")(
        numerator,
        peak,
        denom,
        kernel=_paged_mla_reduce,
        out_shape=jax.ShapeDtypeStruct((t, heads, latent), queries_nope.dtype),
        grid=(t * heads,),
        name="ejkernel::triton::sparse_paged_mla_reduce",
        num_warps=4,
        num_stages=1,
        L=latent,
        SPLITS=splits,
        SPLITS_PAD=splits_pad,
        OUT_SCALE=v_mul,
    )
    return out, updated


__all__ = ("sparse_multi_latent_ragged_page_attention",)
