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

"""Opt-in GPU inference: single-pass fused online-softmax Flash-DSA with optional split-K."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Float, Int

from ....callib import cdiv, triton_call
from ..._registry import Backend, Platform, kernel_registry
from ..._xla.dsa_gather_attention._layout import default_positions, selection_layout, validate
from ._triton_impl_fwd import dsa_gather_flash_fwd, dsa_gather_splitk_reduce

_LOG2E = 1.4426950408889634


def _next_pow2(n: int) -> int:
    """Return the smallest power of two >= ``max(1, n)``."""
    return 1 << (max(1, n) - 1).bit_length()


def _select_launch_params(
    rows: int,
    heads: int,
    dim: int,
    width: int,
    *,
    is_fp32: bool,
) -> tuple[int, int, int, int, int, int, bool]:
    """Select head tile, D tile, key tile, split-K count, warps, stages, and split-D mode.

    When ``dim > 256`` (``split_d=True`` with two 256-D accumulators), cap ``BH=32`` so
    per-CTA registers stay safely inside Blackwell's 65,536-register limit.
    """
    split_d = dim > 256
    if rows <= 4 or split_d:
        bh = 32 if heads >= 32 else 16
    elif heads >= 64:
        bh = 64
    elif heads >= 32:
        bh = 32
    else:
        bh = 16

    head_tiles = cdiv(heads, bh)
    bd = 256 if split_d else max(16, _next_pow2(dim))
    bk = 16 if (width < 32 or (is_fp32 and dim > 128)) else 32

    if rows <= 32 and width >= 128:
        splits = min(8, cdiv(width, 64), cdiv(128, rows * head_tiles))
        splits = max(1, splits)
    else:
        splits = 1

    num_warps = 8 if split_d else 4
    num_stages = 2
    return bh, bd, bk, splits, num_warps, num_stages, split_d


@kernel_registry.register("dsa_gather_attention", Platform.TRITON, Backend.GPU, priority=-1)
@jaxtyping.jaxtyped(typechecker=beartype)
def dsa_gather_attention(
    query: Float[Array, "batch seq num_heads head_dim"],
    latent: Float[Array, "batch kv_seq head_dim"],
    indices: Int[Array, "batch seq num_selected"],
    positions: Int[Array, "batch seq"] | None = None,
    *,
    kpool: int,
    softmax_scale: float | None = None,
    include_tail: bool = True,
    block_q: int = 16,
    pools_per_step: int | None = None,
    num_buffers: int | None = None,
    num_cores: int | None = None,
    fused_backward: bool | None = None,
    interpret: bool | None = None,
) -> Float[Array, "batch seq num_heads head_dim"]:
    """Single-pass Flash-DSA forward. Pallas cost options do not control the Triton launch."""
    validate(query.shape, latent.shape, indices.shape, None if positions is None else positions.shape, kpool)
    _ = block_q, pools_per_step, num_buffers, num_cores
    if fused_backward or interpret:
        raise NotImplementedError("fused_backward=True and interpret=True are not supported by Triton gather DSA")
    if query.dtype != latent.dtype or latent.dtype not in (jnp.bfloat16, jnp.float16, jnp.float32):
        raise NotImplementedError("Unsupported gather DSA dtypes: use matching bf16/fp16/fp32 inputs or platform='xla'")
    b, n, h, d = query.shape
    s = latent.shape[1]
    if min(b, n, h, d, s) == 0:
        return jnp.zeros(query.shape, dtype=latent.dtype)
    if d > 512:
        reference = kernel_registry.get("dsa_gather_attention", platform=Platform.XLA, backend=Backend.ANY)
        return reference(
            query,
            latent,
            indices,
            positions,
            kpool=kpool,
            softmax_scale=softmax_scale,
            include_tail=include_tail,
        )

    if positions is None:
        positions = default_positions(b, n)
    selected, tail, own = selection_layout(indices, positions, kpool=kpool, include_tail=include_tail)
    pools = jnp.concatenate((own[..., None], indices.astype(jnp.int32)), axis=-1)
    lengths = jnp.concatenate((tail[..., None], jnp.where(selected, kpool, 0).astype(jnp.int32)), axis=-1)
    rr = jnp.arange(kpool, dtype=jnp.int32)
    # Match the reference's clip exactly. -1 denotes a masked load, never an address.
    ids = jnp.clip(pools[..., None] * kpool + rr, 0, s - 1)
    ids = jnp.where(rr < lengths[..., None], ids, -1).reshape(b, n, -1)
    width = ids.shape[-1]

    rows = b * n
    is_fp32 = latent.dtype == jnp.float32
    bh, bd, bk, splits, num_warps, num_stages, split_d = _select_launch_params(rows, h, d, width, is_fp32=is_fp32)
    head_tiles = cdiv(h, bh)
    scale = d**-0.5 if softmax_scale is None else float(softmax_scale)
    scale_log2e = scale * _LOG2E
    use_tc = not is_fp32
    d_exact = d == 512 if split_d else d == bd
    h_exact = h % bh == 0

    if splits == 1:
        output_spec = jax.ShapeDtypeStruct(query.shape, latent.dtype)
        stat_spec = jax.ShapeDtypeStruct((1,), jnp.float32)
    else:
        output_spec = jax.ShapeDtypeStruct((b, n, h, splits, d), jnp.float32)
        stat_spec = jax.ShapeDtypeStruct((b, n, h, splits), jnp.float32)

    numerator, peak, denom = jax.named_call(triton_call, name="dsa_gather_flash_fwd")(
        query,
        latent,
        ids,
        kernel=dsa_gather_flash_fwd,
        out_shape=(output_spec, stat_spec, stat_spec),
        grid=(rows, head_tiles, splits),
        name="ejkernel::triton::dsa_gather_flash_fwd",
        num_warps=num_warps,
        num_stages=num_stages,
        N=n,
        S=s,
        H=h,
        D=d,
        W=width,
        BH=bh,
        BD=bd,
        BK=bk,
        SPLITS=splits,
        SCALE_LOG2E=scale_log2e,
        USE_TC=use_tc,
        SPLIT_D=split_d,
        D_EXACT=d_exact,
        H_EXACT=h_exact,
    )
    if splits == 1:
        return numerator

    reduce_bd = max(16, _next_pow2(d))
    splits_pad = _next_pow2(splits)
    return jax.named_call(triton_call, name="dsa_gather_splitk_reduce")(
        numerator,
        peak,
        denom,
        kernel=dsa_gather_splitk_reduce,
        out_shape=jax.ShapeDtypeStruct(query.shape, latent.dtype),
        grid=(rows * h,),
        name="ejkernel::triton::dsa_gather_splitk_reduce",
        num_warps=4,
        num_stages=1,
        D=d,
        BD=reduce_bd,
        SPLITS=splits,
        SPLITS_PAD=splits_pad,
    )
