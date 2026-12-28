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

"""TileLang GPU registry entries for ``gated_delta_rule_grouped_decode`` and ``ragged_gdn_conv_decode``."""

from __future__ import annotations

import jaxtyping
from beartype import beartype
from jax import numpy as jnp
from jaxtyping import Array, Bool, Float, Int

from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ..._registry import Backend, Platform, kernel_registry
from ._impl import (
    conv_decode_unsupported_reason,
    grouped_decode_tilelang,
    grouped_decode_unsupported_reason,
    ragged_gdn_conv_decode_tilelang,
)


def _validate_conv_decode_shapes(
    conv_input: Array,
    b_raw: Array,
    a_raw: Array,
    conv_weight: Array,
    conv_pool: Array,
    recurrent_pool: Array,
    A_log: Array,
    dt_bias: Array,
    token_slots: Array,
    token_init: Array,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
) -> None:
    """Validate ``ragged_gdn_conv_decode`` shapes matching the XLA reference contract."""
    if n_kq <= 0 or n_v <= 0 or d_k <= 0 or d_v <= 0:
        raise ValueError(
            f"n_kq, n_v, d_k, and d_v must be positive integers, got n_kq={n_kq}, n_v={n_v}, d_k={d_k}, d_v={d_v}."
        )
    if n_v % n_kq != 0:
        raise ValueError(f"n_v ({n_v}) must be divisible by n_kq ({n_kq}).")
    key_dim = n_kq * d_k
    conv_dim = 2 * key_dim + n_v * d_v
    if conv_input.ndim != 2 or int(conv_input.shape[-1]) != conv_dim:
        raise ValueError(f"conv_input must have shape (num_tokens, {conv_dim}), got {tuple(conv_input.shape)}.")
    num_tokens = int(conv_input.shape[0])
    if conv_weight.ndim != 2 or int(conv_weight.shape[0]) != conv_dim:
        raise ValueError(f"conv_weight must have shape ({conv_dim}, d_conv), got {tuple(conv_weight.shape)}.")
    d_conv = int(conv_weight.shape[1])
    if conv_pool.ndim != 3 or tuple(int(s) for s in conv_pool.shape[1:]) != (conv_dim, d_conv):
        raise ValueError(f"conv_pool must have shape (num_slots, {conv_dim}, {d_conv}), got {tuple(conv_pool.shape)}.")
    if recurrent_pool.ndim != 4 or tuple(int(s) for s in recurrent_pool.shape[1:]) != (n_v, d_k, d_v):
        raise ValueError(
            f"recurrent_pool must have shape (num_slots, {n_v}, {d_k}, {d_v}), got {tuple(recurrent_pool.shape)}."
        )
    if int(b_raw.size) != num_tokens * n_v:
        raise ValueError(
            f"b_raw must have {num_tokens * n_v} elements for (num_tokens={num_tokens}, n_v={n_v}), "
            f"got shape {tuple(b_raw.shape)}."
        )
    if int(a_raw.size) != num_tokens * n_v:
        raise ValueError(
            f"a_raw must have {num_tokens * n_v} elements for (num_tokens={num_tokens}, n_v={n_v}), "
            f"got shape {tuple(a_raw.shape)}."
        )
    if A_log.ndim != 1 or int(A_log.shape[0]) != n_v:
        raise ValueError(f"A_log must have shape ({n_v},), got {tuple(A_log.shape)}.")
    if dt_bias.ndim != 1 or int(dt_bias.shape[0]) != n_v:
        raise ValueError(f"dt_bias must have shape ({n_v},), got {tuple(dt_bias.shape)}.")
    if token_slots.ndim != 1 or int(token_slots.shape[0]) != num_tokens:
        raise ValueError(f"token_slots must have shape ({num_tokens},), got {tuple(token_slots.shape)}.")
    if token_init.ndim != 1 or int(token_init.shape[0]) != num_tokens:
        raise ValueError(f"token_init must have shape ({num_tokens},), got {tuple(token_init.shape)}.")


@kernel_registry.register("gated_delta_rule_grouped_decode", Platform.TILELANG, Backend.GPU, priority=200)
@jaxtyping.jaxtyped(typechecker=beartype)
def gated_delta_rule_grouped_decode(
    query: Float[Array, "batch num_k_heads head_dim"],
    key: Float[Array, "batch num_k_heads head_dim"],
    value: Float[Array, "batch num_k_heads expand_ratio value_dim"],
    beta: Float[Array, "batch num_k_heads expand_ratio"],
    decay: Float[Array, "batch num_k_heads expand_ratio"] | None,
    recurrent_state: Float[Array, "batch num_v_heads head_dim value_dim"],
) -> tuple[
    Float[Array, "batch num_v_heads value_dim"],
    Float[Array, "batch num_v_heads head_dim value_dim"],
]:
    """Run one grouped GDR decode step on NVIDIA GPU via Blackwell TileLang kernels.

    Uses ``BV=16`` CTA saturation for low batches (256 CTAs at ``B=1, H_v=32,
    V=128``), 128-bit ``T.copy`` state streaming, and in-place ``State -> NewState``
    aliasing. Unsupported dtypes or head dimensions fall back cleanly to XLA.
    """
    batch, heads, dim = query.shape
    ratio, width = value.shape[-2:]
    if recurrent_state.shape != (batch, heads * ratio, dim, width):
        raise ValueError("Expected one recurrent state per value head (num_k_heads * expand_ratio)")

    reason = grouped_decode_unsupported_reason(query, key, value, beta, decay, recurrent_state)
    if reason is not None or not has_tilelang_ffi_support():
        reference = kernel_registry.get("gated_delta_rule_grouped_decode", platform=Platform.XLA, backend=Backend.ANY)
        return reference(query, key, value, beta, decay, recurrent_state)
    return grouped_decode_tilelang(query, key, value, beta, decay, recurrent_state)


@kernel_registry.register("ragged_gdn_conv_decode", Platform.TILELANG, Backend.GPU, priority=200)
@jaxtyping.jaxtyped(typechecker=beartype)
def ragged_gdn_conv_decode(
    conv_input: Float[Array, "num_tokens conv_dim"],
    b_raw: Float[Array, "num_tokens num_value_heads"],
    a_raw: Float[Array, "num_tokens num_value_heads"],
    conv_weight: Float[Array, "conv_dim d_conv"],
    conv_pool: Float[Array, "num_conv_slots conv_dim d_conv"],
    recurrent_pool: Float[Array, "num_rec_slots num_value_heads qk_head_dim v_head_dim"],
    A_log: Float[Array, "num_value_heads"],
    dt_bias: Float[Array, "num_value_heads"],
    token_slots: Int[Array, "num_tokens"],
    token_init: Bool[Array, "num_tokens"],
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    use_qk_l2norm: bool = True,
    apply_silu: bool = True,
    conv_output_dtype: object | None = None,
    out_dtype: object = jnp.float32,
) -> tuple[
    Float[Array, "num_tokens num_value_heads v_head_dim"],
    Float[Array, "num_conv_slots conv_dim d_conv"],
    Float[Array, "num_rec_slots num_value_heads qk_head_dim v_head_dim"],
]:
    """Fused Blackwell TileLang causal Conv1D + SiLU + L2Norm + gates + grouped GDN decode.

    Executes either a single-launch mega-fused kernel (``num_tokens * n_kq >= 128``)
    or a race-free two-stage aliased pipeline (``conv_step`` + ``BV=16`` V-tiled
    decode, 256 CTAs at ``B=1, n_v=32, d_v=128``) with 128-bit ``T.copy`` state
    streaming and in-place pool aliasing. Live tokens must map to distinct slots;
    out-of-range slots emit exact zeros and leave both pools untouched.
    """
    n_kq = int(n_kq)
    n_v = int(n_v)
    d_k = int(d_k)
    d_v = int(d_v)
    _validate_conv_decode_shapes(
        conv_input,
        b_raw,
        a_raw,
        conv_weight,
        conv_pool,
        recurrent_pool,
        A_log,
        dt_bias,
        token_slots,
        token_init,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
    )
    c_dtype = jnp.dtype(conv_output_dtype or conv_input.dtype)
    o_dtype = jnp.dtype(out_dtype)
    reason = conv_decode_unsupported_reason(
        conv_input,
        b_raw,
        a_raw,
        conv_weight,
        conv_pool,
        recurrent_pool,
        A_log,
        dt_bias,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        conv_output_dtype=c_dtype,
        out_dtype=o_dtype,
    )
    if reason is not None or not has_tilelang_ffi_support():
        reference = kernel_registry.get("ragged_gdn_conv_decode", platform=Platform.XLA, backend=Backend.ANY)
        return reference(
            conv_input,
            b_raw,
            a_raw,
            conv_weight,
            conv_pool,
            recurrent_pool,
            A_log,
            dt_bias,
            token_slots,
            token_init,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            use_qk_l2norm=use_qk_l2norm,
            apply_silu=apply_silu,
            conv_output_dtype=conv_output_dtype,
            out_dtype=out_dtype,
        )
    return ragged_gdn_conv_decode_tilelang(
        conv_input,
        b_raw,
        a_raw,
        conv_weight,
        conv_pool,
        recurrent_pool,
        A_log,
        dt_bias,
        token_slots,
        token_init,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        use_qk_l2norm=use_qk_l2norm,
        apply_silu=apply_silu,
        conv_output_dtype=c_dtype,
        out_dtype=o_dtype,
    )


__all__ = ("gated_delta_rule_grouped_decode", "ragged_gdn_conv_decode")
