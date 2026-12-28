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

"""Registered grouped GDR and fused packed GDN GPU decode, with XLA fallback for other layouts."""

from __future__ import annotations

import jaxtyping
from beartype import beartype
from jax import numpy as jnp
from jaxtyping import Array, Bool, Float, Int

from ..._registry import Backend, Platform, kernel_registry
from ._triton_impl_fwd import fwd_triton_impl, packed_gdn_conv_decode_triton

_SUPPORTED_DTYPES = (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16), jnp.dtype(jnp.float32))


@kernel_registry.register("gated_delta_rule_grouped_decode", Platform.TRITON, Backend.GPU, priority=-1)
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
    """Use a full-key reduction only for supported groups and native FP32 state math."""
    batch, heads, dim = query.shape
    ratio, width = value.shape[-2:]
    if recurrent_state.shape != (batch, heads * ratio, dim, width):
        raise ValueError("Expected one recurrent state per value head (num_k_heads * expand_ratio)")

    if (
        not batch
        or not heads
        or dim != 128
        or width != 128
        or ratio not in (2, 3)
        or recurrent_state.dtype != jnp.float32
        or any(jnp.dtype(x.dtype) not in _SUPPORTED_DTYPES for x in (query, key, value, beta, decay) if x is not None)
    ):
        reference = kernel_registry.get("gated_delta_rule_grouped_decode", platform=Platform.XLA, backend=Backend.ANY)
        return reference(query, key, value, beta, decay, recurrent_state)
    return fwd_triton_impl(query, key, value, beta, decay, recurrent_state)


@kernel_registry.register("ragged_gdn_conv_decode", Platform.TRITON, Backend.GPU, priority=10)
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
    """Fused Triton causal Conv1D + SiLU + L2Norm + gates + grouped GDN recurrence.

    Eliminates full-pool XLA conv copies completely. As on TPU, live tokens must
    map to distinct slots; out-of-range and padded tokens may repeat, write neither
    pool, and return zeros.
    """
    rows = conv_input.shape[0]
    num_slots = min(conv_pool.shape[0], recurrent_pool.shape[0])
    d_conv = conv_weight.shape[1] if conv_weight.ndim == 2 else 0
    conv_dim = 2 * n_kq * d_k + n_v * d_v
    c_dtype = jnp.dtype(conv_output_dtype or conv_input.dtype)
    if (
        not rows
        or not num_slots
        or num_slots >= 2**31
        or n_kq <= 0
        or n_v not in (2 * n_kq, 3 * n_kq)
        or d_k != 128
        or d_v != 128
        or d_conv < 1
        or d_conv > 8
        or rows * n_v * (d_v // 16) >= 2**31
        or conv_input.shape != (rows, conv_dim)
        or conv_weight.shape != (conv_dim, d_conv)
        or conv_pool.ndim != 3
        or conv_pool.shape[1:] != (conv_dim, d_conv)
        or recurrent_pool.ndim != 4
        or recurrent_pool.shape[1:] != (n_v, d_k, d_v)
        or b_raw.size != rows * n_v
        or a_raw.size != rows * n_v
        or A_log.shape != (n_v,)
        or dt_bias.shape != (n_v,)
        or token_slots.shape != (rows,)
        or token_init.shape != (rows,)
        or recurrent_pool.dtype != jnp.float32
        or jnp.dtype(out_dtype) != jnp.float32
        or c_dtype not in _SUPPORTED_DTYPES
        or any(
            jnp.dtype(x.dtype) not in _SUPPORTED_DTYPES
            for x in (conv_input, b_raw, a_raw, conv_weight, conv_pool, A_log, dt_bias)
        )
    ):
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
    return packed_gdn_conv_decode_triton(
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
        c_dtype=c_dtype,
    )


__all__ = ("gated_delta_rule_grouped_decode", "ragged_gdn_conv_decode")
