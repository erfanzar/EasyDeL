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

"""TileLang GPU registry entry for fused KDA conv window update, SiLU, L2 norm, and recurrence."""

from __future__ import annotations

import typing as tp

from jax import numpy as jnp
from jaxtyping import Array, Bool, Float, Int

from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ..._registry import Backend, Platform, kernel_registry
from ..._xla.ragged_kda_conv_decode._xla_impl import ragged_kda_conv_decode_xla, validate_shapes
from ._impl import ragged_kda_conv_decode_tilelang, unsupported_reason


@kernel_registry.register("ragged_kda_conv_decode", Platform.TILELANG, Backend.GPU, priority=200)
def ragged_kda_conv_decode(
    query: Float[Array, "num_tokens key_dim"],
    key: Float[Array, "num_tokens key_dim"],
    value: Float[Array, "num_tokens value_dim"],
    beta: Float[Array, "num_tokens num_heads"],
    decay: Float[Array, "num_tokens num_heads head_dim"],
    conv_weights: tuple[Array, Array, Array],
    conv_pools: tuple[Array, Array, Array],
    recurrent_state: Float[Array, "num_slots num_heads head_dim v_dim"],
    token_slots: Int[Array, "num_tokens"],
    token_init: Bool[Array, "num_tokens"],
    *,
    conv_dtype: tp.Any = None,
    use_qk_l2norm: bool = True,
    block_tokens: int = 0,
) -> tuple[Float[Array, "num_tokens num_heads v_dim"], tuple[Array, Array, Array, Array]]:
    """Fused KDA conv + decode step on NVIDIA GPU via native TileLang kernels.

    Uses a single-launch mega-fused kernel (``T * H >= 128``) or a two-stage
    SM-saturating V-tiled pipeline (``T * H < 128``) with dynamic ``(NT, NS)``
    cubins and in-place aliased state pools. Delegates unsupported dtypes or
    shapes cleanly to the XLA reference. ``block_tokens`` is a TPU tiling hint
    accepted for signature parity with ``Platform.XLA`` and ``Platform.PALLAS``.
    """
    _ = block_tokens
    validate_shapes(query, key, value, beta, decay, conv_weights, conv_pools, recurrent_state, token_slots, token_init)
    resolved_conv_dtype = jnp.dtype(query.dtype if conv_dtype is None else conv_dtype)
    reason = unsupported_reason(
        query,
        key,
        value,
        beta,
        decay,
        conv_weights,
        conv_pools,
        recurrent_state,
        resolved_conv_dtype,
    )
    if reason is not None or not has_tilelang_ffi_support():
        return ragged_kda_conv_decode_xla(
            query,
            key,
            value,
            beta,
            decay,
            conv_weights,
            conv_pools,
            recurrent_state,
            token_slots,
            token_init,
            conv_dtype=resolved_conv_dtype,
            use_qk_l2norm=use_qk_l2norm,
        )
    return ragged_kda_conv_decode_tilelang(
        query,
        key,
        value,
        beta,
        decay,
        tuple(conv_weights),
        tuple(conv_pools),
        recurrent_state,
        token_slots,
        token_init,
        conv_dtype=resolved_conv_dtype,
        use_qk_l2norm=use_qk_l2norm,
    )


__all__ = ("ragged_kda_conv_decode",)
