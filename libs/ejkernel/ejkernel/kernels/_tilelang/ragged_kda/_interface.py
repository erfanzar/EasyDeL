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

"""TileLang GPU registry entry for ragged per-channel-decay KDA (``ragged_kda``)."""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int

from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ..._registry import Backend, Platform, kernel_registry
from ..._xla.ragged_kda._xla_impl import ragged_kda_xla, validate_options, validate_shapes
from ._impl import ragged_kda_tilelang

_SUPPORTED_DTYPES = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)})


@kernel_registry.register("ragged_kda", Platform.TILELANG, Backend.GPU, priority=200)
def ragged_kda(
    query: Float[Array, "num_tokens num_heads head_dim"],
    key: Float[Array, "num_tokens num_heads head_dim"],
    value: Float[Array, "num_tokens num_heads v_dim"],
    beta: Float[Array, "num_tokens num_heads"],
    decay: Float[Array, "num_tokens num_heads head_dim"],
    recurrent_state: Float[Array, "num_slots num_heads head_dim v_dim"],
    query_start_loc: Int[Array, "num_rows_plus_1"],
    state_indices: Int[Array, "num_rows"] | None,
    has_initial_state: Bool[Array, "num_rows"] | None = None,
    read_offset: Int[Array, "num_rows"] | None = None,
    commit_lens: Int[Array, "num_rows"] | None = None,
    q_conv_weight: Float[Array, "key_dim d_conv"] | None = None,
    k_conv_weight: Float[Array, "key_dim d_conv"] | None = None,
    v_conv_weight: Float[Array, "value_dim d_conv"] | None = None,
    q_conv_state: Float[Array, "num_slots key_dim d_conv"] | None = None,
    k_conv_state: Float[Array, "num_slots key_dim d_conv"] | None = None,
    v_conv_state: Float[Array, "num_slots value_dim d_conv"] | None = None,
    *,
    short_row_max: int = 1,
    chunk_size: int = 64,
    use_qk_l2norm: bool = True,
    decay_lower_bound: float | None = None,
    precision: str = "highest",
    inverse: str = "auto",
    pairwise: str = "auto",
) -> tuple[Array, ...]:
    """Ragged per-channel-decay KDA on NVIDIA GPU via TileLang WY-chunked Tensor-Core kernels.

    Post-conv calls (9 arrays, eSurge prefill / mixed serving for GLM-5.3-Flash and
    Kimi Linear) run natively on Blackwell/Hopper Tensor Cores with dynamic-shape
    TVM-FFI cubins. Fused-conv speculative verify calls (17 arrays) or unsupported
    dtypes delegate cleanly to the XLA reference.
    """
    arrays = (
        query,
        key,
        value,
        beta,
        decay,
        recurrent_state,
        query_start_loc,
        state_indices,
        has_initial_state,
        read_offset,
        commit_lens,
        q_conv_weight,
        k_conv_weight,
        v_conv_weight,
        q_conv_state,
        k_conv_state,
        v_conv_state,
    )
    validate_options(chunk_size, precision, inverse, pairwise, decay_lower_bound, short_row_max)
    validate_shapes(*arrays)

    supported = (
        q_conv_weight is None
        and has_tilelang_ffi_support()
        and jnp.dtype(query.dtype) in _SUPPORTED_DTYPES
        and jnp.dtype(key.dtype) in _SUPPORTED_DTYPES
        and jnp.dtype(value.dtype) in _SUPPORTED_DTYPES
        and jnp.dtype(beta.dtype) in _SUPPORTED_DTYPES
        and jnp.dtype(decay.dtype) in _SUPPORTED_DTYPES
        and jnp.dtype(recurrent_state.dtype) in _SUPPORTED_DTYPES
    )
    if not supported:
        return ragged_kda_xla(
            *arrays,
            short_row_max=int(short_row_max),
            chunk_size=int(chunk_size),
            use_qk_l2norm=use_qk_l2norm,
            decay_lower_bound=decay_lower_bound,
            precision=precision,
            inverse=inverse,
            pairwise=pairwise,
        )

    return ragged_kda_tilelang(
        query,
        key,
        value,
        beta,
        decay,
        recurrent_state,
        query_start_loc,
        state_indices,
        has_initial_state,
        read_offset,
        commit_lens,
        short_row_max=int(short_row_max),
        chunk_size=int(chunk_size),
        use_qk_l2norm=use_qk_l2norm,
        precision=precision,
    )


__all__ = ("ragged_kda",)
