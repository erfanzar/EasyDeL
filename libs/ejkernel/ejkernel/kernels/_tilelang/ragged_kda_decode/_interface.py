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

"""TileLang GPU registry entry for per-row per-channel-decay KDA decode (``ragged_kda_decode``)."""

from __future__ import annotations

from jaxtyping import Array, Bool, Float, Int

from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ..._registry import Backend, Platform, kernel_registry
from ..._xla.ragged_kda_decode._xla_impl import ragged_kda_decode_xla, validate_shapes
from ._impl import ragged_kda_decode_tilelang, unsupported_reason


@kernel_registry.register("ragged_kda_decode", Platform.TILELANG, Backend.GPU, priority=200)
def ragged_kda_decode(
    query: Float[Array, "num_rows num_heads head_dim"],
    key: Float[Array, "num_rows num_heads head_dim"],
    value: Float[Array, "num_rows num_heads v_dim"],
    beta: Float[Array, "num_rows num_heads"],
    decay: Float[Array, "num_rows num_heads head_dim"],
    recurrent_state: Float[Array, "num_slots num_heads head_dim v_dim"],
    state_indices: Int[Array, "num_rows"] | None,
    valid: Bool[Array, "num_rows"],
    has_initial_state: Bool[Array, "num_rows"] | None = None,
    *,
    use_qk_l2norm: bool = True,
    block_rows: int = 0,
    block_h: int = 0,
) -> tuple[Float[Array, "num_rows num_heads v_dim"], Float[Array, "num_slots num_heads head_dim v_dim"]]:
    """One per-channel KDA decode token per row over a recurrent-state pool on NVIDIA GPU.

    Saturates Blackwell B300 HBM3e bandwidth across ``B = 1..128`` using adaptive
    V-tiling (``BV = 16`` for ``R * H <= 512``, ``BV = 32`` for large batches),
    128-bit ``T.copy`` state streaming overlapped with Q/K L2-norm and ``exp(g)``,
    dynamic ``(NR, NS)`` TVM-FFI cubins, and in-place ``RecState -> NewRecState``
    buffer aliasing (zero full-pool copy). Delegates unsupported shapes or dtypes
    cleanly to the XLA reference. ``block_rows`` and ``block_h`` are TPU tiling
    hints accepted for signature parity with ``Platform.XLA`` and ``Platform.PALLAS``.
    """
    _ = (block_rows, block_h)
    validate_shapes(query, key, value, beta, decay, recurrent_state, state_indices, valid, has_initial_state)
    reason = unsupported_reason(
        query,
        key,
        value,
        beta,
        decay,
        recurrent_state,
        state_indices,
        valid,
        has_initial_state,
    )
    if reason is not None or not has_tilelang_ffi_support():
        return ragged_kda_decode_xla(
            query,
            key,
            value,
            beta,
            decay,
            recurrent_state,
            state_indices,
            valid,
            has_initial_state,
            use_qk_l2norm=use_qk_l2norm,
        )
    return ragged_kda_decode_tilelang(
        query,
        key,
        value,
        beta,
        decay,
        recurrent_state,
        state_indices,
        valid,
        has_initial_state,
        use_qk_l2norm=use_qk_l2norm,
    )


__all__ = ("ragged_kda_decode",)
