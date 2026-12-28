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

"""Explicit GPU registry entry for the FP32 KDA state update and readout."""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int

from ..._registry import Backend, Platform, kernel_registry
from ..._xla.ragged_kda_decode._xla_impl import validate_shapes
from ._triton_impl_fwd import ragged_kda_decode_triton


@kernel_registry.register("ragged_kda_decode", Platform.TRITON, Backend.GPU, priority=-1)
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
    """Advance distinct live slots; invalid or padded rows may repeat any slot.

    ``block_rows`` and ``block_h`` are TPU tiling hints. The GPU grid always
    partitions each (row, head) over the value dimension, never the key axis.
    """
    del block_rows, block_h
    validate_shapes(query, key, value, beta, decay, recurrent_state, state_indices, valid, has_initial_state)
    if recurrent_state.dtype not in (jnp.bfloat16, jnp.float32):
        raise ValueError("Triton ragged_kda_decode requires a bfloat16 or float32 recurrent_state")
    if any(x.dtype not in (jnp.bfloat16, jnp.float16, jnp.float32) for x in (query, key, value, beta, decay)):
        raise ValueError("Triton ragged_kda_decode requires bfloat16, float16 or float32 activations")
    if state_indices is not None and not jnp.issubdtype(state_indices.dtype, jnp.integer):
        raise ValueError("state_indices must be integral")
    if valid.dtype != jnp.bool_ or (has_initial_state is not None and has_initial_state.dtype != jnp.bool_):
        raise ValueError("valid and has_initial_state must be boolean")
    slots, heads, k, v = recurrent_state.shape
    rows = query.shape[0]
    if min(rows, slots, heads, k, v) < 1 or max(k, v) > 128:
        raise ValueError("Triton ragged_kda_decode requires positive dimensions and K, V <= 128")
    if slots >= 2**31 or rows * heads >= 2**31:
        raise ValueError("Triton ragged_kda_decode requires int32 slot and row-head indices")
    return ragged_kda_decode_triton(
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
