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

"""TileLang GPU registry entry for ragged causal depthwise 1D convolution."""

from __future__ import annotations

import jaxtyping
from beartype import beartype
from jaxtyping import Array, Float, Int

from ..._registry import Backend, Platform, kernel_registry
from ._impl import ragged_causal_conv1d_tilelang


@kernel_registry.register("ragged_causal_conv1d", Platform.TILELANG, Backend.GPU)
@jaxtyping.jaxtyped(typechecker=beartype)
def ragged_causal_conv1d(
    x: Float[Array, "num_tokens conv_dim"],
    conv_state: Float[Array, "num_slots conv_dim d_conv_state"],
    kernel: Float[Array, "conv_dim d_conv_kernel"],
    query_start_loc: Int[Array, "num_requests_plus_1"],
    state_indices: Int[Array, "num_requests"],
    distribution: Int[Array, "three"],
    *,
    d_conv: int,
    apply_silu: bool = True,
) -> tuple[
    Float[Array, "num_tokens conv_dim"],
    Float[Array, "num_slots conv_dim d_conv_state"],
]:
    """Run ragged causal depthwise conv1d natively on GPU via TileLang.

    Matches the exact rolling-state convention, ``distribution[2]`` clamping of
    ``query_start_loc``, invalid/negative ``state_indices`` handling, and
    padding zeroing of the XLA reference, with in-place ``conv_state`` aliasing.

    Args:
        x: Packed input token stream, shape ``(num_tokens, conv_dim)``.
        conv_state: Per-slot rolling state, shape
            ``(num_slots, conv_dim, d_conv_state)``.
        kernel: Depthwise convolution kernel, shape ``(conv_dim, d_conv_kernel)``.
        query_start_loc: Cumulative per-request token offsets, shape
            ``(num_requests + 1,)``.
        state_indices: Request-to-slot mapping, shape ``(num_requests,)``.
        distribution: ``(decode_end, prefill_end, mixed_end)`` int32 triple.
        d_conv: Convolution window / state size.
        apply_silu: If ``True`` (default), fuse SiLU activation into the output.

    Returns:
        Tuple ``(output, updated_conv_state)``.
    """
    return ragged_causal_conv1d_tilelang(
        x=x,
        conv_state=conv_state,
        kernel=kernel,
        query_start_loc=query_start_loc,
        state_indices=state_indices,
        distribution=distribution,
        d_conv=d_conv,
        apply_silu=apply_silu,
    )


__all__ = ("ragged_causal_conv1d",)
