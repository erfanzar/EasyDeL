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

"""TileLang GPU registry entry for direct-indexed zero-permute MoE decode."""

from __future__ import annotations

import jaxtyping
from beartype import beartype
from jaxtyping import Array, Float, Int

from ..._registry import Backend, Platform, kernel_registry
from ._impl import direct_moe_decode_tilelang


@kernel_registry.register("direct_moe_decode", Platform.TILELANG, Backend.GPU, priority=100)
@jaxtyping.jaxtyped(typechecker=beartype)
def direct_moe_decode(
    x: Float[Array, "tokens hidden"],
    topk_ids: Int[Array, "tokens k"],
    topk_weights: Float[Array, "tokens k"],
    w_up: Float[Array, "experts hidden n_up"] | Float[Array, "experts n_up hidden"],
    w_down: Float[Array, "experts inter hidden"] | Float[Array, "experts hidden inter"],
    *,
    activation: str = "swiglu",
    act_limit: float | None = None,
    w_gate: Float[Array, "experts hidden inter"] | Float[Array, "experts inter hidden"] | None = None,
    w_gate_bias: Float[Array, "experts inter"] | None = None,
    w_up_bias: Float[Array, "experts n_up"] | None = None,
    w_down_bias: Float[Array, "experts hidden"] | None = None,
    transpose_weights: bool = False,
    split_k_up: int | None = None,
    split_k_down: int | None = None,
) -> Float[Array, "tokens hidden"]:
    """Run direct-indexed zero-permute MoE decode natively on GPU via TileLang.

    Executes 2-4 CUDA-graph-capturable TileLang kernels directly from
    ``(x, topk_ids, topk_weights, w_up, w_down)`` (and optional separate
    ``w_gate``) with zero permutation, sorting, bincount, gather, or cumsum
    launches. Uses single-pass fused ``split_k == 1`` up+bias+activation and
    fused down+bias+combine kernels (both single-route ``K == 1`` and multi-K
    when ``T * h_tiles`` saturates GPU SMs) with 128-bit register-direct weight
    streaming whenever ``split_k`` resolves to 1, falling back to balanced
    split-K + reduction kernels (including 128-bit vectorized ``int64`` loads
    for ``>= 2B``-element expert tensors) when additional SM parallelism,
    transposed weights, or unaligned dimensions require it.

    Args:
        x: Token hidden states, shape ``(tokens, hidden)``.
        topk_ids: Selected expert indices per token, shape ``(tokens, k)``.
            Out-of-range indices (``< 0`` or ``>= experts``) are skipped cleanly.
        topk_weights: Routing combine weights per token, shape ``(tokens, k)``.
        w_up: Stacked up or fused gate-up expert weights, shape
            ``(experts, hidden, n_up)`` or ``(experts, n_up, hidden)`` when
            ``transpose_weights=True``.
        w_down: Stacked down-projection expert weights, shape
            ``(experts, inter, hidden)`` or ``(experts, hidden, inter)`` when
            ``transpose_weights=True``.
        activation: Activation function: ungated ``"relu2"``, ``"silu"``,
            ``"gelu"`` (``n_up == inter``) or gated ``"swiglu"``, ``"geglu"``,
            ``"clamped_swiglu"`` (``n_up == 2 * inter`` when fused or
            ``n_up == inter`` when ``w_gate`` is provided).
        act_limit: Optional positive finite clamp bound required for
            ``activation="clamped_swiglu"`` (``silu(min(gate, limit)) *
            clip(up, -limit, limit)``).
        w_gate: Optional separate gate expert weights, shape
            ``(experts, hidden, inter)`` or ``(experts, inter, hidden)`` when
            ``transpose_weights=True``.
        w_gate_bias: Optional per-expert gate bias ``(experts, inter)`` when
            ``w_gate`` is provided.
        w_up_bias: Optional per-expert up/gate-up bias ``(experts, n_up)``.
        w_down_bias: Optional per-expert down bias ``(experts, hidden)``.
        transpose_weights: Whether expert weights are stored transposed as
            ``(experts, out_dim, in_dim)``.
        split_k_up: Optional explicit split-K factor for the up projection.
        split_k_down: Optional explicit split-K factor for the down projection.

    Returns:
        Combined per-token MoE output of shape ``(tokens, hidden)`` in ``x.dtype``.
    """
    return direct_moe_decode_tilelang(
        x=x,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        w_up=w_up,
        w_down=w_down,
        activation=activation,
        act_limit=act_limit,
        w_gate=w_gate,
        w_gate_bias=w_gate_bias,
        w_up_bias=w_up_bias,
        w_down_bias=w_down_bias,
        transpose_weights=transpose_weights,
        split_k_up=split_k_up,
        split_k_down=split_k_down,
    )


__all__ = ("direct_moe_decode",)
