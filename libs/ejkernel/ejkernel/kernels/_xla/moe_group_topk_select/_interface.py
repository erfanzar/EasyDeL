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

"""XLA registry entry for fused MoE group top-k expert selection."""

from __future__ import annotations

from typing import Literal

import jaxtyping
from beartype import beartype
from jaxtyping import Array, Float, Int

from ..._registry import Backend, Platform, kernel_registry
from ._xla_impl_fwd import moe_group_topk_select_xla


@kernel_registry.register("moe_group_topk_select", Platform.XLA, Backend.ANY, priority=0)
@jaxtyping.jaxtyped(typechecker=beartype)
def moe_group_topk_select(
    gate_logits: Float[Array, "tokens experts"],
    e_score_correction_bias: Float[Array, "experts"] | Float[Array, "tokens experts"] | None = None,
    *,
    k: int = 1,
    score_fn: Literal["sigmoid", "softmax", "none"] = "sigmoid",
    n_group: int = 1,
    topk_group: int = 1,
    group_topk_k: int = 2,
    group_score: Literal["topk_sum", "max"] = "topk_sum",
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.0,
    norm_eps: float = 1e-20,
    num_warps: int | None = None,
) -> tuple[Float[Array, "tokens k"], Int[Array, "tokens k"]]:
    """Select top-``k`` experts per token and compute unbiased combine weights on XLA.

    Args:
        gate_logits: Router logits of shape ``(tokens, experts)``.
        e_score_correction_bias: Optional steering-only bias of shape
            ``(experts,)`` or ``(tokens, experts)``. Never added to returned
            weights and carries zero gradient.
        k: Number of routed experts selected per token.
        score_fn: Score activation applied in fp32 (``"sigmoid"``, ``"softmax"``,
            or ``"none"``).
        n_group: Number of equal-sized expert groups (``1`` disables grouping).
        topk_group: Number of groups kept per token when ``n_group > 1``.
        group_topk_k: Number of top members summed per group when
            ``group_score="topk_sum"``.
        group_score: Group scoring reduction (``"topk_sum"`` or ``"max"``).
        norm_topk_prob: Whether to row-normalize selected weights.
        routed_scaling_factor: Final scalar multiplier on returned weights.
        norm_eps: Denominator epsilon for normalization; all-zero rows keep
            denominator ``1.0``.
        num_warps: GPU warp-count tuning hint (unused on XLA).

    Returns:
        Tuple ``(topk_weights, topk_indices)`` with shapes ``(tokens, k)`` and
        dtypes ``(float32, int32)``.
    """
    _ = num_warps
    return moe_group_topk_select_xla(
        gate_logits,
        e_score_correction_bias,
        k=k,
        score_fn=score_fn,
        n_group=n_group,
        topk_group=topk_group,
        group_topk_k=group_topk_k,
        group_score=group_score,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
        norm_eps=norm_eps,
    )


__all__ = ("moe_group_topk_select",)
