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

"""Portable XLA reference implementation for MoE group top-k expert selection.

Matches ``easydel.layers.moe._routing.moe_group_topk_select`` semantics
bit-for-bit across all score functions (``"sigmoid"``, ``"softmax"``,
``"none"``), optional 1D/2D steering-only selection bias (zero gradient w.r.t.
bias), optional group filtering (``"topk_sum"`` or ``"max"``), lowest-index
tie-breaking, ineligible-slot zero weighting, finite-safe normalization JVP,
and output scaling.
"""

from __future__ import annotations

import functools
from typing import Literal

import jax
import jax.numpy as jnp

ScoreFn = Literal["sigmoid", "softmax", "none"]
GroupScore = Literal["topk_sum", "max"]

SUPPORTED_SCORE_FNS = frozenset({"sigmoid", "softmax", "none"})
SUPPORTED_GROUP_SCORES = frozenset({"topk_sum", "max"})


def validate_moe_group_topk_select_args(
    gate_logits: jax.Array,
    e_score_correction_bias: jax.Array | None,
    *,
    k: int,
    score_fn: str,
    n_group: int,
    topk_group: int,
    group_topk_k: int,
    group_score: str,
) -> tuple[int, int, int, int, int, int, int]:
    """Validate shapes and static parameters for ``moe_group_topk_select``.

    Args:
        gate_logits: Router logits of shape ``(tokens, experts)``.
        e_score_correction_bias: Optional selection bias of shape ``(experts,)``,
            ``(1, experts)``, or ``(tokens, experts)``.
        k: Number of routed experts selected per token.
        score_fn: Score activation (``"sigmoid"``, ``"softmax"``, or ``"none"``).
        n_group: Number of equal-sized expert groups (``1`` disables grouping).
        topk_group: Number of groups kept per token when ``n_group > 1``.
        group_topk_k: Members summed to score a group under ``"topk_sum"``.
        group_score: Group reduction mode (``"topk_sum"`` or ``"max"``).

    Returns:
        Tuple ``(tokens, experts, k, n_group, topk_group, group_topk_k, bias_mode)``
        where ``bias_mode`` is ``0`` (no bias), ``1`` (per-expert 1D / ``(1, E)``
        bias), or ``2`` (per-token 2D ``(T, E)`` bias).

    Raises:
        ValueError: If ranks, shapes, or static parameter values are invalid.
    """
    if gate_logits.ndim != 2:
        raise ValueError(f"gate_logits must be 2D (tokens, experts), got shape {gate_logits.shape}.")
    tokens, experts = (int(d) for d in gate_logits.shape)
    if experts <= 0:
        raise ValueError(f"experts must be positive, got {experts}.")

    k_int = int(k)
    if k_int <= 0 or k_int > experts:
        raise ValueError(f"k must satisfy 1 <= k <= experts ({experts}), got k={k_int}.")

    if score_fn not in SUPPORTED_SCORE_FNS:
        raise ValueError(f"unknown score_fn {score_fn!r}; expected 'sigmoid', 'softmax' or 'none'")

    n_group_int = int(n_group)
    if n_group_int <= 0:
        raise ValueError(f"n_group must be positive, got {n_group_int}.")
    if experts % n_group_int != 0:
        raise ValueError(f"experts ({experts}) must be divisible by n_group ({n_group_int}).")

    topk_group_int = int(topk_group)
    if topk_group_int <= 0:
        raise ValueError(f"topk_group must be positive, got {topk_group_int}.")

    group_topk_k_int = int(group_topk_k)
    if group_topk_k_int <= 0:
        raise ValueError(f"group_topk_k must be positive, got {group_topk_k_int}.")

    if n_group_int > 1 and group_score not in SUPPORTED_GROUP_SCORES:
        raise ValueError(f"unknown group_score {group_score!r}; expected 'topk_sum' or 'max'")

    bias_mode = 0
    if e_score_correction_bias is not None:
        if e_score_correction_bias.ndim == 1:
            if int(e_score_correction_bias.shape[0]) != experts:
                raise ValueError(
                    f"1D e_score_correction_bias must have shape ({experts},), got {e_score_correction_bias.shape}."
                )
            bias_mode = 1
        elif e_score_correction_bias.ndim == 2:
            b0, b1 = (int(d) for d in e_score_correction_bias.shape)
            if b1 != experts or b0 not in (1, tokens):
                raise ValueError(
                    f"2D e_score_correction_bias must have shape ({tokens}, {experts}) or (1, {experts}), "
                    f"got {e_score_correction_bias.shape}."
                )
            bias_mode = 1 if b0 == 1 else 2
        else:
            raise ValueError(f"e_score_correction_bias must be 1D or 2D, got shape {e_score_correction_bias.shape}.")

    return tokens, experts, k_int, n_group_int, topk_group_int, group_topk_k_int, bias_mode


@functools.partial(jax.custom_jvp, nondiff_argnums=(1,))
def _normalize_weights(weights: jax.Array, eps: float) -> jax.Array:
    """Row-normalize selected weights with constant denominator ``1.0`` on all-zero rows."""
    mass = jnp.sum(weights, axis=-1, keepdims=True)
    return weights / jnp.where(mass == 0, 1.0, mass + eps)


@_normalize_weights.defjvp
def _normalize_weights_jvp(
    eps: float,
    primals: tuple[jax.Array],
    tangents: tuple[jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Finite-safe linear JVP through the normalized output (avoids ``denom ** -2`` overflow)."""
    (weights,), (weights_dot,) = primals, tangents
    mass = jnp.sum(weights, axis=-1, keepdims=True)
    denominator = jnp.where(mass == 0, 1.0, mass + eps)
    normalized = _normalize_weights(weights, eps)
    mass_dot = jnp.where(mass == 0, 0.0, jnp.sum(weights_dot, axis=-1, keepdims=True))
    return normalized, (weights_dot - normalized * mass_dot) / denominator


def _compute_scores(gate_logits: jax.Array, score_fn: str) -> jax.Array:
    """Compute per-expert routing scores in float32."""
    logits = gate_logits.astype(jnp.float32)
    if score_fn == "sigmoid":
        return jax.nn.sigmoid(logits)
    if score_fn == "softmax":
        return jax.nn.softmax(logits, axis=-1)
    if score_fn == "none":
        return logits
    raise ValueError(f"unknown score_fn {score_fn!r}; expected 'sigmoid', 'softmax' or 'none'")


def _group_eligibility_xla(
    scores_for_choice: jax.Array,
    *,
    experts: int,
    n_group: int,
    topk_group: int,
    group_topk_k: int,
    group_score: str,
) -> jax.Array:
    """Return boolean mask ``(tokens, experts)`` of experts in the ``topk_group`` winning groups."""
    tokens = scores_for_choice.shape[0]
    group_size = experts // n_group
    grouped = scores_for_choice.reshape(tokens, n_group, group_size)

    if group_score == "max":
        group_scores = jnp.max(grouped, axis=-1)
    elif group_score == "topk_sum":
        group_scores = jnp.sum(jax.lax.top_k(grouped, k=min(group_topk_k, group_size))[0], axis=-1)
    else:
        raise ValueError(f"unknown group_score {group_score!r}; expected 'topk_sum' or 'max'")

    group_ids = jnp.broadcast_to(jnp.arange(n_group, dtype=jnp.int32), group_scores.shape)
    _, ranked = jax.lax.sort_key_val(-group_scores, group_ids, dimension=-1, is_stable=True)
    group_idx = ranked[:, : min(topk_group, n_group)]
    group_mask = jnp.sum(jax.nn.one_hot(group_idx, n_group, dtype=jnp.float32), axis=1)
    return jnp.repeat(group_mask > 0, group_size, axis=1)


def moe_group_topk_select_xla(
    gate_logits: jax.Array,
    e_score_correction_bias: jax.Array | None = None,
    *,
    k: int = 1,
    score_fn: ScoreFn = "sigmoid",
    n_group: int = 1,
    topk_group: int = 1,
    group_topk_k: int = 2,
    group_score: GroupScore = "topk_sum",
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.0,
    norm_eps: float = 1e-20,
) -> tuple[jax.Array, jax.Array]:
    """Portable XLA reference implementation of MoE group top-k routing."""
    _, experts, k_int, n_group_int, topk_group_int, group_topk_k_int, _ = validate_moe_group_topk_select_args(
        gate_logits,
        e_score_correction_bias,
        k=k,
        score_fn=score_fn,
        n_group=n_group,
        topk_group=topk_group,
        group_topk_k=group_topk_k,
        group_score=group_score,
    )

    scores = _compute_scores(gate_logits, score_fn)
    if e_score_correction_bias is None:
        scores_for_choice = scores
    else:
        bias_f32 = jax.lax.stop_gradient(e_score_correction_bias.astype(jnp.float32))
        scores_for_choice = scores + bias_f32

    eligible: jax.Array | None = None
    if n_group_int > 1 and topk_group_int < n_group_int:
        eligible = _group_eligibility_xla(
            scores_for_choice,
            experts=experts,
            n_group=n_group_int,
            topk_group=topk_group_int,
            group_topk_k=group_topk_k_int,
            group_score=group_score,
        )
        scores_for_choice = jnp.where(eligible, scores_for_choice, -jnp.inf)

    # Raise -inf to finfo(float32).min so slots past eligible capacity deterministically
    # pick excluded experts in ascending index order (matching _routing.py).
    key = jnp.maximum(scores_for_choice, jnp.finfo(jnp.float32).min)
    topk_indices = jax.lax.top_k(key, k=k_int)[1].astype(jnp.int32)

    combine = scores if eligible is None else jnp.where(eligible, scores, jnp.zeros((), jnp.float32))
    topk_weights = jnp.take_along_axis(combine, topk_indices, axis=-1)

    if norm_topk_prob:
        topk_weights = _normalize_weights(topk_weights, float(norm_eps))

    return topk_weights * float(routed_scaling_factor), topk_indices


__all__ = (
    "SUPPORTED_GROUP_SCORES",
    "SUPPORTED_SCORE_FNS",
    "moe_group_topk_select_xla",
    "validate_moe_group_topk_select_args",
)
