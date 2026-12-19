# Copyright 2026 The EasyDeL Author @erfanzar (Erfan Zare Chavoshi).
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

"""Shared top-k expert selection and router projection for MoE models."""

from __future__ import annotations

import functools
import math
import typing as tp

import jax
import spectrax as spx
from jax import numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float, Int
from spectrax.common_types import Replicated

from easydel.infra.sharding import inference_mode_forces_decode, sharding_for_layout

ScoreFn = tp.Literal["sigmoid", "softmax", "none"]
GroupScore = tp.Literal["topk_sum", "max"]

_ARGMAX_TOPK_MAX_K = 8
_RANKED_TOPK_COMPARES_PER_PICK = 700_000

__all__ = (
    "TopKRouter",
    "fp32_router_logits",
    "make_group_topk_select_hook",
    "make_sigmoid_bias_select_hook",
    "moe_group_topk_select",
    "normalize_selected_weights",
    "normalize_topk_weights",
)


def fp32_router_logits(
    hidden_states: Array,
    weight: Array,
    hidden_size: int,
    *,
    precision: jax.lax.PrecisionLike = None,
) -> Float[Array, "tokens experts"]:
    """Router projection in float32, flattened to ``[tokens, experts]`` and tagged ``moe_router_logits``."""
    logits = jnp.matmul(hidden_states.astype(jnp.float32), weight.astype(jnp.float32), precision=precision)
    return checkpoint_name(logits.reshape(-1, weight.shape[-1]), "moe_router_logits")


class TopKRouter(spx.Module):
    """Standalone MoE top-k router projection with optional selection-bias buffer."""

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        *,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        compute_dtype: jnp.dtype | None = jnp.float32,
        input_cast_mode: tp.Literal["compute_dtype", "to_weight", "weight_to_input"] = "compute_dtype",
        use_score_correction_bias: bool = True,
        init_method: str = "normal",
        init_kwargs: dict[str, tp.Any] | None = None,
        rngs: spx.Rngs | None = None,
    ) -> None:
        if input_cast_mode not in ("compute_dtype", "to_weight", "weight_to_input"):
            raise ValueError(
                f"Invalid input_cast_mode={input_cast_mode!r}; "
                "expected 'compute_dtype', 'to_weight', or 'weight_to_input'."
            )
        from easydel.infra.utils import ArrayParam

        if rngs is None:
            rngs = spx.Rngs(0)
        self.hidden_size = int(hidden_size)
        self.num_experts = int(num_experts)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.compute_dtype = compute_dtype
        self.input_cast_mode: tp.Literal["compute_dtype", "to_weight", "weight_to_input"] = input_cast_mode
        self.use_score_correction_bias = bool(use_score_correction_bias)

        rep = sharding_for_layout(Replicated)
        self.weight = ArrayParam.bound(
            shape=(self.hidden_size, self.num_experts),
            dtype=param_dtype,
            init_method=init_method,
            init_kwargs=dict(init_kwargs) if init_kwargs is not None else {},
            key=rngs.param,
            sharding=rep,
        )
        if self.use_score_correction_bias:
            self.e_score_correction_bias = ArrayParam.bound(
                shape=(self.num_experts,),
                dtype=jnp.float32,
                init_method="zeros",
                key=rngs.param,
                sharding=rep,
            )

    def project_logits(self, hidden_states: Float[Array, "... hidden_dim"]) -> Array:
        """Project token activations to per-expert router logits while preserving leading batch/sequence axes."""
        weight = self.weight.value
        if self.input_cast_mode == "weight_to_input":
            eff_precision = (
                jax.lax.Precision.HIGHEST
                if (
                    self.compute_dtype is not None
                    and jnp.dtype(hidden_states.dtype) == jnp.float32
                    and self.precision is None
                )
                else self.precision
            )
            logits = jnp.matmul(
                hidden_states,
                weight.astype(hidden_states.dtype),
                precision=eff_precision,
                preferred_element_type=self.compute_dtype,
            )
        elif self.input_cast_mode == "to_weight" or self.compute_dtype is None:
            logits = jnp.matmul(hidden_states.astype(weight.dtype), weight, precision=self.precision)
        else:
            logits = jnp.matmul(
                hidden_states.astype(self.compute_dtype),
                weight.astype(self.compute_dtype),
                precision=self.precision,
            )
        return checkpoint_name(logits, "moe_router_logits")

    def forward(self, hidden_states: Float[Array, "... hidden_dim"], *, flatten: bool = True) -> Array:
        """Project token activations to per-expert router logits."""
        logits = self.project_logits(hidden_states)
        return logits.reshape(-1, self.num_experts) if flatten else logits


@functools.partial(jax.custom_jvp, nondiff_argnums=(1,))
def _normalize(weights: Array, eps: float) -> Array:
    """Row-normalize ``weights``; an all-zero row keeps denominator ``1``."""
    mass = jnp.sum(weights, axis=-1, keepdims=True)
    return weights / jnp.where(mass == 0, 1.0, mass + eps)


@_normalize.defjvp
def _normalize_jvp(eps: float, primals: tuple[Array], tangents: tuple[Array]) -> tuple[Array, Array]:
    (weights,), (weights_dot,) = primals, tangents
    mass = jnp.sum(weights, axis=-1, keepdims=True)
    denominator = jnp.where(mass == 0, 1.0, mass + eps)
    normalized = _normalize(weights, eps)
    mass_dot = jnp.where(mass == 0, 0.0, jnp.sum(weights_dot, axis=-1, keepdims=True))
    return normalized, (weights_dot - normalized * mass_dot) / denominator


def normalize_topk_weights(weights: Float[Array, "tokens k"], eps: float = 1e-20) -> Float[Array, "tokens k"]:
    """Divide each row of selected expert weights by its sum plus ``eps``; an all-zero row stays zero."""
    return _normalize(weights, float(eps))


def normalize_selected_weights(weights: Float[Array, "... k"], eps: float = 1e-8) -> Float[Array, "... k"]:
    """Normalize selected expert probabilities over the last axis with floor ``eps``."""
    return weights / jnp.maximum(weights.sum(axis=-1, keepdims=True), eps)


def _take_topk(scores: Array, indices: Array) -> Array:
    """``jnp.take_along_axis(scores, indices, axis=-1)`` as a one-hot select-and-sum (gather/scatter-free)."""
    hit = indices[..., None] == jnp.arange(scores.shape[-1], dtype=indices.dtype)
    return jnp.sum(jnp.where(hit, scores[..., None, :], jnp.zeros((), scores.dtype)), axis=-1)


def _ranked_topk_pays(num_tokens: int, num_experts: int, k: int) -> bool:
    return num_tokens * num_experts * num_experts <= (k - 2) * _RANKED_TOPK_COMPARES_PER_PICK


def _ranked_topk_indices(scores: Array, k: int) -> Int[Array, "tokens k"]:
    """One-pass pairwise-rank top-k indices for small decode selections."""
    key = jnp.where(jnp.isnan(scores), jnp.inf, jnp.maximum(scores, jnp.finfo(scores.dtype).min))
    ids = jnp.arange(key.shape[-1], dtype=jnp.int32)
    other, mine = key[..., None, :], key[..., :, None]
    rank = jnp.sum((other > mine) | ((other == mine) & (ids[None, :] < ids[:, None])), axis=-1, dtype=jnp.int32)
    hit = rank[..., None, :] == jnp.arange(k, dtype=jnp.int32)[:, None]
    return jnp.sum(jnp.where(hit, ids, 0), axis=-1, dtype=jnp.int32)


def _topk_indices(scores: Array, k: int) -> Int[Array, "tokens k"]:
    """Indices of the ``k`` largest scores per row (descending, lower index first on ties)."""
    if k > _ARGMAX_TOPK_MAX_K:
        return jax.lax.top_k(scores, k=k)[1]
    num_tokens = math.prod(int(d) for d in scores.shape[:-1])
    if inference_mode_forces_decode() and _ranked_topk_pays(num_tokens, int(scores.shape[-1]), k):
        return _ranked_topk_indices(scores, k)
    ids = jnp.arange(scores.shape[-1], dtype=jnp.int32)
    key = jnp.maximum(scores, jnp.finfo(scores.dtype).min)
    picks = []
    for _ in range(k):
        pick = jnp.argmax(key, axis=-1, keepdims=True).astype(jnp.int32)
        picks.append(pick)
        key = jnp.where(ids == pick, -jnp.inf, key)
    return jnp.concatenate(picks, axis=-1)


def _score(gate_logits: Array, score_fn: ScoreFn) -> Array:
    logits = gate_logits.astype(jnp.float32)
    if score_fn == "sigmoid":
        return jax.nn.sigmoid(logits)
    if score_fn == "softmax":
        return jax.nn.softmax(logits, axis=-1)
    if score_fn == "none":
        return logits
    raise ValueError(f"unknown score_fn {score_fn!r}; expected 'sigmoid', 'softmax' or 'none'")


def _group_eligibility(
    scores_for_choice: Array,
    *,
    n_routed_experts: int,
    n_group: int,
    topk_group: int,
    group_topk_k: int,
    group_score: GroupScore,
) -> Bool[Array, "tokens experts"]:
    """Mark the experts inside each token's ``topk_group`` best groups."""
    group_size = n_routed_experts // n_group
    grouped = scores_for_choice.reshape(scores_for_choice.shape[0], n_group, group_size)
    if group_score == "max":
        group_scores = jnp.max(grouped, axis=-1)
    elif group_score == "topk_sum":
        group_scores = jnp.sum(jax.lax.top_k(grouped, k=min(group_topk_k, group_size))[0], axis=-1)
    else:
        raise ValueError(f"unknown group_score {group_score!r}; expected 'topk_sum' or 'max'")
    group_ids = jnp.broadcast_to(jnp.arange(n_group, dtype=jnp.int32), group_scores.shape)
    _, ranked = jax.lax.sort_key_val(-group_scores, group_ids, dimension=-1, is_stable=True)
    group_idx = ranked[:, : min(topk_group, n_group)]
    group_mask = jnp.sum(jax.nn.one_hot(group_idx, n_group, dtype=scores_for_choice.dtype), axis=1)
    return jnp.repeat(group_mask > 0, group_size, axis=1)


def moe_group_topk_select(
    gate_logits: Float[Array, "tokens experts"],
    pre_bias_logits: Array | None,
    k: int,
    *,
    n_routed_experts: int,
    score_fn: ScoreFn = "sigmoid",
    e_score_correction_bias: Array | None = None,
    n_group: int = 1,
    topk_group: int = 1,
    group_topk_k: int = 2,
    group_score: GroupScore = "topk_sum",
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.0,
    norm_eps: float = 1e-20,
) -> tuple[Float[Array, "tokens k"], Int[Array, "tokens k"]]:
    """Select ``k`` experts per token and return their unbiased combine weights."""
    del pre_bias_logits
    scores = _score(gate_logits, score_fn)
    scores_for_choice = (
        scores if e_score_correction_bias is None else scores + e_score_correction_bias.astype(jnp.float32)
    )

    eligible = None
    if n_group > 1:
        eligible = _group_eligibility(
            scores_for_choice,
            n_routed_experts=n_routed_experts,
            n_group=n_group,
            topk_group=topk_group,
            group_topk_k=group_topk_k,
            group_score=group_score,
        )
        scores_for_choice = jnp.where(eligible, scores_for_choice, -jnp.inf)

    topk_indices = _topk_indices(scores_for_choice, k)
    combine = scores if eligible is None else jnp.where(eligible, scores, jnp.zeros((), scores.dtype))
    topk_weights = _take_topk(combine, topk_indices)
    if norm_topk_prob:
        topk_weights = normalize_topk_weights(topk_weights, norm_eps)
    return topk_weights * routed_scaling_factor, topk_indices


def make_group_topk_select_hook(
    *,
    n_routed_experts: int,
    score_fn: ScoreFn = "sigmoid",
    e_score_correction_bias: Array | None = None,
    n_group: int = 1,
    topk_group: int = 1,
    group_topk_k: int = 2,
    group_score: GroupScore = "topk_sum",
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.0,
    norm_eps: float = 1e-20,
    round_weights_dtype: jnp.dtype | None = None,
) -> tp.Callable[[Array, Array | None, int], tuple[Array, Array]]:
    """Build a :attr:`MoeFusedHooks.select_hook` delegating to :func:`moe_group_topk_select`."""
    base_select = functools.partial(
        moe_group_topk_select,
        n_routed_experts=n_routed_experts,
        score_fn=score_fn,
        e_score_correction_bias=e_score_correction_bias,
        n_group=n_group,
        topk_group=topk_group,
        group_topk_k=group_topk_k,
        group_score=group_score,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
        norm_eps=norm_eps,
    )
    if round_weights_dtype is None:
        return base_select

    def _rounded_select(gate_logits: Array, pre_bias_logits: Array | None, k: int) -> tuple[Array, Array]:
        weights, indices = base_select(gate_logits, pre_bias_logits, k)
        return weights.astype(round_weights_dtype).astype(jnp.float32), indices

    return _rounded_select


def make_sigmoid_bias_select_hook(
    *,
    n_routed_experts: int,
    e_score_correction_bias: Array | None = None,
    n_group: int = 1,
    topk_group: int = 1,
    group_topk_k: int = 2,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.0,
    norm_eps: float = 1e-20,
    round_weights_dtype: jnp.dtype | None = None,
) -> tp.Callable[[Array, Array | None, int], tuple[Array, Array]]:
    """Build an auxiliary-loss-free sigmoid + bias top-k ``select_hook``."""
    return make_group_topk_select_hook(
        n_routed_experts=n_routed_experts,
        score_fn="sigmoid",
        e_score_correction_bias=e_score_correction_bias,
        n_group=n_group,
        topk_group=topk_group,
        group_topk_k=group_topk_k,
        group_score="topk_sum",
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
        norm_eps=norm_eps,
        round_weights_dtype=round_weights_dtype,
    )
