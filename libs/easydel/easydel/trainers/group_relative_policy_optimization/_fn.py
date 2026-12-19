# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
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

"""Internal functions for Group Relative Policy Optimization (GRPO) training."""

import collections.abc
import math
import typing as tp

import jax
import numpy as np
import optax  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from spectrax import common_types, with_sharding_constraint

from easydel.caching import TransformerCache
from easydel.caching.shared_prefix import (
    PREFIX_SHARED_ATTENTION_MECHANISMS,
    PREFIX_SHARED_RECURRENT_MODEL_TYPES,
    PrefixCaptureView,
    PrefixForkView,
    PrefixRecurrentCaptureView,
    PrefixRecurrentForkView,
)
from easydel.infra.base_state import EasyDeLState
from easydel.infra.loss_utils import LossConfig, LossMetrics
from easydel.trainers._logprob_utils import (
    compute_per_token_logps_and_entropies_from_hidden_states,
    compute_token_logps_and_entropies_chunked,
    resolve_lmhead_chunksize,
)

from .._policy_gradient_base import (
    maybe_extend_inputs_embeds_for_scoring as _maybe_extend_inputs_embeds_for_scoring,  # noqa: F401
)
from .._policy_gradient_base import (
    run_scoring_forward,
    score_completion_logps_and_entropies,
)
from .._shared.off_policy import (
    SUM_PREFIX,
    acceptance_ok,
    behavior_parity_ok,
    behavior_policy_terms,
    split_behavior_sums,
    summarize_behavior_sums,
    zero_behavior_sums,
)
from ..reward_protocol import RewardProtocol
from ..training_utils import (
    SCHEDULED_UPDATE_GATE_KEY,
    ScheduledLossAdapter,
    _slice_batch_for_scheduled_step,
    can_dynamic_slice_mapping,
    extract_generation_model_kwargs,
    make_assertions_and_get_sizes,
    make_scheduled_state_shell,
    minibatch_call,
    register_scheduled_loss_adapter,
    repeat_prompt_aligned_model_kwargs,
    scan_chunked_loss,
    scan_chunked_value_and_grad,
    scheduled_loss_cache_key,
    slice_leading_axis,
    slice_prompt_aligned_model_kwargs,
    update_metrics,
    update_state_respectfully,
)
from ._sn_bridge import (
    compute_sn_bridge_loss_and_logps_from_hidden_states,
    compute_sn_bridge_per_token_loss,
    sample_shadow_tokens_and_deltas,
    sample_sn_bridge_shadows_and_logps_from_hidden_states,
)

RewardFunc = EasyDeLState | RewardProtocol | tp.Callable[[list, list], list[float]]

_ROW_NORMALIZED_LOSS_TYPES = frozenset({"grpo", "sapo", "gmpo", "luspo"})
_SEQ_MEAN_LOSS_TYPES = frozenset({"grpo", "sapo", "gmpo"})
_TOKEN_NORMALIZED_LOSS_TYPES = frozenset({"cispo", "dapo", "vespo", "dppo", "sn_bridge"})
_CLIP_RATIO_LOSS_TYPES = frozenset({"grpo", "bnpo", "dr_grpo", "dapo", "luspo", "gmpo"})

_GRPO_CHUNK_SLICE_KEYS = (
    ("prompt_ids", "expanded_prompt_ids"),
    ("prompt_mask", "expanded_prompt_mask"),
    ("completion_ids", "completion_ids"),
    ("completion_mask", "completion_mask"),
    ("completion_attention_mask", "completion_attention_mask"),
    ("advantages", "advantages"),
    ("difficulty_weights", "difficulty_weights"),
    ("old_per_token_logps", "old_per_token_logps"),
    ("ref_per_token_logps", "ref_per_token_logps"),
    ("sampling_per_token_logps", "sampling_per_token_logps"),
    ("sampling_topk_indices", "sampling_topk_indices"),
    ("sampling_topk_logps", "sampling_topk_logps"),
    ("sn_bridge_shadow_ids", "sn_bridge_shadow_ids"),
    ("sn_bridge_shadow_deltas", "sn_bridge_shadow_deltas"),
    ("importance_sampling_ratio", "importance_sampling_ratio"),
    ("behavior_per_token_logps", "behavior_per_token_logps"),
)

_GRPO_OPTIONAL_COMPLETION_KEYS = (
    "old_per_token_logps",
    "sampling_per_token_logps",
    "sampling_topk_indices",
    "sampling_topk_logps",
    "sn_bridge_shadow_ids",
    "sn_bridge_shadow_deltas",
)


def _masked_sum_and_count(x: jax.Array, mask: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return additive ``(numerator, denominator)`` in float32 for masked means."""
    if x.shape[1] == 1:
        return jnp.sum(x).astype(jnp.float32), jnp.array(x.shape[0], dtype=jnp.float32)
    return jnp.sum(x * mask).astype(jnp.float32), jnp.sum(mask).astype(jnp.float32)


def _resolve_grpo_loss_denominator(
    *,
    loss_type: str,
    completion_mask: jax.Array,
    difficulty_weights: jax.Array,
    has_difficulty_weights: bool,
    weighted_denominator: tp.Callable[[jax.Array], jax.Array],
    normalizer: jax.Array,
) -> jax.Array:
    """Resolve the minibatch loss denominator shared by chunked and unchunked GRPO paths."""
    if loss_type in _ROW_NORMALIZED_LOSS_TYPES:
        return weighted_denominator(jnp.sum(difficulty_weights))
    if loss_type == "bnpo":
        return weighted_denominator(jnp.sum(completion_mask * difficulty_weights))
    if loss_type == "dr_grpo":
        return weighted_denominator(jnp.sum(difficulty_weights) * completion_mask.shape[1])
    if loss_type in _TOKEN_NORMALIZED_LOSS_TYPES:
        if has_difficulty_weights:
            return weighted_denominator(jnp.sum(completion_mask * difficulty_weights))
        return normalizer
    raise ValueError(f"Unknown loss type: {loss_type}")


def _init_grpo_chunk_metric_acc(
    *,
    beta: float,
    loss_type: str,
    dppo_divergence_type: str | None,
    off_policy_mask_threshold: float | None,
    has_behavior: bool,
    loop_rltt_aux_weight: float = 0.0,
) -> dict[str, jax.Array]:
    """Build zero-initialized additive float32 scalar accumulators for chunked GRPO metrics."""
    z = jnp.zeros((), dtype=jnp.float32)
    keys: list[str] = []
    if beta != 0.0:
        keys.extend(("mean_kl_num", "mean_kl_den", "ref_logps_num", "ref_logps_den"))
    if loss_type in _CLIP_RATIO_LOSS_TYPES:
        keys.extend(
            ("low_clip_num", "low_clip_den", "high_clip_num", "high_clip_den", "region_clip_num", "region_clip_den")
        )
    elif loss_type == "cispo":
        keys.extend(("cispo_clip_num", "cispo_clip_den"))
    elif loss_type == "dppo" and dppo_divergence_type is not None:
        keys.extend(("dppo_mask_num", "dppo_mask_den"))
    elif loss_type == "sn_bridge":
        keys.extend(("sn_bridge_alpha0_num", "sn_bridge_alpha0_den", "sn_bridge_eff_w_num", "sn_bridge_eff_w_den"))
    if off_policy_mask_threshold is not None:
        keys.extend(("off_policy_keep_num", "off_policy_keep_den"))
    if loop_rltt_aux_weight > 0.0:
        keys.extend(("rltt_delta_logp_num", "rltt_delta_logp_den", "rltt_aux_loss"))
    acc: dict[str, jax.Array] = {k: z for k in keys}
    if has_behavior:
        for key, value in zero_behavior_sums().items():
            acc[SUM_PREFIX + key] = value
    return acc


def _finalize_grpo_chunk_metrics(
    total_loss: jax.Array,
    acc: collections.abc.Mapping[str, jax.Array],
    advantages: jax.Array,
    *,
    beta: float,
    loss_type: str,
    dppo_divergence_type: str | None,
    off_policy_mask_threshold: float | None,
    has_behavior: bool,
    loop_rltt_aux_weight: float = 0.0,
    mean_entropy: jax.Array | None = None,
) -> LossMetrics:
    """Convert additive metric accumulators into ``LossMetrics``."""

    def _ratio(prefix: str) -> jax.Array:
        return acc[f"{prefix}_num"] / jnp.maximum(acc[f"{prefix}_den"], 1.0)

    other_metrics: dict[str, jax.Array] = {
        "mean_entropy": mean_entropy if mean_entropy is not None else jnp.array(jnp.nan, dtype=jnp.float32),
        "advantages": jnp.mean(advantages),
    }
    if beta != 0.0:
        other_metrics["mean_kl"] = _ratio("mean_kl")
        other_metrics["ref_per_token_logps"] = _ratio("ref_logps")
    if loss_type in _CLIP_RATIO_LOSS_TYPES:
        other_metrics["clip_ratio/low_mean"] = _ratio("low_clip")
        other_metrics["clip_ratio/high_mean"] = _ratio("high_clip")
        other_metrics["clip_ratio/region_mean"] = _ratio("region_clip")
    elif loss_type == "cispo":
        other_metrics["cispo_clip_ratio"] = _ratio("cispo_clip")
    elif loss_type == "dppo" and dppo_divergence_type is not None:
        other_metrics["dppo_mask_ratio/overall_mean"] = _ratio("dppo_mask")
    elif loss_type == "sn_bridge":
        other_metrics["sn_bridge/alpha_0_mean"] = _ratio("sn_bridge_alpha0")
        other_metrics["sn_bridge/eff_weight_mean"] = _ratio("sn_bridge_eff_w")
    if off_policy_mask_threshold is not None:
        other_metrics["off_policy_keep_ratio"] = _ratio("off_policy_keep")
    if loop_rltt_aux_weight > 0.0 and "rltt_delta_logp_num" in acc:
        other_metrics["rltt/delta_logp"] = _ratio("rltt_delta_logp")
        other_metrics["rltt/aux_loss"] = acc["rltt_aux_loss"]
    if has_behavior:
        for key, value in acc.items():
            if key.startswith(SUM_PREFIX):
                other_metrics[key] = value
    return LossMetrics(loss=total_loss, accuracy=1, other_metrics=other_metrics)


def _slice_grpo_chunk(
    prepared: collections.abc.Mapping[str, tp.Any],
    start: int | jax.Array,
    size: int,
    dynamic: bool,
) -> dict[str, tp.Any]:
    """Slice one static-length completion chunk from a prepared GRPO minibatch."""
    completion_batch_size = int(prepared["completion_batch_size"])
    model_kwargs = prepared["completion_model_kwargs"]
    if not model_kwargs:
        chunk_model_kwargs: dict[str, tp.Any] = {}
    elif can_dynamic_slice_mapping(model_kwargs):
        chunk_model_kwargs = _slice_batch_for_scheduled_step(
            model_kwargs, completion_batch_size, start, size, dynamic=dynamic
        )
    else:
        start_int = int(start)
        chunk_model_kwargs = slice_prompt_aligned_model_kwargs(
            model_kwargs, start_int, start_int + int(size), prompt_batch_size=completion_batch_size
        )
    chunk = {dst: slice_leading_axis(prepared[src], start, size, dynamic=dynamic) for dst, src in _GRPO_CHUNK_SLICE_KEYS}
    chunk["model_kwargs"] = chunk_model_kwargs
    return chunk


def _global_token_normalizer(
    num_items_in_batch: jax.Array | None,
    local_token_count: jax.Array,
    was_truncated: bool,
    gradient_accumulation_steps: int,
    *,
    is_training: bool = True,
) -> jax.Array:
    """Normalizer for globally token-normalized losses (``dapo``/``cispo``/``vespo``/``dppo``)."""
    if was_truncated or num_items_in_batch is None:
        return jnp.maximum(local_token_count, 1.0)
    effective_ga = max(int(gradient_accumulation_steps), 1) if is_training else 1
    return jnp.maximum(num_items_in_batch, 1.0) / effective_ga


def _grpo_weighted_loss_denominator(
    batch: tp.Mapping[str, jax.Array],
    loss_type: str,
    max_loss_completion_tokens: int | None,
) -> jax.Array:
    """Full-batch loss denominator of a GRPO batch (weighted or unweighted)."""
    mask = jnp.asarray(batch["completion_mask"])
    if max_loss_completion_tokens is not None and mask.shape[1] > max_loss_completion_tokens:
        mask = mask[:, :max_loss_completion_tokens]
    mask = mask.astype(jnp.float32)
    weights = batch.get("difficulty_weights")
    if weights is not None:
        weights = jnp.asarray(weights).astype(jnp.float32)
        if weights.ndim == 1:
            weights = weights[:, None]
        if loss_type in _ROW_NORMALIZED_LOSS_TYPES:
            return jnp.sum(weights)
        if loss_type == "dr_grpo":
            return jnp.sum(weights) * mask.shape[1]
        return jnp.sum(mask * weights)
    if loss_type in _ROW_NORMALIZED_LOSS_TYPES:
        return jnp.asarray(mask.shape[0], dtype=jnp.float32)
    if loss_type == "dr_grpo":
        return jnp.asarray(mask.shape[0] * mask.shape[1], dtype=jnp.float32)
    return jnp.sum(mask)


def _compute_log_importance_weights(
    *,
    per_token_logps: jax.Array,
    old_per_token_logps: jax.Array,
    completion_mask: jax.Array,
    importance_sampling_level: str,
) -> jax.Array:
    """Compute token- or sequence-level GRPO log importance weights."""
    masked_log_ratio = jnp.where(completion_mask > 0, per_token_logps - old_per_token_logps, 0.0)
    if importance_sampling_level == "token":
        return masked_log_ratio
    if importance_sampling_level in {"sequence", "sequence_token"}:
        seq_log_w = (masked_log_ratio.sum(axis=-1) / jnp.maximum(completion_mask.sum(axis=-1), 1.0))[:, None]
        if importance_sampling_level == "sequence":
            return seq_log_w
        return per_token_logps - jax.lax.stop_gradient(per_token_logps) + jax.lax.stop_gradient(seq_log_w)
    raise ValueError(
        f"Unknown importance sampling level: {importance_sampling_level}. "
        "Possible values are 'token', 'sequence', and 'sequence_token'."
    )


def _compute_importance_weights(
    *,
    per_token_logps: jax.Array,
    old_per_token_logps: jax.Array,
    completion_mask: jax.Array,
    importance_sampling_level: str,
) -> jax.Array:
    """Compute GRPO importance weights without loss-specific clipping/capping."""
    return jnp.exp(
        _compute_log_importance_weights(
            per_token_logps=per_token_logps,
            old_per_token_logps=old_per_token_logps,
            completion_mask=completion_mask,
            importance_sampling_level=importance_sampling_level,
        )
    )


def _compute_per_token_kl(
    per_token_logps: jax.Array,
    ref_per_token_logps: jax.Array,
    kl_estimator: str = "k3",
    completion_mask: jax.Array | None = None,
) -> jax.Array:
    """Estimate ``KL(pi || pi_ref)`` per token using ``k1``, ``k2``, ``k3``, or ``l2``."""
    ref_minus_policy = ref_per_token_logps - per_token_logps
    if completion_mask is not None:
        ref_minus_policy = jnp.where(completion_mask > 0, ref_minus_policy, 0.0)
    if kl_estimator == "k3":
        clamped = jnp.clip(ref_minus_policy, -80.0, 80.0)
        return jnp.exp(clamped) - clamped - 1
    if kl_estimator == "k1":
        return -ref_minus_policy
    if kl_estimator == "k2":
        return 0.5 * jnp.square(ref_minus_policy)
    if kl_estimator == "l2":
        return jnp.square(ref_minus_policy)
    raise ValueError(f"Unknown kl_estimator: {kl_estimator!r}. Possible values are 'k1', 'k2', 'k3', and 'l2'.")


def _gmpo_sequence_ratio(
    *,
    per_token_logps: jax.Array,
    old_per_token_logps: jax.Array,
    advantages: jax.Array,
    completion_mask: jax.Array,
    epsilon: float,
    epsilon_high: float,
    delta: float | None = None,
    token_is_weights: jax.Array | None = None,
) -> jax.Array:
    """Geometric mean of advantage-sign-aware clipped token ratios (GMPO)."""
    mask = completion_mask > 0
    is_log_weight = None
    if token_is_weights is not None:
        weights = jax.lax.stop_gradient(token_is_weights).astype(jnp.float32)
        keep = jnp.isfinite(weights) & (weights > 0)
        mask = mask & keep
        is_log_weight = jnp.log(jnp.where(keep, weights, 1.0))
    log_ratio = jnp.where(mask, per_token_logps - old_per_token_logps, 0.0)
    clipped = jnp.where(
        advantages > 0,
        jnp.minimum(log_ratio, math.log1p(epsilon_high)),
        jnp.maximum(log_ratio, math.log1p(-epsilon)),
    )
    if delta is not None:
        clipped = jnp.minimum(clipped, math.log(delta))
    clipped = jnp.maximum(clipped, math.log(1e-6))
    if is_log_weight is not None:
        clipped = clipped + is_log_weight
    kept = jnp.sum(mask, axis=-1, keepdims=True).astype(jnp.float32)
    seq_log_ratio = jnp.sum(jnp.where(mask, clipped, 0.0), axis=-1, keepdims=True) / jnp.maximum(kept, 1.0)
    return jnp.where(kept > 0, jnp.exp(seq_log_ratio), 0.0)


def _is_token_level_ratio(ratio: jax.Array | None, per_token_logps: jax.Array) -> bool:
    """Whether a rollout IS ratio is per token (``[batch, seq]``) rather than per sequence."""
    return ratio is not None and ratio.ndim == 2 and int(ratio.shape[-1]) == int(per_token_logps.shape[-1])


def _apply_rollout_is_ratio_post_hoc(loss_type: str, ratio: jax.Array | None, per_token_logps: jax.Array) -> bool:
    """Whether rollout IS ratio multiplies into per-token loss after the surrogate."""
    if ratio is None or loss_type in {"vespo", "dppo"}:
        return False
    return not (loss_type == "gmpo" and _is_token_level_ratio(ratio, per_token_logps))


def _sanitize_rollout_ratio(ratio: jax.Array, accept: jax.Array) -> jax.Array:
    """Zero rollout IS ratios of rejected rows and non-finite entries."""
    return jnp.where(jnp.isfinite(ratio) & accept, ratio, 0.0)


def _finalize_behavior_metrics(
    metrics: LossMetrics,
    accumulation_steps: int,
) -> tuple[LossMetrics, dict[str, jax.Array] | None]:
    """Replace additive behaviour sums in ``metrics`` with ``off_policy/*`` diagnostics."""
    remaining, sums = split_behavior_sums(metrics.other_metrics)
    if not sums:
        return metrics, None
    summary = summarize_behavior_sums(sums, accumulation_steps=accumulation_steps)
    remaining.update(summary)
    return metrics.replace(other_metrics=remaining), summary


def _compute_off_policy_sequence_mask(
    *,
    per_token_logps: jax.Array,
    sampling_per_token_logps: jax.Array,
    advantages: jax.Array,
    completion_mask: jax.Array,
    threshold: float,
) -> jax.Array:
    """Keep positive-advantage rows and low-drift negative-advantage rows."""
    forward_kl = jax.lax.stop_gradient(sampling_per_token_logps - per_token_logps)
    seq_kl = jnp.sum(forward_kl * completion_mask, axis=-1, keepdims=True) / jnp.maximum(
        jnp.sum(completion_mask, axis=-1, keepdims=True), 1.0
    )
    return ((advantages >= 0) | (seq_kl <= threshold)).astype(completion_mask.dtype)


def _compute_dppo_divergence_mask(
    *,
    per_token_logps: jax.Array,
    sampling_per_token_logps: jax.Array,
    advantages: jax.Array,
    completion_mask: jax.Array,
    divergence_type: str,
    epsilon_low: float,
    epsilon_high: float,
    current_topk_logps: jax.Array | None = None,
    sampling_topk_logps: jax.Array | None = None,
) -> jax.Array:
    """Compute DPPO trust-region masks for binary or top-k TV/KL."""
    prob = jnp.exp(per_token_logps.astype(jnp.float32))
    sampling_prob = jnp.exp(sampling_per_token_logps.astype(jnp.float32))

    if divergence_type == "binary_tv":
        divergence = jnp.abs(prob - sampling_prob)
    elif divergence_type == "binary_kl":
        sp = jnp.clip(prob, 1e-7, 1.0 - 1e-7)
        sq = jnp.clip(sampling_prob, 1e-7, 1.0 - 1e-7)
        divergence = sq * (jnp.log(sq) - jnp.log(sp)) + (1.0 - sq) * (jnp.log1p(-sq) - jnp.log1p(-sp))
    elif divergence_type in {"topk_tv", "topk_kl"}:
        if current_topk_logps is None or sampling_topk_logps is None:
            raise ValueError("Top-k DPPO divergence requires current and sampling top-k log-prob tensors.")
        current_logq = jax.nn.log_softmax(current_topk_logps.astype(jnp.float32), axis=-1)
        sampling_logq = jax.nn.log_softmax(jax.lax.stop_gradient(sampling_topk_logps).astype(jnp.float32), axis=-1)
        current_q, sampling_q = jnp.exp(current_logq), jnp.exp(sampling_logq)
        divergence = (
            0.5 * jnp.sum(jnp.abs(current_q - sampling_q), axis=-1)
            if divergence_type == "topk_tv"
            else jnp.sum(sampling_q * (sampling_logq - current_logq), axis=-1)
        )
    else:
        raise ValueError(f"Unknown DPPO divergence_type: {divergence_type}")

    invalid_pos = (divergence > epsilon_high) & (prob > sampling_prob)
    invalid_neg = (divergence > epsilon_low) & (prob < sampling_prob)
    return jnp.where(advantages > 0, ~invalid_pos, ~invalid_neg).astype(completion_mask.dtype) * completion_mask


def _compute_grpo_policy_loss_terms(
    *,
    per_token_logps: jax.Array,
    old_per_token_logps: jax.Array,
    advantages: jax.Array,
    completion_mask: jax.Array,
    loss_type: str,
    epsilon: float,
    epsilon_high: float,
    delta: float | None,
    importance_sampling_level: str,
    sapo_temperature_pos: float,
    sapo_temperature_neg: float,
    vespo_k_pos: float,
    vespo_lambda_pos: float,
    vespo_k_neg: float,
    vespo_lambda_neg: float,
    importance_sampling_ratio: jax.Array | None = None,
    entropy_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Compute TRL-compatible GRPO/CISPO/SAPO/VESPO/GMPO per-token surrogate terms."""
    log_ratio = per_token_logps - old_per_token_logps
    coef_1 = _compute_importance_weights(
        per_token_logps=per_token_logps,
        old_per_token_logps=old_per_token_logps,
        completion_mask=completion_mask,
        importance_sampling_level=importance_sampling_level,
    )
    if loss_type == "cispo":
        clamped_ratios = jax.lax.stop_gradient(jnp.minimum(coef_1, 1.0 + epsilon_high))
        return -clamped_ratios * advantages * per_token_logps, coef_1
    if loss_type == "sapo":
        sapo_temp = jnp.where(advantages > 0, sapo_temperature_pos, sapo_temperature_neg)
        sapo_mult = jax.nn.sigmoid(sapo_temp * (coef_1 - 1.0)) * 4.0 / sapo_temp
        return -sapo_mult * advantages, coef_1
    if loss_type == "vespo":
        phi_seq = _vespo_gamma_weights(
            advantages=advantages,
            log_ratio_per_token=log_ratio,
            mask=completion_mask,
            importance_sampling_ratio=importance_sampling_ratio,
            k_pos=vespo_k_pos,
            lambda_pos=vespo_lambda_pos,
            k_neg=vespo_k_neg,
            lambda_neg=vespo_lambda_neg,
        )
        return -jax.lax.stop_gradient(phi_seq) * advantages * per_token_logps, coef_1
    if loss_type == "gmpo":
        gmpo_mask = completion_mask if entropy_mask is None else completion_mask * entropy_mask
        seq_ratio = _gmpo_sequence_ratio(
            per_token_logps=per_token_logps,
            old_per_token_logps=old_per_token_logps,
            advantages=advantages,
            completion_mask=gmpo_mask,
            epsilon=epsilon,
            epsilon_high=epsilon_high,
            delta=delta,
            token_is_weights=(
                importance_sampling_ratio if _is_token_level_ratio(importance_sampling_ratio, per_token_logps) else None
            ),
        )
        return jnp.broadcast_to(-advantages * seq_ratio, per_token_logps.shape), coef_1
    if loss_type in _CLIP_RATIO_LOSS_TYPES - {"gmpo"}:
        coef_2 = jnp.clip(coef_1, 1 - epsilon, 1 + epsilon_high)
        if delta is not None:
            coef_1 = jnp.minimum(coef_1, delta)
        return -jnp.minimum(coef_1 * advantages, coef_2 * advantages), coef_1
    raise ValueError(f"Unknown loss type: {loss_type}")


def _vespo_gamma_weights(
    *,
    advantages: jax.Array,
    log_ratio_per_token: jax.Array,
    mask: jax.Array,
    importance_sampling_ratio: jax.Array | None,
    k_pos: float = 2.0,
    lambda_pos: float = 3.0,
    k_neg: float = 3.0,
    lambda_neg: float = 2.0,
) -> jax.Array:
    """Compute finite VESPO sequence gamma weights from policy/behavior ratios."""
    lower_clamp = math.log(1e-8)
    seq_log_ratio = jnp.sum(jnp.clip(log_ratio_per_token, -20.0, 20.0) * mask, axis=-1, keepdims=True)
    if importance_sampling_ratio is not None:
        log_is = jnp.clip(jnp.log(jnp.maximum(importance_sampling_ratio, 1e-8)), lower_clamp, 20.0)
        if log_is.shape[-1] == 1:
            seq_log_ratio = seq_log_ratio + jnp.where(jnp.sum(mask, axis=-1, keepdims=True) > 0, log_is, 0.0)
        else:
            seq_log_ratio = seq_log_ratio + jnp.sum(jnp.where(mask > 0, log_is, 0.0), axis=-1, keepdims=True)

    log_w_seq = jnp.clip(seq_log_ratio, lower_clamp, 20.0)
    w_seq = jnp.exp(log_w_seq)
    nonneg = advantages >= 0
    k_seq = jnp.where(nonneg, k_pos, k_neg)
    lam_seq = jnp.maximum(jnp.where(nonneg, lambda_pos, lambda_neg), 1e-4)
    return jnp.nan_to_num(jnp.exp(lam_seq + k_seq * log_w_seq - lam_seq * w_seq), nan=0.0, posinf=0.0, neginf=0.0)


def _score_loop_aux_hidden_states_to_logps(
    model,
    outputs,
    targets: jax.Array,
    *,
    prompt_length: int,
    lmhead_chunksize: int | None,
    logprob_vocab_chunk_size: int | None = None,
    vocab_shard_stage: int | None = None,
) -> tuple[jax.Array, ...]:
    """Compute per-token completion log-probs for each intermediate loop-pass coda hidden state."""
    aux_hiddens = getattr(outputs, "loop_aux_hidden_states", None)
    if not aux_hiddens:
        return ()
    aux_logps: list[jax.Array] = []
    for aux_h in aux_hiddens:
        aux_slice = aux_h[:, prompt_length - 1 : -1, :]
        if lmhead_chunksize is not None:
            aux_lp, _ = compute_per_token_logps_and_entropies_from_hidden_states(
                model,
                aux_slice,
                targets,
                token_chunk_size=lmhead_chunksize,
                vocab_chunk_size=logprob_vocab_chunk_size,
                return_entropy=False,
                vocab_shard_stage=vocab_shard_stage,
            )
        else:
            prepared = model.prepare_lm_head_inputs(aux_slice) if hasattr(model, "prepare_lm_head_inputs") else aux_slice
            aux_lp, _ = compute_token_logps_and_entropies_chunked(
                model.compute_lm_logits(prepared), targets, return_entropy=False, chunk_size=logprob_vocab_chunk_size
            )
        aux_logps.append(aux_lp)
    return tuple(aux_logps)


def _compute_rltt_aux_policy_loss(
    *,
    aux_per_token_logps: tuple[jax.Array, ...],
    advantages: jax.Array,
    completion_mask: jax.Array,
    policy_loss_kw: collections.abc.Mapping[str, tp.Any],
    importance_sampling_ratio: jax.Array | None,
    dppo_divergence_type: str | None = None,
    dppo_divergence_mask: jax.Array | None = None,
    dppo_coefficient: jax.Array | None = None,
    off_policy_mask: jax.Array | None = None,
    entropy_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Compute mean RLTT surrogate policy loss across intermediate loop passes."""
    loss_type = policy_loss_kw["loss_type"]
    aux_losses: list[jax.Array] = []
    for aux_logps in aux_per_token_logps:
        if dppo_divergence_type is not None and dppo_divergence_mask is not None:
            if dppo_coefficient is None:
                raise ValueError("DPPO auxiliary passes require the main policy coefficient.")
            aux_loss = -advantages * dppo_coefficient * dppo_divergence_mask * aux_logps
        else:
            aux_loss, _ = _compute_grpo_policy_loss_terms(
                per_token_logps=aux_logps,
                old_per_token_logps=jax.lax.stop_gradient(aux_logps),
                advantages=advantages,
                completion_mask=completion_mask,
                importance_sampling_ratio=importance_sampling_ratio,
                entropy_mask=entropy_mask,
                **policy_loss_kw,
            )
        if _apply_rollout_is_ratio_post_hoc(loss_type, importance_sampling_ratio, aux_logps):
            aux_loss = aux_loss * jax.lax.stop_gradient(importance_sampling_ratio)
        if off_policy_mask is not None:
            aux_loss = aux_loss * off_policy_mask
        if entropy_mask is not None:
            aux_loss = aux_loss * entropy_mask
        aux_losses.append(aux_loss)
    inv_n = 1.0 / float(len(aux_losses))
    return sum(aux_losses) * inv_n, sum(aux_per_token_logps) * inv_n


def _get_per_token_logps_impl(
    model,
    input_ids,
    attention_mask,
    prompt_length,
    *,
    model_kwargs=None,
    logprob_vocab_chunk_size: int | None = None,
    vocab_shard_stage: int | None = None,
    return_entropy: bool = False,
    return_loop_aux_logps: bool = False,
):
    outputs, targets, lmhead_chunksize = run_scoring_forward(
        model,
        input_ids,
        attention_mask,
        prompt_length,
        model_kwargs=model_kwargs,
        allow_headless=True,
        capture_loop_aux=bool(return_loop_aux_logps),
    )
    token_logps, entropies, _ = score_completion_logps_and_entropies(
        model,
        outputs,
        lmhead_chunksize,
        targets,
        start_idx=prompt_length - 1,
        vocab_chunk_size=logprob_vocab_chunk_size,
        vocab_shard_stage=vocab_shard_stage,
        return_entropy=return_entropy,
        context="GRPO scoring",
        strict_hidden_error_type=TypeError,
    )
    aux_logps = (
        _score_loop_aux_hidden_states_to_logps(
            model,
            outputs,
            targets,
            prompt_length=prompt_length,
            lmhead_chunksize=lmhead_chunksize,
            logprob_vocab_chunk_size=logprob_vocab_chunk_size,
            vocab_shard_stage=vocab_shard_stage,
        )
        if return_loop_aux_logps
        else None
    )
    if return_entropy:
        return (token_logps, entropies, aux_logps) if return_loop_aux_logps else (token_logps, entropies)
    return (token_logps, aux_logps) if return_loop_aux_logps else token_logps


def get_per_token_logps(
    model,
    input_ids,
    attention_mask,
    prompt_length,
    model_kwargs=None,
    logprob_vocab_chunk_size: int | None = None,
    vocab_shard_stage: int | None = None,
    return_loop_aux_logps: bool = False,
):
    """Compute per-token completion log-probabilities (and optional RLTT loop aux log-probs)."""
    return _get_per_token_logps_impl(
        model,
        input_ids,
        attention_mask,
        prompt_length,
        model_kwargs=model_kwargs,
        logprob_vocab_chunk_size=logprob_vocab_chunk_size,
        vocab_shard_stage=vocab_shard_stage,
        return_entropy=False,
        return_loop_aux_logps=return_loop_aux_logps,
    )


def get_per_token_logps_and_entropies(
    model,
    input_ids,
    attention_mask,
    prompt_length,
    model_kwargs=None,
    logprob_vocab_chunk_size: int | None = None,
    vocab_shard_stage: int | None = None,
    return_loop_aux_logps: bool = False,
):
    """Compute per-token completion log-probabilities and entropies (and optional RLTT aux log-probs)."""
    return _get_per_token_logps_impl(
        model,
        input_ids,
        attention_mask,
        prompt_length,
        model_kwargs=model_kwargs,
        logprob_vocab_chunk_size=logprob_vocab_chunk_size,
        vocab_shard_stage=vocab_shard_stage,
        return_entropy=True,
        return_loop_aux_logps=return_loop_aux_logps,
    )


_PREFIX_SHARED_UNSUPPORTED_MODEL_TYPES = frozenset(
    {"mamba", "mamba2", "falcon_mamba", "falcon_h1", "rwkv", "mosaic_mpt", "mpt", "bloom"}
)
_PREFIX_SHARED_DROPOUT_ATTRS = (
    "attention_dropout",
    "attn_pdrop",
    "resid_pdrop",
    "embd_pdrop",
    "hidden_dropout",
    "hidden_dropout_prob",
    "attention_probs_dropout_prob",
)


def validate_prefix_shared_model(model) -> None:
    """Raise ``NotImplementedError`` when ``model`` cannot run the prefix-shared group forward."""
    config = getattr(model, "config", None)
    if config is None:
        raise NotImplementedError("Prefix-shared forward requires a model exposing `config`.")
    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
    mechanism = str(getattr(config, "attn_mechanism", ""))
    if mechanism not in PREFIX_SHARED_ATTENTION_MECHANISMS:
        raise NotImplementedError(
            f"Prefix-shared forward supports attn_mechanism in {sorted(PREFIX_SHARED_ATTENTION_MECHANISMS)}; "
            f"got {mechanism!r}."
        )
    if getattr(config, "kv_cache_quantization_config", None) is not None:
        raise NotImplementedError("Prefix-shared forward does not support a quantized KV cache.")
    for attr in _PREFIX_SHARED_DROPOUT_ATTRS:
        if float(getattr(text_config, attr, 0.0) or 0.0) > 0.0:
            raise NotImplementedError(f"Prefix-shared forward requires dropout to be disabled (`{attr}` == 0).")
    attn_config = getattr(text_config, "attn_config", None)
    if attn_config is not None and float(getattr(attn_config, "attn_pdrop", 0.0) or 0.0) > 0.0:
        raise NotImplementedError(
            "Prefix-shared forward requires dropout to be disabled (`attn_config.attn_pdrop` == 0)."
        )

    mesh = getattr(model, "mesh", None)
    mesh_shape = getattr(mesh, "shape", None) if mesh is not None else None
    if isinstance(mesh_shape, collections.abc.Mapping) and int(mesh_shape.get("pp", 1)) > 1:
        raise NotImplementedError("Prefix-shared forward does not support pipeline parallelism (pp > 1).")
    axis_dims = getattr(config, "sharding_axis_dims", None)
    if axis_dims is not None:
        pp_dim: int | None = None
        other_prod = 1
        if isinstance(axis_dims, collections.abc.Mapping):
            raw_pp = axis_dims.get("pp")
            if raw_pp is not None:
                pp_dim = int(raw_pp)
                other_prod = math.prod(int(v) for k, v in axis_dims.items() if k != "pp" and int(v) > 0)
        elif len(axis_dims) > 0:
            axis_names = getattr(config, "sharding_axis_names", None)
            pp_idx = 0 if axis_names is None else (list(axis_names).index("pp") if "pp" in axis_names else None)
            if pp_idx is not None and pp_idx < len(axis_dims):
                pp_dim = int(axis_dims[pp_idx])
                other_prod = math.prod(int(v) for idx, v in enumerate(axis_dims) if idx != pp_idx and int(v) > 0)
        if pp_dim is not None and (
            pp_dim > 1 or (pp_dim == -1 and mesh_shape is None and jax.device_count() // max(other_prod, 1) > 1)
        ):
            raise NotImplementedError("Prefix-shared forward does not support pipeline parallelism (pp > 1).")

    if getattr(text_config, "use_sliding_window", False):
        raise NotImplementedError("Prefix-shared forward does not support sliding-window attention.")
    model_type = str(getattr(text_config, "model_type", "") or "").lower()
    if model_type in _PREFIX_SHARED_UNSUPPORTED_MODEL_TYPES:
        raise NotImplementedError(
            f"Prefix-shared forward does not support model_type {model_type!r} "
            "(recurrent/SSM and ALiBi architectures are unsupported)."
        )
    if getattr(text_config, "alibi", False) or (attn_config is not None and getattr(attn_config, "alibi", False)):
        raise NotImplementedError("Prefix-shared forward does not support ALiBi positional bias.")
    layer_types = getattr(text_config, "layer_types", None)
    if layer_types is not None:
        allowed = {"full_attention"} | (
            {"linear_attention"} if model_type in PREFIX_SHARED_RECURRENT_MODEL_TYPES else set()
        )
        kinds = set(map(str, layer_types))
        if not kinds <= allowed:
            raise NotImplementedError(
                "Prefix-shared forward supports full-attention layers, plus gated-delta `linear_attention` layers "
                f"for model types {sorted(PREFIX_SHARED_RECURRENT_MODEL_TYPES)}; got model_type {model_type!r} "
                f"with layer_types {sorted(kinds)}."
            )


def _prefix_shared_linear_layers(model, num_layers: int) -> list[bool]:
    layer_types = getattr(model.config.get_text_config(), "layer_types", None)
    return [False] * num_layers if layer_types is None else [str(lt) == "linear_attention" for lt in layer_types]


def get_per_token_logps_prefix_shared(
    model,
    prompt_ids,
    prompt_mask,
    completion_ids,
    completion_attention_mask,
    num_generations: int,
    model_kwargs=None,
    logprob_vocab_chunk_size: int | None = None,
):
    """Per-token completion log-probabilities with each prompt evaluated once per group."""
    validate_prefix_shared_model(model)
    if model_kwargs and any(value is not None for value in dict(model_kwargs).values()):
        raise NotImplementedError(
            f"Prefix-shared forward does not support prompt-aligned model inputs: {sorted(model_kwargs)}."
        )
    prompt_batch, prefix_len = prompt_ids.shape
    fork_batch, completion_len = completion_ids.shape
    if fork_batch != prompt_batch * num_generations:
        raise ValueError(
            f"completion batch {fork_batch} must equal prompt batch {prompt_batch} x num_generations {num_generations}."
        )
    linear_layers = _prefix_shared_linear_layers(model, int(model.config.get_text_config().num_hidden_layers))
    if any(linear_layers) and (prefix_len < 2 or completion_len < 2):
        raise NotImplementedError(
            "Prefix-shared forward with linear-attention layers requires prompt and completion lengths >= 2 "
            f"(single-token gated-delta steps are not supported); got {prefix_len} and {completion_len}."
        )

    capture_views = [PrefixRecurrentCaptureView() if linear else PrefixCaptureView() for linear in linear_layers]
    capture = model(
        input_ids=prompt_ids,
        attention_mask=prompt_mask,
        past_key_values=TransformerCache(views=capture_views),
        mode=common_types.MODE_TRAIN,
        apply_lm_head=False,
    )
    prompt_valid = prompt_mask.astype(jnp.bool_)
    prefix_segment_ids = jnp.where(prompt_valid, 0, -1).astype(jnp.int32)
    fork_views = []
    for view in capture.past_key_values.views:
        if isinstance(view, PrefixRecurrentCaptureView):
            if view.conv_state is None or view.recurrent_state is None:
                raise RuntimeError("A linear-attention layer did not record its prefix state.")
            fork_views.append(
                PrefixRecurrentForkView(
                    prefix_conv_state=view.conv_state,
                    prefix_recurrent_state=view.recurrent_state,
                    num_generations=num_generations,
                )
            )
        else:
            fork_views.append(
                PrefixForkView(
                    prefix_key=view.key,
                    prefix_value=view.value,
                    prefix_segment_ids=prefix_segment_ids,
                    num_generations=num_generations,
                )
            )
    rows = jnp.arange(fork_batch, dtype=jnp.int32) // num_generations
    prompt_lengths = jnp.sum(prompt_valid, axis=1).astype(jnp.int32)
    position_ids = jnp.take(prompt_lengths, rows)[:, None] + jnp.arange(completion_len, dtype=jnp.int32)[None, :]
    fork = model(
        input_ids=completion_ids,
        attention_mask=completion_attention_mask,
        position_ids=position_ids,
        past_key_values=TransformerCache(views=fork_views),
        mode=common_types.MODE_TRAIN,
        apply_lm_head=False,
    )
    last_prompt_hidden = jnp.take(capture.last_hidden_state[:, prefix_len - 1 : prefix_len, :], rows, axis=0)
    hidden_states = jnp.concatenate([last_prompt_hidden, fork.last_hidden_state[:, :-1, :]], axis=1)
    lmhead_chunksize = resolve_lmhead_chunksize(model)
    if lmhead_chunksize is not None:
        token_logps, _ = compute_per_token_logps_and_entropies_from_hidden_states(
            model,
            hidden_states,
            completion_ids,
            token_chunk_size=lmhead_chunksize,
            vocab_chunk_size=logprob_vocab_chunk_size,
            return_entropy=False,
        )
        return token_logps
    logits = model.compute_lm_logits(model.prepare_lm_head_inputs(hidden_states))
    token_logps, _ = compute_token_logps_and_entropies_chunked(
        logits, completion_ids, return_entropy=False, chunk_size=logprob_vocab_chunk_size
    )
    return token_logps


def get_per_token_logps_and_selected_logps(
    model,
    input_ids,
    attention_mask,
    prompt_length,
    selected_indices,
    model_kwargs=None,
    logprob_vocab_chunk_size: int | None = None,
):
    """Return generated-token log-probs plus log-probs gathered at fixed ``selected_indices``."""
    outputs, targets, _ = run_scoring_forward(
        model, input_ids, attention_mask, prompt_length, model_kwargs=model_kwargs, allow_headless=False
    )
    logits = outputs.logits
    if logits is None:
        raise TypeError(f"{type(model).__name__} did not return logits; top-k scoring requires full logits.")
    logits = logits[:, prompt_length - 1 : -1, :]
    scoring_indices = jnp.concatenate((targets[..., None], selected_indices), axis=-1)
    support_logps, _ = compute_token_logps_and_entropies_chunked(
        logits[..., None, :], scoring_indices, return_entropy=False, chunk_size=logprob_vocab_chunk_size
    )
    return support_logps[..., 0].astype(logits.dtype), support_logps[..., 1:].astype(logits.dtype)


def get_per_token_logps_and_topk(
    model,
    input_ids,
    attention_mask,
    prompt_length,
    topk: int,
    model_kwargs=None,
):
    """Return generated-token log-probs and top-k indices/log-probs for each position."""
    outputs, targets, _ = run_scoring_forward(
        model, input_ids, attention_mask, prompt_length, model_kwargs=model_kwargs, allow_headless=False
    )
    logits = outputs.logits
    if logits is None:
        raise TypeError(f"{type(model).__name__} did not return logits; top-k scoring requires full logits.")
    logits = logits[:, prompt_length - 1 : -1, :]
    log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    token_log_probs = jnp.take_along_axis(log_probs, targets[..., None], axis=-1).squeeze(-1)
    topk_logps, topk_indices = jax.lax.top_k(log_probs, int(topk))
    return token_log_probs.astype(logits.dtype), topk_indices, topk_logps.astype(logits.dtype)


def get_per_token_logps_and_sn_bridge_shadows(
    model,
    input_ids,
    attention_mask,
    prompt_length: int,
    rng_key: jax.Array,
    *,
    num_shadows: int = 8,
    temperature: float = 1.0,
    model_kwargs=None,
    logprob_vocab_chunk_size: int | None = None,
    vocab_shard_stage: int | None = None,
):
    """Return behavior-policy per-token log-probs plus SN-Bridge shadow tokens and deltas."""
    outputs, targets, lmhead_chunksize = run_scoring_forward(
        model, input_ids, attention_mask, prompt_length, model_kwargs=model_kwargs, allow_headless=True
    )
    if outputs.logits is None and lmhead_chunksize is not None:
        hidden_states = outputs.last_hidden_state
        if hidden_states is None:
            raise TypeError(
                f"{type(model).__name__} was called with `apply_lm_head=False` but did not return `last_hidden_state`."
            )
        return sample_sn_bridge_shadows_and_logps_from_hidden_states(
            model,
            hidden_states[:, prompt_length - 1 : -1, :],
            targets,
            rng_key=rng_key,
            token_chunk_size=lmhead_chunksize,
            num_shadows=num_shadows,
            temperature=temperature,
            vocab_chunk_size=logprob_vocab_chunk_size,
            vocab_shard_stage=vocab_shard_stage,
        )
    logits = outputs.logits
    if logits is None:
        raise TypeError(f"{type(model).__name__} did not return logits.")
    logits = logits[:, prompt_length - 1 : -1, :]
    token_logps, _ = compute_token_logps_and_entropies_chunked(
        logits, targets, return_entropy=False, chunk_size=logprob_vocab_chunk_size
    )
    shadow_ids, shadow_deltas = sample_shadow_tokens_and_deltas(
        logits, targets, rng_key=rng_key, num_shadows=num_shadows, temperature=temperature
    )
    return jax.lax.stop_gradient(token_logps.astype(jnp.float32)), shadow_ids, shadow_deltas


def get_per_token_sn_bridge_loss_and_logps(
    model,
    input_ids,
    attention_mask,
    prompt_length: int,
    shadow_ids: jax.Array,
    shadow_logp_deltas: jax.Array,
    advantages: jax.Array,
    *,
    gamma: float = 0.5,
    temperature: float = 1.0,
    return_logps: bool = False,
    model_kwargs=None,
    logprob_vocab_chunk_size: int | None = None,
    vocab_shard_stage: int | None = None,
):
    """Compute per-token SN-Bridge loss (and optional emitted log-probs) for ``grpo_step``."""
    outputs, targets, lmhead_chunksize = run_scoring_forward(
        model, input_ids, attention_mask, prompt_length, model_kwargs=model_kwargs, allow_headless=True
    )
    if outputs.logits is None and lmhead_chunksize is not None:
        hidden_states = outputs.last_hidden_state
        if hidden_states is None:
            raise TypeError(
                f"{type(model).__name__} was called with `apply_lm_head=False` but did not return `last_hidden_state`."
            )
        return compute_sn_bridge_loss_and_logps_from_hidden_states(
            model,
            hidden_states[:, prompt_length - 1 : -1, :],
            targets,
            shadow_ids,
            shadow_logp_deltas,
            advantages,
            token_chunk_size=lmhead_chunksize,
            gamma=gamma,
            temperature=temperature,
            return_logps=return_logps,
            vocab_chunk_size=logprob_vocab_chunk_size,
            vocab_shard_stage=vocab_shard_stage,
        )
    logits = outputs.logits
    if logits is None:
        raise TypeError(f"{type(model).__name__} did not return logits.")
    logits = logits[:, prompt_length - 1 : -1, :]
    all_ids = jnp.concatenate([targets[..., None], shadow_ids], axis=-1)
    gathered = jnp.take_along_axis(logits, all_ids, axis=-1).astype(jnp.float32)
    if float(temperature) != 1.0:
        gathered = gathered * jnp.asarray(1.0 / float(temperature), dtype=jnp.float32)
    sn_loss, sn_aux = compute_sn_bridge_per_token_loss(
        gathered_logits=gathered, shadow_logp_deltas=shadow_logp_deltas, advantages=advantages, gamma=gamma
    )
    token_logps = None
    if return_logps:
        token_logps, _ = compute_token_logps_and_entropies_chunked(
            logits, targets, return_entropy=False, chunk_size=logprob_vocab_chunk_size
        )
    return sn_loss, token_logps, sn_aux


def compute_per_token_logps(logits, input_ids, prompt_length):
    """Gather completion per-token log-probabilities from pre-trimmed logits."""
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    target_ids = input_ids[:, prompt_length:]
    return jnp.squeeze(jnp.take_along_axis(log_probs, jnp.expand_dims(target_ids, axis=-1), axis=-1), axis=-1)


def _expand_grpo_prompt_batch(
    batch: collections.abc.Mapping[str, jax.Array],
    *,
    model_callable: tp.Callable[..., tp.Any] | None = None,
) -> dict[str, jax.Array]:
    """Expand prompt-shaped leaves to completion-row granularity before microbatch slicing."""
    expanded = dict(batch)
    prompt_ids, completion_ids = expanded.get("prompt_ids"), expanded.get("completion_ids")
    if prompt_ids is None or completion_ids is None:
        return expanded
    prompt_rows, completion_rows = int(prompt_ids.shape[0]), int(completion_ids.shape[0])
    if prompt_rows == completion_rows:
        return expanded
    if prompt_rows <= 0 or completion_rows % prompt_rows != 0:
        raise ValueError(
            f"GRPO prompt rows ({prompt_rows}) must match or evenly divide completion rows ({completion_rows})."
        )
    effective_num_generations = completion_rows // prompt_rows
    expanded["prompt_ids"] = prompt_ids.repeat(effective_num_generations, axis=0)
    if expanded.get("prompt_mask") is not None:
        expanded["prompt_mask"] = expanded["prompt_mask"].repeat(effective_num_generations, axis=0)
    prompt_model_kwargs = extract_generation_model_kwargs(expanded, model_callable=model_callable)
    if prompt_model_kwargs:
        expanded.update(
            repeat_prompt_aligned_model_kwargs(
                prompt_model_kwargs, effective_num_generations, prompt_batch_size=prompt_rows
            )
        )
    return expanded


def _reduce_per_token_loss_sum(
    per_token_loss: jax.Array,
    completion_mask: jax.Array,
    loss_type: str,
) -> jax.Array:
    """Sum per-token losses with sequence-level averaging for ``grpo``/``sapo``/``gmpo``."""
    if loss_type in _SEQ_MEAN_LOSS_TYPES:
        return jnp.sum(
            jnp.sum(per_token_loss * completion_mask, axis=1) / jnp.maximum(jnp.sum(completion_mask, axis=1), 1.0)
        )
    return jnp.sum(per_token_loss * completion_mask)


def grpo_step(
    state: EasyDeLState,
    batch: collections.abc.Mapping[str, jax.Array],
    num_generations: int,
    beta: float,
    loss_config: LossConfig | None = None,
    learning_rate_fn: optax.Schedule = None,
    partition_spec: PartitionSpec | None = None,
    gradient_accumulation_steps: int = 1,
    is_training: bool = True,
    loss_type: str = "dapo",
    epsilon: float = 0.2,
    epsilon_high: float = 0.2,
    delta: float | None = None,
    importance_sampling_level: str = "token",
    top_entropy_quantile: float = 1.0,
    completion_chunk_size: int | None = None,
    max_loss_completion_tokens: int | None = None,
    logprob_vocab_chunk_size: int | None = None,
    sapo_temperature_pos: float = 1.0,
    sapo_temperature_neg: float = 1.05,
    vespo_k_pos: float = 2.0,
    vespo_lambda_pos: float = 3.0,
    vespo_k_neg: float = 3.0,
    vespo_lambda_neg: float = 2.0,
    off_policy_mask_threshold: float | None = None,
    use_bias_correction_kl: bool = False,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
    dppo_divergence_type: str | None = None,
    dppo_clip_ratio_c: float = 20.0,
    kl_estimator: str = "k3",
    off_policy_k3_threshold: float | None = None,
    off_policy_min_acceptance: float | None = None,
    startup_behavior_k3_max: float | None = None,
    startup_behavior_tail_fraction_max: float = 0.01,
    prefix_shared_forward: bool = False,
    loop_rltt_aux_weight: float = 0.0,
    sn_bridge_gamma: float = 0.5,
    sn_bridge_temperature: float = 1.0,
) -> tuple[EasyDeLState, LossMetrics] | LossMetrics:
    """Perform a single GRPO training or evaluation step."""
    if loss_type == "luspo" and importance_sampling_level == "token":
        importance_sampling_level = "sequence_token"
    scope_root = "easydel/trainer/grpo/" + ("train_step" if is_training else "eval_step")
    effective_ga_steps = max(int(gradient_accumulation_steps), 1) if is_training else 1
    with jax.named_scope(scope_root + "/prepare_batch"):
        state_model = getattr(state, "model", None)
        state_mesh = getattr(state_model, "mesh", None) or getattr(state, "mesh", None)
        model_callable = getattr(state_model, "forward", state_model) if state_model is not None else None
        prompt_group_size: int | None = None
        if not prefix_shared_forward:
            batch = _expand_grpo_prompt_batch(batch, model_callable=model_callable)
        elif effective_ga_steps > 1:
            prompt_ids_full, completion_ids_full = batch.get("prompt_ids"), batch.get("completion_ids")
            if prompt_ids_full is not None and completion_ids_full is not None:
                prompt_rows, completion_rows = int(prompt_ids_full.shape[0]), int(completion_ids_full.shape[0])
                if prompt_rows <= 0 or completion_rows % prompt_rows != 0:
                    raise ValueError(
                        f"GRPO prompt rows ({prompt_rows}) must match or evenly divide "
                        f"completion rows ({completion_rows})."
                    )
                prompt_group_size = completion_rows // prompt_rows
        _batch_size, minibatch_size, partition_spec = make_assertions_and_get_sizes(
            batch=batch,
            gradient_accumulation_steps=effective_ga_steps,
            batch_partition_spec=partition_spec,
        )
        if prefix_shared_forward and effective_ga_steps > 1 and prompt_group_size is not None and prompt_group_size > 1:
            completion_rows = int(batch["completion_ids"].shape[0])
            if _batch_size != completion_rows:
                raise ValueError(
                    f"`prefix_shared_forward=True` with `gradient_accumulation_steps={effective_ga_steps}` "
                    f"inferred batch size {_batch_size}, expected completion rows {completion_rows}."
                )
            if minibatch_size % prompt_group_size != 0:
                prompt_rows = int(batch["prompt_ids"].shape[0])
                raise ValueError(
                    f"`prefix_shared_forward=True` with `gradient_accumulation_steps={effective_ga_steps}` "
                    f"requires whole prompt groups per microbatch: `minibatch_size` ({minibatch_size}) must be "
                    f"divisible by group size ({prompt_group_size}), i.e. prompt batch ({prompt_rows}) must be "
                    f"divisible by `gradient_accumulation_steps` ({effective_ga_steps})."
                )
        batch = with_sharding_constraint(batch, partition_spec, mesh=state_mesh, ignore_mpmd=True)
        accumulated_weighted_denominator = None
        if is_training and effective_ga_steps > 1 and "difficulty_weights" in batch:
            accumulated_weighted_denominator = jnp.maximum(
                _grpo_weighted_loss_denominator(batch, loss_type, max_loss_completion_tokens), 1.0
            ) / float(effective_ga_steps)

    def _prepare_minibatch(
        minibatch: collections.abc.Mapping[str, tp.Any],
        active_model_callable: tp.Callable[..., tp.Any] | None,
    ) -> dict[str, tp.Any]:
        prompt_ids, prompt_mask = minibatch["prompt_ids"], minibatch["prompt_mask"]
        completion_ids, completion_mask = minibatch["completion_ids"], minibatch["completion_mask"]
        completion_attention_mask = minibatch.get("completion_attention_mask", completion_mask)

        completion_was_truncated = False
        if max_loss_completion_tokens is not None and completion_ids.shape[1] > max_loss_completion_tokens:
            completion_ids = completion_ids[:, :max_loss_completion_tokens]
            completion_mask = completion_mask[:, :max_loss_completion_tokens]
            completion_attention_mask = completion_attention_mask[:, :max_loss_completion_tokens]
            completion_was_truncated = True

        effective_num_generations = max(completion_ids.shape[0] // max(prompt_ids.shape[0], 1), 1)
        prompt_len = prompt_ids.shape[-1]
        completion_len = completion_ids.shape[1]
        prompt_model_kwargs = extract_generation_model_kwargs(minibatch, model_callable=active_model_callable)
        completion_model_kwargs = repeat_prompt_aligned_model_kwargs(
            prompt_model_kwargs, effective_num_generations, prompt_batch_size=prompt_ids.shape[0]
        )

        advantages = minibatch["advantages"]
        if advantages.ndim == 1:
            advantages = advantages[:, None]
        elif advantages.shape[1] not in (1, completion_len):
            advantages = advantages[:, :completion_len]

        difficulty_weights = minibatch.get("difficulty_weights")
        has_difficulty_weights = difficulty_weights is not None
        if difficulty_weights is None:
            difficulty_weights = jnp.ones((completion_ids.shape[0], 1), dtype=jnp.float32)
        elif difficulty_weights.ndim == 1:
            difficulty_weights = difficulty_weights[:, None]
        difficulty_weights = difficulty_weights.astype(jnp.float32)

        def weighted_denominator(local_denominator: jax.Array) -> jax.Array:
            if accumulated_weighted_denominator is not None:
                return accumulated_weighted_denominator
            return jnp.maximum(local_denominator, 1.0)

        sliced_opt: dict[str, jax.Array | None] = {}
        for key in _GRPO_OPTIONAL_COMPLETION_KEYS:
            val = minibatch.get(key)
            if val is not None and val.shape[1] != completion_len:
                val = val[:, :completion_len]
            sliced_opt[key] = val

        ref_per_token_logps = minibatch["ref_per_token_logps"][:, :completion_len] if beta != 0.0 else None
        importance_sampling_ratio = minibatch.get("importance_sampling_ratio")
        if importance_sampling_ratio is not None:
            if importance_sampling_ratio.ndim == 1:
                importance_sampling_ratio = importance_sampling_ratio[:, None]
            if importance_sampling_ratio.shape[1] not in (1, completion_len):
                importance_sampling_ratio = importance_sampling_ratio[:, :completion_len]
        behavior_per_token_logps = minibatch.get("behavior_per_token_logps")
        if behavior_per_token_logps is not None:
            behavior_per_token_logps = behavior_per_token_logps[:, :completion_len]

        normalizer = _global_token_normalizer(
            minibatch.get("num_items_in_batch"),
            jnp.sum(completion_mask),
            completion_was_truncated,
            effective_ga_steps,
            is_training=is_training,
        )
        loss_denominator = _resolve_grpo_loss_denominator(
            loss_type=loss_type,
            completion_mask=completion_mask,
            difficulty_weights=difficulty_weights,
            has_difficulty_weights=has_difficulty_weights,
            weighted_denominator=weighted_denominator,
            normalizer=normalizer,
        )
        return {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "expanded_prompt_ids": prompt_ids.repeat(effective_num_generations, 0),
            "expanded_prompt_mask": prompt_mask.repeat(effective_num_generations, 0),
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "completion_attention_mask": completion_attention_mask,
            "completion_batch_size": int(completion_ids.shape[0]),
            "effective_num_generations": effective_num_generations,
            "prompt_len": prompt_len,
            "completion_model_kwargs": completion_model_kwargs,
            "advantages": advantages,
            "difficulty_weights": difficulty_weights,
            "ref_per_token_logps": ref_per_token_logps,
            "importance_sampling_ratio": importance_sampling_ratio,
            "behavior_per_token_logps": behavior_per_token_logps,
            "loss_denominator": loss_denominator,
            **sliced_opt,
        }

    def _evaluate_grpo_subbatch(
        module,
        subbatch: collections.abc.Mapping[str, tp.Any],
        *,
        prompt_len: int,
        loss_denominator: jax.Array,
        allow_prefix_shared: bool = False,
        allow_entropy_mask: bool = False,
        unexpanded_prompt_ids: jax.Array | None = None,
        unexpanded_prompt_mask: jax.Array | None = None,
        effective_num_generations: int | None = None,
        cast_loss_f32: bool = False,
    ) -> tuple[jax.Array, dict[str, jax.Array], jax.Array | None]:
        """Evaluate one GRPO chunk or full minibatch, returning ``(loss, metric_deltas, mean_entropy)``."""
        comp_ids = subbatch["completion_ids"]
        comp_mask = subbatch["completion_mask"]
        comp_attn_mask = subbatch["completion_attention_mask"]
        input_ids = jnp.concatenate([subbatch["prompt_ids"], comp_ids], axis=1)
        attention_mask = jnp.concatenate([subbatch["prompt_mask"], comp_attn_mask], axis=1)
        model_kwargs = subbatch["model_kwargs"]
        topk_indices = subbatch["sampling_topk_indices"]
        advantages = subbatch["advantages"]
        difficulty_weights = subbatch["difficulty_weights"]
        is_ratio = subbatch["importance_sampling_ratio"]
        behavior_logps = subbatch["behavior_per_token_logps"]

        entropies = None
        current_topk_logps = None
        aux_logps: tuple[jax.Array, ...] = ()
        sn_loss = None
        sn_aux: dict[str, jax.Array] | None = None

        with jax.named_scope(scope_root + "/loss_fn/policy_logps"):
            if loss_type == "sn_bridge":
                if allow_prefix_shared and prefix_shared_forward:
                    raise NotImplementedError("prefix_shared_forward does not support loss_type='sn_bridge'.")
                shadow_ids, shadow_deltas = subbatch["sn_bridge_shadow_ids"], subbatch["sn_bridge_shadow_deltas"]
                if shadow_ids is None or shadow_deltas is None:
                    raise ValueError(
                        "`loss_type='sn_bridge'` requires 'sn_bridge_shadow_ids' and 'sn_bridge_shadow_deltas' "
                        "in the batch."
                    )
                need_sn_logps = beta != 0.0 or behavior_logps is not None or off_policy_mask_threshold is not None
                sn_loss, per_token_logps, sn_aux = get_per_token_sn_bridge_loss_and_logps(
                    module,
                    input_ids,
                    attention_mask,
                    prompt_len,
                    shadow_ids,
                    shadow_deltas,
                    advantages,
                    gamma=sn_bridge_gamma,
                    temperature=sn_bridge_temperature,
                    return_logps=need_sn_logps,
                    model_kwargs=model_kwargs,
                    logprob_vocab_chunk_size=logprob_vocab_chunk_size,
                )
            elif allow_prefix_shared and prefix_shared_forward:
                if (dppo_divergence_type in {"topk_tv", "topk_kl"} and topk_indices is not None) or (
                    top_entropy_quantile < 1.0
                ):
                    raise NotImplementedError(
                        "prefix_shared_forward supports neither top-k DPPO divergences nor top_entropy_quantile < 1."
                    )
                if loop_rltt_aux_weight > 0.0:
                    raise NotImplementedError("prefix_shared_forward does not support loop_rltt_aux_weight > 0.")
                per_token_logps = get_per_token_logps_prefix_shared(
                    module,
                    unexpanded_prompt_ids,
                    unexpanded_prompt_mask,
                    comp_ids,
                    comp_attn_mask,
                    int(effective_num_generations or 1),
                    model_kwargs=model_kwargs,
                    logprob_vocab_chunk_size=logprob_vocab_chunk_size,
                )
            elif dppo_divergence_type in {"topk_tv", "topk_kl"} and topk_indices is not None:
                per_token_logps, current_topk_logps = get_per_token_logps_and_selected_logps(
                    module,
                    input_ids,
                    attention_mask,
                    prompt_len,
                    topk_indices,
                    model_kwargs=model_kwargs,
                    logprob_vocab_chunk_size=logprob_vocab_chunk_size,
                )
            elif allow_entropy_mask and top_entropy_quantile < 1.0:
                res = get_per_token_logps_and_entropies(
                    module,
                    input_ids,
                    attention_mask,
                    prompt_len,
                    model_kwargs=model_kwargs,
                    logprob_vocab_chunk_size=logprob_vocab_chunk_size,
                    return_loop_aux_logps=loop_rltt_aux_weight > 0.0,
                )
                if loop_rltt_aux_weight > 0.0:
                    per_token_logps, entropies, aux_logps = res
                else:
                    per_token_logps, entropies = res
            elif loop_rltt_aux_weight > 0.0:
                per_token_logps, aux_logps = get_per_token_logps(
                    module,
                    input_ids,
                    attention_mask,
                    prompt_len,
                    model_kwargs=model_kwargs,
                    logprob_vocab_chunk_size=logprob_vocab_chunk_size,
                    return_loop_aux_logps=True,
                )
            else:
                per_token_logps = get_per_token_logps(
                    module,
                    input_ids,
                    attention_mask,
                    prompt_len,
                    model_kwargs=model_kwargs,
                    logprob_vocab_chunk_size=logprob_vocab_chunk_size,
                )

        old_logps = (
            subbatch["old_per_token_logps"]
            if subbatch["old_per_token_logps"] is not None
            else (jax.lax.stop_gradient(per_token_logps) if per_token_logps is not None else None)
        )
        ref_logps = subbatch["ref_per_token_logps"] if beta != 0.0 else None
        if beta != 0.0:
            per_token_kl = _compute_per_token_kl(per_token_logps, ref_logps, kl_estimator, completion_mask=comp_mask)
            if use_bias_correction_kl:
                per_token_kl = per_token_kl * _compute_importance_weights(
                    per_token_logps=per_token_logps,
                    old_per_token_logps=old_logps,
                    completion_mask=comp_mask,
                    importance_sampling_level=importance_sampling_level,
                )
        else:
            per_token_kl = jnp.zeros_like(per_token_logps if per_token_logps is not None else sn_loss)

        behavior_accept = None
        deltas: dict[str, jax.Array] = {}
        if behavior_logps is not None:
            b_terms = behavior_policy_terms(
                per_token_logps, behavior_logps, comp_mask, k3_threshold=off_policy_k3_threshold
            )
            for key, value in b_terms.sums.items():
                deltas[SUM_PREFIX + key] = value
            behavior_accept = b_terms.accept
            if is_ratio is not None:
                is_ratio = _sanitize_rollout_ratio(is_ratio, behavior_accept)

        entropy_mask = None
        if allow_entropy_mask and top_entropy_quantile < 1.0 and entropies is not None:
            entropy_threshold = jnp.nanquantile(jnp.where(comp_mask > 0, entropies, jnp.nan), 1 - top_entropy_quantile)
            entropy_mask = (entropies >= entropy_threshold).astype(comp_mask.dtype) * comp_mask

        policy_loss_kw = {
            "loss_type": loss_type,
            "epsilon": epsilon,
            "epsilon_high": epsilon_high,
            "delta": delta,
            "importance_sampling_level": importance_sampling_level,
            "sapo_temperature_pos": sapo_temperature_pos,
            "sapo_temperature_neg": sapo_temperature_neg,
            "vespo_k_pos": vespo_k_pos,
            "vespo_lambda_pos": vespo_lambda_pos,
            "vespo_k_neg": vespo_k_neg,
            "vespo_lambda_neg": vespo_lambda_neg,
        }
        sampling_logps = (
            subbatch["sampling_per_token_logps"] if subbatch["sampling_per_token_logps"] is not None else old_logps
        )
        dppo_mask = None
        coef_1 = None
        if loss_type == "sn_bridge":
            assert sn_loss is not None and sn_aux is not None
            per_token_loss = sn_loss
        elif dppo_divergence_type is not None:
            log_ratio = jnp.where(comp_mask > 0, per_token_logps - sampling_logps, 0.0)
            coef_1 = jax.lax.stop_gradient(jnp.exp(jnp.minimum(log_ratio, math.log(dppo_clip_ratio_c))))
            dppo_mask = _compute_dppo_divergence_mask(
                per_token_logps=per_token_logps,
                sampling_per_token_logps=sampling_logps,
                advantages=advantages,
                completion_mask=comp_mask,
                divergence_type=dppo_divergence_type,
                epsilon_low=epsilon,
                epsilon_high=epsilon_high,
                current_topk_logps=current_topk_logps,
                sampling_topk_logps=subbatch["sampling_topk_logps"],
            )
            per_token_loss = -advantages * coef_1 * dppo_mask * per_token_logps
        else:
            per_token_loss, coef_1 = _compute_grpo_policy_loss_terms(
                per_token_logps=per_token_logps,
                old_per_token_logps=old_logps,
                advantages=advantages,
                completion_mask=comp_mask,
                importance_sampling_ratio=is_ratio,
                entropy_mask=entropy_mask,
                **policy_loss_kw,
            )

        if _apply_rollout_is_ratio_post_hoc(
            loss_type, is_ratio, per_token_logps if per_token_logps is not None else per_token_loss
        ):
            per_token_loss = per_token_loss * jax.lax.stop_gradient(is_ratio)

        off_policy_mask = None
        if off_policy_mask_threshold is not None:
            off_policy_mask = _compute_off_policy_sequence_mask(
                per_token_logps=per_token_logps,
                sampling_per_token_logps=sampling_logps,
                advantages=advantages,
                completion_mask=comp_mask,
                threshold=off_policy_mask_threshold,
            )
            deltas["off_policy_keep_num"], deltas["off_policy_keep_den"] = _masked_sum_and_count(
                off_policy_mask, jnp.ones_like(off_policy_mask)
            )
            per_token_loss = per_token_loss * off_policy_mask

        if entropy_mask is not None:
            per_token_loss = per_token_loss * entropy_mask

        if loop_rltt_aux_weight > 0.0:
            if aux_logps:
                mean_aux_loss, mean_aux_logps = _compute_rltt_aux_policy_loss(
                    aux_per_token_logps=aux_logps,
                    advantages=advantages,
                    completion_mask=comp_mask,
                    policy_loss_kw=policy_loss_kw,
                    importance_sampling_ratio=is_ratio,
                    dppo_divergence_type=dppo_divergence_type,
                    dppo_divergence_mask=dppo_mask,
                    dppo_coefficient=coef_1,
                    off_policy_mask=off_policy_mask,
                    entropy_mask=entropy_mask,
                )
                per_token_loss = (1.0 - loop_rltt_aux_weight) * per_token_loss + loop_rltt_aux_weight * mean_aux_loss
                deltas["rltt_delta_logp_num"], deltas["rltt_delta_logp_den"] = _masked_sum_and_count(
                    jax.lax.stop_gradient(per_token_logps - mean_aux_logps), comp_mask
                )
                aux_weighted = mean_aux_loss * difficulty_weights
                if behavior_accept is not None:
                    aux_weighted = jnp.where(behavior_accept, aux_weighted, 0.0)
                aux_num = _reduce_per_token_loss_sum(aux_weighted, comp_mask, loss_type)
                deltas["rltt_aux_loss"] = jax.lax.stop_gradient((aux_num / loss_denominator).astype(jnp.float32))
            else:
                z = jnp.zeros((), dtype=jnp.float32)
                deltas["rltt_delta_logp_num"] = deltas["rltt_delta_logp_den"] = deltas["rltt_aux_loss"] = z

        if beta != 0.0:
            per_token_loss = per_token_loss + beta * per_token_kl
        per_token_loss = per_token_loss * difficulty_weights
        if behavior_accept is not None:
            per_token_loss = jnp.where(behavior_accept, per_token_loss, 0.0)

        loss = _reduce_per_token_loss_sum(per_token_loss, comp_mask, loss_type) / loss_denominator
        if cast_loss_f32:
            loss = loss.astype(jnp.float32)

        if beta != 0.0:
            deltas["mean_kl_num"], deltas["mean_kl_den"] = _masked_sum_and_count(per_token_kl, comp_mask)
            deltas["ref_logps_num"], deltas["ref_logps_den"] = _masked_sum_and_count(ref_logps, comp_mask)
        if loss_type in _CLIP_RATIO_LOSS_TYPES:
            is_low = (coef_1 < 1 - epsilon) & (advantages < 0)
            is_high = (coef_1 > 1 + epsilon_high) & (advantages > 0)
            deltas["low_clip_num"], deltas["low_clip_den"] = _masked_sum_and_count(is_low.astype(jnp.float32), comp_mask)
            deltas["high_clip_num"], deltas["high_clip_den"] = _masked_sum_and_count(
                is_high.astype(jnp.float32), comp_mask
            )
            deltas["region_clip_num"], deltas["region_clip_den"] = _masked_sum_and_count(
                (is_low | is_high).astype(jnp.float32), comp_mask
            )
        elif loss_type == "cispo":
            deltas["cispo_clip_num"], deltas["cispo_clip_den"] = _masked_sum_and_count(
                ((coef_1 > 1.0 + epsilon_high) & (advantages > 0)).astype(jnp.float32), comp_mask
            )
        elif loss_type == "dppo" and dppo_mask is not None:
            deltas["dppo_mask_num"], deltas["dppo_mask_den"] = _masked_sum_and_count(
                ((dppo_mask == 0) & (comp_mask > 0)).astype(jnp.float32), comp_mask
            )
        elif loss_type == "sn_bridge" and sn_aux is not None:
            deltas["sn_bridge_alpha0_num"], deltas["sn_bridge_alpha0_den"] = _masked_sum_and_count(
                sn_aux["alpha_0"].astype(jnp.float32), comp_mask
            )
            deltas["sn_bridge_eff_w_num"], deltas["sn_bridge_eff_w_den"] = _masked_sum_and_count(
                sn_aux["eff_weight"].astype(jnp.float32), comp_mask
            )

        mean_entropy = None
        if entropies is not None:
            e_num, e_den = _masked_sum_and_count(entropies, comp_mask)
            mean_entropy = e_num / jnp.maximum(e_den, 1.0)
        elif not cast_loss_f32:
            mean_entropy = jnp.array(
                jnp.nan, dtype=per_token_logps.dtype if per_token_logps is not None else jnp.float32
            )
        return loss, deltas, mean_entropy

    def _evaluate_grpo_chunk(active_tree, chunk, *, prompt_len: int, loss_denominator: jax.Array):
        with jax.named_scope(scope_root + "/loss_fn/chunked/merge_state"):
            module = state.merge(active_tree)
        chunk_loss, deltas, _ = _evaluate_grpo_subbatch(
            module, chunk, prompt_len=prompt_len, loss_denominator=loss_denominator, cast_loss_f32=True
        )
        return chunk_loss, deltas

    def _finalize(total_loss, deltas, prepared, mean_entropy=None) -> LossMetrics:
        return _finalize_grpo_chunk_metrics(
            total_loss,
            deltas,
            prepared["advantages"],
            beta=beta,
            loss_type=loss_type,
            dppo_divergence_type=dppo_divergence_type,
            off_policy_mask_threshold=off_policy_mask_threshold,
            has_behavior=prepared["behavior_per_token_logps"] is not None,
            loop_rltt_aux_weight=loop_rltt_aux_weight,
            mean_entropy=mean_entropy,
        )

    def chunked_value_and_grad(tree, minibatch):
        active_callable = (
            model_callable if model_callable is not None else getattr(state.merge(tree), "forward", state.merge(tree))
        )
        prepared = _prepare_minibatch(minibatch, active_callable)
        allow_scan = (not bool(getattr(state_mesh, "is_mpmd", False))) and can_dynamic_slice_mapping(
            prepared["completion_model_kwargs"]
        )
        with jax.named_scope(scope_root + "/loss_fn/chunked_scan"):
            (total_loss, total_deltas), grads = scan_chunked_value_and_grad(
                tree=tree,
                batch_size=prepared["completion_batch_size"],
                chunk_size=int(completion_chunk_size),
                slice_chunk_fn=lambda start, size, dynamic: _slice_grpo_chunk(prepared, start, size, dynamic),
                chunk_loss_fn=lambda active_tree, chunk: _evaluate_grpo_chunk(
                    active_tree,
                    chunk,
                    prompt_len=prepared["prompt_len"],
                    loss_denominator=prepared["loss_denominator"],
                ),
                straight_through_emulator=straight_through_emulator if is_training else None,
                allow_scan=allow_scan,
            )
        return (total_loss, _finalize(total_loss, total_deltas, prepared)), grads

    def loss_fn(tree, minibatch):
        if is_training and straight_through_emulator is not None:
            with jax.named_scope(scope_root + "/loss_fn/straight_through_emulator"):
                tree = straight_through_emulator(tree)
        with jax.named_scope(scope_root + "/loss_fn/merge_state"):
            module = state.merge(tree)

        prepared = _prepare_minibatch(minibatch, getattr(module, "forward", module))
        use_chunked = (
            completion_chunk_size is not None
            and prepared["completion_ids"].shape[0] > completion_chunk_size
            and top_entropy_quantile >= 1.0
        )
        if use_chunked and prefix_shared_forward:
            raise NotImplementedError("prefix_shared_forward does not support the chunked completion loss in v1.")
        if use_chunked:
            init_acc = _init_grpo_chunk_metric_acc(
                beta=beta,
                loss_type=loss_type,
                dppo_divergence_type=dppo_divergence_type,
                off_policy_mask_threshold=off_policy_mask_threshold,
                has_behavior=prepared["behavior_per_token_logps"] is not None,
                loop_rltt_aux_weight=loop_rltt_aux_weight,
            )
            allow_scan = (not bool(getattr(state_mesh, "is_mpmd", False))) and can_dynamic_slice_mapping(
                prepared["completion_model_kwargs"]
            )
            with jax.named_scope(scope_root + "/loss_fn/chunked_scan"):
                total_loss, total_deltas = scan_chunked_loss(
                    batch_size=prepared["completion_batch_size"],
                    chunk_size=int(completion_chunk_size),
                    slice_chunk_fn=lambda start, size, dynamic: _slice_grpo_chunk(prepared, start, size, dynamic),
                    chunk_loss_fn=lambda chunk: _evaluate_grpo_chunk(
                        tree,
                        chunk,
                        prompt_len=prepared["prompt_len"],
                        loss_denominator=prepared["loss_denominator"],
                    ),
                    init_aux=init_acc,
                    allow_scan=allow_scan,
                )
            return total_loss, _finalize(total_loss, total_deltas, prepared)

        subbatch = {dst: prepared[src] for dst, src in _GRPO_CHUNK_SLICE_KEYS}
        subbatch["model_kwargs"] = prepared["completion_model_kwargs"]
        loss, deltas, mean_entropy = _evaluate_grpo_subbatch(
            module,
            subbatch,
            prompt_len=prepared["prompt_len"],
            loss_denominator=prepared["loss_denominator"],
            allow_prefix_shared=True,
            allow_entropy_mask=True,
            unexpanded_prompt_ids=prepared["prompt_ids"],
            unexpanded_prompt_mask=prepared["prompt_mask"],
            effective_num_generations=prepared["effective_num_generations"],
            cast_loss_f32=False,
        )
        return loss, _finalize(loss, deltas, prepared, mean_entropy=mean_entropy)

    if is_training:
        completion_minibatch_size = int(batch["completion_ids"].shape[0]) // effective_ga_steps
        use_scanned_chunk_grad = (
            completion_chunk_size is not None
            and completion_minibatch_size > int(completion_chunk_size)
            and top_entropy_quantile >= 1.0
        )
        if use_scanned_chunk_grad and prefix_shared_forward:
            raise NotImplementedError("prefix_shared_forward does not support the chunked completion loss in v1.")
        step_grad_fn = chunked_value_and_grad if use_scanned_chunk_grad else jax.value_and_grad(loss_fn, has_aux=True)
        with jax.named_scope(scope_root + "/grad_and_minibatch"):
            gradients, metrics = minibatch_call(
                state=state,
                batch=batch,
                minibatch_size=minibatch_size,
                grad_fn=step_grad_fn,
                prompt_group_size=prompt_group_size if prefix_shared_forward else None,
            )
        metrics, behavior_summary = _finalize_behavior_metrics(metrics, effective_ga_steps)
        contract_active = off_policy_min_acceptance is not None or startup_behavior_k3_max is not None
        update_gate = None
        if behavior_summary is not None and contract_active:
            update_gate = acceptance_ok(behavior_summary["off_policy/accepted_fraction"], off_policy_min_acceptance)
            parity_flag = batch.get("behavior_parity_gate")
            if startup_behavior_k3_max is not None and parity_flag is not None:
                parity = behavior_parity_ok(
                    behavior_summary["off_policy/behavior_k3"],
                    behavior_summary["off_policy/tail_fraction"],
                    k3_max=startup_behavior_k3_max,
                    tail_fraction_max=startup_behavior_tail_fraction_max,
                )
                update_gate = update_gate & (parity | (jnp.asarray(parity_flag) <= 0))
        elif off_policy_min_acceptance is not None:
            update_gate = jnp.asarray(False)
        elif startup_behavior_k3_max is not None and batch.get("behavior_parity_gate") is not None:
            update_gate = jnp.asarray(batch["behavior_parity_gate"]) <= 0
        metrics = update_metrics(
            metrics=metrics, learning_rate_fn=learning_rate_fn, step=state.step, gradients=gradients
        )
        if update_gate is not None:
            other_metrics = dict(metrics.other_metrics or {})
            other_metrics["off_policy/step_skipped"] = 1.0 - update_gate.astype(jnp.float32)
            metrics = metrics.replace(other_metrics=other_metrics)
        with jax.named_scope(scope_root + "/update_state"):
            if update_gate is None:
                state = update_state_respectfully(
                    state=state, gradients=gradients, loss_config=loss_config, metrics=metrics
                )
            else:
                state = jax.lax.cond(
                    update_gate,
                    lambda current: update_state_respectfully(
                        state=current, gradients=gradients, loss_config=loss_config, metrics=metrics
                    ),
                    lambda current: current,
                    state,
                )
        return state, metrics

    with jax.named_scope(scope_root + "/eval_call"):
        _, metrics = loss_fn(tree=state.graphstate, minibatch=batch)
    metrics, _ = _finalize_behavior_metrics(metrics, 1)
    return metrics


_GRPO_SCHEDULED_VALUE_FIELDS = (
    "num_generations",
    "beta",
    "partition_spec",
    "gradient_accumulation_steps",
    "loss_type",
    "epsilon",
    "epsilon_high",
    "delta",
    "importance_sampling_level",
    "top_entropy_quantile",
    "completion_chunk_size",
    "max_loss_completion_tokens",
    "logprob_vocab_chunk_size",
    "sapo_temperature_pos",
    "sapo_temperature_neg",
    "vespo_k_pos",
    "vespo_lambda_pos",
    "vespo_k_neg",
    "vespo_lambda_neg",
    "off_policy_mask_threshold",
    "use_bias_correction_kl",
    "dppo_divergence_type",
    "dppo_clip_ratio_c",
    "kl_estimator",
    "off_policy_k3_threshold",
    "off_policy_min_acceptance",
    "startup_behavior_k3_max",
    "startup_behavior_tail_fraction_max",
    "prefix_shared_forward",
    "loop_rltt_aux_weight",
    "sn_bridge_gamma",
    "sn_bridge_temperature",
)

_GRPO_SCHEDULED_STEP_DEFAULTS: dict[str, tp.Any] = {
    "loss_config": None,
    "learning_rate_fn": None,
    "partition_spec": None,
    "loss_type": "dapo",
    "epsilon": 0.2,
    "epsilon_high": 0.2,
    "delta": None,
    "importance_sampling_level": "token",
    "top_entropy_quantile": 1.0,
    "completion_chunk_size": None,
    "max_loss_completion_tokens": None,
    "logprob_vocab_chunk_size": None,
    "sapo_temperature_pos": 1.0,
    "sapo_temperature_neg": 1.05,
    "vespo_k_pos": 2.0,
    "vespo_lambda_pos": 3.0,
    "vespo_k_neg": 3.0,
    "vespo_lambda_neg": 2.0,
    "off_policy_mask_threshold": None,
    "use_bias_correction_kl": False,
    "dppo_divergence_type": None,
    "dppo_clip_ratio_c": 20.0,
    "kl_estimator": "k3",
    "off_policy_k3_threshold": None,
    "prefix_shared_forward": False,
    "loop_rltt_aux_weight": 0.0,
    "sn_bridge_gamma": 0.5,
    "sn_bridge_temperature": 1.0,
}


def _grpo_scheduled_loss_cache_key(call) -> tuple[tp.Any, ...]:
    """Build the scheduled-loss cache key for GRPO-family trainers."""
    key = scheduled_loss_cache_key(
        call,
        value_fields=_GRPO_SCHEDULED_VALUE_FIELDS,
        object_fields=("loss_config", "learning_rate_fn", "straight_through_emulator"),
    )
    return (*key, ("difficulty_weights", _grpo_scheduled_weighted(call)))


def _grpo_scheduled_weighted(call) -> bool:
    """Whether the scheduled GRPO call weights its microbatches by their loss denominators."""
    batch = getattr(call, "batch", None)
    if isinstance(batch, tp.Mapping) and "difficulty_weights" in batch:
        return True
    return getattr(call, "schedule", None) is not None and call.get("loss_type") in (
        {"bnpo"} | _TOKEN_NORMALIZED_LOSS_TYPES
    )


def _grpo_local_denominator_correction(denominator: jax.Array) -> jax.Array:
    """Factor turning a microbatch loss ``num / max(d, 1)`` into ``num / d`` (``1`` when ``d <= 0``)."""
    denominator = jnp.asarray(denominator, jnp.float32)
    positive = denominator > 0
    return jnp.where(positive, jnp.maximum(denominator, 1.0) / jnp.where(positive, denominator, 1.0), 1.0)


def _make_grpo_microbatch_weight(call):
    """Build microbatch weight function matching GRPO's loss normalizer across MPMD microbatches."""
    loss_type = call.get("loss_type")
    max_loss_completion_tokens = call.get("max_loss_completion_tokens")

    def weight_fn(_tree, batch):
        return _grpo_weighted_loss_denominator(batch, loss_type, max_loss_completion_tokens)

    return weight_fn


def _make_grpo_scheduled_weight(call):
    """Per-microbatch loss weight of a scheduled GRPO step when denominator weighting is active."""
    return _make_grpo_microbatch_weight(call) if _grpo_scheduled_weighted(call) else None


def _grpo_scheduled_prepare_batch(call):
    """Prepare the GRPO batch before scheduled MPMD microbatching."""
    prepared = dict(call.batch)
    if call.schedule is not None:
        state_model = getattr(call.state, "model", None)
        model_callable = getattr(state_model, "forward", state_model) if state_model is not None else None
        prepared = _expand_grpo_prompt_batch(prepared, model_callable=model_callable)
        prepared.pop("num_items_in_batch", None)
    prepared.pop("behavior_parity_gate", None)
    return prepared


def _make_grpo_scheduled_loss(call):
    """Build a SpectraX-scheduled scalar GRPO-loss closure for ``call``."""
    num_generations = call.get("num_generations")
    beta = call.get("beta")
    straight_through_emulator = call.get("straight_through_emulator")
    step_kwargs = {k: call.get(k, default) for k, default in _GRPO_SCHEDULED_STEP_DEFAULTS.items()}
    loss_type = step_kwargs["loss_type"]
    max_loss_completion_tokens = step_kwargs["max_loss_completion_tokens"]
    gated = _grpo_update_gate_active(call)
    weighted = _grpo_scheduled_weighted(call)
    state_shell = make_scheduled_state_shell(call)

    def scheduled_loss(tree, batch):
        with jax.named_scope("easydel/trainer/grpo/scheduled_loss"):
            if straight_through_emulator is not None:
                tree = straight_through_emulator(tree)
            metrics = grpo_step(
                state_shell.replace(graphstate=tree),
                batch,
                num_generations,
                beta,
                gradient_accumulation_steps=1,
                is_training=False,
                straight_through_emulator=None,
                **step_kwargs,
            )
            loss = metrics.loss
            denominator = None
            if weighted:
                denominator = _grpo_weighted_loss_denominator(batch, loss_type, max_loss_completion_tokens)
                loss = loss * _grpo_local_denominator_correction(denominator).astype(loss.dtype)
            if not gated:
                return loss
            return loss, _grpo_scheduled_gate_sums(
                batch, metrics, max_loss_completion_tokens, loss, microbatch_weight=denominator
            )

    return scheduled_loss


_GRPO_GATE_AUX_PREFIX = "grpo_gate_sums/"
_GRPO_GATE_SUM_KEYS = ("has_behavior", "eligible_rows", "accepted_rows", "tokens", "k3_sum", "tail_count")


def _grpo_update_gate_active(call) -> bool:
    """Whether the GRPO call configures a whole-update gate (acceptance or first-step parity)."""
    return call.get("off_policy_min_acceptance") is not None or call.get("startup_behavior_k3_max") is not None


def _grpo_scheduled_gate_sums(
    batch,
    metrics: LossMetrics,
    max_loss_completion_tokens: int | None,
    loss: jax.Array,
    microbatch_weight: jax.Array | None = None,
) -> dict:
    """Additive per-microbatch sums from which the whole-batch update gate is rebuilt."""
    mask = jnp.asarray(batch["completion_mask"])
    if max_loss_completion_tokens is not None and mask.shape[1] > max_loss_completion_tokens:
        mask = mask[:, :max_loss_completion_tokens]
    mask_f = (mask > 0).astype(jnp.float32)
    tokens = jnp.sum(mask_f)
    eligible = jnp.sum((jnp.sum(mask_f, axis=-1) > 0).astype(jnp.float32))
    other = metrics.other_metrics or {}
    zero = jnp.zeros((), jnp.float32)
    if "off_policy/accepted_fraction" in other:
        sums = {
            "has_behavior": jnp.ones((), jnp.float32),
            "eligible_rows": eligible,
            "accepted_rows": jnp.asarray(other["off_policy/accepted_fraction"], jnp.float32) * eligible,
            "tokens": tokens,
            "k3_sum": jnp.asarray(other["off_policy/behavior_k3"], jnp.float32) * tokens,
            "tail_count": jnp.asarray(other["off_policy/tail_fraction"], jnp.float32) * tokens,
        }
    else:
        sums = {key: zero for key in _GRPO_GATE_SUM_KEYS}
    if microbatch_weight is not None:
        weight = jnp.asarray(microbatch_weight, jnp.float32)
        inverse = jnp.where(weight > 0, 1.0 / jnp.where(weight > 0, weight, 1.0), 1.0)
        sums = {key: value if key == "has_behavior" else value * inverse for key, value in sums.items()}
    anchor = 0.0 * jnp.nan_to_num(jax.lax.stop_gradient(jnp.asarray(loss, jnp.float32)))
    return {_GRPO_GATE_AUX_PREFIX + key: jax.lax.stop_gradient(value) + anchor for key, value in sums.items()}


def _grpo_scheduled_finalize_aux(call, aux):
    """Turn reduced gate sums into ``off_policy/*`` diagnostics and the scheduled update gate."""
    if not aux or not any(key.startswith(_GRPO_GATE_AUX_PREFIX) for key in aux):
        return aux
    aux = dict(aux)
    sums = {
        key: float(np.asarray(jax.device_get(aux.pop(_GRPO_GATE_AUX_PREFIX + key)), np.float64).reshape(()))
        for key in _GRPO_GATE_SUM_KEYS
    }
    min_acceptance = call.get("off_policy_min_acceptance")
    k3_max = call.get("startup_behavior_k3_max")
    tail_max = call.get("startup_behavior_tail_fraction_max", 0.01)
    parity_flag = call.batch.get("behavior_parity_gate")
    parity_pending = parity_flag is not None and int(np.asarray(jax.device_get(parity_flag))) > 0
    has_behavior = sums["has_behavior"] > 0.5 or (call.batch.get("behavior_per_token_logps") is not None)
    if has_behavior:
        eligible, tokens = sums["eligible_rows"], sums["tokens"]
        accepted_fraction = sums["accepted_rows"] / eligible if eligible > 0 else 1.0
        behavior_k3 = sums["k3_sum"] / tokens if tokens > 0 else 0.0
        tail_fraction = sums["tail_count"] / tokens if tokens > 0 else 0.0
        aux["off_policy/accepted_fraction"] = jnp.asarray(accepted_fraction, jnp.float32)
        aux["off_policy/behavior_k3"] = jnp.asarray(behavior_k3, jnp.float32)
        aux["off_policy/tail_fraction"] = jnp.asarray(tail_fraction, jnp.float32)
        gate = min_acceptance is None or bool(np.float32(accepted_fraction) >= np.float32(min_acceptance))
        if k3_max is not None and parity_pending:
            gate = (
                gate
                and bool(np.float32(behavior_k3) <= np.float32(k3_max))
                and bool(np.float32(tail_fraction) <= np.float32(tail_max))
            )
    elif min_acceptance is not None:
        gate = False
    elif k3_max is not None and parity_flag is not None:
        gate = not parity_pending
    else:
        gate = True
    aux["off_policy/step_skipped"] = jnp.asarray(0.0 if gate else 1.0, jnp.float32)
    aux[SCHEDULED_UPDATE_GATE_KEY] = jnp.asarray(1.0 if gate else 0.0, jnp.float32)
    return aux


register_scheduled_loss_adapter(
    step_fn=grpo_step,
    adapter=ScheduledLossAdapter(
        name="grpo",
        make_loss=_make_grpo_scheduled_loss,
        make_cache_key=_grpo_scheduled_loss_cache_key,
        has_aux=_grpo_update_gate_active,
        prepare_batch=_grpo_scheduled_prepare_batch,
        make_microbatch_weight=_make_grpo_scheduled_weight,
        finalize_aux=_grpo_scheduled_finalize_aux,
    ),
)
