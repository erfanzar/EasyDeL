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
"""Fail-closed off-policy contract between the rollout (behaviour) policy and the learner."""

from __future__ import annotations

import collections.abc
import typing as tp

import jax
from jax import numpy as jnp

LOG_RATIO_CLIP = 20.0
TAIL_LOG_RATIO = 0.25
SUM_PREFIX = "off_policy_sums/"
_SUM_KEYS = (
    "tokens",
    "k3_sum",
    "w_sum",
    "w2_sum",
    "chi2_sum",
    "tail_count",
    "nonfinite_count",
    "eligible_rows",
    "accepted_rows",
)


class BehaviorPolicyTerms(tp.NamedTuple):
    """Per-row behaviour-drift terms for one (micro)batch."""

    log_ratio: jax.Array
    nonfinite: jax.Array
    sequence_k3: jax.Array
    accept: jax.Array
    sums: dict[str, jax.Array]


def behavior_log_ratio(
    learner_logps: jax.Array, behavior_logps: jax.Array, action_mask: jax.Array, clip: float = LOG_RATIO_CLIP
) -> tuple[jax.Array, jax.Array]:
    """Sanitised learner/behaviour log ratio clipped to ``[-clip, clip]`` on action tokens."""
    mask = action_mask > 0
    raw = jax.lax.stop_gradient(learner_logps).astype(jnp.float32) - jax.lax.stop_gradient(behavior_logps).astype(
        jnp.float32
    )
    finite = jnp.isfinite(raw)
    return jnp.where(mask & finite, jnp.clip(jnp.where(finite, raw, 0.0), -clip, clip), 0.0), (mask & ~finite)


def token_k3(log_ratio: jax.Array) -> jax.Array:
    """Per-token K3 estimate ``expm1(lr) - lr`` (non-negative)."""
    return jnp.expm1(log_ratio) - log_ratio


def behavior_policy_terms(
    learner_logps: jax.Array, behavior_logps: jax.Array, action_mask: jax.Array, *, k3_threshold: float | None = None
) -> BehaviorPolicyTerms:
    """Compute behaviour-drift terms, per-row rejection decisions, and additive sums."""
    mask_f = (action_mask > 0).astype(jnp.float32)
    log_ratio, nonfinite = behavior_log_ratio(learner_logps, behavior_logps, action_mask)
    k3 = token_k3(log_ratio) * mask_f
    row_tokens = jnp.sum(mask_f, axis=-1, keepdims=True)
    sequence_k3 = jnp.sum(k3, axis=-1, keepdims=True) / jnp.maximum(row_tokens, 1.0)
    eligible = row_tokens > 0
    accepted = eligible & ~jnp.any(nonfinite, axis=-1, keepdims=True)
    if k3_threshold is not None:
        accepted = accepted & (sequence_k3 <= k3_threshold)
    weights = jnp.exp(log_ratio) * mask_f
    sums = {
        "tokens": jnp.sum(mask_f),
        "k3_sum": jnp.sum(k3),
        "w_sum": jnp.sum(weights),
        "w2_sum": jnp.sum(jnp.square(weights)),
        "chi2_sum": jnp.sum(jnp.square(jnp.exp(log_ratio) - 1.0) * mask_f),
        "tail_count": jnp.sum(((jnp.abs(log_ratio) > TAIL_LOG_RATIO) & (mask_f > 0)).astype(jnp.float32)),
        "nonfinite_count": jnp.sum(nonfinite.astype(jnp.float32)),
        "eligible_rows": jnp.sum(eligible.astype(jnp.float32)),
        "accepted_rows": jnp.sum(accepted.astype(jnp.float32)),
    }
    return BehaviorPolicyTerms(
        log_ratio=log_ratio, nonfinite=nonfinite, sequence_k3=sequence_k3, accept=accepted | ~eligible, sums=sums
    )


def zero_behavior_sums() -> dict[str, jax.Array]:
    return {key: jnp.zeros((), dtype=jnp.float32) for key in _SUM_KEYS}


def add_behavior_sums(
    accumulated: dict[str, jax.Array] | None, sums: collections.abc.Mapping[str, jax.Array]
) -> dict[str, jax.Array]:
    return dict(sums) if accumulated is None else {key: accumulated[key] + sums[key] for key in _SUM_KEYS}


def summarize_behavior_sums(
    sums: collections.abc.Mapping[str, jax.Array], *, accumulation_steps: int = 1
) -> dict[str, jax.Array]:
    """Turn additive sums into logged ``off_policy/*`` diagnostics."""
    tokens = sums["tokens"]
    safe_tokens, has_tokens = jnp.maximum(tokens, 1e-12), tokens > 0
    eligible = sums["eligible_rows"]
    return {
        "off_policy/behavior_k3": jnp.where(has_tokens, sums["k3_sum"] / safe_tokens, 0.0),
        "off_policy/ess": jnp.where(
            has_tokens, jnp.square(sums["w_sum"]) / jnp.maximum(tokens * sums["w2_sum"], 1e-30), 1.0
        ),
        "off_policy/chi2": jnp.where(has_tokens, sums["chi2_sum"] / safe_tokens, 0.0),
        "off_policy/tail_fraction": jnp.where(has_tokens, sums["tail_count"] / safe_tokens, 0.0),
        "off_policy/accepted_fraction": jnp.where(
            eligible > 0, sums["accepted_rows"] / jnp.maximum(eligible, 1e-12), 1.0
        ),
        "off_policy/nonfinite_tokens": sums["nonfinite_count"] * float(max(int(accumulation_steps), 1)),
    }


def split_behavior_sums(
    other_metrics: collections.abc.Mapping[str, jax.Array] | None,
) -> tuple[dict[str, jax.Array], dict[str, jax.Array]]:
    remaining: dict[str, jax.Array] = {}
    sums: dict[str, jax.Array] = {}
    for k, v in (other_metrics or {}).items():
        if k.startswith(SUM_PREFIX):
            sums[k[len(SUM_PREFIX) :]] = v
        else:
            remaining[k] = v
    return remaining, sums


def acceptance_ok(accepted_fraction: jax.Array, min_acceptance: float | None) -> jax.Array:
    return jnp.asarray(True) if min_acceptance is None else (accepted_fraction >= min_acceptance)


def behavior_parity_ok(
    behavior_k3: jax.Array, tail_fraction: jax.Array, *, k3_max: float, tail_fraction_max: float
) -> jax.Array:
    return (behavior_k3 <= k3_max) & (tail_fraction <= tail_fraction_max)


def check_startup_behavior_parity(
    metrics: collections.abc.Mapping[str, tp.Any] | None, *, k3_max: float, tail_fraction_max: float
) -> None:
    """Host-side first-step parity gate; raises when the rollout engine disagrees with the learner."""
    metrics = metrics or {}
    if "off_policy/behavior_k3" not in metrics or "off_policy/tail_fraction" not in metrics:
        raise RuntimeError(
            "startup_behavior_k3_max is set but the first training step produced no behaviour diagnostics; "
            "the rollout engine did not return sampling log-probabilities."
        )
    behavior_k3 = float(jax.device_get(metrics["off_policy/behavior_k3"]))
    tail_fraction = float(jax.device_get(metrics["off_policy/tail_fraction"]))
    if not (behavior_k3 <= k3_max and tail_fraction <= tail_fraction_max):
        raise RuntimeError(
            "Behaviour-policy parity check failed on the first training step: "
            f"token-mean K3={behavior_k3:.6g} (max {k3_max:.6g}), "
            f"tail fraction={tail_fraction:.6g} (max {tail_fraction_max:.6g}). "
            "The rollout engine's log-probabilities do not match the learner's. Likely causes: rollout engine "
            "weights not in sync with the learner, a quantisation mismatch between rollout and learner, or "
            "sampling temperature / top-k / top-p filters that the learner's logprob computation does not apply. "
            "The first step's update was skipped."
        )
