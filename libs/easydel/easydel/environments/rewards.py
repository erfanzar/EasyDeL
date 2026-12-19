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

"""Ordering-safe reward composition, structural gating, and token-efficiency shaping."""

from __future__ import annotations

import collections.abc
import dataclasses
import math
import operator
import typing as tp

from easydel.trainers.reward_protocol import RewardProtocol
from easydel.trainers.training_utils import filter_kwargs_for_callable

__all__ = (
    "RewardShaper",
    "StructuralValidity",
    "TokenEfficiencyStats",
    "compose_outcome_reward",
    "correct_answer_floor",
    "count_think_tokens",
    "gate_invalid",
    "lexicographic_blend",
    "shape_group_token_efficiency_rewards",
    "structural_validity",
    "think_budget_penalty",
    "validate_structural_config",
)


def _check_finite(
    value: float,
    name: str,
    *,
    ge: float | None = None,
    gt: float | None = None,
    le: float | None = None,
    lt: float | None = None,
) -> float:
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"`{name}` must be finite; got {value}.")
    if ge is not None and v < ge:
        raise ValueError(f"`{name}` must be >= {ge}; got {value}.")
    if gt is not None and v <= gt:
        raise ValueError(f"`{name}` must be > {gt}; got {value}.")
    if le is not None and v > le:
        raise ValueError(f"`{name}` must be <= {le}; got {value}.")
    if lt is not None and v >= lt:
        raise ValueError(f"`{name}` must be < {lt}; got {value}.")
    return v


def _check_outcome_bounds(incorrect_ceiling: float, correct_reward: float) -> None:
    if not (math.isfinite(incorrect_ceiling) and math.isfinite(correct_reward)):
        raise ValueError("`incorrect_ceiling` and `correct_reward` must be finite.")
    if not incorrect_ceiling < correct_reward:
        raise ValueError(
            f"`incorrect_ceiling` ({incorrect_ceiling}) must be strictly below `correct_reward` ({correct_reward})."
        )


def correct_answer_floor(incorrect_ceiling: float, correct_reward: float) -> float:
    """Return the midpoint floor ``incorrect_ceiling + (correct_reward - incorrect_ceiling) / 2``."""
    ceil, corr = float(incorrect_ceiling), float(correct_reward)
    _check_outcome_bounds(ceil, corr)
    return ceil + (corr - ceil) / 2.0


def compose_outcome_reward(
    correct: bool,
    shaping_terms: collections.abc.Iterable[float | None] = (),
    *,
    correct_reward: float = 1.0,
    incorrect_ceiling: float = 0.5,
    incorrect_reward: float = 0.0,
) -> float:
    """Combine a binary outcome with additive shaping while guaranteeing correct > incorrect."""
    floor = correct_answer_floor(incorrect_ceiling, correct_reward)
    inc_reward = _check_finite(incorrect_reward, "incorrect_reward")
    terms = [float(term) for term in shaping_terms if term is not None]
    if not all(math.isfinite(term) for term in terms):
        raise ValueError(f"Shaping terms must be finite; got {terms}.")
    shaping = _check_finite(math.fsum(terms), "sum of shaping terms")
    return (
        max(float(correct_reward) + shaping, floor) if correct else min(inc_reward + shaping, float(incorrect_ceiling))
    )


@dataclasses.dataclass(frozen=True)
class StructuralValidity:
    """Structural validity flags for one completion's token IDs."""

    has_eos: bool
    truncated: bool
    restarted: bool
    extra_turn_ends: bool
    think_ok: bool
    valid: bool


def validate_structural_config(
    *,
    eos_ids: collections.abc.Collection[int],
    max_completion_length: int,
    forbidden_ids: collections.abc.Collection[int] = (),
    turn_end_ids: collections.abc.Collection[int] = (),
    max_turn_ends: int = 1,
    think_close_ids: collections.abc.Collection[int] = (),
    require_single_think_close: bool = False,
) -> None:
    """Validate structural-validity configuration bounds and required token ID sets."""
    del forbidden_ids, turn_end_ids
    if not eos_ids:
        raise ValueError("`eos_ids` must contain at least one token id.")
    if int(max_completion_length) < 1:
        raise ValueError(f"`max_completion_length` must be positive; got {max_completion_length}.")
    if int(max_turn_ends) < 0:
        raise ValueError(f"`max_turn_ends` must be non-negative; got {max_turn_ends}.")
    if require_single_think_close and not think_close_ids:
        raise ValueError("`require_single_think_close=True` needs non-empty `think_close_ids`.")


def structural_validity(
    token_ids: collections.abc.Sequence[int],
    *,
    eos_ids: collections.abc.Collection[int],
    max_completion_length: int,
    forbidden_ids: collections.abc.Collection[int] = (),
    turn_end_ids: collections.abc.Collection[int] = (),
    max_turn_ends: int = 1,
    think_close_ids: collections.abc.Collection[int] = (),
    require_single_think_close: bool = False,
) -> StructuralValidity:
    """Check a completion's token IDs for EOS, truncation, restarts, turn ends, and thinking tags."""
    validate_structural_config(
        eos_ids=eos_ids,
        max_completion_length=max_completion_length,
        forbidden_ids=forbidden_ids,
        turn_end_ids=turn_end_ids,
        max_turn_ends=max_turn_ends,
        think_close_ids=think_close_ids,
        require_single_think_close=require_single_think_close,
    )
    ids = [int(t) for t in token_ids]
    eos, forbidden, turn_end, think_close = (
        set(map(int, s)) for s in (eos_ids, forbidden_ids, turn_end_ids, think_close_ids)
    )
    has_eos = any(t in eos for t in ids)
    truncated = not has_eos and len(ids) >= int(max_completion_length)
    restarted = any(t in forbidden for t in ids)
    extra_turn_ends = sum(t in turn_end for t in ids) > int(max_turn_ends)
    n_close = sum(t in think_close for t in ids)
    think_ok = n_close == 1 if require_single_think_close else n_close <= 1
    valid = has_eos and not truncated and not restarted and not extra_turn_ends and think_ok
    return StructuralValidity(has_eos, truncated, restarted, extra_turn_ends, think_ok, valid)


def gate_invalid(reward: float, valid: bool, *, cap: float = 0.0) -> float:
    """Cap a structurally invalid completion's reward at ``cap`` while preserving negative shaping."""
    r, c = _check_finite(reward, "reward"), _check_finite(cap, "cap")
    return r if valid else min(c, r)


def lexicographic_blend(
    primary: float,
    secondaries: collections.abc.Sequence[float],
    weights: collections.abc.Sequence[float] | None = None,
    *,
    primary_scale: float = 1.0,
    secondary_max: float = 1.0,
    band: float = 0.5,
) -> float:
    """Blend ``primary`` with weighted secondary tie-breakers strictly within ``[0, band * primary_scale]``."""
    prim = _check_finite(primary, "primary")
    pscale = _check_finite(primary_scale, "primary_scale", gt=0.0)
    smax = _check_finite(secondary_max, "secondary_max", gt=0.0)
    b = _check_finite(band, "band", ge=0.0, lt=1.0)
    secs = [float(s) for s in secondaries]
    if not all(math.isfinite(s) for s in secs):
        raise ValueError(f"`secondaries` must be finite; got {secs}.")
    if not secs:
        return prim
    wts = [1.0] * len(secs) if weights is None else [float(w) for w in weights]
    if len(wts) != len(secs):
        raise ValueError(f"Got {len(wts)} weights for {len(secs)} secondaries.")
    if not all(math.isfinite(w) and w >= 0.0 for w in wts):
        raise ValueError("Weights must be finite and non-negative.")
    total_w = _check_finite(math.fsum(wts), "total_weight", gt=0.0)
    mean = min(
        max(math.fsum(w * min(max(s, 0.0), smax) / smax for w, s in zip(wts, secs, strict=True)) / total_w, 0.0), 1.0
    )
    return prim + b * pscale * mean


def think_budget_penalty(
    n_think_tokens: int,
    *,
    budget: int,
    min_fraction: float = 0.1,
    tolerance: float = 0.5,
    weight: float = 0.2,
) -> float:
    """Piecewise non-positive penalty for under-thinking or exceeding ``budget`` thinking tokens."""
    if isinstance(budget, bool) or not math.isfinite(float(budget)) or int(budget) < 1:
        raise ValueError(f"`budget` must be positive; got {budget}.")
    nt = _check_finite(n_think_tokens, "n_think_tokens")
    mf = _check_finite(min_fraction, "min_fraction", ge=0.0, le=1.0)
    tol = _check_finite(tolerance, "tolerance", gt=0.0)
    wt = _check_finite(weight, "weight", ge=0.0)
    n, lo = max(0.0, nt), mf * float(budget)
    if n < lo:
        return -wt * ((lo - n) / lo) ** 2
    if n > budget:
        return -wt * min(1.0, (n - float(budget)) / (tol * float(budget)))
    return 0.0


def count_think_tokens(
    token_ids: collections.abc.Sequence[int], think_close_ids: collections.abc.Collection[int]
) -> int:
    """Count tokens before the first think-close ID (or ``len(token_ids)`` if unclosed)."""
    close = set(map(int, think_close_ids))
    return next((idx for idx, t in enumerate(token_ids) if int(t) in close), len(token_ids))


RewardCallable = tp.Callable[..., collections.abc.Sequence[float | None]]


def _call_reward(fn: RewardCallable, payload: collections.abc.Mapping[str, tp.Any], n: int) -> list[float | None]:
    values = list(fn(**filter_kwargs_for_callable(fn, payload)))
    if len(values) != n:
        raise ValueError(
            f"Reward function {getattr(fn, '__name__', fn)!r} returned {len(values)} values for {n} completions."
        )
    return [
        val if (val := (None if v is None else float(v))) is not None and math.isfinite(val) else None for v in values
    ]


class RewardShaper(RewardProtocol):
    """Wrap any reward callable with ordering-safe shaping, think-budget penalty, and structural gating."""

    def __init__(
        self,
        base_reward: RewardCallable,
        *,
        shaping_funcs: collections.abc.Sequence[RewardCallable] = (),
        correct_threshold: float = 0.5,
        correct_reward: float = 1.0,
        incorrect_ceiling: float = 0.5,
        incorrect_reward: float = 0.0,
        structural: collections.abc.Mapping[str, tp.Any] | None = None,
        think_budget: collections.abc.Mapping[str, tp.Any] | None = None,
        think_close_ids: collections.abc.Collection[int] = (),
        weight: float | None = None,
        name: str | None = None,
    ) -> None:
        _check_outcome_bounds(float(incorrect_ceiling), float(correct_reward))
        self.incorrect_reward = _check_finite(incorrect_reward, "incorrect_reward")
        self.correct_threshold = _check_finite(correct_threshold, "correct_threshold")
        if weight is not None:
            _check_finite(weight, "weight")
        if structural is not None:
            validate_structural_config(**structural)
        if think_budget is not None:
            if not think_close_ids:
                raise ValueError("`think_budget` needs `think_close_ids` to count thinking tokens.")
            think_budget_penalty(0, **think_budget)
        base_name = getattr(base_reward, "__name__", type(base_reward).__name__)
        super().__init__(weight=weight, name=name or f"shaped_{base_name}")
        self.base_reward = base_reward
        self.discard_unscorable = bool(getattr(base_reward, "discard_unscorable", False))
        self.shaping_funcs = tuple(shaping_funcs)
        self.correct_reward = float(correct_reward)
        self.incorrect_ceiling = float(incorrect_ceiling)
        self.structural = dict(structural) if structural is not None else None
        self.think_budget = dict(think_budget) if think_budget is not None else None
        self.think_close_ids = tuple(int(t) for t in think_close_ids)

    def compute_batch(
        self,
        *,
        prompts: tp.Sequence[tp.Any] | None = None,
        completions: tp.Sequence[tp.Any],
        completion_ids: tp.Sequence[tp.Sequence[int]] | None = None,
        **kwargs: tp.Any,
    ) -> list[float | None]:
        """Score a batch: base reward, shaping, outcome composition, and structural gate."""
        n = len(completions)
        payload = {"prompts": prompts, "completions": completions, "completion_ids": completion_ids, **kwargs}
        base = _call_reward(self.base_reward, payload, n)
        shaping = [_call_reward(fn, payload, n) for fn in self.shaping_funcs]
        if (self.structural is not None or self.think_budget is not None) and (
            completion_ids is None or len(completion_ids) != n
        ):
            raise ValueError("RewardShaper needs per-completion `completion_ids` for structural/think-budget rules.")
        out: list[float | None] = []
        for i in range(n):
            if base[i] is None:
                out.append(None)
                continue
            terms = [col[i] for col in shaping]
            if self.think_budget is not None:
                assert completion_ids is not None
                terms.append(
                    think_budget_penalty(
                        count_think_tokens(completion_ids[i], self.think_close_ids), **self.think_budget
                    )
                )
            reward = compose_outcome_reward(
                base[i] >= self.correct_threshold,
                terms,
                correct_reward=self.correct_reward,
                incorrect_ceiling=self.incorrect_ceiling,
                incorrect_reward=self.incorrect_reward,
            )
            if self.structural is not None:
                assert completion_ids is not None
                reward = gate_invalid(
                    reward,
                    structural_validity(completion_ids[i], **self.structural).valid,
                    cap=min(self.incorrect_reward, self.incorrect_ceiling),
                )
            out.append(reward)
        return out


@dataclasses.dataclass(frozen=True)
class TokenEfficiencyStats:
    """Summary statistics emitted by :func:`shape_group_token_efficiency_rewards`."""

    shaped_groups: int
    correct_count: int
    mean_correct_tokens: float
    mean_penalty: float


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"`{name}` must be a positive integer; got bool {value!r}.")
    try:
        parsed = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"`{name}` must be a positive integer; got {value!r}.") from exc
    if parsed < 1:
        raise ValueError(f"`{name}` must be >= 1; got {value!r}.")
    return parsed


def _is_efficiency_row_valid(mask_value: float | bool, reward_value: float) -> bool:
    if not bool(mask_value):
        return False
    m = float(mask_value)
    return math.isfinite(m) and m > 0.0 and math.isfinite(reward_value)


def shape_group_token_efficiency_rewards(
    rewards: collections.abc.Sequence[float],
    valid_mask: collections.abc.Sequence[float | bool],
    action_token_counts: collections.abc.Sequence[int | float],
    *,
    group_size: int,
    weight: float = 0.0,
    pass_threshold: float = 0.5,
    min_correct_in_group: int = 2,
    soft_token_budget: int | None = None,
    max_token_budget: int | None = None,
    overlong_weight: float = 0.0,
) -> tuple[list[float], TokenEfficiencyStats]:
    """Apply ordering-safe within-group conciseness and optional overlong-taper shaping."""
    rewards_raw, valid_raw, counts_raw = list(rewards), list(valid_mask), list(action_token_counts)
    n = len(rewards_raw)
    if not (n == len(valid_raw) == len(counts_raw)):
        raise ValueError(
            f"Input sequences must have matching lengths; got rewards={len(rewards_raw)}, "
            f"valid_mask={len(valid_raw)}, action_token_counts={len(counts_raw)}."
        )
    gs = _validate_positive_int(group_size, "group_size")
    min_correct = _validate_positive_int(min_correct_in_group, "min_correct_in_group")
    wt = _check_finite(weight, "weight", ge=0.0)
    owt = _check_finite(overlong_weight, "overlong_weight", ge=0.0)
    if not math.isfinite(wt + owt):
        raise ValueError(
            f"`weight + overlong_weight` must be finite; got weight={weight}, overlong_weight={overlong_weight}."
        )
    thr = _check_finite(pass_threshold, "pass_threshold")
    soft_budget = (
        _validate_positive_int(soft_token_budget, "soft_token_budget") if soft_token_budget is not None else None
    )
    resolved_max_budget: int | None = None
    if max_token_budget is not None:
        resolved_max_budget = _validate_positive_int(max_token_budget, "max_token_budget")
        if soft_budget is not None and resolved_max_budget <= soft_budget:
            raise ValueError(
                f"`max_token_budget` ({resolved_max_budget}) must be strictly greater than `soft_token_budget` ({soft_budget})."
            )
    elif soft_budget is not None:
        resolved_max_budget = max(soft_budget + 1, round(soft_budget * 1.5))

    shaped = [float(r) for r in rewards_raw]
    total_correct = shaped_groups = 0
    correct_tokens_all: list[float] = []
    penalties_all: list[float] = []
    over_span = (
        max(1.0, float(resolved_max_budget - soft_budget))
        if (soft_budget is not None and resolved_max_budget is not None)
        else 1.0
    )
    shaping_active = wt > 0.0 or owt > 0.0

    for start in range(0, n, gs):
        end = min(start + gs, n)
        correct_indices, incorrect_indices = [], []
        for i in range(start, end):
            if _is_efficiency_row_valid(valid_raw[i], shaped[i]):
                (correct_indices if shaped[i] >= thr else incorrect_indices).append(i)
        if not correct_indices:
            continue

        toks: list[float] = []
        for i in correct_indices:
            tok_val = float(counts_raw[i])
            if not math.isfinite(tok_val):
                raise ValueError(
                    f"`action_token_counts[{i}]` must be finite on valid correct rows; got {counts_raw[i]}."
                )
            toks.append(max(0.0, tok_val))
        total_correct += len(correct_indices)
        correct_tokens_all.extend(toks)
        if not shaping_active:
            continue

        min_correct_base = min(shaped[i] for i in correct_indices)
        if incorrect_indices:
            max_inc = max(shaped[i] for i in incorrect_indices)
            half_gap = 0.5 * (min_correct_base - max_inc)
            group_floor = min(
                max_inc + half_gap if math.isfinite(half_gap) else 0.5 * max_inc + 0.5 * min_correct_base,
                min_correct_base,
            )
            if min_correct_base > max_inc and group_floor <= max_inc:
                group_floor = min_correct_base
        else:
            group_floor = min_correct_base - (wt + owt)

        l_min, l_max = min(toks), max(toks)
        apply_rel = wt > 0.0 and len(correct_indices) >= min_correct and l_max > l_min
        rel_span = (l_max - l_min) if apply_rel else 1.0

        group_had_penalty = False
        for i, tok_i in zip(correct_indices, toks, strict=True):
            base_i = shaped[i]
            rel_pen = wt * min(1.0, max(0.0, (tok_i - l_min) / rel_span)) if apply_rel else 0.0
            over_pen = (
                owt * min(1.0, (tok_i - float(soft_budget)) / over_span)
                if (soft_budget is not None and owt > 0.0 and tok_i > soft_budget)
                else 0.0
            )
            shaped[i] = min(max(base_i - (rel_pen + over_pen), group_floor), base_i)
            applied = base_i - shaped[i]
            penalties_all.append(applied)
            group_had_penalty |= applied > 0.0
        if group_had_penalty:
            shaped_groups += 1

    mean_toks = math.fsum(correct_tokens_all) / total_correct if total_correct > 0 else 0.0
    mean_pen = math.fsum(penalties_all) / total_correct if total_correct > 0 else 0.0
    return shaped, TokenEfficiencyStats(shaped_groups, total_correct, mean_toks, mean_pen)
