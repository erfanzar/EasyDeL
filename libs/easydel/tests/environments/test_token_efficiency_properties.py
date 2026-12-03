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

"""Hypothesis property-based tests for ordering-safe group token-efficiency reward shaping."""

from __future__ import annotations

import math

import pytest
from easydel.environments.rewards import TokenEfficiencyStats, shape_group_token_efficiency_rewards
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

pytestmark = pytest.mark.cpu_ok

_FINITE_REWARDS = st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False)
_NONFINITE_OR_REWARDS = st.one_of(
    _FINITE_REWARDS,
    st.just(float("nan")),
    st.just(float("inf")),
    st.just(float("-inf")),
)
_VALID_MASKS = st.one_of(
    st.booleans(),
    st.sampled_from([0.0, 1.0, 0.5, -1.0, float("nan"), float("inf")]),
)
_TOKENS = st.floats(min_value=-100.0, max_value=200_000.0, allow_nan=False, allow_infinity=False)
_WEIGHTS = st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False)
_POS_WEIGHTS = st.floats(min_value=1e-4, max_value=10.0, allow_nan=False, allow_infinity=False)


def _is_valid(mask_val: float | bool, reward_val: float) -> bool:
    if not bool(mask_val):
        return False
    m = float(mask_val)
    return math.isfinite(m) and m > 0.0 and math.isfinite(float(reward_val))


@st.composite
def _batch_strategy(draw, *, min_groups: int = 1, max_groups: int = 4, allow_partial: bool = False):
    group_size = draw(st.integers(min_value=1, max_value=8))
    num_groups = draw(st.integers(min_value=min_groups, max_value=max_groups))
    n = group_size * num_groups
    if allow_partial:
        n += draw(st.integers(min_value=0, max_value=group_size - 1))
    rewards = draw(st.lists(_NONFINITE_OR_REWARDS, min_size=n, max_size=n))
    valid_mask = draw(st.lists(_VALID_MASKS, min_size=n, max_size=n))
    action_tokens = draw(st.lists(_TOKENS, min_size=n, max_size=n))
    return rewards, valid_mask, action_tokens, group_size


@st.composite
def _budget_strategy(draw):
    soft = draw(st.one_of(st.none(), st.integers(min_value=1, max_value=100_000)))
    if soft is None:
        max_b = draw(st.one_of(st.none(), st.integers(min_value=1, max_value=150_000)))
    else:
        max_b = draw(st.one_of(st.none(), st.integers(min_value=soft + 1, max_value=soft + 100_000)))
    return soft, max_b


@settings(max_examples=200, deadline=None)
@given(
    batch=_batch_strategy(allow_partial=True),
    pass_threshold=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    min_correct_in_group=st.integers(min_value=1, max_value=8),
    budgets=_budget_strategy(),
)
def test_property_zero_weight_identity(batch, pass_threshold, min_correct_in_group, budgets):
    """Invariant 1: weight=0 and overlong_weight=0 returns an exact float copy with zero penalties."""
    rewards, valid_mask, action_tokens, group_size = batch
    soft_budget, max_budget = budgets

    shaped, stats = shape_group_token_efficiency_rewards(
        rewards,
        valid_mask,
        action_tokens,
        group_size=group_size,
        weight=0.0,
        pass_threshold=pass_threshold,
        min_correct_in_group=min_correct_in_group,
        soft_token_budget=soft_budget,
        max_token_budget=max_budget,
        overlong_weight=0.0,
    )

    assert len(shaped) == len(rewards)
    for out_v, in_v in zip(shaped, rewards, strict=True):
        if math.isnan(in_v):
            assert math.isnan(out_v)
        else:
            assert out_v == float(in_v)

    valid_correct_toks = [
        max(0.0, float(t))
        for r, m, t in zip(rewards, valid_mask, action_tokens, strict=True)
        if _is_valid(m, r) and float(r) >= pass_threshold
    ]
    assert isinstance(stats, TokenEfficiencyStats)
    assert stats.shaped_groups == 0
    assert stats.mean_penalty == 0.0
    assert stats.correct_count == len(valid_correct_toks)
    expected_mean_toks = math.fsum(valid_correct_toks) / len(valid_correct_toks) if valid_correct_toks else 0.0
    assert stats.mean_correct_tokens == pytest.approx(expected_mean_toks, rel=1e-12, abs=1e-12)


@settings(max_examples=250, deadline=None)
@example(
    batch=(
        [0.5, 0.5, math.nextafter(0.5, 0.0), 0.0],
        [True, True, True, True],
        [100.0, 50_000.0, 10.0, 5.0],
        4,
    ),
    weight=5.0,
    overlong_weight=5.0,
    pass_threshold=0.5,
    min_correct_in_group=2,
    budgets=(1000, 2000),
)
@given(
    batch=_batch_strategy(allow_partial=True),
    weight=_WEIGHTS,
    overlong_weight=_WEIGHTS,
    pass_threshold=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    min_correct_in_group=st.integers(min_value=1, max_value=8),
    budgets=_budget_strategy(),
)
def test_property_strict_outcome_ordering_invariance(
    batch,
    weight,
    overlong_weight,
    pass_threshold,
    min_correct_in_group,
    budgets,
):
    """Invariant 2: min(shaped[correct]) > max(shaped[incorrect]) whenever min(base[correct]) > max(base[incorrect])."""
    rewards, valid_mask, action_tokens, group_size = batch
    soft_budget, max_budget = budgets

    shaped, _ = shape_group_token_efficiency_rewards(
        rewards,
        valid_mask,
        action_tokens,
        group_size=group_size,
        weight=weight,
        pass_threshold=pass_threshold,
        min_correct_in_group=min_correct_in_group,
        soft_token_budget=soft_budget,
        max_token_budget=max_budget,
        overlong_weight=overlong_weight,
    )

    n = len(rewards)
    for start in range(0, n, group_size):
        end = min(start + group_size, n)
        correct_idx = []
        incorrect_idx = []
        for i in range(start, end):
            if not _is_valid(valid_mask[i], rewards[i]):
                # Invalid rows are completely untouched.
                if math.isnan(rewards[i]):
                    assert math.isnan(shaped[i])
                else:
                    assert shaped[i] == float(rewards[i])
                continue
            if float(rewards[i]) >= pass_threshold:
                correct_idx.append(i)
            else:
                incorrect_idx.append(i)
                # Incorrect rows are never modified.
                assert shaped[i] == float(rewards[i])

        if correct_idx and incorrect_idx:
            min_base_correct = min(float(rewards[i]) for i in correct_idx)
            max_base_incorrect = max(float(rewards[i]) for i in incorrect_idx)
            if min_base_correct > max_base_incorrect:
                min_shaped_correct = min(shaped[i] for i in correct_idx)
                max_shaped_incorrect = max(shaped[i] for i in incorrect_idx)
                assert min_shaped_correct > max_shaped_incorrect


@settings(max_examples=200, deadline=None)
@given(
    n_correct=st.integers(min_value=2, max_value=8),
    n_incorrect=st.integers(min_value=0, max_value=4),
    base_correct=st.floats(min_value=0.5, max_value=10.0, allow_nan=False, allow_infinity=False),
    gap=st.floats(min_value=0.1, max_value=5.0, allow_nan=False, allow_infinity=False),
    weight=st.floats(min_value=1e-3, max_value=2.0, allow_nan=False, allow_infinity=False),
    overlong_weight=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    budgets=_budget_strategy(),
    data=st.data(),
)
def test_property_strict_conciseness_monotonicity(
    n_correct,
    n_incorrect,
    base_correct,
    gap,
    weight,
    overlong_weight,
    budgets,
    data,
):
    """Invariant 3: among equal-base correct samples not clamped at floor, tokens[a] < tokens[b] => shaped[a] > shaped[b]."""
    correct_toks = data.draw(
        st.lists(
            st.integers(min_value=1, max_value=100_000),
            min_size=n_correct,
            max_size=n_correct,
        )
    )
    assume(max(correct_toks) > min(correct_toks))
    soft_budget, max_budget = budgets
    min_correct_in_group = data.draw(st.integers(min_value=1, max_value=n_correct))

    base_incorrect = base_correct - gap
    rewards = [base_correct] * n_correct + [base_incorrect] * n_incorrect
    valid_mask = [True] * (n_correct + n_incorrect)
    tokens = correct_toks + [50] * n_incorrect
    group_size = n_correct + n_incorrect
    pass_threshold = base_correct

    shaped, stats = shape_group_token_efficiency_rewards(
        rewards,
        valid_mask,
        tokens,
        group_size=group_size,
        weight=weight,
        pass_threshold=pass_threshold,
        min_correct_in_group=min_correct_in_group,
        soft_token_budget=soft_budget,
        max_token_budget=max_budget,
        overlong_weight=overlong_weight,
    )

    if n_incorrect > 0:
        group_floor = base_incorrect + 0.5 * (base_correct - base_incorrect)
    else:
        group_floor = base_correct - (weight + overlong_weight)

    assert stats.shaped_groups == 1
    for a in range(n_correct):
        for b in range(n_correct):
            if correct_toks[a] <= correct_toks[b]:
                assert shaped[a] >= shaped[b]
            if correct_toks[a] < correct_toks[b] and shaped[b] > group_floor:
                assert shaped[a] > shaped[b]


@settings(max_examples=200, deadline=None)
@given(
    group_size=st.integers(min_value=2, max_value=12),
    min_correct_in_group=st.integers(min_value=2, max_value=6),
    base_correct=st.floats(min_value=0.5, max_value=10.0, allow_nan=False, allow_infinity=False),
    base_incorrect=st.floats(min_value=-5.0, max_value=0.49, allow_nan=False, allow_infinity=False),
    weight=_WEIGHTS,
    solo_tokens=st.floats(min_value=0.0, max_value=500_000.0, allow_nan=False, allow_infinity=False),
    soft_budget=st.one_of(st.none(), st.integers(min_value=1, max_value=100_000)),
    data=st.data(),
)
def test_property_hard_problem_protection(
    group_size,
    min_correct_in_group,
    base_correct,
    base_incorrect,
    weight,
    solo_tokens,
    soft_budget,
    data,
):
    """Invariant 4: when len(correct) == 1 (< min_correct_in_group) and overlong_weight == 0, zero penalty applies."""
    correct_pos = data.draw(st.integers(min_value=0, max_value=group_size - 1))
    rewards = [base_incorrect] * group_size
    rewards[correct_pos] = base_correct
    valid_mask = [True] * group_size
    tokens = [10.0] * group_size
    tokens[correct_pos] = solo_tokens

    shaped, stats = shape_group_token_efficiency_rewards(
        rewards,
        valid_mask,
        tokens,
        group_size=group_size,
        weight=weight,
        pass_threshold=0.5,
        min_correct_in_group=min_correct_in_group,
        soft_token_budget=soft_budget,
        overlong_weight=0.0,
    )

    assert shaped[correct_pos] == base_correct
    assert stats.shaped_groups == 0
    assert stats.correct_count == 1
    assert stats.mean_penalty == 0.0
    assert stats.mean_correct_tokens == pytest.approx(solo_tokens)


@settings(max_examples=200, deadline=None)
@given(
    batch=_batch_strategy(allow_partial=True),
    weight=_WEIGHTS,
    overlong_weight=_WEIGHTS,
    pass_threshold=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    min_correct_in_group=st.integers(min_value=1, max_value=6),
    budgets=_budget_strategy(),
    corrupt_token=st.sampled_from([-1e9, 0.0, 1e12, float("nan"), float("inf"), float("-inf")]),
)
def test_property_invalid_and_nan_isolation(
    batch,
    weight,
    overlong_weight,
    pass_threshold,
    min_correct_in_group,
    budgets,
    corrupt_token,
):
    """Invariant 5: corrupting token counts of invalid/env_error/NaN rows never changes valid rows or stats."""
    rewards, valid_mask, action_tokens, group_size = batch
    soft_budget, max_budget = budgets

    corrupted_tokens = [
        corrupt_token if not _is_valid(m, r) else t for r, m, t in zip(rewards, valid_mask, action_tokens, strict=True)
    ]

    shaped_clean, stats_clean = shape_group_token_efficiency_rewards(
        rewards,
        valid_mask,
        action_tokens,
        group_size=group_size,
        weight=weight,
        pass_threshold=pass_threshold,
        min_correct_in_group=min_correct_in_group,
        soft_token_budget=soft_budget,
        max_token_budget=max_budget,
        overlong_weight=overlong_weight,
    )
    shaped_corrupt, stats_corrupt = shape_group_token_efficiency_rewards(
        rewards,
        valid_mask,
        corrupted_tokens,
        group_size=group_size,
        weight=weight,
        pass_threshold=pass_threshold,
        min_correct_in_group=min_correct_in_group,
        soft_token_budget=soft_budget,
        max_token_budget=max_budget,
        overlong_weight=overlong_weight,
    )

    assert stats_clean == stats_corrupt
    for i, (vc, vx) in enumerate(zip(shaped_clean, shaped_corrupt, strict=True)):
        if _is_valid(valid_mask[i], rewards[i]):
            assert vc == vx
        elif math.isnan(rewards[i]):
            assert math.isnan(vc) and math.isnan(vx)
        else:
            assert vc == vx == float(rewards[i])


@settings(max_examples=200, deadline=None)
@given(
    batch=_batch_strategy(allow_partial=True),
    weight=_WEIGHTS,
    overlong_weight=_WEIGHTS,
    pass_threshold=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    min_correct_in_group=st.integers(min_value=1, max_value=6),
    budgets=_budget_strategy(),
)
def test_property_bounds_finiteness_and_stats(
    batch,
    weight,
    overlong_weight,
    pass_threshold,
    min_correct_in_group,
    budgets,
):
    """Invariant 6: every valid output is finite and lies in [base - weight - overlong_weight, base]."""
    rewards, valid_mask, action_tokens, group_size = batch
    soft_budget, max_budget = budgets

    shaped, stats = shape_group_token_efficiency_rewards(
        rewards,
        valid_mask,
        action_tokens,
        group_size=group_size,
        weight=weight,
        pass_threshold=pass_threshold,
        min_correct_in_group=min_correct_in_group,
        soft_token_budget=soft_budget,
        max_token_budget=max_budget,
        overlong_weight=overlong_weight,
    )

    max_pen = weight + overlong_weight
    correct_pens = []
    correct_toks = []
    for r, m, t, s in zip(rewards, valid_mask, action_tokens, shaped, strict=True):
        if not _is_valid(m, r):
            continue
        base = float(r)
        assert math.isfinite(s)
        assert s <= base
        assert s >= base - max_pen - 1e-12
        if base >= pass_threshold:
            correct_pens.append(base - s)
            correct_toks.append(max(0.0, float(t)))
        else:
            assert s == base

    num_groups = math.ceil(len(rewards) / group_size) if rewards else 0
    assert 0 <= stats.shaped_groups <= num_groups
    assert stats.correct_count == len(correct_pens)
    assert math.isfinite(stats.mean_correct_tokens)
    assert math.isfinite(stats.mean_penalty)
    assert 0.0 <= stats.mean_penalty <= max_pen + 1e-12
    expected_pen = math.fsum(correct_pens) / len(correct_pens) if correct_pens else 0.0
    expected_toks = math.fsum(correct_toks) / len(correct_toks) if correct_toks else 0.0
    assert stats.mean_penalty == pytest.approx(expected_pen, rel=1e-12, abs=1e-12)
    assert stats.mean_correct_tokens == pytest.approx(expected_toks, rel=1e-12, abs=1e-12)


@settings(max_examples=120, deadline=None)
@given(
    group_size=st.integers(min_value=2, max_value=6),
    weight=_POS_WEIGHTS,
    overlong_weight=_WEIGHTS,
    budgets=_budget_strategy(),
    data=st.data(),
)
def test_property_group_independence(group_size, weight, overlong_weight, budgets, data):
    """Modifying group 1 never affects shaped rewards in group 0."""
    soft_budget, max_budget = budgets
    r0 = data.draw(st.lists(_FINITE_REWARDS, min_size=group_size, max_size=group_size))
    r1_a = data.draw(st.lists(_FINITE_REWARDS, min_size=group_size, max_size=group_size))
    r1_b = data.draw(st.lists(_FINITE_REWARDS, min_size=group_size, max_size=group_size))
    t0 = data.draw(st.lists(_TOKENS, min_size=group_size, max_size=group_size))
    t1_a = data.draw(st.lists(_TOKENS, min_size=group_size, max_size=group_size))
    t1_b = data.draw(st.lists(_TOKENS, min_size=group_size, max_size=group_size))
    mask = [True] * (2 * group_size)

    out_a, _ = shape_group_token_efficiency_rewards(
        r0 + r1_a,
        mask,
        t0 + t1_a,
        group_size=group_size,
        weight=weight,
        soft_token_budget=soft_budget,
        max_token_budget=max_budget,
        overlong_weight=overlong_weight,
    )
    out_b, _ = shape_group_token_efficiency_rewards(
        r0 + r1_b,
        mask,
        t0 + t1_b,
        group_size=group_size,
        weight=weight,
        soft_token_budget=soft_budget,
        max_token_budget=max_budget,
        overlong_weight=overlong_weight,
    )
    assert out_a[:group_size] == out_b[:group_size]


def test_stage2_preset_exact_values_and_overlong_taper():
    """Verify exact closed-form values for Stage-2 preset (weight=0.20, soft=48000, overlong=0.05)."""
    # Group 0: 3 correct (12k, 36k, 60k) + 1 incorrect (5k). Default max_budget = 72000.
    #   rel_pen: [0.0, 0.20 * 24/48 = 0.10, 0.20 * 48/48 = 0.20]
    #   over_pen: [0.0, 0.0, 0.05 * (60000 - 48000) / (72000 - 48000) = 0.025]
    #   group_floor = 0.0 + 0.5 * (1.0 - 0.0) = 0.5
    #   shaped: [1.0, 0.9, 0.775, 0.0]
    # Group 1: 1 correct (90k -> hard problem, rel_pen=0, over_pen=0.05 saturated) + 3 incorrect
    #   shaped: [0.95, 0.0, 0.0, 0.0]
    rewards = [1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    valid_mask = [1.0] * 8
    tokens = [12_000, 36_000, 60_000, 5_000, 90_000, 100, 200, 300]

    shaped, stats = shape_group_token_efficiency_rewards(
        rewards,
        valid_mask,
        tokens,
        group_size=4,
        weight=0.20,
        pass_threshold=0.5,
        min_correct_in_group=2,
        soft_token_budget=48_000,
        overlong_weight=0.05,
    )

    assert shaped == pytest.approx([1.0, 0.9, 0.775, 0.0, 0.95, 0.0, 0.0, 0.0])
    assert stats.shaped_groups == 2
    assert stats.correct_count == 4
    assert stats.mean_correct_tokens == pytest.approx((12_000 + 36_000 + 60_000 + 90_000) / 4.0)
    assert stats.mean_penalty == pytest.approx((0.0 + 0.10 + 0.225 + 0.05) / 4.0)


def test_empty_and_validation_errors():
    """Verify empty batches and all invalid parameter combinations raise ValueError."""
    out, stats = shape_group_token_efficiency_rewards([], [], [], group_size=4, weight=0.2)
    assert out == []
    assert stats == TokenEfficiencyStats(shaped_groups=0, correct_count=0, mean_correct_tokens=0.0, mean_penalty=0.0)

    # Length mismatch
    with pytest.raises(ValueError, match="matching lengths"):
        shape_group_token_efficiency_rewards([1.0], [True, False], [10], group_size=1)

    # Invalid integer params (bool, float, <= 0)
    for bad_int in (0, -2, True, False, 1.5):
        with pytest.raises(ValueError):
            shape_group_token_efficiency_rewards([1.0], [True], [10], group_size=bad_int)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            shape_group_token_efficiency_rewards(
                [1.0],
                [True],
                [10],
                group_size=1,
                min_correct_in_group=bad_int,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError):
            shape_group_token_efficiency_rewards(
                [1.0],
                [True],
                [10],
                group_size=1,
                soft_token_budget=bad_int,  # type: ignore[arg-type]
            )

    # Invalid weights / threshold
    for bad_w in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            shape_group_token_efficiency_rewards([1.0], [True], [10], group_size=1, weight=bad_w)
        with pytest.raises(ValueError):
            shape_group_token_efficiency_rewards([1.0], [True], [10], group_size=1, overlong_weight=bad_w)

    with pytest.raises(ValueError):
        shape_group_token_efficiency_rewards([1.0], [True], [10], group_size=1, pass_threshold=float("nan"))

    # max_token_budget <= soft_token_budget
    with pytest.raises(ValueError, match="strictly greater"):
        shape_group_token_efficiency_rewards(
            [1.0], [True], [10], group_size=1, soft_token_budget=100, max_token_budget=100
        )
    with pytest.raises(ValueError, match="strictly greater"):
        shape_group_token_efficiency_rewards(
            [1.0], [True], [10], group_size=1, soft_token_budget=100, max_token_budget=50
        )

    # Non-finite token count on valid correct row raises ValueError (both zero-weight and active paths).
    for wt in (0.0, 0.2):
        with pytest.raises(ValueError, match="must be finite"):
            shape_group_token_efficiency_rewards([1.0, 1.0], [True, True], [10.0, float("nan")], group_size=2, weight=wt)
