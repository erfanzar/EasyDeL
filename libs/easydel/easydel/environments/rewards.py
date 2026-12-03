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

"""Ordering-safe reward composition for group-relative policy optimization.

Group-relative trainers (GRPO and its relatives) only consume the *ordering* of
rewards inside one ``num_generations`` group: the advantage of a sample is its
reward minus the group baseline, so what matters is which samples rank above
which. Additive shaping terms (length, format, thinking budget, ...) are useful
tie-breakers but are dangerous when they can reorder the primary outcome: a
wrong answer with perfect formatting must never outrank a right answer with
sloppy formatting.

The helpers here make those guarantees explicit and testable:

* :func:`compose_outcome_reward` floors correct samples at
  :func:`correct_answer_floor` and caps incorrect samples at
  ``incorrect_ceiling``, so every correct sample outranks every incorrect one
  regardless of how the shaping terms add up.
* :func:`structural_validity` / :func:`gate_invalid` detect structurally broken
  completions (no EOS, truncation, restarted turns, malformed thinking blocks)
  and remove all of their upside while keeping negative shaping.
* :func:`lexicographic_blend` lets secondary criteria break ties without ever
  outweighing one unit of the primary score.
* :func:`think_budget_penalty` is a piecewise thinking-length penalty.
* :func:`shape_group_token_efficiency_rewards` applies ordering-safe
  within-group conciseness shaping and optional overlong taper across
  correct rollouts in each group without penalizing single-correct hard
  problems or reordering correct vs. incorrect samples.
* :class:`RewardShaper` packages all of the above around any existing reward
  callable as a :class:`~easydel.trainers.reward_protocol.RewardProtocol`.
"""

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


def _check_outcome_bounds(incorrect_ceiling: float, correct_reward: float) -> None:
    """Raise when the incorrect ceiling does not sit strictly below the correct reward."""
    if not (math.isfinite(incorrect_ceiling) and math.isfinite(correct_reward)):
        raise ValueError("`incorrect_ceiling` and `correct_reward` must be finite.")
    if not incorrect_ceiling < correct_reward:
        raise ValueError(
            f"`incorrect_ceiling` ({incorrect_ceiling}) must be strictly below `correct_reward` ({correct_reward})."
        )


def correct_answer_floor(incorrect_ceiling: float, correct_reward: float) -> float:
    """Return the lowest reward a correct sample may receive after shaping.

    The floor is the midpoint ``incorrect_ceiling + (correct_reward - incorrect_ceiling) / 2``.
    It is strictly above ``incorrect_ceiling``, so a correct sample clamped to the
    floor still outranks the best possible incorrect sample, and leaves headroom
    on both sides for shaping terms to order samples within each class.

    Args:
        incorrect_ceiling: Highest reward an incorrect sample may receive.
        correct_reward: Base reward of a correct sample.

    Returns:
        The floor value.

    Raises:
        ValueError: If ``incorrect_ceiling >= correct_reward``.
    """
    _check_outcome_bounds(float(incorrect_ceiling), float(correct_reward))
    return float(incorrect_ceiling) + (float(correct_reward) - float(incorrect_ceiling)) / 2.0


def compose_outcome_reward(
    correct: bool,
    shaping_terms: collections.abc.Iterable[float | None] = (),
    *,
    correct_reward: float = 1.0,
    incorrect_ceiling: float = 0.5,
    incorrect_reward: float = 0.0,
) -> float:
    """Combine a binary outcome with additive shaping without reordering the outcome.

    The raw value is ``(correct_reward if correct else incorrect_reward) + sum(shaping_terms)``.
    A correct sample is then floored at :func:`correct_answer_floor` and an
    incorrect sample capped at ``incorrect_ceiling``. Because the floor is strictly
    above the ceiling, for any two samples ``c`` (correct) and ``w`` (incorrect)
    ``reward(c) >= floor > ceiling >= reward(w)`` holds whatever the shaping adds.

    Args:
        correct: Whether the sample's outcome is correct.
        shaping_terms: Additive shaping terms; ``None`` entries contribute nothing.
        correct_reward: Base reward of a correct sample.
        incorrect_ceiling: Upper bound for incorrect samples (must be below ``correct_reward``).
        incorrect_reward: Base reward of an incorrect sample. Values above the
            ceiling are capped like any other incorrect total.

    Returns:
        The composed reward.

    Raises:
        ValueError: If ``incorrect_ceiling >= correct_reward``, or a shaping term
            is NaN/infinite (a non-finite term would silently poison the floor
            and ceiling clamps, so it is rejected rather than guessed at).
    """
    floor = correct_answer_floor(incorrect_ceiling, correct_reward)
    inc_reward = float(incorrect_reward)
    if not math.isfinite(inc_reward):
        raise ValueError(f"`incorrect_reward` must be finite; got {incorrect_reward}.")
    terms = [float(term) for term in shaping_terms if term is not None]
    if not all(math.isfinite(term) for term in terms):
        raise ValueError(f"Shaping terms must be finite; got {terms}.")
    shaping = math.fsum(terms)
    if not math.isfinite(shaping):
        raise ValueError(f"Sum of shaping terms must be finite; got {shaping}.")
    if correct:
        return max(float(correct_reward) + shaping, floor)
    return min(inc_reward + shaping, float(incorrect_ceiling))


@dataclasses.dataclass(frozen=True)
class StructuralValidity:
    """Structural flags of one completion's token ids.

    Attributes:
        has_eos: An EOS id occurs in the completion.
        truncated: The completion reached ``max_completion_length`` without an EOS.
        restarted: A forbidden id occurs (e.g. a new conversation/turn header
            emitted mid-completion, meaning the model restarted the dialogue).
        extra_turn_ends: More than ``max_turn_ends`` turn-end ids occur.
        think_ok: The thinking block is well formed (see :func:`structural_validity`).
        valid: All checks passed.
    """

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
    """Validate a structural-validity configuration up front.

    Args:
        eos_ids: Token ids that terminate a completion. Must be non-empty.
        max_completion_length: Generation length cap. Must be positive.
        forbidden_ids: Ids that must not appear in a completion.
        turn_end_ids: Ids that end an assistant turn.
        max_turn_ends: Allowed number of turn-end ids. Must be non-negative.
        think_close_ids: Ids that close a thinking block.
        require_single_think_close: Strict thinking mode; requires ``think_close_ids``.

    Raises:
        ValueError: If a strict mode is requested without the ids it needs, or a
            bound is out of range.
    """
    del forbidden_ids
    if not eos_ids:
        raise ValueError("`eos_ids` must contain at least one token id.")
    if int(max_completion_length) < 1:
        raise ValueError(f"`max_completion_length` must be positive; got {max_completion_length}.")
    if int(max_turn_ends) < 0:
        raise ValueError(f"`max_turn_ends` must be non-negative; got {max_turn_ends}.")
    if require_single_think_close and not think_close_ids:
        raise ValueError("`require_single_think_close=True` needs non-empty `think_close_ids`.")
    del turn_end_ids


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
    """Check a completion's token ids for structural problems.

    ``token_ids`` is the generated completion with padding removed. Thinking is
    ``think_ok`` when the number of think-close ids is exactly one in strict mode
    (``require_single_think_close=True``), and at most one otherwise (several
    closing tags are always malformed). A completion is ``valid`` when it has an
    EOS, is not truncated, did not restart, has no extra turn ends, and
    ``think_ok`` holds. An EOS id that is also listed in ``turn_end_ids`` counts
    as a turn end.

    Args:
        token_ids: Completion token ids.
        eos_ids: Ids that terminate a completion.
        max_completion_length: Generation length cap.
        forbidden_ids: Ids whose presence marks a restarted dialogue.
        turn_end_ids: Ids that end an assistant turn.
        max_turn_ends: Allowed number of turn-end ids.
        think_close_ids: Ids that close a thinking block.
        require_single_think_close: Require exactly one think-close id.

    Returns:
        The :class:`StructuralValidity` flags.

    Raises:
        ValueError: If the configuration is invalid (see :func:`validate_structural_config`).
    """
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
    return StructuralValidity(
        has_eos=has_eos,
        truncated=truncated,
        restarted=restarted,
        extra_turn_ends=extra_turn_ends,
        think_ok=think_ok,
        valid=valid,
    )


def gate_invalid(reward: float, valid: bool, *, cap: float = 0.0) -> float:
    """Remove all upside from a structurally invalid sample.

    Args:
        reward: The composed reward.
        valid: Whether the sample is structurally valid.
        cap: Highest reward an invalid sample may keep. :class:`RewardShaper`
            passes ``min(incorrect_reward, incorrect_ceiling)``, the reward of a
            valid incorrect sample with zero shaping.

    Returns:
        ``reward`` when valid, else ``min(cap, reward)`` (negative shaping is kept).

    Raises:
        ValueError: If ``reward`` or ``cap`` is non-finite.
    """
    r = float(reward)
    c = float(cap)
    if not (math.isfinite(r) and math.isfinite(c)):
        raise ValueError(f"`reward` and `cap` must be finite; got reward={reward}, cap={cap}.")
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
    """Blend a primary score with secondary tie-breakers lexicographically.

    Each secondary is clipped to ``[0, secondary_max]`` and normalized to
    ``[0, 1]``; ``s`` is their weighted mean (also in ``[0, 1]``). The result is::

        primary + band * primary_scale * s,   with 0 <= band < 1

    ``primary_scale`` is the size of one primary *unit* (the smallest primary
    difference that should matter, e.g. ``1`` for an integer 0-10 grade). The
    secondary contribution lies in ``[0, band * primary_scale]``, a band strictly
    narrower than one unit, which gives the ordering guarantee: whenever
    ``primary_a >= primary_b + primary_scale``,

        blend_a >= primary_a >= primary_b + primary_scale > primary_b + band * primary_scale >= blend_b.

    So secondaries only reorder samples whose primaries are equal (or closer than
    one unit), and the result is never below the primary-only score.

    Args:
        primary: Primary score.
        secondaries: Secondary scores on ``[0, secondary_max]``.
        weights: Non-negative weights, one per secondary; ``None`` means equal weights.
        primary_scale: Size of one primary unit. Must be positive.
        secondary_max: Maximum of the secondary scale. Must be positive.
        band: Fraction of one primary unit the secondaries may span, in ``[0, 1)``.

    Returns:
        The blended score.

    Raises:
        ValueError: On mismatched weights, negative/all-zero weights, or out-of-range parameters.
    """
    prim = float(primary)
    pscale = float(primary_scale)
    smax = float(secondary_max)
    b = float(band)
    if not math.isfinite(prim):
        raise ValueError(f"`primary` must be finite; got {primary}.")
    if not (math.isfinite(pscale) and pscale > 0.0):
        raise ValueError(f"`primary_scale` must be finite and positive; got {primary_scale}.")
    if not (math.isfinite(smax) and smax > 0.0):
        raise ValueError(f"`secondary_max` must be finite and positive; got {secondary_max}.")
    if not (math.isfinite(b) and 0.0 <= b < 1.0):
        raise ValueError(f"`band` must be finite and in [0, 1); got {band}.")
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
    total_weight = math.fsum(wts)
    if not (math.isfinite(total_weight) and total_weight > 0.0):
        raise ValueError("Weights must have a finite positive sum.")
    normalized = [min(max(s, 0.0), smax) / smax for s in secs]
    mean = math.fsum(w * s for w, s in zip(wts, normalized, strict=True)) / total_weight
    mean = min(max(mean, 0.0), 1.0)
    return prim + b * pscale * mean


def think_budget_penalty(
    n_think_tokens: int,
    *,
    budget: int,
    min_fraction: float = 0.1,
    tolerance: float = 0.5,
    weight: float = 0.2,
) -> float:
    """Piecewise penalty on the number of thinking tokens.

    With ``lo = min_fraction * budget``:

    * ``lo <= n <= budget``: ``0``.
    * ``n < lo``: quadratic, ``-weight * ((lo - n) / lo) ** 2`` (reaches ``-weight`` at ``n = 0``).
    * ``n > budget``: linear in the overshoot and capped,
      ``-weight * min(1, (n - budget) / (tolerance * budget))``; the full penalty
      is reached at ``budget * (1 + tolerance)`` tokens.

    Defaults (``min_fraction=0.1``, ``tolerance=0.5``, ``weight=0.2``) penalize
    only near-empty thinking and overshoots, and keep the maximum penalty small
    enough to act as shaping beside a unit-scale outcome reward. Pair it with
    :func:`compose_outcome_reward` so it can never reorder correct vs. incorrect.

    Args:
        n_think_tokens: Number of thinking tokens.
        budget: Thinking-token budget. Must be positive.
        min_fraction: Lower edge of the free zone as a fraction of ``budget``, in ``[0, 1]``.
        tolerance: Overshoot (fraction of ``budget``) at which the penalty saturates. Must be positive.
        weight: Maximum penalty magnitude. Must be non-negative.

    Returns:
        A non-positive penalty.

    Raises:
        ValueError: If a parameter is out of range.
    """
    if isinstance(budget, bool) or not math.isfinite(float(budget)) or int(budget) < 1:
        raise ValueError(f"`budget` must be positive; got {budget}.")
    mf = float(min_fraction)
    tol = float(tolerance)
    wt = float(weight)
    nt = float(n_think_tokens)
    if not math.isfinite(nt):
        raise ValueError(f"`n_think_tokens` must be finite; got {n_think_tokens}.")
    if not (math.isfinite(mf) and 0.0 <= mf <= 1.0):
        raise ValueError(f"`min_fraction` must be finite and in [0, 1]; got {min_fraction}.")
    if not (math.isfinite(tol) and tol > 0.0):
        raise ValueError(f"`tolerance` must be finite and positive; got {tolerance}.")
    if not (math.isfinite(wt) and wt >= 0.0):
        raise ValueError(f"`weight` must be finite and non-negative; got {weight}.")
    n = max(0.0, nt)
    lo = mf * float(budget)
    if n < lo:
        return -wt * ((lo - n) / lo) ** 2
    if n > budget:
        return -wt * min(1.0, (n - float(budget)) / (tol * float(budget)))
    return 0.0


def count_think_tokens(
    token_ids: collections.abc.Sequence[int], think_close_ids: collections.abc.Collection[int]
) -> int:
    """Count thinking tokens as the tokens before the first think-close id.

    Args:
        token_ids: Completion token ids.
        think_close_ids: Ids that close a thinking block.

    Returns:
        The index of the first think-close id, or ``len(token_ids)`` when the
        block is never closed (the whole completion was spent thinking).
    """
    close = set(map(int, think_close_ids))
    for index, token in enumerate(token_ids):
        if int(token) in close:
            return index
    return len(token_ids)


RewardCallable = tp.Callable[..., collections.abc.Sequence[float | None]]


def _call_reward(fn: RewardCallable, payload: collections.abc.Mapping[str, tp.Any], n: int) -> list[float | None]:
    """Call a trainer-style reward callable and check its output length."""
    values = list(fn(**filter_kwargs_for_callable(fn, payload)))
    if len(values) != n:
        raise ValueError(
            f"Reward function {getattr(fn, '__name__', fn)!r} returned {len(values)} values for {n} completions."
        )
    out: list[float | None] = []
    for v in values:
        value = None if v is None else float(v)  # float() first so numpy scalars are caught too
        out.append(value if value is not None and math.isfinite(value) else None)
    return out


class RewardShaper(RewardProtocol):
    """Wrap any reward callable with ordering-safe outcome shaping.

    For each completion:

    1. ``base_reward`` scores it; ``None`` (unscorable) propagates as ``None``.
    2. The sample is *correct* when its base score is ``>= correct_threshold``.
    3. Shaping terms from ``shaping_funcs`` (and the optional thinking-budget
       penalty) are combined with :func:`compose_outcome_reward`, so no shaping
       can make an incorrect sample outrank a correct one.
    4. With ``structural`` set, :func:`gate_invalid` caps structurally invalid
       completions at ``min(incorrect_reward, incorrect_ceiling)``, the reward of
       a valid incorrect sample with zero shaping. So an invalid sample never
       outranks a correct one, nor a valid incorrect one whose shaping is
       non-negative; it can only outrank a valid incorrect sample whose own
       negative shaping pushed it lower.

    Non-finite outputs (NaN/inf, including numpy scalars) of any wrapped callable
    are treated like ``None``: unscorable for ``base_reward``, ``0`` for shaping.
    The wrapper copies ``base_reward``'s ``discard_unscorable`` marker, so a base
    that asks the trainer to drop groups with unscorable samples keeps doing so.

    ``base_reward`` and every entry in ``shaping_funcs`` use the trainer's reward
    calling convention (keyword batch payload in, one value per completion out),
    so plain functions and other :class:`RewardProtocol` instances both work.

    Args:
        base_reward: Outcome reward callable.
        shaping_funcs: Additive shaping callables; ``None`` outputs count as ``0``.
        correct_threshold: Base score at or above which a sample is correct.
        correct_reward: Base reward of a correct sample.
        incorrect_ceiling: Cap for incorrect samples (strictly below ``correct_reward``).
        incorrect_reward: Base reward of an incorrect sample.
        structural: Keyword arguments for :func:`structural_validity` (without
            ``token_ids``). Requires the trainer to forward ``completion_ids``.
        think_budget: Keyword arguments for :func:`think_budget_penalty` (without
            ``n_think_tokens``). Thinking tokens are counted with
            :func:`count_think_tokens`, so ``think_close_ids`` is required.
        weight: Weight in the trainer's multi-reward sum.
        name: Metric name; defaults to ``"shaped_<base name>"``.

    Raises:
        ValueError: On an invalid outcome, structural, or thinking-budget configuration.
    """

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
        if not math.isfinite(float(incorrect_reward)):
            raise ValueError(f"`incorrect_reward` must be finite; got {incorrect_reward}.")
        if not math.isfinite(float(correct_threshold)):
            raise ValueError(f"`correct_threshold` must be finite; got {correct_threshold}.")
        if weight is not None and not math.isfinite(float(weight)):
            raise ValueError(f"`weight` must be finite; got {weight}.")
        if structural is not None:
            validate_structural_config(**structural)
        if think_budget is not None:
            if not think_close_ids:
                raise ValueError("`think_budget` needs `think_close_ids` to count thinking tokens.")
            think_budget_penalty(0, **think_budget)  # validates the parameters
        base_name = getattr(base_reward, "__name__", type(base_reward).__name__)
        super().__init__(weight=weight, name=name or f"shaped_{base_name}")
        self.base_reward = base_reward
        # A ``None`` from the base stays ``None`` here, so the base's group-discard policy must carry over too.
        self.discard_unscorable = bool(getattr(base_reward, "discard_unscorable", False))
        self.shaping_funcs = tuple(shaping_funcs)
        self.correct_threshold = float(correct_threshold)
        self.correct_reward = float(correct_reward)
        self.incorrect_ceiling = float(incorrect_ceiling)
        self.incorrect_reward = float(incorrect_reward)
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
        """Score a batch: base reward, shaping, outcome composition, structural gate.

        Args:
            prompts: Per-completion prompts.
            completions: Per-completion outputs.
            completion_ids: Per-completion generated token ids (needed for the
                structural gate and the thinking budget).
            **kwargs: Remaining trainer payload, forwarded to the wrapped callables.

        Returns:
            One shaped reward per completion, ``None`` where the base reward is unscorable.

        Raises:
            ValueError: If token ids are needed but missing, or a callable returns the wrong length.
        """
        n = len(completions)
        payload = {"prompts": prompts, "completions": completions, "completion_ids": completion_ids, **kwargs}
        base = _call_reward(self.base_reward, payload, n)
        shaping = [_call_reward(fn, payload, n) for fn in self.shaping_funcs]
        needs_ids = self.structural is not None or self.think_budget is not None
        if needs_ids and (completion_ids is None or len(completion_ids) != n):
            raise ValueError("RewardShaper needs per-completion `completion_ids` for structural/think-budget rules.")
        out: list[float | None] = []
        for i in range(n):
            if base[i] is None:
                out.append(None)
                continue
            terms = [column[i] for column in shaping]
            if self.think_budget is not None:
                assert completion_ids is not None
                n_think = count_think_tokens(completion_ids[i], self.think_close_ids)
                terms.append(think_budget_penalty(n_think, **self.think_budget))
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
    """Summary statistics emitted by :func:`shape_group_token_efficiency_rewards`.

    Attributes:
        shaped_groups: Number of groups in which at least one correct sample
            received a non-zero efficiency penalty.
        correct_count: Total number of valid correct samples across all groups.
        mean_correct_tokens: Mean non-negative action token count across all
            valid correct samples (``0.0`` when ``correct_count == 0``).
        mean_penalty: Mean applied penalty ``base - shaped`` across all valid
            correct samples (``0.0`` when ``correct_count == 0``).
    """

    shaped_groups: int
    correct_count: int
    mean_correct_tokens: float
    mean_penalty: float


def _validate_positive_int(value: int, name: str) -> int:
    """Validate that ``value`` is a non-boolean integer >= 1."""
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
    """Return whether a row is valid and has a finite base reward."""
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
    """Apply ordering-safe within-group token-efficiency shaping to episode rewards.

    Each contiguous ``group_size`` slice is shaped independently so that:

    1. **Strict outcome ordering is preserved:** every valid correct sample
       (``reward >= pass_threshold``) is floored strictly above the highest valid
       incorrect sample in its group whenever ``min(correct) > max(incorrect)``.
       Incorrect and invalid rows are never modified.
    2. **Hard problems are protected:** the relative within-group conciseness
       penalty only activates when a group has at least ``min_correct_in_group``
       valid correct samples with distinct token counts. A hard prompt solved by
       a single rollout receives zero relative conciseness penalty.
    3. **Optional soft overlong taper:** when ``soft_token_budget`` is set and
       ``overlong_weight > 0``, valid correct rollouts exceeding
       ``soft_token_budget`` incur a bounded linear taper up to
       ``overlong_weight`` at ``max_token_budget``, still clamped above the
       per-group correctness floor.

    Args:
        rewards: Per-episode base outcome rewards.
        valid_mask: Per-episode validity flags or weights (rows with falsy,
            non-positive, or non-finite mask values, or non-finite rewards, are
            treated as invalid and left untouched).
        action_token_counts: Per-episode total action token counts (for example
            summed across primary and prior compaction segments). Negative finite
            counts are clamped to ``0.0``; invalid rows' counts are ignored.
        group_size: Number of rollouts per prompt group (must be ``>= 1``).
        weight: Maximum relative conciseness penalty applied to the longest
            correct rollout in a group (``0.0`` disables relative shaping).
        pass_threshold: Base reward threshold separating correct
            (``>= pass_threshold``) from incorrect (``< pass_threshold``) rows.
        min_correct_in_group: Minimum valid correct samples in a group required
            before applying relative conciseness shaping (must be ``>= 1``).
        soft_token_budget: Optional token count above which the soft overlong
            taper starts (must be ``>= 1`` when given).
        max_token_budget: Optional token count at which the overlong taper
            saturates at ``overlong_weight`` (must be ``> soft_token_budget``
            when both are given; defaults to
            ``max(soft_token_budget + 1, int(round(soft_token_budget * 1.5)))``).
        overlong_weight: Maximum overlong taper penalty applied to correct
            rollouts exceeding ``soft_token_budget`` (must be ``>= 0.0``).

    Returns:
        Tuple ``(shaped_rewards, stats)`` where ``shaped_rewards`` is a new
        ``list[float]`` aligned with ``rewards`` and ``stats`` is a
        :class:`TokenEfficiencyStats` summary.

    Raises:
        ValueError: On mismatched sequence lengths, non-positive integer bounds,
            non-finite or negative weights, invalid budget bounds, or non-finite
            token counts on valid correct rows.
    """
    rewards_raw = list(rewards)
    valid_raw = list(valid_mask)
    counts_raw = list(action_token_counts)
    n = len(rewards_raw)
    if not (n == len(valid_raw) == len(counts_raw)):
        raise ValueError(
            "Input sequences must have matching lengths; got "
            f"rewards={len(rewards_raw)}, valid_mask={len(valid_raw)}, action_token_counts={len(counts_raw)}."
        )

    gs = _validate_positive_int(group_size, "group_size")
    min_correct = _validate_positive_int(min_correct_in_group, "min_correct_in_group")

    wt = float(weight)
    if not (math.isfinite(wt) and wt >= 0.0):
        raise ValueError(f"`weight` must be finite and non-negative; got {weight}.")
    owt = float(overlong_weight)
    if not (math.isfinite(owt) and owt >= 0.0):
        raise ValueError(f"`overlong_weight` must be finite and non-negative; got {overlong_weight}.")
    if not math.isfinite(wt + owt):
        raise ValueError(
            f"`weight + overlong_weight` must be finite; got weight={weight}, overlong_weight={overlong_weight}."
        )

    thr = float(pass_threshold)
    if not math.isfinite(thr):
        raise ValueError(f"`pass_threshold` must be finite; got {pass_threshold}.")

    soft_budget: int | None = None
    if soft_token_budget is not None:
        soft_budget = _validate_positive_int(soft_token_budget, "soft_token_budget")

    resolved_max_budget: int | None = None
    if max_token_budget is not None:
        resolved_max_budget = _validate_positive_int(max_token_budget, "max_token_budget")
        if soft_budget is not None and resolved_max_budget <= soft_budget:
            raise ValueError(
                f"`max_token_budget` ({resolved_max_budget}) must be strictly greater than "
                f"`soft_token_budget` ({soft_budget})."
            )
    elif soft_budget is not None:
        resolved_max_budget = max(soft_budget + 1, round(soft_budget * 1.5))

    shaped = [float(r) for r in rewards_raw]

    total_correct = 0
    correct_tokens_all: list[float] = []
    penalties_all: list[float] = []
    shaped_groups = 0

    if wt == 0.0 and owt == 0.0:
        for i in range(n):
            r_val = shaped[i]
            if _is_efficiency_row_valid(valid_raw[i], r_val) and r_val >= thr:
                tok_val = float(counts_raw[i])
                if not math.isfinite(tok_val):
                    raise ValueError(
                        f"`action_token_counts[{i}]` must be finite on valid correct rows; got {counts_raw[i]}."
                    )
                total_correct += 1
                correct_tokens_all.append(max(0.0, tok_val))
        mean_toks = math.fsum(correct_tokens_all) / total_correct if total_correct > 0 else 0.0
        return shaped, TokenEfficiencyStats(
            shaped_groups=0,
            correct_count=total_correct,
            mean_correct_tokens=mean_toks,
            mean_penalty=0.0,
        )

    over_span = (
        max(1.0, float(resolved_max_budget - soft_budget))
        if (soft_budget is not None and resolved_max_budget is not None)
        else 1.0
    )

    for start in range(0, n, gs):
        end = min(start + gs, n)
        correct_indices: list[int] = []
        incorrect_indices: list[int] = []
        for i in range(start, end):
            r_val = shaped[i]
            if not _is_efficiency_row_valid(valid_raw[i], r_val):
                continue
            if r_val >= thr:
                correct_indices.append(i)
            else:
                incorrect_indices.append(i)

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

        min_correct_base = min(shaped[i] for i in correct_indices)
        if incorrect_indices:
            max_incorrect = max(shaped[i] for i in incorrect_indices)
            half_gap = 0.5 * (min_correct_base - max_incorrect)
            if math.isfinite(half_gap):
                group_floor = max_incorrect + half_gap
            else:
                group_floor = 0.5 * max_incorrect + 0.5 * min_correct_base
            # Guarantee strict ordering max_incorrect < group_floor <= min_correct_base even for adjacent IEEE-754 floats.
            group_floor = min(group_floor, min_correct_base)
            if min_correct_base > max_incorrect and group_floor <= max_incorrect:
                group_floor = min_correct_base
        else:
            group_floor = min_correct_base - (wt + owt)

        l_min = min(toks)
        l_max = max(toks)
        apply_rel = wt > 0.0 and len(correct_indices) >= min_correct and l_max > l_min
        rel_span = l_max - l_min if apply_rel else 1.0

        group_had_penalty = False
        for i, tok_i in zip(correct_indices, toks, strict=True):
            base_i = shaped[i]
            if apply_rel:
                frac = min(1.0, max(0.0, (tok_i - l_min) / rel_span))
                rel_pen = wt * frac
            else:
                rel_pen = 0.0

            if soft_budget is not None and owt > 0.0 and tok_i > soft_budget:
                over_pen = owt * min(1.0, (tok_i - float(soft_budget)) / over_span)
            else:
                over_pen = 0.0

            total_pen = rel_pen + over_pen
            new_val = min(max(base_i - total_pen, group_floor), base_i)
            shaped[i] = new_val
            applied_pen = base_i - new_val
            penalties_all.append(applied_pen)
            if applied_pen > 0.0:
                group_had_penalty = True

        if group_had_penalty:
            shaped_groups += 1

    mean_toks = math.fsum(correct_tokens_all) / total_correct if total_correct > 0 else 0.0
    mean_pen = math.fsum(penalties_all) / total_correct if total_correct > 0 else 0.0
    return shaped, TokenEfficiencyStats(
        shaped_groups=shaped_groups,
        correct_count=total_correct,
        mean_correct_tokens=mean_toks,
        mean_penalty=mean_pen,
    )
