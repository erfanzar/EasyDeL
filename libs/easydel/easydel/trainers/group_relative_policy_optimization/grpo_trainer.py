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
"""Group Relative Policy Optimization (GRPO) trainer.

GRPO -- DeepSeek (2024) -- replaces the PPO critic with a group-
relative advantage: rewards are mean-centred (and optionally
standardised) within each prompt group of online rollouts.  This
trainer drives the online generation pipeline, calls the registered
reward functions / models, computes reference log-probabilities for
the KL penalty, and dispatches to the JIT-compiled GRPO step.
"""

from __future__ import annotations

import collections.abc
import contextlib
import inspect
import json
import pickle
import typing as tp
import weakref
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import numpy as np
import spectrax as spx
from eformer.paths import UniversalPath, ePath, is_remote_path
from jax import numpy as jnp
from jax.experimental import multihost_utils
from jax.sharding import NamedSharding
from spectrax import with_sharding_constraint
from transformers import AutoTokenizer

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.mixins.looping import bypass_loop_core
from easydel.infra.sharding import replicated_named_sharding
from easydel.infra.utils import ProcessingClassType
from easydel.utils import Registry
from easydel.utils.helpers import (  # pyright: ignore[reportPrivateLocalImportUsage]
    capture_time,
    get_logger,
)

from .._shared import copy_frozen_policy, drop_optimizer_state, polyak_update_reference_graphstate
from .._shared.environment import ToolEnvWrapper, create_tool_call_parser
from .._shared.esurge_generation import clamp_new_tokens_to_bound, generation_length_bound
from .._shared.off_policy import check_startup_behavior_parity
from .._shared.reward_scores import reward_scores
from .._shared.rollout_consistency import check_reward_rows, match_array_sharding
from .._shared.tools import function_to_json, make_tool
from ..async_rollout_mixin import AsyncRolloutMixin
from ..base_trainer import BaseTrainer, GenerationResults
from ..metrics import _host_mean_float, _host_scalar_float
from ..model_loading import disable_state_dropout, reject_string_model_id
from ..prompt_transforms import GRPOPreprocessTransform
from ..prompt_utils import apply_chat_template
from ..reward_protocol import RewardProtocol
from ..trainer.trainer import Trainer
from ..trainer_protocol import TrainerConfigureFunctionOutput
from ..training_configurations import MetricsType
from ..training_utils import (
    compile_trainer_step,
    extract_generation_model_kwargs,
    filter_kwargs_for_callable,
    infer_prompt_batch_axis,
    normalize_generation_model_kwargs,
    repeat_prompt_aligned_model_kwargs,
    resolve_straight_through_emulator,
    sanitize_model_call_kwargs,
    slice_prompt_aligned_model_kwargs,
    strip_prompt_only_scoring_model_kwargs,
    validate_prompt_aligned_generation_model_kwargs,
)
from ._fn import (
    get_per_token_logps,
    get_per_token_logps_and_sn_bridge_shadows,
    get_per_token_logps_and_topk,
    grpo_step,
)
from .grpo_config import GRPOConfig

if tp.TYPE_CHECKING:
    from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]

    from easydel.data.core.protocols import ShardedDataSource

logger = get_logger(__name__)
RewardFunc = EasyDeLBaseModule | EasyDeLState | RewardProtocol | tp.Callable[[list, list], list[float]]


class _ToolLike(tp.Protocol):
    """Protocol for executable tools used by GRPO environment feedback.

    A tool must expose a stable name, a chat-template schema, and an execution
    method that accepts the serialized arguments emitted by the model. This is
    intentionally structural so native tool objects, agentic-moshpit tools, and
    local adapters can all be consumed without inheritance.
    """

    @property
    def name(self) -> str:
        """Return the externally visible tool name.

        The name is used both when rendering tool schemas into prompts and when
        matching model-emitted tool calls back to an executable implementation.
        """
        ...

    @property
    def chat_schema(self) -> dict[str, object]:
        """Return a serializable function schema for chat-template rendering.

        The schema should describe the callable name, description, and argument
        shape in the format expected by the tokenizer or processor chat
        template.
        """
        ...

    def execute(self, arguments: str) -> str:
        """Execute the tool with serialized model-provided arguments.

        Implementations are expected to parse the argument string according to
        their own schema and return a text observation that can be appended to
        the dialogue for another generation turn.
        """
        ...


class _CallableToolAdapter:
    """Adapt a plain Python callable to the GRPO executable-tool protocol.

    The adapter derives a chat schema from the callable signature and maps
    JSON object arguments to keyword arguments. Non-object arguments are passed
    to the first positional parameter when one exists, matching the simple
    single-input tool style used by agentic rollouts.
    """

    def __init__(self, func: tp.Callable[..., object]):
        self._func = func

    @property
    def name(self) -> str:
        """Return the callable name exposed to chat-template tool schemas.

        The function ``__name__`` is preferred for stable prompt rendering; a
        class name fallback keeps callable instances usable.
        """
        return getattr(self._func, "__name__", type(self._func).__name__)

    @property
    def chat_schema(self) -> dict[str, object]:
        """Return an OpenAI-style function schema for the wrapped callable.

        The schema is generated from the Python signature so callables can be
        passed directly to GRPO without manually creating tool dictionaries.
        """
        return function_to_json(self._func)["function"]

    def execute(self, arguments: str) -> str:
        """Parse tool-call arguments and execute the wrapped callable.

        JSON objects are expanded as keyword arguments. Other payloads are
        treated as a single value for the callable's first parameter, and the
        result is stringified for use as a model-visible observation.
        """
        try:
            parsed = json.loads(arguments)
        except (TypeError, json.JSONDecodeError):
            parsed = arguments
        if isinstance(parsed, dict):
            result = self._func(**parsed)
        else:
            parameters = inspect.signature(self._func).parameters
            first_param = next(iter(parameters), None)
            result = self._func(**{first_param: parsed}) if first_param is not None else self._func()
        return str(result)


def _clip_rewards_if_configured(rewards: jax.Array, arguments: GRPOConfig) -> jax.Array:
    """Apply symmetric reward clipping when the GRPO config requests it.

    ``reward_clip_range=None`` leaves rewards unchanged. Otherwise each reward
    is clipped into ``[-reward_clip_range, reward_clip_range]`` before grouped
    advantage normalization, matching TRL-style reward clipping semantics.
    """
    reward_clip_range = getattr(arguments, "reward_clip_range", None)
    if reward_clip_range is None:
        return rewards
    return jnp.clip(rewards, -reward_clip_range, reward_clip_range)


def _unscorable_group_rows(
    rewards_per_func: jax.Array,
    generation_factor: int,
    discard_columns: np.ndarray | jax.Array | None = None,
) -> jax.Array:
    """Flag every row of a prompt group that holds an unscorable (NaN / ``None``) reward.

    Args:
        rewards_per_func: Rewards ``[completions, reward_funcs]``; ``None`` rewards arrive as NaN.
        generation_factor: Completions per prompt group.
        discard_columns: Optional boolean ``[reward_funcs]``; only NaNs in ``True`` columns
            count. ``None`` counts every column.

    Returns:
        Boolean ``[completions]``; ``True`` for all rows of a group in which any reward function
        failed to score any sample.
    """
    nan = jnp.isnan(rewards_per_func)
    if discard_columns is not None:
        nan = nan & match_array_sharding(rewards_per_func, np.asarray(discard_columns, dtype=bool))[None, :]
    row_bad = jnp.any(nan, axis=-1)
    group_bad = jnp.any(row_bad.reshape(-1, generation_factor), axis=-1)
    return jnp.repeat(group_bad, generation_factor, axis=0)


def _feedback_unscorable(result: object | None) -> bool:
    """Whether an environment ``reset``/``step`` result carries no usable reward.

    Applies :func:`easydel.environments.auto.is_unscorable` (``info["discard"]`` or
    ``info["env_error"]``) to any result object exposing an ``info`` mapping; ``None`` and results
    without ``info`` are scorable.
    """
    if result is None:
        return False
    info = getattr(result, "info", None)
    if not isinstance(info, dict):
        return False
    from easydel.environments.auto import is_unscorable  # lazy: environments imports trainer modules

    return is_unscorable(result)  # type: ignore[arg-type]


def _resolve_discard_columns(
    discard_unscorable_groups: bool | None,
    reward_funcs: tp.Sequence[object],
    num_columns: int,
) -> np.ndarray | None:
    """Return which reward columns drop their prompt group on a ``None`` (NaN) reward.

    Args:
        discard_unscorable_groups: The ``GRPOConfig`` policy. ``True`` marks every column,
            ``False`` none, ``None`` (default) only the columns whose reward function sets
            ``discard_unscorable = True``.
        reward_funcs: The trainer's reward functions, one per leading column.
        num_columns: Total reward columns; columns beyond ``reward_funcs`` are the
            environment-feedback reward, which opts in under the ``None`` policy.

    Returns:
        Boolean ``[num_columns]`` or ``None`` when no column can discard a group.
    """
    if discard_unscorable_groups is False:
        return None
    if discard_unscorable_groups is True:
        return np.ones((num_columns,), dtype=bool)
    marked = [bool(getattr(func, "discard_unscorable", False)) for func in reward_funcs]
    marked = (marked + [True] * num_columns)[:num_columns]
    columns = np.asarray(marked, dtype=bool)
    return columns if columns.any() else None


def _apply_discarded_groups(
    model_batch: dict[str, jax.Array],
    discarded_rows: jax.Array,
    generation_factor: int,
) -> tuple[dict[str, jax.Array], dict[str, float]]:
    """Drop discarded groups from the loss: zero their advantages, completion-mask rows and weights.

    ``num_items_in_batch`` is recomputed from the masked completion mask so token-count
    normalisers exclude the discarded tokens. When any group is discarded, the discarded rows'
    ``difficulty_weights`` are zeroed (created as ones first when absent) so the sequence-count
    normalisers (``grpo``/``gmpo``/``sapo``/``dr_grpo``/``luspo``) exclude them too. With nothing
    discarded the batch structure is unchanged.

    Returns:
        ``(model_batch, metrics)`` with ``rewards/discarded_groups`` and
        ``rewards/discarded_group_fraction``.
    """
    model_batch = dict(model_batch)
    keep = ~discarded_rows
    completion_mask = model_batch["completion_mask"]
    model_batch["completion_mask"] = completion_mask * keep[:, None].astype(completion_mask.dtype)
    advantages = model_batch["advantages"]
    model_batch["advantages"] = jnp.where(keep.reshape((-1,) + (1,) * (advantages.ndim - 1)), advantages, 0.0)
    model_batch["num_items_in_batch"] = jnp.sum(model_batch["completion_mask"])
    groups = discarded_rows.reshape(-1, max(int(generation_factor), 1))[:, 0]
    num_discarded = int(jax.device_get(jnp.sum(groups)))
    if num_discarded > 0:
        weights = model_batch.get("difficulty_weights")
        if weights is None:
            weights = jnp.ones_like(keep, dtype=jnp.float32)
        keep_w = keep.reshape((-1,) + (1,) * (weights.ndim - 1)).astype(weights.dtype)
        model_batch["difficulty_weights"] = weights * keep_w
    return model_batch, {
        "rewards/discarded_groups": num_discarded,
        "rewards/discarded_group_fraction": num_discarded / max(int(groups.shape[0]), 1),
    }


def _leave_one_out_group_baseline(grouped: jax.Array, *, axis: int) -> tuple[jax.Array, jax.Array]:
    """Compute NaN-aware leave-one-out group baseline and centered advantages.

    Divides each sibling's leave-one-out sum by the actual count of finite
    siblings rather than ``generation_factor - 1``, preventing NaN siblings from
    biasing the baseline or producing NaN advantages. Invalid and singleton rows
    (fewer than two finite siblings in the group) emit ``NaN`` in ``centered`` so
    downstream batch whitening (``nanmean``/``nanstd``) excludes them rather than
    treating them as artificial zero observations.
    """
    valid_mask = ~jnp.isnan(grouped)
    valid_f = valid_mask.astype(grouped.dtype)
    valid_count = jnp.sum(valid_f, axis=axis, keepdims=True)
    safe_vals = jnp.where(valid_mask, grouped, 0.0)
    other_sum = jnp.sum(safe_vals, axis=axis, keepdims=True) - safe_vals
    other_count = valid_count - valid_f
    baseline = jnp.where(other_count > 0, other_sum / jnp.maximum(other_count, 1.0), safe_vals)
    centered = jnp.where(valid_mask & (other_count > 0), grouped - baseline, jnp.nan)
    return baseline, centered


def _raw_weighted_rewards(
    *,
    rewards_per_func: jax.Array,
    reward_weights: jax.Array,
    generation_factor: int,
    arguments: GRPOConfig,
    discard_columns: np.ndarray | None = None,
) -> jax.Array:
    """Compute un-centered weighted scalar rewards for honest logging across aggregation modes."""
    policy = getattr(arguments, "discard_unscorable_groups", None)
    if policy is False:
        discard_columns = None
    elif discard_columns is None and policy is True:
        discard_columns = np.ones((rewards_per_func.shape[-1],), dtype=bool)
    discarded_rows = (
        _unscorable_group_rows(rewards_per_func, generation_factor, discard_columns)
        if discard_columns is not None and bool(np.any(discard_columns))
        else None
    )
    aligned_weights = match_array_sharding(rewards_per_func, reward_weights, dtype=rewards_per_func.dtype)
    rewards = jnp.nansum(rewards_per_func * aligned_weights[None, :], axis=1)
    rewards = _clip_rewards_if_configured(rewards, arguments)
    if discarded_rows is not None:
        rewards = jnp.where(discarded_rows, jnp.nan, rewards)
    return rewards


def _compute_rewards_and_advantages(
    *,
    rewards_per_func: jax.Array,
    reward_weights: jax.Array,
    generation_factor: int,
    scale_rewards: str,
    multi_objective_aggregation: str,
    arguments: GRPOConfig,
    group_reduction: str = "mean",
    discard_columns: np.ndarray | None = None,
    advantage_valid_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Aggregate reward-function outputs and compute grouped advantages.

    Returns the scalar reward per completion, normalized advantages, per-group
    (or batch) reward standard deviations, and per-group zero-variance flags
    used by the GRPO loss and logging path.

    ``group_reduction`` selects how the per-group baseline subtracted from the
    rewards is reduced over the ``num_generations`` completions: ``"mean"``
    (the classic GRPO baseline) or ``"sum"``.  It applies to the ``group_mean``
    advantage estimator only; ``leave_one_out`` keeps its own RLOO baseline.

    ``scale_rewards`` selects the advantage scaling:

    * ``"group"``: ``A / (std_group(r) + eps)``,
    * ``"batch"``: ``A / (std_batch(r) + eps)`` (raw rewards, including between-group variance),
    * ``"batch_advantage"``: ``(A - mean_batch(A)) / (std_batch(A) + eps)`` over the group-centred
      advantages ``A = r - baseline``, so only within-group variance sets the scale,
    * ``"none"``: no scaling.

    Discard protocol: a NaN reward (a reward function returned ``None``) in a *discarding* column
    marks its whole prompt group as unscorable. Those rows get a NaN aggregated reward, are ignored
    by every mean/std statistic, and receive a zero advantage. NaNs in other columns keep the
    nan-aware aggregation (``nansum``/``nanmean``). ``discard_columns`` (boolean per column, see
    :func:`_resolve_discard_columns`) selects the discarding columns; when omitted, every column
    discards iff ``arguments.discard_unscorable_groups is True``. ``discard_unscorable_groups=False``
    always disables discarding.
    """
    if scale_rewards not in ("batch", "batch_advantage", "group", "none"):
        raise ValueError(
            f"Invalid value for scale_rewards: {scale_rewards}. Must be 'batch', 'batch_advantage', 'group', or 'none'."
        )
    advantage_estimator = getattr(arguments, "advantage_estimator", "group_mean")
    policy = getattr(arguments, "discard_unscorable_groups", None)
    if policy is False:
        discard_columns = None
    elif discard_columns is None and policy is True:
        discard_columns = np.ones((rewards_per_func.shape[-1],), dtype=bool)
    discarded_rows = (
        _unscorable_group_rows(rewards_per_func, generation_factor, discard_columns)
        if discard_columns is not None and bool(np.any(discard_columns))
        else None
    )
    aligned_weights = match_array_sharding(rewards_per_func, reward_weights, dtype=rewards_per_func.dtype)
    adv_valid_bool = (
        match_array_sharding(rewards_per_func, advantage_valid_mask, dtype=jnp.bool_)
        if advantage_valid_mask is not None
        else None
    )
    if multi_objective_aggregation == "sum_then_normalize":
        rewards = jnp.nansum(rewards_per_func * aligned_weights[None, :], axis=1)
        rewards = _clip_rewards_if_configured(rewards, arguments)
        if discarded_rows is not None:
            rewards = jnp.where(discarded_rows, jnp.nan, rewards)
        adv_rewards = jnp.where(adv_valid_bool, rewards, jnp.nan) if adv_valid_bool is not None else rewards
        grouped_rewards = adv_rewards.reshape(-1, generation_factor)
        valid_per_group = jnp.sum(~jnp.isnan(grouped_rewards), axis=-1)
        group_std = jnp.nanstd(grouped_rewards, axis=-1)
        has_group_contrast = valid_per_group >= 2
        row_has_contrast = has_group_contrast.repeat(generation_factor, axis=0)
        is_std_zero = ((~has_group_contrast) | jnp.isnan(group_std) | jnp.isclose(group_std, 0.0)).repeat(
            generation_factor, axis=0
        )

        if advantage_estimator == "leave_one_out":
            if generation_factor <= 1:
                raise ValueError("RLOO leave-one-out advantages require `num_generations > 1`.")
            _, centered = _leave_one_out_group_baseline(grouped_rewards, axis=-1)
            advantages = centered.reshape(-1)
        else:
            if group_reduction == "sum":
                grouped_baseline = jnp.nansum(grouped_rewards, axis=-1)
            else:
                grouped_baseline = jnp.nanmean(grouped_rewards, axis=-1)
            advantages = adv_rewards - grouped_baseline.repeat(generation_factor, axis=0)
            if group_reduction != "sum":
                # Singleton valid groups (e.g. 1 non-truncated row + G-1 truncated rows) have no
                # sibling contrast; keep them NaN so batch whitening does not treat them as 0.0 samples.
                advantages = jnp.where(row_has_contrast, advantages, jnp.nan)

        if scale_rewards in ("group", "none"):
            std_rewards = group_std.repeat(generation_factor, axis=0)
        elif scale_rewards == "batch":
            batch_adv_rewards = (
                jnp.where(row_has_contrast, adv_rewards, jnp.nan) if group_reduction != "sum" else adv_rewards
            )
            std_rewards = jnp.broadcast_to(jnp.nanstd(batch_adv_rewards), advantages.shape)
        elif scale_rewards == "batch_advantage":
            std_rewards = jnp.broadcast_to(jnp.nanstd(advantages), advantages.shape)
            advantages = advantages - jnp.nanmean(advantages)
            if group_reduction != "sum":
                advantages = jnp.where(is_std_zero, 0.0, advantages)
        else:
            raise ValueError(
                f"Invalid value for scale_rewards: {scale_rewards}. "
                "Must be 'batch', 'batch_advantage', 'group', or 'none'."
            )
        if scale_rewards != "none":
            advantages = advantages / (std_rewards + 1e-4)
        out_std = (
            jnp.where(discarded_rows, jnp.nan, jnp.nan_to_num(std_rewards))
            if (discarded_rows is not None and scale_rewards in ("group", "none"))
            else jnp.nan_to_num(std_rewards)
        )
        return rewards, jnp.nan_to_num(advantages), out_std, is_std_zero

    if multi_objective_aggregation == "normalize_then_sum":
        if discarded_rows is not None:
            rewards_per_func = jnp.where(discarded_rows[:, None], jnp.nan, rewards_per_func)
        adv_rewards_per_func = (
            jnp.where(adv_valid_bool[:, None], rewards_per_func, jnp.nan)
            if adv_valid_bool is not None
            else rewards_per_func
        )
        grouped = adv_rewards_per_func.reshape(-1, generation_factor, rewards_per_func.shape[-1])
        valid_per_col = jnp.sum(~jnp.isnan(grouped), axis=1, keepdims=True)
        if advantage_estimator == "leave_one_out":
            if generation_factor <= 1:
                raise ValueError("RLOO leave-one-out advantages require `num_generations > 1`.")
            _, centered_per_reward = _leave_one_out_group_baseline(grouped, axis=1)
        elif group_reduction == "sum":
            centered_per_reward = grouped - jnp.nansum(grouped, axis=1, keepdims=True)
        else:
            centered_per_reward = grouped - jnp.nanmean(grouped, axis=1, keepdims=True)
            centered_per_reward = jnp.where(valid_per_col >= 2, centered_per_reward, jnp.nan)
        std_per_reward = jnp.nanstd(grouped, axis=1, keepdims=True)
        if scale_rewards == "none":
            normalized_per_reward = centered_per_reward
        else:
            normalized_per_reward = centered_per_reward / (std_per_reward + 1e-4)
        normalized_per_reward = normalized_per_reward.reshape(-1, rewards_per_func.shape[-1])
        weighted_norm = normalized_per_reward * aligned_weights[None, :]
        row_has_finite = jnp.any(~jnp.isnan(weighted_norm), axis=1)
        rewards = jnp.where(row_has_finite, jnp.nansum(weighted_norm, axis=1), jnp.nan)
        rewards = _clip_rewards_if_configured(rewards, arguments)
        if discarded_rows is not None:
            rewards = jnp.where(discarded_rows, jnp.nan, rewards)
        if adv_valid_bool is not None:
            rewards = jnp.where(adv_valid_bool, rewards, jnp.nan)
        grouped_summed = rewards.reshape(-1, generation_factor)
        valid_in_group = jnp.sum(~jnp.isnan(grouped_summed), axis=-1)
        group_std = jnp.nanstd(grouped_summed, axis=-1)
        is_std_zero = ((valid_in_group < 2) | jnp.isnan(group_std) | jnp.isclose(group_std, 0.0)).repeat(
            generation_factor, axis=0
        )
        std_rewards = jnp.broadcast_to(jnp.nanstd(rewards), rewards.shape)
        if scale_rewards == "none":
            advantages = rewards - jnp.nanmean(rewards)
        else:
            advantages = (rewards - jnp.nanmean(rewards)) / (std_rewards + 1e-4)
        if group_reduction != "sum":
            advantages = jnp.where(is_std_zero, 0.0, advantages)
        return rewards, jnp.nan_to_num(advantages), jnp.nan_to_num(std_rewards), is_std_zero

    raise ValueError(
        "Invalid multi_objective_aggregation: "
        f"{multi_objective_aggregation}. Must be 'sum_then_normalize' or 'normalize_then_sum'."
    )


_COMPLETION_ALIGNED_BATCH_KEYS = (
    "completion_ids",
    "completion_mask",
    "completion_attention_mask",
    "ref_per_token_logps",
    "old_per_token_logps",
    "sampling_per_token_logps",
    "importance_sampling_ratio",
    "sampling_topk_indices",
    "sampling_topk_logps",
    "sn_bridge_shadow_ids",
    "sn_bridge_shadow_deltas",
    "difficulty_weights",
    "behavior_per_token_logps",
)
"""GRPO model-batch keys holding one row per completion (swapped row-wise by dynamic sampling)."""


@dataclass(slots=True)
class _SamplingPass:
    """One set of retries, isolated from evaluation and background rollout workers."""

    trainer: GRPOTrainer
    holds_runtime: bool = False


_SAMPLING_PASS: ContextVar[_SamplingPass | None] = ContextVar("grpo_sampling_pass", default=None)


class _ScoredRollout(tp.NamedTuple):
    """One generated and scored GRPO batch before batch-reuse buffering.

    Attributes:
        model_batch: Batch consumed by ``grpo_step``.
        metrics: Host-side rollout metrics.
        rewards_per_func: Gathered rewards, shape ``[completions, reward_funcs]``.
        reward_weights: Weights used to aggregate ``rewards_per_func``.
    """

    model_batch: dict[str, jax.Array]
    metrics: dict[str, float | int | str]
    rewards_per_func: jax.Array
    reward_weights: jax.Array


def _zero_variance_groups(
    *,
    rewards_per_func: jax.Array,
    reward_weights: jax.Array,
    generation_factor: int,
    multi_objective_aggregation: str,
    arguments: GRPOConfig,
    scale_rewards: str | None = None,
    group_reduction: str = "mean",
    discard_columns: np.ndarray | None = None,
    advantage_valid_mask: jax.Array | None = None,
) -> np.ndarray:
    """Flag prompt groups whose advantage-eligible reward has zero variance (DAPO filter).

    Uses the exact same normalization, discard, and ``advantage_valid_mask`` rules as
    :func:`_compute_rewards_and_advantages`, so a group is flagged precisely when it
    would contribute zero policy advantage (including ``pass_vs_trunc_ONLY`` groups
    under ``exclude_truncated_from_advantage=True`` and per-reward normalized sums
    under ``normalize_then_sum``).

    Args:
        rewards_per_func: Rewards of shape ``[completions, reward_funcs]``.
        reward_weights: Per-function weights.
        generation_factor: Completions per prompt group.
        multi_objective_aggregation: ``"sum_then_normalize"`` or ``"normalize_then_sum"``.
        arguments: GRPO config (reward clipping / advantage estimator).
        scale_rewards: Advantage scaling mode. Defaults to ``"group"`` (preserving
            per-reward normalization under ``normalize_then_sum``).
        group_reduction: Per-group baseline reduction (``"mean"`` or ``"sum"``).
        discard_columns: Optional boolean mask of discarding reward columns.
        advantage_valid_mask: Optional per-completion boolean mask excluding
            truncated rows from advantage contrast computation.

    Returns:
        Host boolean array of shape ``[groups]``.
    """
    resolved_scale = scale_rewards if scale_rewards is not None else getattr(arguments, "scale_rewards", "group")
    if resolved_scale is True:
        resolved_scale = "group"
    elif resolved_scale is False:
        resolved_scale = "none"
    _, _, _, is_std_zero = _compute_rewards_and_advantages(
        rewards_per_func=rewards_per_func,
        reward_weights=reward_weights,
        generation_factor=generation_factor,
        scale_rewards=str(resolved_scale),
        multi_objective_aggregation=multi_objective_aggregation,
        arguments=arguments,
        group_reduction=group_reduction,
        discard_columns=discard_columns,
        advantage_valid_mask=advantage_valid_mask,
    )
    return np.array(jax.device_get(is_std_zero.reshape(-1, generation_factor)[:, 0]), dtype=bool, copy=True)


def _pad_array_along_axis(
    array: jax.Array,
    *,
    axis: int,
    target_size: int,
    pad_value: int | float,
    side: tp.Literal["left", "right"],
) -> jax.Array:
    """Pad ``array`` on ``side`` along ``axis`` up to ``target_size``."""
    pad_len = int(target_size) - int(array.shape[axis])
    if pad_len <= 0:
        return array
    pad_width = [(0, 0)] * array.ndim
    pad_width[axis] = (pad_len, 0) if side == "left" else (0, pad_len)
    const_val = match_array_sharding(array, np.asarray(pad_value, dtype=array.dtype))
    return jnp.pad(array, pad_width, constant_values=const_val)


def _align_dynamic_sampling_batches(
    target_batch: dict[str, jax.Array],
    cand_batch: dict[str, jax.Array],
    *,
    pad_token_id: int,
    align_prompts: bool,
    sequence_importance_sampling: bool = False,
) -> tuple[dict[str, jax.Array], dict[str, jax.Array]]:
    """Align completion (and optionally prompt) sequence widths between two GRPO batches."""
    target_batch = dict(target_batch)
    cand_batch = dict(cand_batch)
    t_comp_w = int(target_batch["completion_ids"].shape[1])
    c_comp_w = int(cand_batch["completion_ids"].shape[1])
    if t_comp_w != c_comp_w:
        max_comp_w = max(t_comp_w, c_comp_w)
        t_is = target_batch.get("importance_sampling_ratio")
        c_is = cand_batch.get("importance_sampling_ratio")
        skip_seq_is = sequence_importance_sampling or (
            t_is is not None
            and c_is is not None
            and hasattr(t_is, "ndim")
            and hasattr(c_is, "ndim")
            and t_is.ndim >= 2
            and c_is.ndim >= 2
            and int(t_is.shape[1]) == 1
            and int(c_is.shape[1]) == 1
        )
        for batch_dict, cur_w in ((target_batch, t_comp_w), (cand_batch, c_comp_w)):
            if cur_w >= max_comp_w:
                continue
            for key in (*_COMPLETION_ALIGNED_BATCH_KEYS, "_papo_reward_delta"):
                if key == "importance_sampling_ratio" and skip_seq_is:
                    continue
                val = batch_dict.get(key)
                if val is None or not hasattr(val, "ndim") or val.ndim < 2 or int(val.shape[1]) != cur_w:
                    continue
                if key == "completion_ids":
                    pad_val: int | float = pad_token_id
                elif key == "importance_sampling_ratio":
                    pad_val = 1.0
                else:
                    pad_val = 0
                batch_dict[key] = _pad_array_along_axis(
                    val, axis=1, target_size=max_comp_w, pad_value=pad_val, side="right"
                )
    if align_prompts:
        t_prompt_w = int(target_batch["prompt_ids"].shape[1])
        c_prompt_w = int(cand_batch["prompt_ids"].shape[1])
        if t_prompt_w != c_prompt_w:
            max_prompt_w = max(t_prompt_w, c_prompt_w)
            for batch_dict, cur_w in ((target_batch, t_prompt_w), (cand_batch, c_prompt_w)):
                if cur_w >= max_prompt_w:
                    continue
                batch_dict["prompt_ids"] = _pad_array_along_axis(
                    batch_dict["prompt_ids"], axis=1, target_size=max_prompt_w, pad_value=pad_token_id, side="left"
                )
                batch_dict["prompt_mask"] = _pad_array_along_axis(
                    batch_dict["prompt_mask"], axis=1, target_size=max_prompt_w, pad_value=0, side="left"
                )
    return target_batch, cand_batch


def _replace_indexed_axis_slots(
    current: jax.Array,
    replacement: jax.Array,
    *,
    axis: int,
    dst_indices: np.ndarray,
    src_indices: np.ndarray,
) -> jax.Array:
    """Copy ``replacement[src_indices]`` into ``current[dst_indices]`` along ``axis``."""
    src = match_array_sharding(replacement, np.asarray(src_indices, dtype=np.int32))
    dst = match_array_sharding(current, np.asarray(dst_indices, dtype=np.int32))
    gathered = jnp.take(replacement, src, axis=axis)
    idx = [slice(None)] * current.ndim
    idx[axis] = dst
    return current.at[tuple(idx)].set(gathered)


def _fileaf(x):
    """``is_leaf`` predicate that stops at JAX arrays.

    Args:
        x: Pytree leaf candidate.

    Returns:
        ``True`` when ``x`` is a JAX array.
    """
    return isinstance(x, jax.Array)


def delete_tree(pytree):
    """Eagerly free every JAX-array leaf inside ``pytree``.

    Used after a generation pass to release on-device buffers before
    the next compiled step allocates new ones.

    Args:
        pytree: A pytree mixing JAX arrays with Python objects.

    Returns:
        A pytree of ``None`` leaves, returned for caller symmetry; the
        side effect is the in-place buffer deletion.
    """
    return jax.tree_util.tree_map(
        lambda x: x.delete() if isinstance(x, jax.Array) else None,
        pytree,
        is_leaf=_fileaf,
    )


@Registry.register("trainer", "grpo")
class GRPOTrainer(AsyncRolloutMixin, Trainer):
    """Group Relative Policy Optimization trainer for RLHF.

    GRPO is a reinforcement learning method that optimizes policies by comparing
    responses within groups, providing more stable training than standard PPO.
    It uses relative scoring within batches to reduce variance and improve
    convergence in preference-based learning tasks.

    Key features:
    - Group-based advantage normalization
    - Stable policy updates with KL regularization
    - Support for multiple reward models
    - Efficient generation and scoring pipeline

    Attributes:
        arguments: GRPOConfig instance with training hyperparameters
        ref_state: Reference model state for KL divergence computation
        processing_class: Tokenizer or processor for text encoding
        reward_processing_classes: Optional separate processors for reward models
        generation_config: Configuration for response generation
        data_tokenize_fn: Function to tokenize dataset samples

    Example:
        >>> config = GRPOConfig(
        ...     per_device_train_batch_size=4,
        ...     grpo_n_samples=4,
        ...     grpo_beta=0.1,
        ...     learning_rate=1e-6
        ... )
        >>> trainer = GRPOTrainer(
        ...     arguments=config,
        ...     model=model,
        ...     reward_funcs=reward_model,
        ...     train_dataset=dataset,
        ...     processing_class=tokenizer
        ... )
        >>> trainer.train()
    """

    supports_sequence_packing: tp.ClassVar[bool] = False  # RL/online or paired-preference: warn-and-ignore packing

    _required_config: tp.ClassVar[type[GRPOConfig]] = GRPOConfig
    arguments: GRPOConfig
    reward_processing_classes: list | None

    def __init__(
        self,
        arguments: GRPOConfig,
        model: EasyDeLBaseModule | EasyDeLState | None,
        reward_funcs: RewardFunc | list[RewardFunc],
        train_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        eval_dataset: Dataset | IterableDataset | ShardedDataSource | dict[str, Dataset] | None = None,
        processing_class: ProcessingClassType | None = None,
        reward_processing_classes: ProcessingClassType | None = None,
        data_tokenize_fn: tp.Callable | None = None,
        tools: list[dict | str | tp.Callable[..., object] | _ToolLike] | None = None,
        environment_factory: tp.Callable[[], object] | None = None,
    ):
        """Initialize the GRPO trainer.

        Resolves the policy state, deep-copies it into a frozen
        reference state, sets up reward modules / callables (lifting
        :class:`EasyDeLBaseModule` rewards into compiled
        :class:`EasyDeLState` apply functions when needed), and forwards
        construction to :class:`Trainer`.

        Args:
            arguments: GRPO-specific training configuration.
            model: Policy module or state.
            reward_funcs: Single reward callable / module / state, or a
                list of them.  Reward modules are converted to
                :class:`EasyDeLState` automatically.
            train_dataset: Optional dataset of prompts.
            eval_dataset: Optional evaluation dataset.
            processing_class: Tokenizer/processor; defaults to
                ``AutoTokenizer.from_pretrained(model.config._name_or_path)``.
            reward_processing_classes: Per-reward tokenizer overrides;
                falls back to ``AutoTokenizer`` based on each reward
                model's ``config._name_or_path``.
            data_tokenize_fn: Optional custom tokenization callable.

        Raises:
            ValueError: If ``arguments`` is ``None`` or the reward-
                weight count does not match the number of rewards.
            TypeError: If ``arguments`` is not a :class:`GRPOConfig`.
        """
        if arguments is None:
            raise ValueError(
                "You Have to pass `arguments` that will be used for training, but you have passed `arguments=None`"
            )
        if not isinstance(arguments, self._required_config):
            raise TypeError(f"arguments type must be `{self._required_config.__name__}` but got {type(arguments)}")
        self.arguments = arguments
        self.truncation_mode = arguments.truncation_mode
        self.loss_type = arguments.loss_type.lower() if isinstance(arguments.loss_type, str) else arguments.loss_type
        self.epsilon = arguments.epsilon
        self.epsilon_high = arguments.epsilon_high
        self.delta = arguments.delta
        self.kl_estimator = str(getattr(arguments, "kl_estimator", "k3")).lower()
        self.importance_sampling_level = arguments.importance_sampling_level
        if isinstance(self.importance_sampling_level, str):
            self.importance_sampling_level = self.importance_sampling_level.lower()
        self.scale_rewards = arguments.scale_rewards
        if isinstance(self.scale_rewards, str):
            self.scale_rewards = self.scale_rewards.lower()
        self.multi_objective_aggregation = arguments.multi_objective_aggregation
        if isinstance(self.multi_objective_aggregation, str):
            self.multi_objective_aggregation = self.multi_objective_aggregation.lower()
        self.top_entropy_quantile = arguments.top_entropy_quantile
        self.ref_logps_chunk_size = arguments.ref_logps_chunk_size
        self.num_iterations = arguments.num_iterations
        self.steps_per_generation = int(arguments.steps_per_generation or 1)
        self._buffered_grpo_batch: tuple[dict[str, jax.Array], dict[str, float | int | str]] | None = None
        self._buffered_grpo_queue: list[tuple[dict[str, jax.Array], dict[str, float | int | str]]] = []
        self._buffered_grpo_remaining = 0
        self._grpo_fetch_cycle_pos = 0
        self._sn_bridge_draw_counter = 0
        self._grpo_active_reuse_span = 0
        self._pending_grpo_step_rows: int | None = None
        self._grpo_cached_raw_batch: object | None = None
        self._completion_log_dir: Path | None = None
        self._completion_commit_scheduler: object | None = None
        self._completion_hub_staging: TemporaryDirectory | None = None
        self._completion_hub_dir: Path | None = None
        self._completion_hub_finalizer: weakref.finalize | None = None

        if isinstance(model, str):
            reject_string_model_id(model, role="policy model")
        if not isinstance(model, EasyDeLState):
            model_selector = getattr(model, "trainable_selector", "parameters")
            effective_selector = (
                model_selector
                if arguments.trainable_selector == "parameters" and model_selector != "parameters"
                else arguments.trainable_selector
            )
            model = model.to_state(trainable_selector=effective_selector)

        self.ref_state = self._create_reference_state(model)
        if self.ref_state is not None:
            if arguments.disable_dropout:
                model, self.ref_state = self._disable_state_dropout(model, self.ref_state)
        else:
            # beta == 0 -> no KL term. Skip the reference model entirely: no
            # deep-copy (saves ~13.6 GB/chip for a 27B) and no reference forward
            # (which would otherwise alias the donated policy buffers under the
            # async rollout overlap and crash with "Buffer has been deleted").
            if arguments.disable_dropout:
                (model,) = self._disable_state_dropout(model)
            self.ref_state = None

        if processing_class is None:
            processing_class = AutoTokenizer.from_pretrained(
                model.model.config._name_or_path,
                padding_side="left",
            )
        self.processing_class = processing_class
        self.environment_factory = environment_factory or arguments.environment_factory
        self._environment_tools = self._normalize_environment_tools(tools or arguments.tools)
        self._environment_tool_parser = (
            create_tool_call_parser(arguments.tool_caller, tokenizer=processing_class)
            if self._environment_tools
            else None
        )
        pad_token_id = getattr(self.processing_class, "pad_token_id", None)
        if pad_token_id is None and hasattr(self.processing_class, "tokenizer"):
            pad_token_id = getattr(self.processing_class.tokenizer, "pad_token_id", None)
        self.padding_value = 0 if pad_token_id is None else int(pad_token_id)
        reward_funcs = list(reward_funcs) if isinstance(reward_funcs, list) else [reward_funcs]
        self.reward_funcs = reward_funcs
        if reward_processing_classes is None:
            reward_processing_classes = [None] * len(reward_funcs)
        elif not isinstance(reward_processing_classes, list):
            reward_processing_classes = [reward_processing_classes] * len(reward_funcs)
        else:
            if len(reward_processing_classes) != len(reward_funcs):
                raise ValueError("The number of reward processing classes must match the number of reward functions.")

        empty_sharding = replicated_named_sharding(model.model.mesh)
        for i, (reward_processing_class, reward_func) in enumerate(
            zip(reward_processing_classes, reward_funcs, strict=True)
        ):
            reward_func = self._resolve_reward_func_model(reward_func)
            if isinstance(reward_func, EasyDeLBaseModule | EasyDeLState):
                if isinstance(reward_func, EasyDeLBaseModule):
                    reward_func = reward_func.to_state(trainable_selector=arguments.trainable_selector)
                reward_func = drop_optimizer_state(reward_func)
                if reward_func.apply_fn is None:
                    sharding = reward_func.shardings

                    def apply_fn(gd, gs, gt, batch):
                        """Sharded reward-model forward used as the state's ``apply_fn``.

                        Args:
                            gd: Reward-module graphdef.
                            gs: Trainable graphstate.
                            gt: Frozen graphother (stop-gradient applied).
                            batch: Tokenized input batch.

                        Returns:
                            The reward module's output (typically a
                            ``logits`` field with the per-example score).
                        """
                        gt = jax.tree_util.tree_map(
                            lambda x: jax.lax.stop_gradient(x) if hasattr(x, "shape") else x,
                            gt,
                        )
                        module = spx.bind(gd, gs.merge(gt, copy=False))
                        batch = with_sharding_constraint(
                            arr=batch,
                            sharding=self.arguments.step_partition_spec,
                            mesh=module.mesh,
                            ignore_mpmd=True,
                        )
                        # SpectraX's default __call__ dispatches to forward, but
                        # reward modules may override __call__ directly.
                        reward_callable = module.forward if type(module).__call__ is spx.Module.__call__ else module
                        call_kwargs = filter_kwargs_for_callable(reward_callable, batch)
                        call_kwargs = sanitize_model_call_kwargs(call_kwargs)
                        return module(**call_kwargs)

                    apply_fn = compile_trainer_step(
                        apply_fn,
                        mesh=model.model.mesh,
                        static_argnums=(0,),
                        in_shardings=(sharding.graphstate, sharding.graphother, empty_sharding),
                        out_shardings=empty_sharding,
                    )
                    reward_func = reward_func.replace(apply_fn=apply_fn)
                else:
                    # Preserve user forwards and adapt graphdef-bound forwards
                    # (including PPO's) to the graphdef-first reward interface.
                    apply_fn = reward_func.apply_fn
                    try:
                        signature = inspect.signature(apply_fn)
                    except (TypeError, ValueError):
                        signature = None
                    if signature is not None:
                        try:
                            signature.bind(None, None, None, None)
                        except TypeError:
                            signature.bind(None, None, None)
                            reward_func = reward_func.replace(
                                apply_fn=partial(self._bound_reward_forward, apply_fn=apply_fn)
                            )

                if reward_processing_class is None:
                    reward_model_name = reward_func.model.config._name_or_path
                    try:
                        reward_processing_class = AutoTokenizer.from_pretrained(reward_model_name)
                    except ValueError as exc:
                        if "tiktoken" in str(exc).lower():
                            reward_processing_class = AutoTokenizer.from_pretrained(reward_model_name, use_fast=False)
                        else:
                            raise
                if reward_processing_class.pad_token_id is None:
                    reward_processing_class.pad_token = reward_processing_class.eos_token

                reward_func.model.config.pad_token_id = reward_processing_class.pad_token_id
                if arguments.disable_dropout:
                    (reward_func,) = self._disable_state_dropout(reward_func)
                reward_processing_classes[i] = reward_processing_class
                reward_funcs[i] = reward_func

        if arguments.reward_weights is not None and len(arguments.reward_weights) != len(reward_funcs):
            raise ValueError(
                f"Expected {len(reward_funcs)} reward weights, but got {len(arguments.reward_weights)} instead."
            )

        # Weights come from each reward's own `weight` (RewardProtocol.weight, default
        # 1.0; plain callables/models -> 1.0). An explicit `reward_weights` in the
        # trainer config overrides them.
        self.reward_weights = jnp.asarray(
            arguments.reward_weights
            if arguments.reward_weights is not None
            else [float(getattr(func, "weight", 1.0)) for func in reward_funcs],
            dtype="f4",
        )
        self.reward_func_names = [getattr(func, "__name__", None) or func.__class__.__name__ for func in reward_funcs]
        self._group_reduction = self._resolve_group_reduction(reward_funcs)

        self.num_generations = arguments.num_generations
        self.eval_num_generations = arguments.num_generations_eval or arguments.num_generations
        self.reward_processing_classes = reward_processing_classes
        self.reward_funcs = reward_funcs
        self.arguments = arguments
        self._initialize_conversational_flags(train_dataset, eval_dataset)

        self.data_tokenize_fn = data_tokenize_fn
        _m = model.model
        self._resume_model_meta: dict[str, tp.Any] | None = {
            "dtype": _m.dtype,
            "param_dtype": _m.param_dtype,
            "precision": _m.precision,
            "partition_axis": _m.config.partition_axis,
            "sharding_axis_names": _m.config.sharding_axis_names,
            "sharding_axis_dims": _m.config.sharding_axis_dims,
            "sharding_dcn_axis_dims": _m.config.sharding_dcn_axis_dims,
            "model_task": _m.model_task,
        }
        del _m

        try:
            super().__init__(
                model_state=model,
                arguments=arguments,
                dataset_train=train_dataset,
                dataset_eval=eval_dataset,
                data_collator=None,
                processing_class=processing_class,
            )
        finally:
            self._resume_model_meta = None
        self._setup_completion_hub_logging()

    def _uses_ref_bypass_loop_core(self) -> bool:
        """Return whether reference log-probs are served by bypassing the expanded PGLE loop core."""
        return bool(getattr(self.arguments, "ref_bypass_loop_core", False)) and float(self.arguments.beta) != 0.0

    def _create_reference_state(self, model: EasyDeLState) -> EasyDeLState | None:
        """Resolve the frozen reference before auxiliary forwards are configured."""
        if float(self.arguments.beta) == 0.0:
            return None
        if bool(getattr(self.arguments, "ref_bypass_loop_core", False)):
            if bool(getattr(self.arguments, "sync_ref_model", False)):
                raise ValueError("`ref_bypass_loop_core=True` cannot be combined with `sync_ref_model=True`.")
            model_cfg = getattr(model.model, "config", None)
            text_cfg = model_cfg.get_text_config() if hasattr(model_cfg, "get_text_config") else model_cfg
            if (
                text_cfg is None
                or not bool(getattr(text_cfg, "is_looped", False))
                or str(getattr(text_cfg, "loop_mode", "shared") or "shared") != "expanded"
                or not bool(getattr(text_cfg, "loop_freeze_base_trunk", False))
            ):
                raise ValueError(
                    "`ref_bypass_loop_core=True` requires a PGLE expanded-loop policy model with "
                    "`loop_mode='expanded'`, `is_looped=True`, and `loop_freeze_base_trunk=True`."
                )
            return None
        return copy_frozen_policy(model)

    @staticmethod
    def _bound_reward_forward(graphdef, graphstate, graphother, batch, *, apply_fn):
        """Adapt a graphdef-bound custom reward forward without replacing its behavior."""
        return apply_fn(graphstate, graphother, batch)

    @staticmethod
    def _resolve_group_reduction(reward_funcs: list[RewardFunc]) -> str:
        """Resolve the group-baseline reduction used by advantage estimation.

        Reads the ``reduction`` attribute of any :class:`RewardProtocol` in
        ``reward_funcs``.  When at least one is present its reduction is used
        (all protocols must agree); otherwise the classic ``"mean"`` baseline is
        kept so plain reward callables / models are unaffected.

        Args:
            reward_funcs: The normalized list of reward functions/models.

        Returns:
            ``"sum"`` or ``"mean"``.

        Raises:
            ValueError: If two ``RewardProtocol`` instances request conflicting
                reductions.
        """
        reductions = {func.reduction for func in reward_funcs if isinstance(func, RewardProtocol)}
        if len(reductions) > 1:
            raise ValueError(
                f"Conflicting RewardProtocol.reduction values {sorted(reductions)}; "
                "all RewardProtocols passed together must use the same reduction."
            )
        return reductions.pop() if reductions else "mean"

    def _discard_columns(self, num_columns: int) -> np.ndarray | None:
        """Reward columns whose ``None`` drops the prompt group (see :func:`_resolve_discard_columns`)."""
        return _resolve_discard_columns(
            getattr(self.arguments, "discard_unscorable_groups", None),
            getattr(self, "reward_funcs", []),
            num_columns,
        )

    @staticmethod
    def _resolve_reward_func_model(reward_func: RewardFunc) -> RewardFunc:
        """Reject string reward identifiers and return a concrete reward object.

        EasyDeL trainer APIs expect initialized modules, states, or callables.
        A string would imply implicit model loading, so this helper fails early
        with a targeted message before reward setup mutates tokenizer/model
        padding state.
        """
        if isinstance(reward_func, str):
            reject_string_model_id(reward_func, role="reward model")
        return reward_func

    @staticmethod
    def _disable_state_dropout(*states: EasyDeLState | None) -> tuple[EasyDeLState | None, ...]:
        """Put GRPO policy, reference, or reward states into eval mode.

        ``None`` entries are preserved so callers can pass optional state slots
        without branching. Concrete states are routed through the shared helper
        that disables dropout on the underlying EasyDeL module graph.
        """
        return tuple(disable_state_dropout(state) for state in states)

    def _generation_reuse_span(self) -> int:
        """Return how many optimizer steps may consume one generated batch.

        GRPO can reuse a rollout across ``steps_per_generation`` and
        ``num_iterations`` update passes. The product is clamped to at least one
        so downstream cache accounting never stores a zero or negative reuse
        budget.
        """
        steps_per_generation = int(getattr(self, "steps_per_generation", 1) or 1)
        num_iterations = int(getattr(self, "num_iterations", 1) or 1)
        span = max(1, steps_per_generation * num_iterations)
        if bool(getattr(self, "_async_grpo_force_old_logps", False)):
            return max(span, 2)
        return span

    def _concat_raw_prompt_batches(self, chunks: list[object]) -> object:
        """Concatenate ``steps_per_generation`` raw prompt batches into one generation batch."""
        if len(chunks) == 1:
            return chunks[0]
        if all(isinstance(chunk, list) for chunk in chunks):
            return [item for chunk in chunks for item in chunk]
        if not all(isinstance(chunk, dict) for chunk in chunks):
            return chunks[0]

        pad_token_id = int(getattr(self, "padding_value", 0) or 0)
        combined: dict[str, object] = {}
        keys = list(chunks[0].keys())
        for key in keys:
            values = [chunk[key] for chunk in chunks if key in chunk]
            if len(values) != len(chunks):
                continue
            first = values[0]
            if isinstance(first, (list, tuple)):
                merged: list[object] = []
                for val in values:
                    merged.extend(list(val))
                combined[key] = merged if isinstance(first, list) else tuple(merged)
                continue
            if isinstance(first, (np.ndarray, jax.Array)):
                arrays = [np.asarray(val) for val in values]
                is_mrope_pos = (key == "position_ids" or key.endswith("_position_ids")) and all(
                    arr.ndim >= 3 and arr.shape[0] == 3 for arr in arrays
                )
                if is_mrope_pos:
                    if len({arr.shape[2] for arr in arrays}) > 1:
                        max_width = max(arr.shape[2] for arr in arrays)
                        padded = []
                        for arr in arrays:
                            pad_len = max_width - arr.shape[2]
                            if pad_len > 0:
                                pad_shape = (*arr.shape[:2], pad_len, *arr.shape[3:])
                                pad_block = np.zeros(pad_shape, dtype=arr.dtype)
                                arr = np.concatenate([pad_block, arr], axis=2)
                            padded.append(arr)
                        arrays = padded
                    combined[key] = np.concatenate(arrays, axis=1)
                    continue
                if all(arr.ndim == 2 for arr in arrays) and len({arr.shape[1] for arr in arrays}) > 1:
                    max_width = max(arr.shape[1] for arr in arrays)
                    pad_val = 0 if "mask" in key else pad_token_id
                    padded = []
                    for arr in arrays:
                        pad_len = max_width - arr.shape[1]
                        if pad_len > 0:
                            pad_block = np.full((arr.shape[0], pad_len), pad_val, dtype=arr.dtype)
                            arr = np.concatenate([pad_block, arr], axis=1)
                        padded.append(arr)
                    arrays = padded
                combined[key] = np.concatenate(arrays, axis=0)
                continue
            combined[key] = first
        return combined

    def _fetch_fresh_raw_batch(self, data_iter, dataloader):
        """Pull a fresh generation-sized raw prompt batch without advancing GRPO's reuse cycle."""
        steps_per_generation = max(1, int(getattr(self, "steps_per_generation", 1) or 1))
        if steps_per_generation <= 1:
            return super()._get_next_batch(data_iter, dataloader)
        chunks: list[object] = []
        for _ in range(steps_per_generation):
            chunk, data_iter = super()._get_next_batch(data_iter, dataloader)
            chunks.append(chunk)
        return self._concat_raw_prompt_batches(chunks), data_iter

    def _get_next_batch(self, data_iter, dataloader):
        """Pause training dataloader advancement while reusing buffered GRPO steps.

        When ``num_iterations > 1`` or ``steps_per_generation > 1``, fetching a
        fresh batch on every optimizer step would discard ``(reuse_span - 1) / reuse_span``
        of the training dataset. Instead, we pull ``steps_per_generation`` distinct
        batches once per generation cycle and return a lightweight placeholder
        during the remaining buffered steps without advancing ``data_iter``.
        """
        if bool(getattr(self.arguments, "async_mode", False)):
            return super()._get_next_batch(data_iter, dataloader)
        reuse_span = self._generation_reuse_span()
        active_span = max(reuse_span, int(getattr(self, "_grpo_active_reuse_span", 0) or 0))
        steps_per_generation = max(1, int(getattr(self, "steps_per_generation", 1) or 1))
        train_loader = getattr(self, "dataloader_train", None)
        is_train_loader = train_loader is not None and dataloader is train_loader
        if not is_train_loader:
            return super()._get_next_batch(data_iter, dataloader)

        cycle_pos = int(getattr(self, "_grpo_fetch_cycle_pos", 0))
        cached_raw = getattr(self, "_grpo_cached_raw_batch", None)
        if active_span > 1 and cycle_pos > 0 and cached_raw is not None:
            next_pos = (cycle_pos + 1) % active_span
            self._grpo_fetch_cycle_pos = next_pos
            if next_pos == 0:
                self._grpo_active_reuse_span = reuse_span
            return cached_raw, data_iter

        self._grpo_active_reuse_span = reuse_span
        if reuse_span <= 1:
            batch, data_iter = super()._get_next_batch(data_iter, dataloader)
            self._grpo_cached_raw_batch = batch
            self._grpo_fetch_cycle_pos = 0
            return batch, data_iter

        if steps_per_generation <= 1:
            batch, data_iter = super()._get_next_batch(data_iter, dataloader)
            self._grpo_cached_raw_batch = batch
            self._grpo_fetch_cycle_pos = 1 % reuse_span
            return batch, data_iter

        chunks: list[object] = []
        for _ in range(steps_per_generation):
            chunk, data_iter = super()._get_next_batch(data_iter, dataloader)
            chunks.append(chunk)
        combined = self._concat_raw_prompt_batches(chunks)
        self._grpo_cached_raw_batch = chunks[0]
        self._grpo_fetch_cycle_pos = 1 % reuse_span
        return combined, data_iter

    @staticmethod
    def _slice_model_batch_chunks(
        model_batch: dict[str, jax.Array],
        num_chunks: int,
    ) -> list[dict[str, jax.Array]]:
        """Slice a multi-step generated ``model_batch`` into ``num_chunks`` distinct minibatches."""
        prompt_ids = model_batch.get("prompt_ids")
        completion_ids = model_batch.get("completion_ids")
        if prompt_ids is None or completion_ids is None or num_chunks <= 1:
            return [model_batch]
        prompt_rows = int(prompt_ids.shape[0])
        completion_rows = int(completion_ids.shape[0])
        if prompt_rows < num_chunks or prompt_rows % num_chunks != 0 or completion_rows % num_chunks != 0:
            return [model_batch]
        prompt_step = prompt_rows // num_chunks
        completion_step = completion_rows // num_chunks

        def _slice_leaf(key: str, val, p_start: int, p_end: int, c_start: int, c_end: int):
            if not hasattr(val, "shape") or len(val.shape) == 0:
                return val
            comp_axis = infer_prompt_batch_axis(val, completion_rows, key=key)
            if comp_axis is not None:
                index = [slice(None)] * val.ndim
                index[comp_axis] = slice(c_start, c_end)
                return val[tuple(index)]
            prompt_axis = infer_prompt_batch_axis(val, prompt_rows, key=key)
            if prompt_axis is not None:
                index = [slice(None)] * val.ndim
                index[prompt_axis] = slice(p_start, p_end)
                return val[tuple(index)]
            return val

        chunks: list[dict[str, jax.Array]] = []
        for chunk_idx in range(num_chunks):
            p_start = chunk_idx * prompt_step
            p_end = p_start + prompt_step
            c_start = chunk_idx * completion_step
            c_end = c_start + completion_step
            sub: dict[str, jax.Array] = {}
            for key, value in model_batch.items():
                if key == "num_items_in_batch":
                    continue
                sub[key] = jax.tree_util.tree_map(
                    lambda leaf, k=key, ps=p_start, pe=p_end, cs=c_start, ce=c_end: _slice_leaf(k, leaf, ps, pe, cs, ce),
                    value,
                )
            if "completion_mask" in sub:
                sub["num_items_in_batch"] = jnp.sum(sub["completion_mask"])
            elif "num_items_in_batch" in model_batch:
                sub["num_items_in_batch"] = model_batch["num_items_in_batch"]
            chunks.append(sub)
        return chunks

    def _take_buffered_grpo_batch(self) -> tuple[dict[str, jax.Array], dict[str, float | int | str]] | None:
        """Return a cached generated/scored batch when GRPO reuse is active.

        The cached batch is shallow-copied before returning so callers can add
        step-local fields without mutating the stored copy. Metrics are copied
        and annotated with ``generation_reused`` plus the remaining reuse count
        for logging and debugging.
        """
        buffered_remaining = int(getattr(self, "_buffered_grpo_remaining", 0))
        if buffered_remaining <= 0:
            return None
        queued = getattr(self, "_buffered_grpo_queue", None)
        if isinstance(queued, list) and queued:
            model_batch, metrics = queued.pop(0)
            buffered_remaining = len(queued)
            self._buffered_grpo_remaining = buffered_remaining
            self._buffered_grpo_batch = queued[0] if queued else None
        else:
            buffered_batch = getattr(self, "_buffered_grpo_batch", None)
            if buffered_batch is None:
                return None
            buffered_remaining -= 1
            self._buffered_grpo_remaining = buffered_remaining
            model_batch, metrics = buffered_batch
            if buffered_remaining <= 0:
                self._buffered_grpo_batch = None
        reused_metrics = dict(metrics)
        reused_metrics["generation_reused"] = 1
        reused_metrics["generation_reuse_remaining"] = buffered_remaining
        refresh_ref = getattr(self, "_refresh_cached_reference", None)
        out_batch = refresh_ref(dict(model_batch)) if callable(refresh_ref) else dict(model_batch)
        return out_batch, reused_metrics

    def _store_buffered_grpo_batch(
        self,
        model_batch: dict[str, jax.Array],
        metrics: dict[str, float | int | str],
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        """Cache a newly generated/scored GRPO batch for configured reuse.

        When ``steps_per_generation > 1`` and the generated batch carries
        ``steps_per_generation`` distinct prompt chunks, the batch is sliced
        into distinct minibatches cycled ``num_iterations`` times instead of
        repeating one identical minibatch. When reuse is inactive (span 1), any
        previous cache is cleared and the batch is returned directly.
        """
        if bool(getattr(self, "_async_grpo_force_old_logps", False)):
            metrics = dict(metrics)
            metrics["generation_reused"] = 0
            metrics["generation_reuse_span"] = 1
            metrics["generation_reuse_remaining"] = 0
            self._buffered_grpo_batch = None
            self._buffered_grpo_queue = []
            self._buffered_grpo_remaining = 0
            if bool(getattr(self.arguments, "async_mode", False)):
                metrics.update(
                    {
                        "async_rollout/max_inflight_tasks": int(self.arguments.max_inflight_tasks),
                        "async_rollout/max_staleness": int(self.arguments.max_staleness),
                        "async_rollout/weight_sync_steps": int(self.arguments.weight_sync_steps),
                        "async_rollout/esurge_async_scheduling": int(bool(self.arguments.esurge_async_scheduling)),
                        "async_rollout/esurge_overlap_execution": int(bool(self.arguments.esurge_overlap_execution)),
                    }
                )
            return model_batch, metrics

        reuse_span = self._generation_reuse_span()
        steps_per_generation = max(1, int(getattr(self, "steps_per_generation", 1) or 1))
        num_iterations = max(1, int(getattr(self, "num_iterations", 1) or 1))
        metrics = dict(metrics)
        metrics["generation_reused"] = 0

        prompt_ids = model_batch.get("prompt_ids")
        completion_ids = model_batch.get("completion_ids")
        args_obj = getattr(self, "arguments", None)
        expected_step_batch = max(1, int(getattr(args_obj, "total_batch_size", 1) or 1))
        num_generations = max(
            1,
            int(getattr(args_obj, "num_generations", None) or getattr(self, "num_return_sequences", None) or 1),
        )
        explicit_step_rows = getattr(self, "_pending_grpo_step_rows", None)
        if explicit_step_rows is not None:
            self._pending_grpo_step_rows = None

        num_chunks = 1
        if prompt_ids is not None and completion_ids is not None:
            prompt_rows = int(prompt_ids.shape[0])
            completion_rows = int(completion_ids.shape[0])
            if explicit_step_rows is not None and int(explicit_step_rows) > 0:
                step_rows = int(explicit_step_rows)
                if (
                    prompt_rows > step_rows
                    and prompt_rows % step_rows == 0
                    and completion_rows % (prompt_rows // step_rows) == 0
                ):
                    num_chunks = prompt_rows // step_rows
            else:
                expected_step_completions = expected_step_batch * num_generations
                if (
                    prompt_rows == completion_rows
                    and completion_rows > expected_step_completions
                    and completion_rows % expected_step_completions == 0
                ):
                    num_chunks = completion_rows // expected_step_completions
                elif (
                    steps_per_generation > 1
                    and prompt_rows >= steps_per_generation * expected_step_batch
                    and prompt_rows % steps_per_generation == 0
                    and completion_rows % steps_per_generation == 0
                ):
                    num_chunks = steps_per_generation
        elif (
            steps_per_generation > 1
            and prompt_ids is not None
            and int(prompt_ids.shape[0]) >= steps_per_generation * expected_step_batch
            and int(prompt_ids.shape[0]) % steps_per_generation == 0
        ):
            num_chunks = steps_per_generation

        can_slice_distinct = num_chunks > 1
        effective_span = num_chunks * num_iterations if can_slice_distinct else reuse_span
        metrics["generation_reuse_span"] = effective_span
        if effective_span <= 1:
            self._buffered_grpo_batch = None
            self._buffered_grpo_queue = []
            self._buffered_grpo_remaining = 0
            self._grpo_active_reuse_span = 1
            metrics["generation_reuse_remaining"] = 0
            return model_batch, metrics

        if can_slice_distinct:
            minibatches = self._slice_model_batch_chunks(model_batch, num_chunks)
            schedule = [mb for _ in range(num_iterations) for mb in minibatches]
            first_batch = schedule[0]
            remaining_queue = [(dict(mb), dict(metrics)) for mb in schedule[1:]]
        else:
            first_batch = model_batch
            remaining_queue = [(dict(model_batch), dict(metrics)) for _ in range(reuse_span - 1)]

        self._buffered_grpo_queue = remaining_queue
        self._buffered_grpo_batch = remaining_queue[0] if remaining_queue else None
        self._buffered_grpo_remaining = len(remaining_queue)
        self._grpo_active_reuse_span = effective_span
        if effective_span > reuse_span and int(getattr(self, "_grpo_fetch_cycle_pos", 0) or 0) == 0:
            self._grpo_fetch_cycle_pos = 1 % effective_span
        metrics["generation_reuse_remaining"] = self._buffered_grpo_remaining
        return first_batch, metrics

    @staticmethod
    def _is_tool_like(tool: object) -> tp.TypeGuard[_ToolLike]:
        """Return whether ``tool`` implements the executable tool protocol.

        The check is deliberately structural because user-supplied tools do not
        have to inherit from EasyDeL classes. A valid tool needs a name, a chat
        schema, and a callable ``execute`` method.
        """
        return (
            hasattr(tool, "name")
            and hasattr(tool, "execute")
            and callable(tool.execute)
            and hasattr(tool, "chat_schema")
        )

    @classmethod
    def _normalize_environment_tools(
        cls,
        tools: list[dict | str | tp.Callable[..., object] | _ToolLike] | None,
    ) -> list[_ToolLike]:
        """Return executable tools for environment feedback.

        Dict-only tool schemas are useful for chat-template rendering but
        do not carry an implementation, so they are intentionally ignored
        for execution.
        """
        if not tools:
            return []
        normalized: list[_ToolLike] = []
        for tool in tools:
            if isinstance(tool, dict):
                continue
            if isinstance(tool, str):
                normalized.append(make_tool(tool))
                continue
            if cls._is_tool_like(tool):
                normalized.append(tool)
                continue
            if callable(tool):
                normalized.append(_CallableToolAdapter(tool))
        return normalized

    def _prompt_chat_template_tools(self) -> list[dict[str, object]] | list[dict | tp.Callable] | None:
        """Return tool schemas/callables passed into prompt chat templating.

        Explicit config tools take precedence because they may include schema
        dictionaries that are prompt-only. If only executable environment tools
        are present, their ``chat_schema`` values are exposed to the tokenizer.
        """
        if self.arguments.tools is not None:
            return self.arguments.tools
        if self._environment_tools:
            return [tool.chat_schema for tool in self._environment_tools]
        return None

    def _get_preprocess_transform(self) -> GRPOPreprocessTransform | None:
        """Return the GRPO preprocessing transform for sharded sources.

        Skips transform construction when the underlying dataset is
        already tokenised (i.e. carries ``input_ids``); otherwise builds
        a :class:`GRPOPreprocessTransform` wired with this trainer's
        tokenizer, ``max_prompt_length``, ``tools`` registry, and
        chat-template policy.

        Returns:
            A :class:`GRPOPreprocessTransform` instance, or ``None`` if
            the dataset is already tokenised.
        """

        if self._is_pretokenized():
            return None
        return GRPOPreprocessTransform(
            tokenizer=self.processing_class,
            max_prompt_length=self.arguments.max_prompt_length,
            tools=self._prompt_chat_template_tools(),
            skip_apply_chat_template=self.arguments.skip_apply_chat_template,
            pad_to_multiple_of=self.arguments.pad_to_multiple_of,
            chat_template_kwargs=self.arguments.chat_template_kwargs,
        )

    def _is_pretokenized(self) -> bool:
        """Return ``True`` when the training source already exposes ``input_ids``.

        Peeks at the first record of the first training shard to decide
        whether GRPO preprocessing (tokenisation, chat-template
        application, prompt truncation) is required or can be skipped.

        Returns:
            ``True`` if the sample carries an ``input_ids`` field;
            ``False`` otherwise (including when the source is empty or
            missing).
        """
        if self._train_source is None:
            return False
        try:
            sample = next(iter(self._train_source.open_shard(self._train_source.shard_names[0])))
            return "input_ids" in sample
        except (StopIteration, IndexError):
            return False

    def create_grain_collect_function(
        self,
        max_sequence_length: int,
        truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end",
    ) -> tp.Callable:
        """Build the Grain-side collator for GRPO prompt batches.

        Args:
            max_sequence_length: Unused for GRPO collation (kept for
                interface parity with other trainers).
            truncation_mode: Unused for GRPO collation (kept for
                interface parity).

        Returns:
            A :class:`GRPODataCollatorGrain` instance configured with
            the trainer's ``max_prompt_length`` and padding value.
        """
        from ..utils import GRPODataCollatorGrain

        return GRPODataCollatorGrain(
            max_prompt_length=self.arguments.max_prompt_length,
            pad_token_id=self.padding_value,
            pad_to_multiple_of=self.arguments.pad_to_multiple_of,
        )

    def create_tfds_collect_function(
        self,
        max_sequence_length: int,
        truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end",
    ) -> tp.Callable:
        """Build the TFDS-side collator for GRPO prompt batches.

        Args:
            max_sequence_length: Unused for GRPO collation (kept for
                interface parity with other trainers).
            truncation_mode: Unused for GRPO collation (kept for
                interface parity).

        Returns:
            A :class:`GRPODataCollatorTFDS` instance configured with
            the trainer's ``max_prompt_length`` and padding value.
        """
        from ..utils import GRPODataCollatorTFDS

        return GRPODataCollatorTFDS(
            max_prompt_length=self.arguments.max_prompt_length,
            pad_token_id=self.padding_value,
            pad_to_multiple_of=self.arguments.pad_to_multiple_of,
        )

    def _run_environment_feedback(
        self,
        *,
        action_texts: list[str],
        tool_calls: list[object | None],
    ) -> dict[str, list[object]] | None:
        """Step opt-in environments with generated completions.

        This is intentionally scoped to explicit ``environment_factory``
        users. It does not affect normal GRPO and keeps dynamic access
        limited to user-supplied environment objects.
        """
        if getattr(self, "environment_factory", None) is None:
            return None

        observations: list[object] = []
        rewards: list[object] = []
        terminated: list[object] = []
        truncated: list[object] = []
        infos: list[object] = []

        for idx, action_text in enumerate(action_texts):
            env = self.environment_factory()
            if self._environment_tools and not isinstance(env, ToolEnvWrapper):
                env = ToolEnvWrapper(
                    env=env,
                    tools=self._environment_tools,
                    tool_call_parser=self._environment_tool_parser,
                    max_tool_calls_per_step=self.arguments.max_tool_calls_per_step,
                )

            try:
                reset = getattr(env, "reset", None)
                reset_result = reset() if callable(reset) else None
                if _feedback_unscorable(reset_result):
                    # The episode never started (sandbox/infra failure): report NaN, never a 0.0 reward,
                    # so the environment column (a discarding column) drops the prompt group.
                    observations.append(getattr(reset_result, "observation", ""))
                    rewards.append(float("nan"))
                    terminated.append(True)
                    truncated.append(False)
                    infos.append(dict(getattr(reset_result, "info", None) or {}))
                    continue

                step_with_tool_calls = getattr(env, "step_with_tool_calls", None)
                if callable(step_with_tool_calls):
                    step_result = step_with_tool_calls(
                        action_text,
                        tool_calls=tool_calls[idx] if idx < len(tool_calls) else None,
                    )
                else:
                    step = getattr(env, "step", None)
                    if not callable(step):
                        raise TypeError(
                            "GRPO environment_factory must create environments with step(action) "
                            "or step_with_tool_calls(action, tool_calls=...)."
                        )
                    step_result = step(action_text)

                observations.append(getattr(step_result, "observation", ""))
                rewards.append(
                    float("nan") if _feedback_unscorable(step_result) else float(getattr(step_result, "reward", 0.0))
                )
                terminated.append(bool(getattr(step_result, "terminated", False)))
                truncated.append(bool(getattr(step_result, "truncated", False)))
                infos.append(getattr(step_result, "info", {}))
            finally:
                close = getattr(env, "close", None)
                if callable(close):
                    close()

        return {
            "environment_observations": observations,
            "environment_rewards": rewards,
            "environment_terminated": terminated,
            "environment_truncated": truncated,
            "environment_infos": infos,
        }

    def _tool_call_loop_enabled(self) -> bool:
        """Return whether generated tool calls should be executed and appended.

        Tool-call looping requires at least one executable environment tool and
        a non-zero iteration budget. A zero budget disables the loop while still
        allowing tool schemas to be rendered into the prompt.
        """
        return bool(getattr(self, "_environment_tools", None)) and self.arguments.max_tool_calling_iterations != 0

    def _encode_tool_loop_fragment(self, text: str) -> list[int]:
        """Encode one tool-observation fragment with the trainer processor.

        Tokenizers exposing ``encode`` are used directly; processor-style
        objects are called and their ``input_ids`` are normalized to Python
        integers for concatenation with generated token ids.
        """
        processor = self.processing_class
        if hasattr(processor, "encode"):
            return [int(token) for token in processor.encode(text, add_special_tokens=False)]
        tokenized = processor(text, add_special_tokens=False)
        return [int(token) for token in tokenized["input_ids"]]

    @staticmethod
    def _completion_prompt_to_text(prompt: str | list[dict[str, object]] | object) -> str:
        """Normalize string or chat-message prompts to plain text.

        Chat message lists are flattened as ``role: content`` lines so tool-loop
        observations can be logged and passed through fallback text-only paths.
        Non-chat objects are converted with ``str`` as a last resort.
        """
        if isinstance(prompt, str):
            return prompt
        if isinstance(prompt, list):
            parts = []
            for message in prompt:
                if isinstance(message, dict):
                    role = message.get("role", "user")
                    content = message.get("content", "")
                    parts.append(f"{role}: {content}")
                else:
                    parts.append(str(message))
            return "\n".join(parts)
        return str(prompt)

    def _execute_tool_calls_as_observation(self, tool_calls: object | None) -> str | None:
        """Execute parsed tool calls and render textual observations for the model.

        Unknown tool names are converted into explicit error observations rather
        than raising, which lets the model continue the interaction. Execution
        is capped by ``max_tool_calls_per_step`` to keep a single completion
        from monopolizing the rollout loop.
        """
        normalized_calls = self._normalize_tool_call_payloads(tool_calls)
        if not normalized_calls:
            return None

        tool_by_name = {tool.name: tool for tool in self._environment_tools}
        observations: list[str] = []
        for call in normalized_calls[: self.arguments.max_tool_calls_per_step]:
            function = call.get("function")
            if not isinstance(function, dict):
                continue
            name = function.get("name")
            if not isinstance(name, str):
                continue
            tool = tool_by_name.get(name)
            if tool is None:
                observations.append(f"[{name}]: {{'error': 'Tool not found.'}}")
                continue
            arguments = function.get("arguments", {})
            try:
                argument_text = json.dumps(arguments)
            except (TypeError, ValueError):
                argument_text = str(arguments)
            try:
                result = tool.execute(argument_text)
            except Exception as exc:
                result = {"error": str(exc)}
            observations.append(f"[{name}]: {result}")
        return "\n".join(observations) if observations else None

    def _generation_config_overrides_for_phase(self, is_train: bool, step: int | None = None) -> dict[str, int] | None:
        """Return generation overrides for the train/eval rollout count and the Toggle budget.

        Args:
            is_train: Whether the rollout feeds a training step.
            step: Optimizer step of the rollout; only read when Toggle budget
                alternation is enabled.

        Returns:
            Generation-config overrides, or ``None`` when nothing is overridden.
        """
        overrides: dict[str, int] = {}
        num_generations = getattr(self.arguments, "num_generations" if is_train else "num_generations_eval", None)
        if num_generations is not None:
            overrides["num_return_sequences"] = int(num_generations)
        if is_train and self._toggle_budget_active(step):
            overrides["max_new_tokens"] = int(self.arguments.toggle_max_completion_length)
        return overrides or None

    def _toggle_enabled(self) -> bool:
        """Return whether Kimi Toggle budget alternation is configured."""
        return int(getattr(self.arguments, "toggle_budget_interval", 0) or 0) > 0

    def _toggle_budget_active(self, step: int | None) -> bool:
        """Return whether ``step`` falls in a constrained-budget Toggle period.

        Periods of ``toggle_budget_interval`` steps alternate between the full
        completion budget (even periods) and ``toggle_max_completion_length``
        (odd periods).
        """
        interval = int(getattr(self.arguments, "toggle_budget_interval", 0) or 0)
        if interval <= 0 or step is None:
            return False
        return (int(step) // interval) % 2 == 1

    def _full_completion_width(self) -> int:
        """Completion width produced by an unconstrained rollout."""
        return int(getattr(self.arguments, "generation_max_new_tokens", None) or self.arguments.max_completion_length)

    def _pad_rollout_to_completion_width(self, results: GenerationResults, width: int) -> GenerationResults:
        """Right-pad a budget-constrained rollout to ``width`` completion tokens.

        Keeps the compiled GRPO step shapes fixed while Toggle shortens the
        generation budget; padded tokens are masked out and carry zero
        sampling log-probabilities.
        """
        pad = width - int(results.completion_ids.shape[1])
        if pad <= 0:
            return results
        pad_token_id = int(self._pad_token_id or 0)

        def right_pad(value: jax.Array | None, fill: float) -> jax.Array | None:
            if value is None:
                return None
            return jnp.pad(value, ((0, 0), (0, pad)), constant_values=fill)

        completion_mask = results.completion_mask
        if completion_mask is None:
            completion_mask = jnp.ones_like(results.completion_ids, dtype=jnp.int32)

        return results._replace(
            completion_ids=right_pad(results.completion_ids, pad_token_id),
            completion_mask=right_pad(completion_mask, 0),
            sequences=right_pad(results.sequences, pad_token_id),
            sampling_per_token_logps=right_pad(results.sampling_per_token_logps, 0.0),
        )

    def _select_completion_log_rows(
        self,
        *,
        prompts: tp.Sequence[object],
        completions: tp.Sequence[object],
        completion_lengths: jax.Array | np.ndarray | tp.Sequence[float] | None,
    ) -> list[dict[str, object]]:
        """Select prompt/completion rows for TRL-style completion logging."""
        args = self.arguments
        length_rows = None
        if completion_lengths is not None:
            length_rows = np.asarray(jax.device_get(completion_lengths)).reshape(-1).tolist()

        rows: list[dict[str, object]] = []
        seen_prompts: set[str] = set()
        limit = getattr(args, "num_completions_to_print", None)
        log_unique_prompts = bool(getattr(args, "log_unique_prompts", False))
        for idx, (prompt, completion) in enumerate(zip(prompts, completions, strict=False)):
            prompt_text = self._wandb_stringify_generation_value(prompt) or "<prompt>"
            if log_unique_prompts:
                if prompt_text in seen_prompts:
                    continue
                seen_prompts.add(prompt_text)
            completion_length = None if length_rows is None or idx >= len(length_rows) else float(length_rows[idx])
            rows.append(
                {
                    "sample_idx": idx,
                    "prompt": prompt_text,
                    "completion": self._wandb_stringify_generation_value(completion) or "<completion>",
                    "completion_length": completion_length,
                }
            )
            if limit is not None and len(rows) >= limit:
                break
        return rows

    def _maybe_log_grpo_completions(
        self,
        *,
        prompts: tp.Sequence[object],
        completions: tp.Sequence[object],
        completion_lengths: jax.Array | np.ndarray | tp.Sequence[float] | None,
        step: int | None = None,
    ) -> list[dict[str, object]]:
        """Log sampled GRPO completions when ``GRPOConfig.log_completions`` is enabled."""
        if not bool(getattr(self.arguments, "log_completions", False)):
            return []
        rows = self._select_completion_log_rows(
            prompts=prompts,
            completions=completions,
            completion_lengths=completion_lengths,
        )
        if rows:
            logger.info("GRPO completion samples: %s", json.dumps(rows, ensure_ascii=False, default=str))
            self._write_completion_log_rows(rows, step=step)
        return rows

    @staticmethod
    def _cleanup_completion_hub_resources(
        scheduler: object | None,
        staging: TemporaryDirectory | None,
    ) -> None:
        """Stop a Hub completion CommitScheduler and delete any temporary staging directory."""
        if scheduler is not None:
            stop_fn = getattr(scheduler, "stop", None)
            if callable(stop_fn):
                try:
                    stop_fn()
                except Exception as exc:  # pragma: no cover - best-effort cleanup
                    logger.debug("Failed to stop completion commit scheduler: %s", exc)
            last_future = getattr(scheduler, "last_future", None)
            if last_future is not None and callable(getattr(last_future, "done", None)) and not last_future.done():
                try:
                    last_future.result(timeout=5.0)
                except Exception:  # pragma: no cover - best-effort flush
                    pass
        if staging is not None:
            try:
                staging.cleanup()
            except Exception as exc:  # pragma: no cover - best-effort cleanup
                logger.debug("Failed to clean up completion hub staging directory: %s", exc)

    def close_completion_hub_logging(self) -> None:
        """Stop the background Hub completion scheduler and remove temporary staging files."""
        finalizer = getattr(self, "_completion_hub_finalizer", None)
        self._completion_hub_finalizer = None
        if finalizer is not None:
            finalizer.detach()
        scheduler = getattr(self, "_completion_commit_scheduler", None)
        staging = getattr(self, "_completion_hub_staging", None)
        self._completion_commit_scheduler = None
        self._completion_hub_staging = None
        self._completion_hub_dir = None
        self._cleanup_completion_hub_resources(scheduler, staging)

    def finish(self, *, status: str | None = None) -> None:
        """Release GRPO Hub completion logging resources before base trainer teardown."""
        try:
            self.close_completion_hub_logging()
        finally:
            super().finish(status=status)

    def _prune_completion_hub_staging(self, *, max_staged_files: int = 32) -> None:
        """Prune uploaded and excess staging parquets inside the remote Hub staging tempdir."""
        staging = getattr(self, "_completion_hub_staging", None)
        hub_dir = getattr(self, "_completion_hub_dir", None)
        if staging is None or hub_dir is None:
            return
        scheduler = getattr(self, "_completion_commit_scheduler", None)
        lock = getattr(scheduler, "lock", None)
        lock_ctx = lock if lock is not None else contextlib.nullcontext()
        with lock_ctx:
            resolved_hub_dir = hub_dir.resolve()
            last_uploaded = getattr(scheduler, "last_uploaded", None)
            if isinstance(last_uploaded, dict):
                for uploaded_path in list(last_uploaded.keys()):
                    try:
                        candidate = Path(uploaded_path)
                        if candidate.parent.resolve() == resolved_hub_dir and candidate.exists():
                            candidate.unlink(missing_ok=True)
                            last_uploaded.pop(uploaded_path, None)
                    except OSError:
                        pass
            try:
                staged_files = [p for p in hub_dir.glob("*.parquet") if p.is_file()]
            except OSError:
                return
            if len(staged_files) > max_staged_files:
                staged_files.sort(key=lambda p: (p.stat().st_mtime, p.name))
                for stale in staged_files[: len(staged_files) - max_staged_files]:
                    try:
                        stale.unlink(missing_ok=True)
                        if isinstance(last_uploaded, dict):
                            last_uploaded.pop(stale, None)
                    except OSError:
                        pass

    def _setup_completion_hub_logging(self) -> None:
        """Prepare local completion logs and optional Hub background uploads."""
        if not bool(getattr(self.arguments, "log_completions", False)):
            return
        if int(jax.process_index()) != 0:
            return

        save_root = self.arguments._get_save_directory(create=True)
        if save_root is None:
            # Completion logging does not require a model-specific checkpoint name.
            save_root = getattr(self.arguments, "save_directory", None)
        if save_root is None:
            return
        completion_log_dir = ePath(str(save_root)) / "completions"
        completion_log_dir.mkdir(parents=True, exist_ok=True)
        self._completion_log_dir = completion_log_dir

        repo_id = self.arguments.log_completions_hub_repo
        if repo_id is None:
            return
        if getattr(self, "_completion_commit_scheduler", None) is not None:
            return

        from huggingface_hub import CommitScheduler, create_repo

        staging: TemporaryDirectory | None = None
        if is_remote_path(completion_log_dir):
            staging = TemporaryDirectory(prefix="easydel-completions-")
            hub_dir = Path(staging.name)
        else:
            hub_dir = Path(str(completion_log_dir))

        try:
            create_repo(repo_id, repo_type="dataset", exist_ok=True)
            scheduler = CommitScheduler(
                repo_id=repo_id,
                repo_type="dataset",
                folder_path=hub_dir,
                every=2,
                allow_patterns=["*.parquet"],
            )
        except BaseException:
            if staging is not None:
                try:
                    staging.cleanup()
                except Exception:
                    pass
            self._completion_hub_staging = None
            self._completion_hub_dir = None
            self._completion_commit_scheduler = None
            raise

        self._completion_hub_staging = staging
        self._completion_hub_dir = hub_dir
        self._completion_commit_scheduler = scheduler
        self._completion_hub_finalizer = weakref.finalize(
            self,
            self._cleanup_completion_hub_resources,
            scheduler,
            staging,
        )

    def _write_completion_log_rows(self, rows: list[dict[str, object]], *, step: int | None) -> UniversalPath | None:
        """Write completion rows as parquet and trigger the optional Hub scheduler."""
        if int(jax.process_index()) != 0 or not rows:
            return None
        completion_log_dir = getattr(self, "_completion_log_dir", None)
        if completion_log_dir is None:
            self._setup_completion_hub_logging()
            completion_log_dir = getattr(self, "_completion_log_dir", None)
        if completion_log_dir is None:
            return None

        import pandas as pd

        step_value = -1 if step is None else int(step)
        enriched_rows = [
            {
                "step": step_value,
                "process_index": int(jax.process_index()),
                **row,
            }
            for row in rows
        ]
        filename = f"step-{step_value:08d}-process-{int(jax.process_index()):05d}.parquet"
        path = ePath(str(completion_log_dir)) / filename
        parquet_bytes = pd.DataFrame(enriched_rows).to_parquet(index=False)
        path.write_bytes(parquet_bytes)
        hub_dir = getattr(self, "_completion_hub_dir", None)
        scheduler = getattr(self, "_completion_commit_scheduler", None)
        if hub_dir is not None and is_remote_path(path):
            self._prune_completion_hub_staging()
            lock = getattr(scheduler, "lock", None)
            lock_ctx = lock if lock is not None else contextlib.nullcontext()
            with lock_ctx:
                (hub_dir / filename).write_bytes(parquet_bytes)
            self._prune_completion_hub_staging()

        trigger = getattr(scheduler, "trigger", None)
        if callable(trigger):
            trigger()
        return path

    @staticmethod
    def _broadcast_host_object(obj: tp.Any) -> tp.Any:
        """Broadcast a Python object from process 0 to all hosts on multi-host meshes."""
        if int(jax.process_count()) <= 1:
            return obj
        is_primary = int(jax.process_index()) == 0
        payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL) if is_primary else b""
        length = int(multihost_utils.broadcast_one_to_all(np.asarray(len(payload), dtype=np.int64)))
        if length == 0:
            return None
        if is_primary:
            buf = np.frombuffer(payload, dtype=np.uint8).copy()
        else:
            buf = np.zeros((length,), dtype=np.uint8)
        synced = np.asarray(multihost_utils.broadcast_one_to_all(buf), dtype=np.uint8)
        return pickle.loads(synced.tobytes())

    def _maybe_run_tool_call_generation_loop(
        self,
        *,
        state: EasyDeLState,
        results,
        completion_mask: jax.Array,
    ):
        """Execute GRPO tools and regenerate until calls stop or budget is exhausted."""
        if not self._tool_call_loop_enabled():
            return results, completion_mask

        raw_texts = self._coerce_generation_texts(results.raw_text, fallback=results.text)
        visible_texts = self._coerce_generation_texts(results.text, fallback=raw_texts)
        target_len = int(results.completion_ids.shape[0])
        tool_call_records = self._coerce_generation_metadata_list(results.tool_calls, target_len=target_len)
        finish_reason_records = self._coerce_generation_metadata_list(
            getattr(results, "finish_reason", None),
            target_len=target_len,
        )
        # Synchronize tool-call state from process 0 on multi-host meshes so every
        # host enters and exits collective `self.rollout(...)` calls in lockstep.
        if int(jax.process_count()) > 1:
            tool_call_records = self._broadcast_host_object(tool_call_records)
            finish_reason_records = self._broadcast_host_object(finish_reason_records)
        if not any(tool_call_records):
            return results, completion_mask

        host_completion_ids = np.asarray(jax.device_get(results.completion_ids), dtype=np.int32)
        host_completion_mask = np.asarray(jax.device_get(completion_mask), dtype=np.int32)
        max_completion_length = (
            max(int(host_completion_ids.shape[1]), self._full_completion_width())
            if self.supports_dynamic_sequence_buckets()
            else int(host_completion_ids.shape[1])
        )
        pad_token_id = int(self._pad_token_id or 0)

        completion_rows: list[list[int]] = []
        completion_mask_rows: list[list[int]] = []
        sampling_logps = getattr(results, "sampling_per_token_logps", None)
        sampling_rows = None
        if sampling_logps is not None:
            host_sampling_logps = np.asarray(jax.device_get(sampling_logps), dtype=np.float32)
            sampling_rows = [
                row[mask.astype(bool)].tolist()
                for row, mask in zip(host_sampling_logps, host_completion_mask, strict=True)
            ]
        for ids, mask in zip(host_completion_ids, host_completion_mask, strict=True):
            active = [int(token) for token, keep in zip(ids.tolist(), mask.tolist(), strict=True) if keep]
            completion_rows.append(active)
            completion_mask_rows.append([1] * len(active))

        if len(raw_texts) < target_len:
            raw_texts.extend([""] * (target_len - len(raw_texts)))
        if len(visible_texts) < target_len:
            visible_texts.extend(raw_texts[len(visible_texts) : target_len])
        raw_texts = raw_texts[:target_len]
        visible_texts = visible_texts[:target_len]

        completion_prompts = results.completion_prompts or []
        if len(completion_prompts) < target_len:
            completion_prompts = [*completion_prompts, *([None] * (target_len - len(completion_prompts)))]

        # Follow-up requests condition on exact tokens: the prompt row's real ids, then the completion so far.
        host_prompt_ids = np.asarray(jax.device_get(results.prompt_ids), dtype=np.int32)
        host_prompt_mask = np.asarray(jax.device_get(results.prompt_mask), dtype=np.int32)
        if host_prompt_ids.ndim == 1:
            host_prompt_ids = host_prompt_ids[None, :]
            host_prompt_mask = host_prompt_mask[None, :]
        rows_per_prompt = max(target_len // max(host_prompt_ids.shape[0], 1), 1)
        prompt_token_rows = [
            [int(token) for token in ids[keep.astype(bool)]]
            for ids, keep in zip(host_prompt_ids, host_prompt_mask, strict=True)
        ]

        active_indices = [idx for idx, calls in enumerate(tool_call_records) if calls]
        max_iterations = self.arguments.max_tool_calling_iterations
        if max_iterations is None:
            max_iterations = max_completion_length

        is_multihost = int(jax.process_count()) > 1
        is_primary = int(jax.process_index()) == 0

        uses_default_rollout = (
            "rollout" not in getattr(self, "__dict__", {})
            and getattr(type(self), "rollout", None) is BaseTrainer.rollout
        )
        can_cb_fn = getattr(self, "can_use_continuous_rollout", None)
        use_continuous_tools = (
            uses_default_rollout
            and state is not None
            and callable(can_cb_fn)
            and bool(can_cb_fn(state))
            and callable(getattr(self, "run_continuous_rollout_session", None))
        )

        iteration = 0
        ran_followup_rollout = False
        try:
            if use_continuous_tools and active_indices:
                import concurrent.futures
                import copy
                import threading

                from .._shared.esurge_generation import extract_completion_tokens_and_logps

                ran_followup_rollout = True
                length_bound = generation_length_bound(self.arguments)
                base_sp = self.resolve_rollout_sampling_params(
                    config_overrides={"num_return_sequences": 1},
                    require_logprobs=True,
                    detokenize=True,
                )

                def _continuous_tool_leader(session: tp.Any) -> dict[str, tp.Any]:
                    nonlocal sampling_rows
                    done_count = 0
                    done_lock = threading.Lock()
                    total_active = len(active_indices)
                    row_has_logps = sampling_rows is not None
                    per_idx_updates: dict[int, dict[str, tp.Any]] = {}

                    def _run_sequence(idx: int) -> tuple[int, dict[str, tp.Any]]:
                        nonlocal done_count
                        c_tokens = list(completion_rows[idx])
                        c_mask = list(completion_mask_rows[idx])
                        c_lps = list(sampling_rows[idx]) if (row_has_logps and sampling_rows is not None) else None
                        raw_t = raw_texts[idx]
                        vis_t = visible_texts[idx]
                        fin_r = finish_reason_records[idx]
                        t_calls = tool_call_records[idx]
                        p_tokens = prompt_token_rows[idx // rows_per_prompt]
                        p_text = self._completion_prompt_to_text(completion_prompts[idx])

                        local_iter = 0
                        while t_calls and local_iter < max_iterations and not session.stop_event.is_set():
                            obs = self._execute_tool_calls_as_observation(t_calls)
                            if not obs:
                                break
                            observation_text = f"\n{obs}\n"
                            observation_tokens = self._encode_tool_loop_fragment(observation_text)
                            remaining = max_completion_length - len(c_tokens)
                            if remaining <= 0:
                                fin_r = "length"
                                break
                            if len(observation_tokens) >= remaining:
                                observation_tokens = observation_tokens[:remaining]
                                fin_r = "length"
                            c_tokens.extend(observation_tokens)
                            c_mask.extend([0] * len(observation_tokens))
                            if c_lps is not None:
                                c_lps.extend([0.0] * len(observation_tokens))
                            raw_t = f"{raw_t}{observation_text}"
                            vis_t = f"{vis_t}{observation_text}"

                            remaining = max_completion_length - len(c_tokens)
                            if remaining <= 0:
                                fin_r = "length"
                                break
                            ctx_tokens = p_tokens + c_tokens
                            if length_bound > 1 and len(ctx_tokens) > (length_bound - 1):
                                ctx_tokens = ctx_tokens[-(length_bound - 1) :]
                            turn_max_new = clamp_new_tokens_to_bound(
                                self.arguments,
                                prompt_len=len(ctx_tokens),
                                max_new_tokens=remaining,
                            )
                            if turn_max_new <= 0:
                                fin_r = "length"
                                break
                            turn_sp = copy.copy(base_sp)
                            turn_sp.n = 1
                            turn_sp.max_tokens = int(turn_max_new)
                            req_out = session.generate_request_output(
                                f"{p_text}{raw_t}",
                                prompt_token_ids=ctx_tokens,
                                sampling_params=turn_sp,
                            )
                            tok_ids, lps, row_finish = extract_completion_tokens_and_logps(
                                req_out,
                                max_new_tokens=turn_max_new,
                            )
                            comp0 = (getattr(req_out, "outputs", None) or [None])[0]
                            truncated_by_budget = len(tok_ids) > remaining
                            active_tokens = tok_ids[:remaining]
                            c_tokens.extend(active_tokens)
                            c_mask.extend([1] * len(active_tokens))
                            if c_lps is not None:
                                if lps is not None and len(lps) >= len(active_tokens):
                                    c_lps.extend(lps[: len(active_tokens)])
                                else:
                                    c_lps = None
                            if comp0 is not None:
                                comp_vis = str(getattr(comp0, "text", "") or "")
                                comp_raw = str(getattr(comp0, "raw_text", None) or comp_vis)
                                raw_t = f"{raw_t}{comp_raw}"
                                vis_t = f"{vis_t}{comp_vis}"
                                t_calls = getattr(comp0, "tool_calls", None)
                            else:
                                t_calls = None
                            if truncated_by_budget or row_finish == "length":
                                fin_r = "length"
                            elif row_finish is not None:
                                fin_r = row_finish
                            if row_finish == "abort":
                                break
                            local_iter += 1

                        with done_lock:
                            done_count += 1
                            cur_done = done_count
                        session.arm_straggler_cutoff(
                            cur_done,
                            total_active,
                            unfinished_count_fn=lambda: max(0, total_active - done_count),
                        )
                        return idx, {
                            "tokens": c_tokens,
                            "mask": c_mask,
                            "logps": c_lps,
                            "raw_text": raw_t,
                            "visible_text": vis_t,
                            "finish_reason": fin_r,
                            "tool_calls": t_calls,
                        }

                    workers = max(1, min(total_active, 32))
                    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                        futs = [pool.submit(_run_sequence, idx) for idx in active_indices]
                        for fut in concurrent.futures.as_completed(futs):
                            idx_done, payload = fut.result()
                            per_idx_updates[idx_done] = payload
                    return {str(k): v for k, v in per_idx_updates.items()}

                synced_updates = self.run_continuous_rollout_session(
                    state=state,
                    prompt_len=int(results.prompt_ids.shape[-1]),
                    max_new_tokens=max_completion_length,
                    sampling_params=base_sp,
                    leader_fn=_continuous_tool_leader,
                    serialize_fn=lambda obj: json.dumps(obj, default=str).encode("utf-8"),
                    deserialize_fn=lambda raw: json.loads(raw.decode("utf-8")) if raw else {},
                    request_prefix="ed-grpo-tool",
                )
                for k_str, upd in synced_updates.items():
                    idx = int(k_str)
                    completion_rows[idx] = [int(t) for t in upd["tokens"]]
                    completion_mask_rows[idx] = [int(m) for m in upd["mask"]]
                    if sampling_rows is not None:
                        if upd["logps"] is None:
                            sampling_rows = None
                        else:
                            sampling_rows[idx] = [float(x) for x in upd["logps"]]
                    raw_texts[idx] = str(upd["raw_text"])
                    visible_texts[idx] = str(upd["visible_text"])
                    finish_reason_records[idx] = upd["finish_reason"]
                    tool_call_records[idx] = upd["tool_calls"]
                active_indices = []

            while active_indices and iteration < max_iterations:
                if not is_multihost or is_primary:
                    observations_by_idx: dict[int, str] = {}
                    for idx in active_indices:
                        obs = self._execute_tool_calls_as_observation(tool_call_records[idx])
                        if obs:
                            observations_by_idx[idx] = obs
                else:
                    observations_by_idx = {}
                if is_multihost:
                    observations_by_idx = self._broadcast_host_object(observations_by_idx)

                loop_prompts: list[str] = []
                loop_indices: list[int] = []
                for idx in active_indices:
                    observation = observations_by_idx.get(idx)
                    if not observation:
                        continue

                    observation_text = f"\n{observation}\n"
                    observation_tokens = self._encode_tool_loop_fragment(observation_text)
                    remaining = max_completion_length - len(completion_rows[idx])
                    if remaining <= 0:
                        finish_reason_records[idx] = "length"
                        continue
                    if len(observation_tokens) >= remaining:
                        observation_tokens = observation_tokens[:remaining]
                        finish_reason_records[idx] = "length"
                    completion_rows[idx].extend(observation_tokens)
                    completion_mask_rows[idx].extend([0] * len(observation_tokens))
                    if sampling_rows is not None:
                        sampling_rows[idx].extend([0.0] * len(observation_tokens))
                    raw_texts[idx] = f"{raw_texts[idx]}{observation_text}"
                    visible_texts[idx] = f"{visible_texts[idx]}{observation_text}"

                    remaining = max_completion_length - len(completion_rows[idx])
                    if remaining <= 0:
                        finish_reason_records[idx] = "length"
                        continue
                    prompt_text = self._completion_prompt_to_text(completion_prompts[idx])
                    loop_prompts.append(f"{prompt_text}{raw_texts[idx]}")
                    loop_indices.append(idx)

                if is_multihost:
                    synced_step = self._broadcast_host_object(
                        (
                            loop_indices,
                            loop_prompts,
                            [prompt_token_rows[idx // rows_per_prompt] + completion_rows[idx] for idx in loop_indices],
                            max((max_completion_length - len(completion_rows[idx]) for idx in loop_indices), default=0),
                        )
                    )
                    loop_indices, loop_prompts, loop_token_rows, max_new_tokens = synced_step
                else:
                    loop_token_rows = [
                        prompt_token_rows[idx // rows_per_prompt] + completion_rows[idx] for idx in loop_indices
                    ]
                    max_new_tokens = max(
                        (max_completion_length - len(completion_rows[idx]) for idx in loop_indices),
                        default=0,
                    )

                if not loop_prompts or max_new_tokens <= 0:
                    break

                length_bound = generation_length_bound(self.arguments)
                if length_bound > 1:
                    max_loop_prompt = length_bound - 1
                    loop_token_rows = [
                        row[-max_loop_prompt:] if len(row) > max_loop_prompt else row for row in loop_token_rows
                    ]
                loop_width = max(len(row) for row in loop_token_rows)
                max_new_tokens = clamp_new_tokens_to_bound(
                    self.arguments,
                    prompt_len=loop_width,
                    max_new_tokens=max_new_tokens,
                )
                loop_input_ids = np.asarray(
                    [[pad_token_id] * (loop_width - len(row)) + row for row in loop_token_rows], dtype=np.int32
                )
                loop_attention_mask = np.asarray(
                    [[0] * (loop_width - len(row)) + [1] * len(row) for row in loop_token_rows], dtype=np.int32
                )
                ran_followup_rollout = True
                followup_results = self.rollout(
                    input_ids=loop_input_ids,
                    attention_mask=loop_attention_mask,
                    prompts=loop_prompts,
                    state=state,
                    apply_chat_template=False,
                    shard_inputs=True,
                    all_gather=False,
                    release_runtime_after_generation=False,
                    config_overrides={
                        "max_new_tokens": max_new_tokens,
                        "num_return_sequences": 1,
                    },
                )
                followup_mask = np.asarray(jax.device_get(followup_results.completion_mask), dtype=np.int32)
                followup_ids = np.asarray(jax.device_get(followup_results.completion_ids), dtype=np.int32)
                followup_raw = self._coerce_generation_texts(followup_results.raw_text, fallback=followup_results.text)
                followup_visible = self._coerce_generation_texts(followup_results.text, fallback=followup_raw)
                followup_tool_calls = self._coerce_generation_metadata_list(
                    followup_results.tool_calls,
                    target_len=len(loop_indices),
                )
                followup_finish_reasons = self._coerce_generation_metadata_list(
                    getattr(followup_results, "finish_reason", None),
                    target_len=len(loop_indices),
                )
                if is_multihost:
                    followup_tool_calls = self._broadcast_host_object(followup_tool_calls)
                    followup_finish_reasons = self._broadcast_host_object(followup_finish_reasons)

                followup_logps = getattr(followup_results, "sampling_per_token_logps", None)
                if followup_logps is None:
                    sampling_rows = None
                else:
                    followup_logps = np.asarray(jax.device_get(followup_logps), dtype=np.float32)
                next_active: list[int] = []
                for row, idx in enumerate(loop_indices):
                    remaining = max_completion_length - len(completion_rows[idx])
                    if remaining <= 0:
                        finish_reason_records[idx] = "length"
                        continue
                    raw_active_tokens = [
                        int(token)
                        for token, keep in zip(followup_ids[row].tolist(), followup_mask[row].tolist(), strict=True)
                        if keep
                    ]
                    truncated_by_budget = len(raw_active_tokens) > remaining
                    active_tokens = raw_active_tokens[:remaining]
                    completion_rows[idx].extend(active_tokens)
                    completion_mask_rows[idx].extend([1] * len(active_tokens))
                    if sampling_rows is not None:
                        sampled = followup_logps[row][followup_mask[row].astype(bool)][:remaining]
                        sampling_rows[idx].extend(sampled.tolist())
                    if row < len(followup_raw):
                        raw_texts[idx] = f"{raw_texts[idx]}{followup_raw[row]}"
                    if row < len(followup_visible):
                        visible_texts[idx] = f"{visible_texts[idx]}{followup_visible[row]}"
                    tool_call_records[idx] = followup_tool_calls[row]
                    row_finish_reason = followup_finish_reasons[row] if row < len(followup_finish_reasons) else None
                    if truncated_by_budget or row_finish_reason == "length":
                        finish_reason_records[idx] = "length"
                    elif row_finish_reason is not None:
                        finish_reason_records[idx] = row_finish_reason
                    if followup_tool_calls[row] and len(completion_rows[idx]) < max_completion_length:
                        next_active.append(idx)

                active_indices = next_active
                iteration += 1
        finally:
            sampling = _SAMPLING_PASS.get()
            held = sampling is not None and sampling.trainer is self and sampling.holds_runtime
            if ran_followup_rollout and state is not None and not held:
                release_runtime = getattr(self, "release_generation_runtime", None)
                if callable(release_runtime):
                    release_runtime(state=state)

        target_completion_length = max_completion_length
        if self.supports_dynamic_sequence_buckets():
            max_observed_comp_len = max((len(ids) for ids in completion_rows), default=0)
            _, target_completion_length = self.resolve_dynamic_sequence_widths(
                prompt_width=int(results.prompt_ids.shape[-1]),
                max_comp_width=max_completion_length,
                max_observed_comp_len=max_observed_comp_len,
                sync_multihost=True,
            )

        padded_ids = []
        padded_masks = []
        padded_attention_masks = []
        for ids, mask in zip(completion_rows, completion_mask_rows, strict=True):
            ids = ids[:target_completion_length]
            mask = mask[:target_completion_length]
            pad_len = target_completion_length - len(ids)
            padded_ids.append([*ids, *([pad_token_id] * pad_len)])
            padded_masks.append([*mask, *([0] * pad_len)])
            padded_attention_masks.append([*([1] * len(ids)), *([0] * pad_len)])

        completion_ids = jnp.asarray(np.asarray(padded_ids, dtype=np.int32))
        completion_mask = jnp.asarray(np.asarray(padded_masks, dtype=np.int32))
        generation_factor = completion_ids.shape[0] // max(results.prompt_ids.shape[0], 1)
        generation_factor = max(generation_factor, 1)
        prompt_rows = results.prompt_ids.repeat(generation_factor, 0)
        sequences = jnp.concatenate([prompt_rows, completion_ids], axis=-1)
        extra_updates: dict[str, tp.Any] = {}
        if hasattr(results, "finish_reason"):
            extra_updates["finish_reason"] = finish_reason_records
        if hasattr(results, "sampling_per_token_logps"):
            extra_updates["sampling_per_token_logps"] = (
                None
                if sampling_rows is None
                else jnp.asarray(
                    np.asarray(
                        [
                            [*row[:target_completion_length], *([0.0] * max(0, target_completion_length - len(row)))]
                            for row in sampling_rows
                        ],
                        dtype=np.float32,
                    )
                )
            )
        return (
            results._replace(
                sequences=sequences,
                completion_ids=completion_ids,
                completion_mask=jnp.asarray(np.asarray(padded_attention_masks, dtype=np.int32)),
                text=visible_texts,
                raw_text=raw_texts,
                tool_calls=tool_call_records,
                **extra_updates,
            ),
            completion_mask,
        )

    @property
    def step_sharding(self):
        """Return the :class:`NamedSharding` used for per-step batch tensors."""
        return NamedSharding(
            mesh=self.model.mesh,
            spec=self.arguments.step_partition_spec,
        )

    def _grpo_step_static_args(
        self,
        *,
        num_generations: int,
        is_train: bool,
        straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None,
    ) -> tuple[tp.Any, ...]:
        """Positional static arguments bound to :func:`grpo_step` after ``(state, batch)``.

        The order matches ``grpo_step``'s signature from ``num_generations`` onward.

        Args:
            num_generations: Completions per prompt for this phase.
            is_train: Whether the tuple drives the training (``True``) or evaluation step.
            straight_through_emulator: Optional QAT straight-through emulator.

        Returns:
            The static-argument tuple.
        """
        return (
            num_generations,
            self.arguments.beta,
            self.arguments.loss_config,
            self.scheduler,
            self.arguments.step_partition_spec,
            self.arguments.gradient_accumulation_steps if is_train else 1,
            is_train,
            self.loss_type,
            self.epsilon,
            self.epsilon_high,
            self.delta,
            self.importance_sampling_level,
            self.top_entropy_quantile,
            self.arguments.completion_chunk_size,
            self.arguments.max_loss_completion_tokens,
            self.arguments.logprob_vocab_chunk_size,
            self.arguments.sapo_temperature_pos,
            self.arguments.sapo_temperature_neg,
            self.arguments.vespo_k_pos,
            self.arguments.vespo_lambda_pos,
            self.arguments.vespo_k_neg,
            self.arguments.vespo_lambda_neg,
            self.arguments.off_policy_mask_threshold,
            self.arguments.use_bias_correction_kl,
            straight_through_emulator,
            getattr(self.arguments, "divergence_type", None) if self.loss_type == "dppo" else None,
            getattr(self.arguments, "clip_ratio_c", 20.0),
            self.kl_estimator,
            self.arguments.off_policy_k3_threshold,
            self.arguments.off_policy_min_acceptance,
            self.arguments.startup_behavior_k3_max,
            self.arguments.startup_behavior_tail_fraction_max,
            bool(getattr(self.arguments, "prefix_shared_forward", False)),
            float(getattr(self.arguments, "loop_rltt_aux_weight", 0.0) or 0.0),
            float(getattr(self.arguments, "sn_bridge_gamma", 0.5)),
            float(
                self.arguments.generation_temperature
                if getattr(self.arguments, "generation_temperature", None) is not None
                else getattr(self.arguments, "temperature", 1.0)
            ),
        )

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Build the JIT-compiled GRPO training/evaluation step functions.

        Resolves the optional QAT straight-through emulator, wires up
        the captured static-arg tuples for both training and
        evaluation passes (``num_generations``, ``beta``, loss type,
        clip bounds, importance-sampling level, chunk sizes, ...),
        compiles :func:`grpo_step` once for each mode under the
        active MPMD pipeline schedule, and registers the sharded
        reference-model forward callable used inside
        :meth:`_preprocess_batch_input`.

        Returns:
            ``TrainerConfigureFunctionOutput`` with the sharded
            training / evaluation step callables, the model mesh, and
            the streaming checkpoint manager.
        """
        mesh = self.model.mesh

        empty_sharding = replicated_named_sharding(mesh)
        straight_through_emulator = resolve_straight_through_emulator(
            quantization_mode=self.arguments.quantization_mode,
            quantization_group_size=self.arguments.quantization_group_size,
            quantization_bits=self.arguments.quantization_bits,
            tensor_straight_through=self.arguments.tensor_straight_through,
            straight_through_emulator=self.arguments.straight_through_emulator,
        )

        self._train_shared_fn_static_args = self._grpo_step_static_args(
            num_generations=self.num_generations,
            is_train=True,
            straight_through_emulator=straight_through_emulator,
        )

        static_argnames = tuple(range(2, 2 + len(self._train_shared_fn_static_args)))

        self._runtime_trace("train.compile_wrapper.begin")
        sharded_training_step_function = compile_trainer_step(
            grpo_step,
            in_shardings=(self.state_shardings, empty_sharding),
            out_shardings=(self.state_shardings, empty_sharding),
            donate_argnums=(0,),
            static_argnums=static_argnames,
            mesh=self.model.mesh,
            schedule=self.arguments.mpmd_scheduler,
            arguments=self.arguments,
        )
        self._runtime_trace("train.compile_wrapper.end")

        self._eval_shared_fn_static_args = self._grpo_step_static_args(
            num_generations=self.eval_num_generations,
            is_train=False,
            straight_through_emulator=straight_through_emulator,
        )

        self._runtime_trace("eval.compile_wrapper.begin")
        sharded_evaluation_step_function = compile_trainer_step(
            grpo_step,
            in_shardings=(self.eval_state_shardings, empty_sharding),
            out_shardings=empty_sharding,
            static_argnums=static_argnames,
            mesh=self.model.mesh,
            schedule=self.arguments.mpmd_scheduler,
            arguments=self.arguments,
        )
        self._runtime_trace("eval.compile_wrapper.end")

        use_ref_bypass = self._uses_ref_bypass_loop_core()
        if self.ref_state is not None or use_ref_bypass:
            ref_source_state = self.model_state if use_ref_bypass else self.ref_state
            assert ref_source_state is not None
            ref_graphdef = ref_source_state.graphdef
            ref_model_callable = getattr(self.model, "forward", self.model)

            def _compute_refmodel_logps(
                graphtree,
                graphother,
                ids,
                mask,
                model_kwargs,
                prompt_length: int,
            ):
                """Sharded reference-model per-token log-prob forward.

                Stops gradients through the reference parameters, applies
                the trainer's step partition spec, and dispatches to
                :func:`get_per_token_logps` with the runtime ``prompt_length`` and
                configured vocab chunk size.

                Args:
                    graphtree: Reference trainable graphstate.
                    graphother: Reference frozen graphother.
                    ids: Token id array ``[batch, seq_len]``.
                    mask: Attention mask ``[batch, seq_len]``.
                    model_kwargs: Normalized dict of additional model kwargs.
                    prompt_length: Static runtime prompt width ``prompt_ids.shape[-1]``.

                Returns:
                    ``[batch, seq_len - prompt_length]`` reference log-probabilities.
                """
                graphtree = jax.tree_util.tree_map(
                    lambda x: jax.lax.stop_gradient(x) if hasattr(x, "shape") else x,
                    graphtree,
                )
                graphother = jax.tree_util.tree_map(
                    lambda x: jax.lax.stop_gradient(x) if hasattr(x, "shape") else x,
                    graphother,
                )
                apply = spx.bind(ref_graphdef, graphtree.merge(graphother, copy=False))
                with apply.mesh:
                    ids = with_sharding_constraint(
                        ids,
                        self.arguments.step_partition_spec,
                        mesh=apply.mesh,
                        ignore_mpmd=True,
                    )
                    mask = with_sharding_constraint(
                        mask,
                        self.arguments.step_partition_spec,
                        mesh=apply.mesh,
                        ignore_mpmd=True,
                    )
                    normalized_kwargs = normalize_generation_model_kwargs(
                        model_kwargs,
                        model_callable=getattr(apply, "forward", apply),
                    )
                    with bypass_loop_core(True) if use_ref_bypass else contextlib.nullcontext():
                        return get_per_token_logps(
                            apply,
                            ids,
                            mask,
                            prompt_length,
                            model_kwargs=normalized_kwargs,
                            logprob_vocab_chunk_size=self.arguments.logprob_vocab_chunk_size,
                        )

            compiled_refmodel_logps = compile_trainer_step(
                _compute_refmodel_logps,
                mesh=mesh,
                static_argnums=(5,),
                in_shardings=(
                    ref_source_state.shardings.graphstate,
                    ref_source_state.shardings.graphother,
                    empty_sharding,
                    empty_sharding,
                    {key: None for key in normalize_generation_model_kwargs(None).keys()},
                ),
                out_shardings=empty_sharding,
            )

            def _call_refmodel_logps(
                graphtree,
                graphother,
                ids,
                mask,
                model_kwargs=None,
                prompt_length: int | None = None,
            ):
                resolved_prompt_length = (
                    self.arguments.max_prompt_length if prompt_length is None else int(prompt_length)
                )
                normalized_kwargs = normalize_generation_model_kwargs(
                    model_kwargs,
                    model_callable=ref_model_callable,
                )
                return compiled_refmodel_logps(
                    graphtree,
                    graphother,
                    ids,
                    mask,
                    normalized_kwargs,
                    resolved_prompt_length,
                )

            self.compute_refmodel_logps = _call_refmodel_logps
        else:
            # beta == 0: no reference model, so no reference-logps function.
            self.compute_refmodel_logps = None

        def _compute_state_logps(
            model_state: EasyDeLState,
            ids,
            mask,
            model_kwargs=None,
            *,
            prompt_length: int,
            logprob_vocab_chunk_size: int | None,
        ):
            """JIT-compiled policy/teacher per-token log-prob forward."""
            module = model_state.model
            with module.mesh:
                ids = with_sharding_constraint(
                    ids,
                    self.arguments.step_partition_spec,
                    mesh=module.mesh,
                    ignore_mpmd=True,
                )
                mask = with_sharding_constraint(
                    mask,
                    self.arguments.step_partition_spec,
                    mesh=module.mesh,
                    ignore_mpmd=True,
                )
                model_kwargs = normalize_generation_model_kwargs(
                    model_kwargs,
                    model_callable=getattr(module, "forward", module),
                )
                return get_per_token_logps(
                    module,
                    ids,
                    mask,
                    prompt_length,
                    model_kwargs=model_kwargs,
                    logprob_vocab_chunk_size=logprob_vocab_chunk_size,
                )

        def _compute_state_logps_and_topk(
            model_state: EasyDeLState,
            ids,
            mask,
            model_kwargs=None,
            *,
            prompt_length: int,
            topk: int,
        ):
            """JIT-compiled policy log-prob forward with top-k support snapshot."""
            module = model_state.model
            with module.mesh:
                ids = with_sharding_constraint(
                    ids,
                    self.arguments.step_partition_spec,
                    mesh=module.mesh,
                    ignore_mpmd=True,
                )
                mask = with_sharding_constraint(
                    mask,
                    self.arguments.step_partition_spec,
                    mesh=module.mesh,
                    ignore_mpmd=True,
                )
                model_kwargs = normalize_generation_model_kwargs(
                    model_kwargs,
                    model_callable=getattr(module, "forward", module),
                )
                return get_per_token_logps_and_topk(
                    module,
                    ids,
                    mask,
                    prompt_length,
                    topk,
                    model_kwargs=model_kwargs,
                )

        def _compute_state_logps_and_sn_bridge_shadows(
            model_state: EasyDeLState,
            ids,
            mask,
            rng_step,
            model_kwargs=None,
            *,
            prompt_length: int,
            num_shadows: int,
            temperature: float,
            seed: int,
            logprob_vocab_chunk_size: int | None,
        ):
            """JIT-compiled behavior log-prob + SN-Bridge shadow token sampler."""
            module = model_state.model
            with module.mesh:
                ids = with_sharding_constraint(
                    ids,
                    self.arguments.step_partition_spec,
                    mesh=module.mesh,
                    ignore_mpmd=True,
                )
                mask = with_sharding_constraint(
                    mask,
                    self.arguments.step_partition_spec,
                    mesh=module.mesh,
                    ignore_mpmd=True,
                )
                model_kwargs = normalize_generation_model_kwargs(
                    model_kwargs,
                    model_callable=getattr(module, "forward", module),
                )
                rng_key = jax.random.fold_in(jax.random.PRNGKey(int(seed)), rng_step)
                return get_per_token_logps_and_sn_bridge_shadows(
                    module,
                    ids,
                    mask,
                    prompt_length,
                    rng_key,
                    num_shadows=num_shadows,
                    temperature=temperature,
                    model_kwargs=model_kwargs,
                    logprob_vocab_chunk_size=logprob_vocab_chunk_size,
                )

        self.compute_state_logps = compile_trainer_step(
            _compute_state_logps,
            mesh=mesh,
            static_argnames=("prompt_length", "logprob_vocab_chunk_size"),
            out_shardings=empty_sharding,
        )
        self.compute_state_logps_and_topk = compile_trainer_step(
            _compute_state_logps_and_topk,
            mesh=mesh,
            static_argnames=("prompt_length", "topk"),
            out_shardings=(empty_sharding, empty_sharding, empty_sharding),
        )
        self.compute_state_logps_and_sn_bridge_shadows = compile_trainer_step(
            _compute_state_logps_and_sn_bridge_shadows,
            mesh=mesh,
            static_argnames=("prompt_length", "num_shadows", "temperature", "seed", "logprob_vocab_chunk_size"),
            out_shardings=(empty_sharding, empty_sharding, empty_sharding),
        )

        sharded_training_step_function.static_argnums_ = static_argnames
        sharded_evaluation_step_function.static_argnums_ = static_argnames

        self.arguments.ensure_checkpoint_path()
        checkpoint_manager = self.arguments.get_streaming_checkpointer()

        return TrainerConfigureFunctionOutput(
            sharded_training_step_function=sharded_training_step_function,
            sharded_evaluation_step_function=sharded_evaluation_step_function,
            mesh=mesh,
            checkpoint_manager=checkpoint_manager,
        )

    def _esurge_importance_sampling_ratio(self, policy_logps, sampling_logps, completion_mask):
        """Correct rollout/learner drift at token or sequence granularity."""
        policy_f32 = policy_logps.astype(jnp.float32)
        sampling_f32 = sampling_logps.astype(jnp.float32)
        log_ratio = policy_f32 - sampling_f32
        mode = self.arguments.esurge_importance_sampling_mode
        cap = float(self.arguments.esurge_importance_sampling_cap)
        cap_low = getattr(self.arguments, "esurge_importance_sampling_cap_low", None)
        log_cap = jnp.log(cap)
        if mode.endswith("_kpop"):
            kpop_threshold = float(getattr(self.arguments, "esurge_importance_sampling_kpop_threshold", 2.0))
            finite_tok = jnp.isfinite(policy_f32) & jnp.isfinite(sampling_f32)
            safe_p_log = jnp.where(finite_tok, jnp.clip(policy_f32, -80.0, 0.0), 0.0)
            safe_q_log = jnp.where(finite_tok, jnp.clip(sampling_f32, -80.0, 0.0), 0.0)
            prob_eps = jnp.float32(1e-7)
            p = jnp.clip(jnp.exp(safe_p_log), prob_eps, 1.0 - prob_eps)
            q = jnp.clip(jnp.exp(safe_q_log), prob_eps, 1.0 - prob_eps)
            log_p_s = jnp.log(p)
            log_q_s = jnp.log(q)
            log1m_p = jnp.log1p(-p)
            log1m_q = jnp.log1p(-q)
            kl_fwd = p * (log_p_s - log_q_s) + (1.0 - p) * (log1m_p - log1m_q)
            kl_rev = q * (log_q_s - log_p_s) + (1.0 - q) * (log1m_q - log1m_p)
            kpop_kl = jnp.maximum(kl_fwd, kl_rev)
            safe_log_ratio = jnp.where(finite_tok, log_ratio, 0.0)
            if mode.startswith("sequence_"):
                active = (completion_mask > 0).astype(jnp.float32)
                active_count = jnp.maximum(jnp.sum(active, axis=-1, keepdims=True), 1.0)
                seq_kpop_kl = (
                    jnp.sum(jnp.where(completion_mask > 0, kpop_kl, 0.0), axis=-1, keepdims=True) / active_count
                )
                seq_finite = jnp.all(jnp.where(completion_mask > 0, finite_tok, True), axis=-1, keepdims=True)
                seq_log_ratio = jnp.sum(jnp.where(completion_mask > 0, safe_log_ratio, 0.0), axis=-1, keepdims=True)
                in_band = seq_finite & (seq_kpop_kl <= kpop_threshold)
                ratio = jnp.where(in_band, jnp.exp(jnp.clip(seq_log_ratio, -80.0, log_cap)), 0.0)
            else:
                in_band = finite_tok & (kpop_kl <= kpop_threshold)
                ratio = jnp.where(in_band, jnp.exp(jnp.clip(safe_log_ratio, -80.0, log_cap)), 0.0)
                ratio = jnp.where(completion_mask > 0, ratio, 1.0)
            return jax.lax.stop_gradient(ratio)
        if mode.startswith("sequence_"):
            log_ratio = jnp.sum(jnp.where(completion_mask > 0, log_ratio, 0.0), axis=-1, keepdims=True)
        if mode.endswith("_truncate"):
            ratio = jnp.exp(jnp.minimum(log_ratio, log_cap))
        elif mode.endswith("_log_mask"):
            ratio = (jnp.abs(log_ratio) <= log_cap).astype(jnp.float32)
        elif mode.endswith("_icepop"):
            log_cap_low = -log_cap if cap_low is None else jnp.log(float(cap_low))
            in_band = (log_ratio >= log_cap_low) & (log_ratio <= log_cap)
            ratio = jnp.where(in_band, jnp.exp(jnp.clip(log_ratio, log_cap_low, log_cap)), 0.0)
        else:
            ratio = jnp.where(log_ratio <= log_cap, jnp.exp(jnp.minimum(log_ratio, log_cap)), 0.0)
        if mode.startswith("token_"):
            ratio = jnp.where(completion_mask > 0, ratio, 1.0)
        return jax.lax.stop_gradient(ratio)

    def _has_independent_advantages(self) -> bool:
        """Whether the objective adds a signal independent of the group baseline."""
        return bool(getattr(self.arguments, "rkl_advantage", False))

    def _select_rollout_indices(
        self,
        completion_ids,
        completion_mask,
        rewards,
        generation_factor,
        completion_attention_mask=None,
    ):
        """Optionally select completion rows before computing final advantages."""
        return None

    def _should_compute_old_per_token_logps(
        self,
        *,
        is_train: bool,
        needs_dppo: bool,
        needs_esurge_correction: bool,
        needs_off_policy_mask: bool,
    ) -> bool:
        """Return whether training preprocessing should snapshot ``old_per_token_logps``."""
        return bool(
            is_train
            and (self._generation_reuse_span() > 1 or needs_dppo or needs_esurge_correction or needs_off_policy_mask)
        )

    def _call_compute_refmodel_logps(
        self,
        graphstate,
        graphother,
        ids,
        mask,
        model_kwargs,
        *,
        prompt_length: int,
    ):
        """Invoke ``compute_refmodel_logps`` positionally when supported, with safe fallbacks.

        Prefers a 6-argument positional call whenever ``compute_refmodel_logps``
        accepts ``prompt_length`` as its 6th positional parameter, avoiding JAX's
        ``ValueError: pjit does not support kwargs when in_shardings is specified``
        on compiled callables. Falls back to keyword dispatch for keyword-only
        ``prompt_length`` / ``**kwargs`` callables, and to the legacy 5-argument
        signature when ``prompt_length`` is unsupported or rejected by ``pjit``.
        """
        fn = self.compute_refmodel_logps
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            sig = None

        call_mode = "positional"
        has_var_positional = False
        if sig is not None:
            params = list(sig.parameters.values())
            positional_params = [
                p
                for p in params
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            has_var_positional = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params)
            has_var_keyword = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params)
            prompt_param = sig.parameters.get("prompt_length")

            if prompt_param is not None:
                if len(positional_params) == 5 and positional_params[4].name == "prompt_length":
                    call_mode = "no_kwargs"
                elif prompt_param.kind is inspect.Parameter.KEYWORD_ONLY:
                    call_mode = "keyword"
                elif len(positional_params) >= 6 and positional_params[5].name == "prompt_length":
                    call_mode = "positional"
                else:
                    call_mode = "keyword"
            elif has_var_keyword:
                call_mode = "keyword"
            elif has_var_positional:
                call_mode = "positional"
            else:
                call_mode = "legacy5"

        if call_mode == "no_kwargs":
            return fn(graphstate, graphother, ids, mask, prompt_length=prompt_length)

        if call_mode == "legacy5":
            return fn(graphstate, graphother, ids, mask, model_kwargs)

        if call_mode == "positional":
            try:
                return fn(graphstate, graphother, ids, mask, model_kwargs, prompt_length)
            except TypeError as exc:
                msg = str(exc)
                if "positional argument" in msg or "prompt_length" in msg:
                    return fn(graphstate, graphother, ids, mask, model_kwargs)
                raise

        try:
            return fn(graphstate, graphother, ids, mask, model_kwargs, prompt_length=prompt_length)
        except TypeError as exc:
            if "prompt_length" in str(exc):
                return fn(graphstate, graphother, ids, mask, model_kwargs)
            raise
        except ValueError as exc:
            if "pjit does not support kwargs" in str(exc):
                if has_var_positional:
                    return fn(graphstate, graphother, ids, mask, model_kwargs, prompt_length)
                return fn(graphstate, graphother, ids, mask, model_kwargs)
            raise

    def _resolve_state_logps_chunk_size(self) -> int | None:
        """Resolve batch chunk size for ``compute_state_logps`` forward passes.

        Prefers ``ref_logps_chunk_size`` (matching the reference-model log-prob
        chunking path) and falls back to ``arguments.completion_chunk_size`` so
        long-horizon / multi-step rollout waves do not execute an unchunked
        full-wave forward pass when snapshotting ``old_per_token_logps``.
        """
        raw = getattr(self, "ref_logps_chunk_size", None)
        if raw is None:
            raw = getattr(getattr(self, "arguments", None), "completion_chunk_size", None)
        if raw is None:
            return None
        chunk_size = int(raw)
        return chunk_size if chunk_size > 0 else None

    def _call_compute_state_logps(
        self,
        state: EasyDeLState,
        ids,
        mask,
        model_kwargs,
        *,
        prompt_length: int,
        logprob_vocab_chunk_size: int | None,
    ):
        """Run ``compute_state_logps`` in bounded batch chunks when configured."""
        chunk_size = self._resolve_state_logps_chunk_size()
        full_batch_size = int(ids.shape[0])
        if chunk_size is None or full_batch_size <= chunk_size:
            return self.compute_state_logps(
                state,
                ids,
                mask,
                model_kwargs,
                prompt_length=prompt_length,
                logprob_vocab_chunk_size=logprob_vocab_chunk_size,
            )
        chunks = []
        for start in range(0, full_batch_size, chunk_size):
            end = min(start + chunk_size, full_batch_size)
            chunks.append(
                self.compute_state_logps(
                    state,
                    ids[start:end],
                    mask[start:end],
                    slice_prompt_aligned_model_kwargs(
                        model_kwargs,
                        start,
                        end,
                        prompt_batch_size=full_batch_size,
                    ),
                    prompt_length=prompt_length,
                    logprob_vocab_chunk_size=logprob_vocab_chunk_size,
                )
            )
        if isinstance(chunks[0], np.ndarray):
            return np.concatenate(chunks, axis=0)
        return jnp.concatenate(chunks, axis=0)

    def _call_compute_state_logps_and_topk(
        self,
        state: EasyDeLState,
        ids,
        mask,
        model_kwargs,
        *,
        prompt_length: int,
        topk: int,
    ):
        """Run ``compute_state_logps_and_topk`` in bounded batch chunks when configured."""
        chunk_size = self._resolve_state_logps_chunk_size()
        full_batch_size = int(ids.shape[0])
        if chunk_size is None or full_batch_size <= chunk_size:
            return self.compute_state_logps_and_topk(
                state,
                ids,
                mask,
                model_kwargs,
                prompt_length=prompt_length,
                topk=topk,
            )
        logps_chunks = []
        idx_chunks = []
        topk_logps_chunks = []
        for start in range(0, full_batch_size, chunk_size):
            end = min(start + chunk_size, full_batch_size)
            c_logps, c_idx, c_topk_logps = self.compute_state_logps_and_topk(
                state,
                ids[start:end],
                mask[start:end],
                slice_prompt_aligned_model_kwargs(
                    model_kwargs,
                    start,
                    end,
                    prompt_batch_size=full_batch_size,
                ),
                prompt_length=prompt_length,
                topk=topk,
            )
            logps_chunks.append(c_logps)
            idx_chunks.append(c_idx)
            topk_logps_chunks.append(c_topk_logps)
        cat = np.concatenate if isinstance(logps_chunks[0], np.ndarray) else jnp.concatenate
        return cat(logps_chunks, axis=0), cat(idx_chunks, axis=0), cat(topk_logps_chunks, axis=0)

    def _reference_logps(
        self,
        active_ref_state,
        prompt_completion_ids,
        prompt_completion_mask,
        repeated_prompt_model_kwargs,
        prompt_length,
    ):
        """Score the current reference, including chunking for reused rollouts."""
        normalized_repeated_model_kwargs = normalize_generation_model_kwargs(
            repeated_prompt_model_kwargs,
            model_callable=getattr(active_ref_state.model, "forward", active_ref_state.model),
        )
        if self.ref_logps_chunk_size is not None and prompt_completion_ids.shape[0] > self.ref_logps_chunk_size:
            ref_chunks: list[jax.Array] = []
            full_batch_size = int(prompt_completion_ids.shape[0])
            for start in range(0, full_batch_size, self.ref_logps_chunk_size):
                end = min(start + self.ref_logps_chunk_size, full_batch_size)
                ref_chunks.append(
                    self._call_compute_refmodel_logps(
                        active_ref_state.graphstate,
                        active_ref_state.graphother,
                        prompt_completion_ids[start:end],
                        prompt_completion_mask[start:end],
                        slice_prompt_aligned_model_kwargs(
                            normalized_repeated_model_kwargs,
                            start,
                            end,
                            prompt_batch_size=full_batch_size,
                        ),
                        prompt_length=prompt_length,
                    )
                )
            ref_per_token_logps = jnp.concatenate(ref_chunks, axis=0)
        else:
            ref_per_token_logps = self._call_compute_refmodel_logps(
                active_ref_state.graphstate,
                active_ref_state.graphother,
                prompt_completion_ids,
                prompt_completion_mask,
                normalized_repeated_model_kwargs,
                prompt_length=prompt_length,
            )
        return ref_per_token_logps

    def _refresh_cached_reference(self, batch):
        """Refresh only reference scores. Behavior scores stay tied to generation."""
        if batch.get("ref_per_token_logps") is None:
            return batch
        if not getattr(getattr(self, "arguments", None), "sync_ref_model", False) or self.ref_state is None:
            return batch
        prompts = batch["prompt_ids"]
        completions = batch["completion_ids"]
        repeats = completions.shape[0] // prompts.shape[0]
        ids = jnp.concatenate([prompts.repeat(repeats, 0), completions], axis=-1)
        attention = batch.get("completion_attention_mask", batch["completion_mask"])
        mask = jnp.concatenate([batch["prompt_mask"].repeat(repeats, 0), attention], axis=-1)
        model = self.ref_state.model
        kwargs = extract_generation_model_kwargs(batch, model_callable=getattr(model, "forward", model))
        repeated = repeat_prompt_aligned_model_kwargs(
            strip_prompt_only_scoring_model_kwargs(kwargs), repeats, prompt_batch_size=prompts.shape[0]
        )
        return {
            **batch,
            "ref_per_token_logps": self._reference_logps(self.ref_state, ids, mask, repeated, prompts.shape[-1]),
        }

    def _make_replicated_uint32_scalar(self, value: int) -> jax.Array:
        """Create a globally replicated uint32 scalar safe for multi-host SPMD JIT calls."""
        host = np.asarray(int(value) & 0xFFFFFFFF, dtype=np.uint32)
        mesh = getattr(getattr(self, "model", None), "mesh", None)
        if mesh is None:
            return jnp.asarray(host, dtype=jnp.uint32)
        target = replicated_named_sharding(mesh)
        return jax.make_array_from_callback(host.shape, target, lambda index: host[index])

    def _call_compute_state_logps_and_sn_bridge_shadows(
        self,
        state: EasyDeLState,
        ids,
        mask,
        draw_counter: int,
        model_kwargs,
        *,
        prompt_length: int,
        num_shadows: int,
        temperature: float,
        seed: int,
        logprob_vocab_chunk_size: int | None,
    ):
        """Run ``compute_state_logps_and_sn_bridge_shadows`` in bounded batch chunks when configured."""
        chunk_size = self._resolve_state_logps_chunk_size()
        full_batch_size = int(ids.shape[0])
        base_step = int(draw_counter) * 1024
        if chunk_size is None or full_batch_size <= chunk_size:
            return self.compute_state_logps_and_sn_bridge_shadows(
                state,
                ids,
                mask,
                self._make_replicated_uint32_scalar(base_step),
                model_kwargs,
                prompt_length=prompt_length,
                num_shadows=num_shadows,
                temperature=temperature,
                seed=seed,
                logprob_vocab_chunk_size=logprob_vocab_chunk_size,
            )
        logps_chunks = []
        sids_chunks = []
        deltas_chunks = []
        for chunk_idx, start in enumerate(range(0, full_batch_size, chunk_size)):
            end = min(start + chunk_size, full_batch_size)
            c_logps, c_sids, c_deltas = self.compute_state_logps_and_sn_bridge_shadows(
                state,
                ids[start:end],
                mask[start:end],
                self._make_replicated_uint32_scalar(base_step + chunk_idx),
                slice_prompt_aligned_model_kwargs(
                    model_kwargs,
                    start,
                    end,
                    prompt_batch_size=full_batch_size,
                ),
                prompt_length=prompt_length,
                num_shadows=num_shadows,
                temperature=temperature,
                seed=seed,
                logprob_vocab_chunk_size=logprob_vocab_chunk_size,
            )
            logps_chunks.append(c_logps)
            sids_chunks.append(c_sids)
            deltas_chunks.append(c_deltas)
        cat = np.concatenate if isinstance(logps_chunks[0], np.ndarray) else jnp.concatenate
        return cat(logps_chunks, axis=0), cat(sids_chunks, axis=0), cat(deltas_chunks, axis=0)

    def _preprocess_batch_input(
        self,
        state: EasyDeLState,
        batch: dict[str, jax.Array],
        is_train: bool,
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        """Run online generation, score completions, and assemble the GRPO batch.

        For every prompt this hook:

        1. Calls :meth:`rollout` to draw ``num_generations``
           completions per prompt.
        2. Scores completions with the registered reward functions and
           resamples uninformative groups when dynamic sampling is enabled.
        3. Computes reference and policy log-probabilities, deferring
           these forwards until after sampling when retries are possible.
        4. Packs prompt/completion ids, masks, advantages, and reward
           breakdown into a JAX-friendly batch.

        Args:
            state: Current policy state.
            batch: Raw batch from the dataloader (containing prompt
                tokens and any per-prompt side-channel metadata).
            is_train: Whether the call is during training or eval.

        Returns:
            A ``(batch, info)`` tuple where ``batch`` is the JAX-pure
            dict consumed by ``grpo_step`` and ``info`` is a dict of
            timing / reward metrics.
        """
        if is_train:
            cached = self._take_buffered_grpo_batch()
            if cached is not None:
                return self._with_behavior_parity_gate(*cached)

        dynamic_sampling_enabled = is_train and bool(getattr(self.arguments, "dynamic_sampling", False))
        sampling = None
        if dynamic_sampling_enabled and self.arguments.dynamic_sampling_max_attempts > 1:
            sampling = _SamplingPass(self)
        token = _SAMPLING_PASS.set(sampling)
        try:
            scored = self._generate_and_score_batch(state, batch, is_train)
            if dynamic_sampling_enabled:
                scored = self._apply_dynamic_sampling(state, batch, scored)
        finally:
            _SAMPLING_PASS.reset(token)
            if sampling is not None and sampling.holds_runtime:
                self.release_generation_runtime(state=state)
        if sampling is not None:
            scored = self._finalize_deferred_logps(state=state, scored=scored, is_train=is_train)
        if is_train:
            return self._with_behavior_parity_gate(*self._store_buffered_grpo_batch(scored.model_batch, scored.metrics))
        return scored.model_batch, scored.metrics

    def _accepts_batch_key(self, key: str) -> bool:
        """Whether a subclass that whitelists model-batch keys (replay buffers) can carry ``key``.

        Subclasses exposing ``_replay_known_batch_keys`` skip replay entirely when the batch holds
        an unknown key, so optional side tensors are only attached once the subclass lists them.
        Without the key the off-policy contract fails closed (gated steps are skipped).
        """
        known = getattr(self, "_replay_known_batch_keys", None)
        if known is not None and key not in known():
            return False
        if key == "behavior_per_token_logps":
            # Only carried when the off-policy contract is configured, so default batches keep their
            # existing structure (downstream key whitelists, compiled shapes).
            return any(
                getattr(self.arguments, knob, None) is not None
                for knob in ("off_policy_k3_threshold", "off_policy_min_acceptance", "startup_behavior_k3_max")
            )
        return True

    def _make_replicated_int32_scalar(
        self,
        value: int,
        reference: jax.Array | None = None,
    ) -> jax.Array:
        """Create a globally replicated int32 scalar safe for multi-host SPMD JIT calls."""
        host = np.asarray(int(value), dtype=np.int32)
        if reference is not None:
            return match_array_sharding(reference, host, dtype=jnp.int32)
        mesh = getattr(getattr(self, "model", None), "mesh", None)
        if mesh is None:
            return jnp.asarray(host, dtype=jnp.int32)
        target = replicated_named_sharding(mesh)
        if getattr(target, "is_fully_addressable", True):
            return jnp.asarray(host, dtype=jnp.int32)
        return jax.make_array_from_callback(host.shape, target, lambda index: host[index])

    def _with_behavior_parity_gate(
        self,
        model_batch: dict[str, jax.Array],
        metrics: dict[str, float | int | str],
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        """Attach the 0-dim ``behavior_parity_gate`` flag used by the first-step parity check.

        The flag is ``1`` until the host-side check in :meth:`on_step_end` has run once and ``0``
        afterwards; it is always present when ``startup_behavior_k3_max`` is set so the batch
        structure (and the compiled step) never changes between steps.
        """
        if getattr(self.arguments, "startup_behavior_k3_max", None) is None:
            return model_batch, metrics
        model_batch = dict(model_batch)
        pending = not bool(getattr(self, "_startup_behavior_parity_checked", False))
        ref_arr = next((v for v in model_batch.values() if isinstance(v, jax.Array)), None)
        model_batch["behavior_parity_gate"] = self._make_replicated_int32_scalar(int(pending), reference=ref_arr)
        return model_batch, metrics

    def _refresh_behavior_parity_gate_for_step(
        self,
        batch: dict[str, jax.Array],
    ) -> dict[str, jax.Array]:
        """Refresh ``behavior_parity_gate`` on the learner thread right before executing a step.

        In ``async_mode=True``, background rollout workers can preprocess lookahead batches
        before step 0 completes :meth:`on_step_end` (which sets
        ``_startup_behavior_parity_checked = True``). Refreshing the 0-dim flag immediately
        before step dispatch ensures step 0 enforces the startup parity gate while every
        subsequent step (including prefetched lookahead batches) clears it to ``0`` without
        altering the batch pytree structure.
        """
        if not isinstance(batch, collections.abc.Mapping):
            return batch
        if getattr(self.arguments, "startup_behavior_k3_max", None) is None:
            return batch
        pending = not bool(getattr(self, "_startup_behavior_parity_checked", False))
        refreshed = dict(batch)
        existing = refreshed.get("behavior_parity_gate")
        if isinstance(existing, jax.Array):
            refreshed["behavior_parity_gate"] = jnp.full_like(existing, int(pending), dtype=jnp.int32)
        else:
            ref_arr = next((v for v in refreshed.values() if isinstance(v, jax.Array)), None)
            refreshed["behavior_parity_gate"] = self._make_replicated_int32_scalar(int(pending), reference=ref_arr)
        return refreshed

    def _advantage_valid_mask(self, completion_mask: jax.Array | None) -> jax.Array | None:
        """Return per-row mask excluding truncated completions from advantage baselines when configured."""
        if completion_mask is None:
            return None
        if not (
            bool(getattr(self.arguments, "mask_truncated_completions", False))
            and bool(getattr(self.arguments, "exclude_truncated_from_advantage", False))
        ):
            return None
        return jnp.any(completion_mask > 0, axis=-1)

    def _apply_dynamic_sampling(
        self,
        state: EasyDeLState,
        batch: dict[str, jax.Array],
        scored: _ScoredRollout,
    ) -> _ScoredRollout:
        """Re-sample or backfill prompt groups whose advantage-eligible rewards have zero variance.

        In ``"fresh_prompts"`` mode (default, DAPO), attempts ``2..dynamic_sampling_max_attempts``
        draw fresh prompt batches from the active training dataloader hook (falling back to
        re-rolling ``batch`` when no live dataloader hook is attached) and pack any informative
        candidate group into any still-zero-variance slot — swapping both prompt-aligned and
        completion-aligned tensors. In ``"same_batch"`` mode, the original prompt batch is
        re-rolled and groups are replaced in-place by matching prompt index.

        Groups that remain uninformative after ``dynamic_sampling_max_attempts`` are masked out
        of ``completion_mask``, ``difficulty_weights``, and ``advantage_valid_mask`` *before*
        recomputing advantages so filtered groups never distort batch-level whitening or loss
        denominators.

        Args:
            state: Current policy state used for the extra rollouts.
            batch: Raw dataloader batch of the first rollout.
            scored: First scored rollout of ``batch``.

        Returns:
            The merged rollout with ``dynamic_sampling/*`` metrics added.
        """
        model_batch = dict(scored.model_batch)
        metrics = dict(scored.metrics)
        rewards_per_func = scored.rewards_per_func
        reward_weights = scored.reward_weights
        num_rows = int(model_batch["completion_ids"].shape[0])
        num_prompt_groups = max(int(model_batch["prompt_ids"].shape[0]), 1)
        generation_factor = max(num_rows // num_prompt_groups, 1)
        aggregation = self.multi_objective_aggregation
        group_reduction = getattr(self, "_group_reduction", "mean")
        discard_columns = self._discard_columns(int(rewards_per_func.shape[-1]))
        pad_token_id = int(getattr(self, "_pad_token_id", getattr(self, "padding_value", 0)) or 0)
        resample_mode = str(getattr(self.arguments, "dynamic_sampling_resample_mode", "fresh_prompts")).lower()
        fetch_extra_fn = getattr(self, "_dynamic_sampling_fetch_batch_fn", None)
        use_fresh_prompts = resample_mode == "fresh_prompts" and callable(fetch_extra_fn)

        def zero_variance(rewards: jax.Array, completion_mask: jax.Array | None) -> np.ndarray:
            return _zero_variance_groups(
                rewards_per_func=rewards,
                reward_weights=reward_weights,
                generation_factor=generation_factor,
                scale_rewards=self.scale_rewards,
                multi_objective_aggregation=aggregation,
                arguments=self.arguments,
                group_reduction=group_reduction,
                discard_columns=discard_columns,
                advantage_valid_mask=self._advantage_valid_mask(completion_mask),
            )

        zero = zero_variance(rewards_per_func, model_batch.get("completion_mask"))
        num_groups = max(int(zero.size), 1)
        initial_zero = int(zero.sum())
        attempts = 1
        max_attempts = int(self.arguments.dynamic_sampling_max_attempts)
        min_valid_frac = float(getattr(self.arguments, "dynamic_sampling_min_valid_group_frac", 1.0))

        non_swappable_keys = {
            *_COMPLETION_ALIGNED_BATCH_KEYS,
            "advantages",
            "num_items_in_batch",
            "behavior_parity_gate",
            "_papo_reward_delta",
        }

        while attempts < max_attempts and (num_groups - int(zero.sum())) / num_groups < min_valid_frac:
            check_eyvan_reclaim = getattr(self, "_should_save_eyvan_reclaim_checkpoint", None)
            if callable(check_eyvan_reclaim):
                raw_step = getattr(state, "step", 0)
                try:
                    cur_step = int(jax.device_get(raw_step))
                except Exception:
                    cur_step = int(raw_step) if isinstance(raw_step, (int, np.integer)) else 0
                if check_eyvan_reclaim(cur_step) is not None:
                    break
            candidate_raw_batch = fetch_extra_fn() if use_fresh_prompts else batch
            candidate = self._generate_and_score_batch(state, candidate_raw_batch, True)
            attempts += 1
            for key in ("generation_time", "rewarding_time", "grouped_comp_time", "filter_time", "preprocessing_time"):
                if key in candidate.metrics:
                    metrics[key] = float(metrics.get(key, 0.0)) + float(candidate.metrics[key])
            if (
                int(candidate.model_batch["completion_ids"].shape[0]) != num_rows
                or int(candidate.model_batch["prompt_ids"].shape[0]) != num_prompt_groups
                or candidate.rewards_per_func.shape != rewards_per_func.shape
            ):
                continue
            cand_zero = zero_variance(candidate.rewards_per_func, candidate.model_batch.get("completion_mask"))
            if use_fresh_prompts:
                dst_groups = np.flatnonzero(zero)
                src_groups = np.flatnonzero(~cand_zero)
                pack_count = min(dst_groups.size, src_groups.size)
                if pack_count == 0:
                    continue
                dst_groups = dst_groups[:pack_count]
                src_groups = src_groups[:pack_count]
            else:
                take = zero & ~cand_zero
                if not take.any():
                    continue
                dst_groups = np.flatnonzero(take)
                src_groups = dst_groups

            seq_is_mode = str(
                getattr(self.arguments, "esurge_importance_sampling_mode", "token_truncate") or ""
            ).startswith("sequence_")
            aligned_model_batch, aligned_cand_batch = _align_dynamic_sampling_batches(
                model_batch,
                candidate.model_batch,
                pad_token_id=pad_token_id,
                align_prompts=use_fresh_prompts,
                sequence_importance_sampling=seq_is_mode,
            )
            # Never score new completions against a previous attempt's sampling distribution.
            sampling_logps = aligned_model_batch.get("sampling_per_token_logps")
            candidate_logps = aligned_cand_batch.get("sampling_per_token_logps")
            if (sampling_logps is None) != (candidate_logps is None) or (
                sampling_logps is not None
                and candidate_logps is not None
                and sampling_logps.shape != candidate_logps.shape
            ):
                continue
            if use_fresh_prompts:
                prompt_keys_compatible = True
                prompt_swap_specs: list[tuple[str, int]] = []
                for key, current in aligned_model_batch.items():
                    if key in non_swappable_keys or not isinstance(current, jax.Array):
                        continue
                    replacement = aligned_cand_batch.get(key)
                    p_axis = infer_prompt_batch_axis(current, num_prompt_groups, key=key)
                    if p_axis is None:
                        continue
                    if not isinstance(replacement, jax.Array) or replacement.shape != current.shape:
                        prompt_keys_compatible = False
                        break
                    prompt_swap_specs.append((key, p_axis))
                if not prompt_keys_compatible:
                    continue
                model_batch, cand_batch = aligned_model_batch, aligned_cand_batch
                for key, p_axis in prompt_swap_specs:
                    model_batch[key] = _replace_indexed_axis_slots(
                        model_batch[key],
                        cand_batch[key],
                        axis=p_axis,
                        dst_indices=dst_groups,
                        src_indices=src_groups,
                    )
            else:
                model_batch, cand_batch = aligned_model_batch, aligned_cand_batch

            dst_rows = np.concatenate(
                [np.arange(g * generation_factor, (g + 1) * generation_factor, dtype=np.int32) for g in dst_groups]
            )
            src_rows = np.concatenate(
                [np.arange(g * generation_factor, (g + 1) * generation_factor, dtype=np.int32) for g in src_groups]
            )
            for key in (*_COMPLETION_ALIGNED_BATCH_KEYS, "_papo_reward_delta"):
                current = model_batch.get(key)
                replacement = cand_batch.get(key)
                if key == "difficulty_weights" and current is not None and replacement is None:
                    # A candidate without weights discarded nothing and carries no dataset weights, so
                    # every row it contributes has the implicit weight 1. Keeping ``current`` would let a
                    # resampled group inherit the zero weight of the discarded group it replaces.
                    replacement = jnp.ones_like(current)
                elif key == "difficulty_weights" and current is None and replacement is not None:
                    current = jnp.ones_like(replacement)
                    model_batch[key] = current
                if current is None or replacement is None or current.shape != replacement.shape:
                    continue
                model_batch[key] = _replace_indexed_axis_slots(
                    current,
                    replacement,
                    axis=0,
                    dst_indices=dst_rows,
                    src_indices=src_rows,
                )
            rewards_per_func = _replace_indexed_axis_slots(
                rewards_per_func,
                candidate.rewards_per_func,
                axis=0,
                dst_indices=dst_rows,
                src_indices=src_rows,
            )
            zero[dst_groups] = False

        resampled = initial_zero - int(zero.sum())
        if zero.any():
            completion_mask = model_batch["completion_mask"]
            keep_rows = match_array_sharding(completion_mask, np.repeat(~zero, generation_factor), dtype=jnp.bool_)
            model_batch["completion_mask"] = completion_mask * keep_rows[:, None].astype(completion_mask.dtype)
            weights = model_batch.get("difficulty_weights")
            if weights is None:
                weights = jnp.ones_like(keep_rows, dtype=jnp.float32)
            keep_w = keep_rows.reshape((-1,) + (1,) * (weights.ndim - 1)).astype(weights.dtype)
            model_batch["difficulty_weights"] = weights * keep_w

        if resampled > 0 or zero.any():
            base_adv_mask = self._advantage_valid_mask(model_batch.get("completion_mask"))
            if zero.any():
                keep_rows_bool = match_array_sharding(
                    model_batch["completion_mask"], np.repeat(~zero, generation_factor), dtype=jnp.bool_
                )
                effective_adv_mask = keep_rows_bool if base_adv_mask is None else (base_adv_mask & keep_rows_bool)
            else:
                effective_adv_mask = base_adv_mask
            rewards, advantages, std_rewards, is_std_zero = _compute_rewards_and_advantages(
                rewards_per_func=rewards_per_func,
                reward_weights=reward_weights,
                generation_factor=generation_factor,
                scale_rewards=self.scale_rewards,
                multi_objective_aggregation=aggregation,
                arguments=self.arguments,
                group_reduction=group_reduction,
                discard_columns=discard_columns,
                advantage_valid_mask=effective_adv_mask,
            )
            if zero.any():
                keep_rows_bool = match_array_sharding(advantages, np.repeat(~zero, generation_factor), dtype=jnp.bool_)
                advantages = jnp.where(
                    keep_rows_bool.reshape((-1,) + (1,) * (advantages.ndim - 1)),
                    advantages,
                    0.0,
                )
            model_batch["advantages"] = advantages
            logged_rewards = (
                _raw_weighted_rewards(
                    rewards_per_func=rewards_per_func,
                    reward_weights=reward_weights,
                    generation_factor=generation_factor,
                    arguments=self.arguments,
                    discard_columns=discard_columns,
                )
                if aggregation == "normalize_then_sum"
                else rewards
            )
            metrics["reward_mean"] = _host_mean_float(jnp.nanmean(logged_rewards, -1))
            metrics["reward_std"] = _host_scalar_float(jnp.nan_to_num(jnp.nanmean(std_rewards)))
            metrics["frac_reward_zero_std"] = _host_mean_float(is_std_zero.astype(jnp.float32))
            metrics["completion_length"] = _host_mean_float(jnp.sum(model_batch["completion_mask"], -1))
            rl_health_metrics, _, _ = self._compute_grpo_rl_health_metrics(
                rewards=logged_rewards,
                is_std_zero=is_std_zero,
                completion_ids=model_batch["completion_ids"],
                completion_mask=model_batch["completion_mask"],
                completion_attention_mask=model_batch.get("completion_attention_mask"),
                importance_sampling_ratio=model_batch.get("importance_sampling_ratio"),
            )
            metrics.update(rl_health_metrics)
            if discard_columns is not None:
                discarded_rows = _unscorable_group_rows(rewards_per_func, generation_factor, discard_columns)
                discarded_groups = discarded_rows.reshape(-1, max(int(generation_factor), 1))[:, 0]
                num_discarded = int(jax.device_get(jnp.sum(discarded_groups)))
                metrics["rewards/discarded_groups"] = num_discarded
                metrics["rewards/discarded_group_fraction"] = num_discarded / max(int(discarded_groups.shape[0]), 1)
        model_batch["num_items_in_batch"] = jnp.sum(model_batch["completion_mask"])
        metrics["dynamic_sampling/attempts"] = attempts
        metrics["dynamic_sampling/initial_zero_std_group_frac"] = initial_zero / num_groups
        metrics["dynamic_sampling/resampled_group_frac"] = resampled / num_groups
        metrics["dynamic_sampling/filtered_group_frac"] = int(zero.sum()) / num_groups
        return _ScoredRollout(model_batch, metrics, rewards_per_func, reward_weights)

    def _compute_rollout_logps_and_aux(
        self,
        *,
        state: EasyDeLState,
        prompt_ids: jax.Array,
        prompt_mask: jax.Array,
        completion_ids: jax.Array,
        completion_mask: jax.Array,
        completion_attention_mask: jax.Array,
        scoring_prompt_model_kwargs: dict[str, tp.Any],
        rollout_logps: jax.Array | None,
        is_train: bool,
    ) -> tuple[dict[str, jax.Array], float, float]:
        """Return completion-aligned scoring tensors and the reference and policy timings."""
        generation_factor = completion_ids.shape[0] // max(prompt_mask.shape[0], 1)
        prompt_length = int(prompt_ids.shape[-1])
        prompt_completion_ids = jnp.concatenate([prompt_ids.repeat(generation_factor, 0), completion_ids], axis=-1)
        ridmask = prompt_mask.repeat(generation_factor, 0)
        repeated_prompt_model_kwargs = repeat_prompt_aligned_model_kwargs(
            scoring_prompt_model_kwargs,
            generation_factor,
            prompt_batch_size=prompt_mask.shape[0],
        )
        policy_repeated_model_kwargs = normalize_generation_model_kwargs(
            repeated_prompt_model_kwargs,
            model_callable=getattr(state.model, "forward", state.model),
        )
        prompt_completion_mask = jnp.concatenate([ridmask, completion_attention_mask], -1)
        old_per_token_logps = None

        with capture_time() as token_logps_time_fn:
            active_ref_state = state if self._uses_ref_bypass_loop_core() else self.ref_state
            if active_ref_state is None:
                # beta == 0: KL term disabled -> skip the reference forward
                # entirely. The placeholder is never read by the loss.
                ref_per_token_logps = jnp.zeros(
                    (completion_ids.shape[0], completion_ids.shape[1]),
                    dtype=jnp.float32,
                )
            else:
                ref_per_token_logps = self._reference_logps(
                    active_ref_state,
                    prompt_completion_ids,
                    prompt_completion_mask,
                    repeated_prompt_model_kwargs,
                    prompt_length,
                )
        token_logps_time = token_logps_time_fn()
        old_token_logps_time = 0.0
        sampling_topk_indices = None
        sampling_topk_logps = None
        sn_bridge_shadow_ids = None
        sn_bridge_shadow_deltas = None
        loss_type = getattr(self, "loss_type", getattr(self.arguments, "loss_type", None))
        needs_sn_bridge = loss_type == "sn_bridge"
        dppo_divergence_type = getattr(self.arguments, "divergence_type", None) if loss_type == "dppo" else None
        needs_dppo = dppo_divergence_type is not None
        needs_dppo_topk = dppo_divergence_type in {"topk_tv", "topk_kl"}
        needs_esurge_correction = (
            bool(getattr(self.arguments, "esurge_importance_sampling_correction", False)) and rollout_logps is not None
        )
        needs_off_policy_mask = getattr(self.arguments, "off_policy_mask_threshold", None) is not None
        if needs_sn_bridge:
            with capture_time() as old_token_logps_time_fn:
                draw_counter = int(getattr(self, "_sn_bridge_draw_counter", 0))
                self._sn_bridge_draw_counter = draw_counter + 1
                seed_val = int(getattr(self.arguments, "seed", 0) or 0)
                sn_temp = float(
                    self.arguments.generation_temperature
                    if getattr(self.arguments, "generation_temperature", None) is not None
                    else getattr(self.arguments, "temperature", 1.0)
                )
                (
                    old_per_token_logps,
                    sn_bridge_shadow_ids,
                    sn_bridge_shadow_deltas,
                ) = self._call_compute_state_logps_and_sn_bridge_shadows(
                    state,
                    prompt_completion_ids,
                    prompt_completion_mask,
                    draw_counter,
                    policy_repeated_model_kwargs,
                    prompt_length=prompt_length,
                    num_shadows=int(getattr(self.arguments, "sn_bridge_num_shadows", 8)),
                    temperature=sn_temp,
                    seed=seed_val,
                    logprob_vocab_chunk_size=self.arguments.logprob_vocab_chunk_size,
                )
            old_token_logps_time = old_token_logps_time_fn()
        elif needs_dppo_topk or self._should_compute_old_per_token_logps(
            is_train=is_train,
            needs_dppo=needs_dppo,
            needs_esurge_correction=needs_esurge_correction,
            needs_off_policy_mask=needs_off_policy_mask,
        ):
            with capture_time() as old_token_logps_time_fn:
                if needs_dppo_topk:
                    (
                        old_per_token_logps,
                        sampling_topk_indices,
                        sampling_topk_logps,
                    ) = self._call_compute_state_logps_and_topk(
                        state,
                        prompt_completion_ids,
                        prompt_completion_mask,
                        policy_repeated_model_kwargs,
                        prompt_length=prompt_length,
                        topk=int(getattr(self.arguments, "divergence_topk", 20)),
                    )
                else:
                    old_per_token_logps = self._call_compute_state_logps(
                        state,
                        prompt_completion_ids,
                        prompt_completion_mask,
                        policy_repeated_model_kwargs,
                        prompt_length=prompt_length,
                        logprob_vocab_chunk_size=self.arguments.logprob_vocab_chunk_size,
                    )
            old_token_logps_time = old_token_logps_time_fn()
        fields = {"ref_per_token_logps": ref_per_token_logps}
        if old_per_token_logps is not None:
            fields["old_per_token_logps"] = old_per_token_logps
        if sampling_topk_indices is not None and sampling_topk_logps is not None:
            fields["sampling_topk_indices"] = sampling_topk_indices
            fields["sampling_topk_logps"] = sampling_topk_logps
        if sn_bridge_shadow_ids is not None and sn_bridge_shadow_deltas is not None:
            fields["sn_bridge_shadow_ids"] = sn_bridge_shadow_ids
            fields["sn_bridge_shadow_deltas"] = sn_bridge_shadow_deltas
        if is_train and needs_esurge_correction:
            fields["importance_sampling_ratio"] = self._esurge_importance_sampling_ratio(
                old_per_token_logps, rollout_logps, completion_mask
            )
            if self._accepts_batch_key("behavior_per_token_logps"):
                fields["behavior_per_token_logps"] = jnp.asarray(rollout_logps, dtype=jnp.float32)
        return fields, token_logps_time, old_token_logps_time

    @staticmethod
    def _icepop_metrics(
        completion_mask: jax.Array | np.ndarray, importance_sampling_ratio: jax.Array | np.ndarray
    ) -> tuple[dict[str, float], np.ndarray]:
        """Measure finite ratios over active tokens for both sequence and token correction."""
        mask = np.asarray(jax.device_get(completion_mask)) > 0
        ratios = np.asarray(jax.device_get(importance_sampling_ratio), dtype=np.float32)
        if ratios.ndim == 1 and mask.ndim == 2 and ratios.shape[0] == mask.shape[0]:
            ratios = ratios[:, None]
        active = np.broadcast_to(ratios, mask.shape)[mask]
        active = active[np.isfinite(active)]
        return {
            "rl/icepop_ratio_mean": float(np.mean(active)) if active.size else 0.0,
            "rl/icepop_ratio_max": float(np.max(active)) if active.size else 0.0,
            "rl/icepop_masked_frac": float(np.mean(active == 0.0)) if active.size else 0.0,
        }, active

    def _finalize_deferred_logps(
        self,
        *,
        state: EasyDeLState,
        scored: _ScoredRollout,
        is_train: bool,
    ) -> _ScoredRollout:
        """Compute deferred reference/policy log-probs once on the final dynamic-sampled batch."""
        model_batch = dict(scored.model_batch)
        if model_batch.get("ref_per_token_logps") is not None:
            return scored
        metrics = dict(scored.metrics)
        prompt_ids = model_batch["prompt_ids"]
        prompt_mask = model_batch["prompt_mask"]
        completion_ids = model_batch["completion_ids"]
        completion_mask = model_batch["completion_mask"]
        completion_attention_mask = model_batch.get("completion_attention_mask")
        if completion_attention_mask is None:
            completion_attention_mask = self._make_attn_mask(completion_ids)
        rollout_logps = model_batch.get("sampling_per_token_logps")
        fields, token_logps_time, old_token_logps_time = self._compute_rollout_logps_and_aux(
            state=state,
            prompt_ids=prompt_ids,
            prompt_mask=prompt_mask,
            completion_ids=completion_ids,
            completion_mask=completion_mask,
            completion_attention_mask=completion_attention_mask,
            scoring_prompt_model_kwargs=extract_generation_model_kwargs(model_batch),
            rollout_logps=rollout_logps,
            is_train=is_train,
        )
        model_batch.update({key: self._all_gather(value) for key, value in fields.items()})
        if rollout_logps is None and "old_per_token_logps" in fields:
            model_batch["sampling_per_token_logps"] = model_batch["old_per_token_logps"]
        if "importance_sampling_ratio" in fields:
            icepop, _ = self._icepop_metrics(completion_mask, model_batch["importance_sampling_ratio"])
            metrics.update(icepop)
        metrics["token_logps_time"] = token_logps_time
        metrics["old_token_logps_time"] = old_token_logps_time
        metrics["preprocessing_time"] = float(metrics.get("preprocessing_time", 0.0)) + (
            token_logps_time + old_token_logps_time
        )
        return _ScoredRollout(model_batch, metrics, scored.rewards_per_func, scored.reward_weights)

    def _generate_and_score_batch(
        self,
        state: EasyDeLState,
        batch: dict[str, jax.Array],
        is_train: bool,
    ) -> _ScoredRollout:
        """Generate, score, and pack one GRPO rollout of ``batch`` without batch reuse.

        Args:
            state: Current policy state.
            batch: Raw dataloader batch; it is not mutated, so it can be
                rolled out again (dynamic sampling).
            is_train: Whether the rollout feeds a training step.

        Returns:
            The packed model batch, its metrics, and the gathered per-function
            rewards with the weights used to aggregate them.
        """
        batch = self._apply_user_data_collator(batch)
        reward_sidechannels = self._extract_reward_batch_sidechannels(batch)
        batch = self._purify_batch(batch)
        if reward_sidechannels:
            reward_batch = {**batch, **reward_sidechannels}
        else:
            reward_batch = batch
        with capture_time() as preprocessing_time_fn:
            prompt_ids, prompt_mask = batch["input_ids"], batch["attention_mask"]
            prompt_model_kwargs = extract_generation_model_kwargs(
                batch,
                model_callable=getattr(state.model, "forward", state.model),
            )
            scoring_prompt_model_kwargs = strip_prompt_only_scoring_model_kwargs(prompt_model_kwargs)
            validate_prompt_aligned_generation_model_kwargs(
                scoring_prompt_model_kwargs,
                prompt_batch_size=prompt_ids.shape[0],
            )

            rollout_step = int(jax.device_get(state.step)) if is_train and self._toggle_enabled() else None
            sampling = _SAMPLING_PASS.get()
            defer_logps = is_train and sampling is not None and sampling.trainer is self
            rollout_extra_kwargs = {}
            if defer_logps and sampling is not None:
                # Custom rollout implementations may not expose runtime ownership.
                if not sampling.holds_runtime:
                    with contextlib.suppress(TypeError, ValueError):
                        sampling.holds_runtime = (
                            "release_runtime_after_generation" in inspect.signature(self.rollout).parameters
                        )
                if sampling.holds_runtime:
                    rollout_extra_kwargs["release_runtime_after_generation"] = False
            with capture_time() as generation_time_fn:
                results = self.rollout(
                    input_ids=prompt_ids,
                    attention_mask=prompt_mask,
                    model_kwargs=prompt_model_kwargs,
                    state=state,
                    apply_chat_template=False,  # GRPO doesn't apply chat template to prompts
                    shard_inputs=False,  # Already sharded
                    all_gather=False,  # We'll handle gathering ourselves
                    config_overrides=self._generation_config_overrides_for_phase(is_train, step=rollout_step),
                    **rollout_extra_kwargs,
                )
                toggle_constrained = self._toggle_budget_active(rollout_step)
                if toggle_constrained and not self.supports_dynamic_sequence_buckets():
                    results = self._pad_rollout_to_completion_width(results, self._full_completion_width())
                prompt_ids = results.prompt_ids
                prompt_mask = results.prompt_mask
                completion_ids = results.completion_ids
                completion_prompts = results.completion_prompts

            generation_time = generation_time_fn()

            completion_mask = self._make_attn_mask(completion_ids)
            if results.completion_mask is not None:
                completion_mask = completion_mask * results.completion_mask
            results, completion_mask = self._maybe_run_tool_call_generation_loop(
                state=state,
                results=results,
                completion_mask=completion_mask,
            )
            completion_ids = results.completion_ids
            completion_prompts = results.completion_prompts
            completion_attention_mask = results.completion_mask
            if completion_attention_mask is None:
                completion_attention_mask = self._make_attn_mask(completion_ids)
            unmasked_completion_mask = completion_mask
            if self.arguments.mask_truncated_completions:
                eos_tokens = match_array_sharding(completion_ids, np.asarray(self._eos_token_id).reshape(-1))
                active_bool = completion_mask > 0
                has_active = jnp.any(active_bool, axis=1)
                positions = match_array_sharding(
                    completion_ids, np.arange(int(completion_ids.shape[1]), dtype=np.int32)
                )[None, :]
                last_active_idx = jnp.max(jnp.where(active_bool, positions, 0), axis=1)
                last_token = jnp.take_along_axis(completion_ids, last_active_idx[:, None], axis=1).squeeze(-1)
                ends_with_eos = has_active & jnp.isin(last_token, eos_tokens)
                finish_reasons_raw = self._coerce_generation_metadata_list(
                    getattr(results, "finish_reason", None),
                    target_len=int(completion_ids.shape[0]),
                )
                is_finish_stop = match_array_sharding(
                    completion_ids,
                    np.asarray([reason == "stop" for reason in finish_reasons_raw], dtype=np.bool_),
                )
                is_finish_length = match_array_sharding(
                    completion_ids,
                    np.asarray([reason == "length" for reason in finish_reasons_raw], dtype=np.bool_),
                )
                not_truncated = has_active & (ends_with_eos | is_finish_stop) & (~is_finish_length)
                completion_mask = completion_mask * not_truncated[:, None].astype(completion_mask.dtype)
            # Derive how many completions we have per prompt instead of trusting config-only value.
            generation_factor = completion_ids.shape[0] // max(prompt_mask.shape[0], 1)
            if completion_ids.shape[0] != prompt_mask.shape[0] * generation_factor or generation_factor < 1:
                raise ValueError("Rollouts must contain equally sized, nonempty prompt groups.")
            if is_train and generation_factor < 2 and not self._has_independent_advantages():
                raise ValueError(
                    "Group-relative rewards require at least two completions per prompt. Check num_generations."
                )
            difficulty_weights = None
            difficulty_key = getattr(self.arguments, "difficulty_key", None)
            if getattr(self.arguments, "difficulty_loss_weight", False) and difficulty_key is not None:
                difficulty_values = batch.get(difficulty_key)
                if difficulty_values is None:
                    difficulty_values = reward_batch.get(difficulty_key)
                if difficulty_values is not None:
                    difficulty_weights = jnp.asarray(difficulty_values, dtype=jnp.float32).reshape(-1)
                    difficulty_weights = difficulty_weights.repeat(generation_factor, axis=0)
            rollout_logps = getattr(results, "sampling_per_token_logps", None)
            if defer_logps:
                logp_fields = {}
                token_logps_time = 0.0
                old_token_logps_time = 0.0
            else:
                logp_fields, token_logps_time, old_token_logps_time = self._compute_rollout_logps_and_aux(
                    state=state,
                    prompt_ids=prompt_ids,
                    prompt_mask=prompt_mask,
                    completion_ids=completion_ids,
                    completion_mask=completion_mask,
                    completion_attention_mask=completion_attention_mask,
                    scoring_prompt_model_kwargs=scoring_prompt_model_kwargs,
                    rollout_logps=rollout_logps,
                    is_train=is_train,
                )

            raw_completions_text = self._coerce_generation_texts(
                results.raw_text,
                fallback=results.text,
            )
            clean_completions_text = self._coerce_generation_texts(
                results.text,
                fallback=raw_completions_text,
            )
            if not raw_completions_text or not clean_completions_text:
                host_completion_ids = np.asarray(jax.device_get(completion_ids), dtype=np.int64)
                host_completion_mask = np.asarray(jax.device_get(unmasked_completion_mask), dtype=np.int32)
                if not raw_completions_text:
                    raw_completions_text = self._decode_prompt_batch(
                        self.processing_class,
                        host_completion_ids,
                        skip_special_tokens=False,
                        pad_token_id=self._pad_token_id,
                        pop_pad_tokens=True,
                        attention_mask=host_completion_mask,
                    )
                if not clean_completions_text:
                    clean_completions_text = self._decode_prompt_batch(
                        self.processing_class,
                        host_completion_ids,
                        skip_special_tokens=True,
                        pad_token_id=self._pad_token_id,
                        pop_pad_tokens=True,
                        attention_mask=host_completion_mask,
                    )

            is_conversational = self.train_is_conversational if is_train else self.eval_is_conversational

            if is_conversational:
                raw_completions = [[{"role": "assistant", "content": completion}] for completion in raw_completions_text]
                clean_completions = [
                    [{"role": "assistant", "content": completion}] for completion in clean_completions_text
                ]
            else:
                raw_completions = raw_completions_text
                clean_completions = clean_completions_text
            target_len = len(clean_completions_text) or len(raw_completions_text) or int(completion_ids.shape[0])
            reasoning_records = self._coerce_optional_generation_texts(
                results.reasoning,
                target_len=target_len,
            )
            tool_call_records = self._coerce_generation_metadata_list(
                results.tool_calls,
                target_len=target_len,
            )
            # Per-completion generation signals exposed to reward functions:
            # finish_reason / truncated (hit the length cap), token-level length,
            # and the (padding-trimmed) completion token ids.
            finish_reason_records = self._coerce_generation_metadata_list(
                results.finish_reason,
                target_len=target_len,
            )
            truncated_records = [
                (reason == "length") if isinstance(reason, str) else None for reason in finish_reason_records
            ]
            host_unmasked_mask = np.asarray(jax.device_get(unmasked_completion_mask), dtype=np.int32)
            host_completion_ids = np.asarray(jax.device_get(completion_ids), dtype=np.int64)
            completion_token_lengths = host_unmasked_mask.sum(axis=-1).tolist()
            completion_length_records = self._coerce_generation_metadata_list(
                [int(length) for length in completion_token_lengths],
                target_len=target_len,
            )
            completion_ids_records = self._coerce_generation_metadata_list(
                [
                    row[mask.astype(bool)].tolist()
                    for row, mask in zip(host_completion_ids, host_unmasked_mask, strict=True)
                ],
                target_len=target_len,
            )
            self._warn_on_ungradeable_completions(
                clean_texts=clean_completions_text,
                raw_texts=raw_completions_text,
                truncated=truncated_records,
            )
            structured_clean_completions = (
                self._build_structured_assistant_messages(
                    clean_completions_text,
                    tool_calls=tool_call_records,
                )
                if is_conversational
                else clean_completions
            )
            environment_feedback = self._run_environment_feedback(
                action_texts=raw_completions_text or clean_completions_text,
                tool_calls=tool_call_records,
            )

            reward_batch = self._completion_aligned_reward_batch(
                reward_batch,
                reward_sidechannels,
                prompt_count=prompt_ids.shape[0],
                completion_count=prompt_ids.shape[0] * generation_factor,
            )
            rewards_per_func = jnp.full(
                (prompt_ids.shape[0] * generation_factor, len(self.reward_funcs)),
                jnp.nan,
                dtype="f4",
            )
            with capture_time() as rewarding_time_fn:
                for i, (reward_func, reward_processing_class) in enumerate(
                    zip(self.reward_funcs, self.reward_processing_classes, strict=True)
                ):
                    if isinstance(reward_func, EasyDeLState):
                        if is_conversational:
                            messages = [
                                {"messages": p + c}
                                for p, c in zip(completion_prompts, structured_clean_completions, strict=False)
                            ]
                            texts = [
                                apply_chat_template(
                                    x,
                                    reward_processing_class,
                                    tools=self._reward_chat_template_tools(),
                                )["text"]
                                for x in messages
                            ]
                        else:
                            texts = [p + c for p, c in zip(completion_prompts, clean_completions, strict=False)]

                        rew = reward_scores(
                            reward_func.apply_fn(
                                reward_func.graphdef,
                                reward_func.graphstate,
                                reward_func.graphother,
                                dict(
                                    reward_processing_class(
                                        texts,
                                        return_tensors="np",
                                        padding="max_length",
                                        padding_side="right",
                                        add_special_tokens=False,
                                        truncation=True,
                                        return_attention_mask=True,
                                        max_length=self.arguments.max_length,
                                    )
                                ),
                            ).logits
                        )
                    else:
                        in_prompts = completion_prompts
                        reward_call_kwargs = self._build_reward_call_kwargs(
                            reward_func,
                            prompts=in_prompts,
                            completions=clean_completions,
                            raw_completions=raw_completions,
                            completion_texts=clean_completions_text,
                            raw_text=raw_completions_text,
                            reasoning=reasoning_records,
                            tool_calls=tool_call_records,
                            finish_reason=finish_reason_records,
                            truncated=truncated_records,
                            completion_length=completion_length_records,
                            completion_ids=completion_ids_records,
                            max_length=self.arguments.max_length,
                            batch=reward_batch,
                            **(environment_feedback or {}),
                        )
                        output_reward_func = reward_func(**reward_call_kwargs)
                        rew = jnp.array(
                            [val if val is not None else jnp.nan for val in output_reward_func],
                            dtype="f4",
                        )
                    rewards_per_func = rewards_per_func.at[:, i].set(rew.reshape(-1))
                if environment_feedback is not None:
                    environment_rewards = jnp.asarray(environment_feedback["environment_rewards"], dtype="f4").reshape(
                        -1, 1
                    )
                    rewards_per_func = jnp.concatenate([rewards_per_func, environment_rewards], axis=1)
            check_reward_rows(self, rewards_per_func)
            rewarding_time = rewarding_time_fn()
            log_completion_length = jnp.sum(unmasked_completion_mask, -1)

            prompt_ids = self._all_gather(prompt_ids)
            prompt_mask = self._all_gather(prompt_mask)
            completion_ids = self._all_gather(completion_ids)
            completion_mask = self._all_gather(completion_mask)
            completion_attention_mask = self._all_gather(completion_attention_mask)
            logp_fields = {key: self._all_gather(value) for key, value in logp_fields.items()}
            if rollout_logps is not None:
                rollout_logps = self._all_gather(rollout_logps)
            rewards_per_func = self._all_gather(rewards_per_func)
            if difficulty_weights is not None:
                difficulty_weights = self._all_gather(difficulty_weights)
            scoring_prompt_model_kwargs = jax.tree_util.tree_map(
                lambda x: self._all_gather(x) if isinstance(x, jax.Array) else x,
                scoring_prompt_model_kwargs,
            )

            with capture_time() as grouped_comp_time_fn:
                generation_factor = completion_ids.shape[0] // max(prompt_mask.shape[0], 1)
                generation_factor = max(generation_factor, 1)
                reward_weights = self.reward_weights
                if environment_feedback is not None:
                    reward_weights = jnp.concatenate([reward_weights, jnp.ones((1,), dtype=reward_weights.dtype)])
                discard_columns = self._discard_columns(int(rewards_per_func.shape[-1]))
                discarded_rows = (
                    _unscorable_group_rows(rewards_per_func, generation_factor, discard_columns)
                    if discard_columns is not None
                    else None
                )
                rewards, advantages, std_rewards, is_std_zero = _compute_rewards_and_advantages(
                    rewards_per_func=rewards_per_func,
                    reward_weights=reward_weights,
                    generation_factor=generation_factor,
                    scale_rewards=self.scale_rewards,
                    multi_objective_aggregation=self.multi_objective_aggregation,
                    arguments=self.arguments,
                    group_reduction=getattr(self, "_group_reduction", "mean"),
                    discard_columns=discard_columns,
                    advantage_valid_mask=self._advantage_valid_mask(completion_mask),
                )
                with capture_time() as filter_time_fn:
                    try:
                        selected_indices = self._select_rollout_indices(
                            completion_ids,
                            completion_mask,
                            rewards,
                            generation_factor,
                            completion_attention_mask=completion_attention_mask,
                        )
                    except TypeError:
                        selected_indices = self._select_rollout_indices(
                            completion_ids, completion_mask, rewards, generation_factor
                        )
                    if selected_indices is not None:
                        completion_ids = completion_ids[selected_indices]
                        completion_mask = completion_mask[selected_indices]
                        completion_attention_mask = completion_attention_mask[selected_indices]
                        logp_fields = {key: value[selected_indices] for key, value in logp_fields.items()}
                        rewards_per_func = rewards_per_func[selected_indices]
                        if discarded_rows is not None:
                            discarded_rows = discarded_rows[selected_indices]
                            discard_cols_arr = match_array_sharding(
                                rewards_per_func, np.asarray(discard_columns, dtype=bool)
                            )[None, :]
                            rewards_per_func = jnp.where(
                                discarded_rows[:, None] & discard_cols_arr,
                                jnp.nan,
                                rewards_per_func,
                            )
                        if rollout_logps is not None:
                            rollout_logps = rollout_logps[selected_indices]
                        if difficulty_weights is not None:
                            difficulty_weights = difficulty_weights[selected_indices]
                        generation_factor = completion_ids.shape[0] // max(prompt_mask.shape[0], 1)
                        rewards, advantages, std_rewards, is_std_zero = _compute_rewards_and_advantages(
                            rewards_per_func=rewards_per_func,
                            reward_weights=reward_weights,
                            generation_factor=generation_factor,
                            scale_rewards=self.scale_rewards,
                            multi_objective_aggregation=self.multi_objective_aggregation,
                            arguments=self.arguments,
                            group_reduction=getattr(self, "_group_reduction", "mean"),
                            discard_columns=discard_columns,
                            advantage_valid_mask=self._advantage_valid_mask(completion_mask),
                        )
                filter_time = filter_time_fn()
            grouped_comp_time = grouped_comp_time_fn()
        preprocessing_time = preprocessing_time_fn()
        completion_length = jnp.sum(completion_mask, -1)
        cur_step = int(jax.device_get(state.step))
        effective_prompts = completion_prompts
        effective_completions = clean_completions_text
        effective_finish_reasons = finish_reason_records
        if selected_indices is not None:
            host_selected = np.asarray(jax.device_get(selected_indices), dtype=np.int64).reshape(-1).tolist()
            if len(effective_completions) > 0 and max(host_selected, default=-1) < len(effective_completions):
                effective_completions = [effective_completions[idx] for idx in host_selected]
            if len(effective_prompts) > 0 and max(host_selected, default=-1) < len(effective_prompts):
                effective_prompts = [effective_prompts[idx] for idx in host_selected]
            if len(effective_finish_reasons) > 0 and max(host_selected, default=-1) < len(effective_finish_reasons):
                effective_finish_reasons = [effective_finish_reasons[idx] for idx in host_selected]

        logged_rewards = (
            _raw_weighted_rewards(
                rewards_per_func=rewards_per_func,
                reward_weights=reward_weights,
                generation_factor=generation_factor,
                arguments=self.arguments,
                discard_columns=discard_columns,
            )
            if self.multi_objective_aggregation == "normalize_then_sum"
            else rewards
        )
        rl_health_metrics, truncated_flags, active_is_ratios = self._compute_grpo_rl_health_metrics(
            rewards=logged_rewards,
            is_std_zero=is_std_zero,
            completion_ids=completion_ids,
            completion_mask=completion_mask,
            completion_attention_mask=completion_attention_mask,
            finish_reasons=effective_finish_reasons,
            importance_sampling_ratio=logp_fields.get("importance_sampling_ratio"),
        )
        metrics_dict: dict[str, float | int | str] = {
            "reward_mean": _host_mean_float(jnp.nanmean(logged_rewards, -1)),
            "reward_std": _host_scalar_float(jnp.nan_to_num(jnp.nanmean(std_rewards))),
            "completion_length": _host_mean_float(completion_length),
            "grouped_comp_time": grouped_comp_time,
            "filter_time": filter_time,
            "rewarding_time": rewarding_time,
            "token_logps_time": token_logps_time,
            "old_token_logps_time": old_token_logps_time,
            "generation_time": generation_time,
            "preprocessing_time": preprocessing_time,
            "frac_reward_zero_std": _host_mean_float(is_std_zero.astype(jnp.float32)),
            **rl_health_metrics,
        }
        for i, reward_func_name in enumerate(self.reward_func_names):
            metrics_dict[reward_func_name] = _host_scalar_float(jnp.nanmean(rewards_per_func[:, i]))
        if environment_feedback is not None:
            metrics_dict["environment_reward"] = _host_scalar_float(jnp.nanmean(rewards_per_func[:, -1]))
        if difficulty_weights is not None:
            metrics_dict["difficulty_weight_mean"] = _host_mean_float(difficulty_weights)
        if getattr(self.arguments, "eyvan_tracking_enabled", False):
            self._log_eyvan_grpo_rl_metrics(
                cur_step=cur_step,
                prompts=effective_prompts,
                completions=effective_completions,
                rewards=logged_rewards,
                rewards_per_func=rewards_per_func,
                reward_weights=reward_weights,
                advantages=advantages,
                completion_length=completion_length,
                completion_mask=completion_mask,
                ref_per_token_logps=(
                    logp_fields.get("ref_per_token_logps")
                    if (self.ref_state is not None or self._uses_ref_bypass_loop_core())
                    else None
                ),
                old_per_token_logps=logp_fields.get("old_per_token_logps"),
                rollout_logps=rollout_logps,
                truncated_flags=truncated_flags,
                generation_factor=generation_factor,
                has_environment_feedback=environment_feedback is not None,
                active_is_ratios=active_is_ratios,
            )
        self._maybe_log_grpo_completions(
            prompts=completion_prompts,
            completions=clean_completions_text,
            completion_lengths=log_completion_length,
            step=cur_step,
        )
        self._log_training_generations_to_wandb(
            state=state,
            prompts=completion_prompts,
            completions=clean_completions_text,
            completion_lengths=log_completion_length,
            generation_time=generation_time,
            reasoning=reasoning_records,
            tool_calls=tool_call_records,
            source="policy",
        )

        model_batch = {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "completion_attention_mask": completion_attention_mask,
            "advantages": advantages,
            "num_items_in_batch": jnp.sum(completion_mask),
            **scoring_prompt_model_kwargs,
            **logp_fields,
        }
        if rollout_logps is not None:
            model_batch["sampling_per_token_logps"] = rollout_logps
        elif "old_per_token_logps" in logp_fields:
            model_batch["sampling_per_token_logps"] = logp_fields["old_per_token_logps"]
        if difficulty_weights is not None:
            model_batch["difficulty_weights"] = difficulty_weights
        if discarded_rows is not None:
            model_batch, discard_metrics = _apply_discarded_groups(
                model_batch,
                discarded_rows,
                generation_factor,
            )
            metrics_dict.update(discard_metrics)
        if self._toggle_enabled() and is_train:
            metrics_dict["toggle/budget_constrained"] = int(toggle_constrained)
        return _ScoredRollout(model_batch, metrics_dict, rewards_per_func, reward_weights)

    def _compute_grpo_rl_health_metrics(
        self,
        *,
        rewards: jax.Array | np.ndarray,
        is_std_zero: jax.Array | np.ndarray,
        completion_ids: jax.Array | np.ndarray,
        completion_mask: jax.Array | np.ndarray,
        completion_attention_mask: jax.Array | np.ndarray | None = None,
        finish_reasons: tp.Sequence[object] | None = None,
        importance_sampling_ratio: jax.Array | np.ndarray | None = None,
    ) -> tuple[dict[str, float], list[bool], np.ndarray | None]:
        """Compute unified GRPO RL health and IcePop masking diagnostics on host arrays."""
        rewards_np = np.asarray(jax.device_get(rewards), dtype=np.float32).reshape(-1)
        finite_rewards = rewards_np[np.isfinite(rewards_np)]
        pass_rate = float(np.mean(finite_rewards > 0.0)) if finite_rewards.size > 0 else 0.0

        zero_std_np = np.asarray(jax.device_get(is_std_zero), dtype=np.float32).reshape(-1)
        zero_var_group_frac = float(np.mean(zero_std_np)) if zero_std_np.size > 0 else 0.0

        comp_ids_np = np.asarray(jax.device_get(completion_ids))
        raw_mask_source = completion_attention_mask if completion_attention_mask is not None else completion_mask
        raw_mask_np = np.asarray(jax.device_get(raw_mask_source), dtype=np.float32) > 0
        max_comp_len = int(getattr(self.arguments, "max_completion_length", None) or comp_ids_np.shape[-1])
        eos_raw = getattr(self, "_eos_token_id", None)
        if eos_raw is None:
            proc = getattr(self, "processing_class", None)
            eos_raw = getattr(proc, "eos_token_id", None)
        eos_arr = (
            np.asarray(jax.device_get(eos_raw), dtype=np.int64).reshape(-1)
            if eos_raw is not None
            else np.asarray([], dtype=np.int64)
        )
        raw_lengths = raw_mask_np.sum(axis=-1)
        finish_list = list(finish_reasons) if finish_reasons is not None else []
        truncated_flags: list[bool] = []
        for idx in range(comp_ids_np.shape[0]):
            active_tokens = comp_ids_np[idx][raw_mask_np[idx]]
            has_eos = (
                bool(np.any(np.isin(active_tokens, eos_arr))) if eos_arr.size > 0 and active_tokens.size > 0 else False
            )
            is_trunc = bool(int(raw_lengths[idx]) >= max_comp_len and not has_eos)
            if idx < len(finish_list) and finish_list[idx] == "length":
                is_trunc = True
            truncated_flags.append(is_trunc)
        truncation_rate = float(np.mean(truncated_flags)) if truncated_flags else 0.0

        health: dict[str, float] = {
            "rl/pass_rate": pass_rate,
            "rl/truncation_rate": truncation_rate,
            "rl/zero_var_group_frac": zero_var_group_frac,
        }

        active_is_ratios: np.ndarray | None = None
        if importance_sampling_ratio is not None:
            icepop, active_is_ratios = self._icepop_metrics(completion_mask, importance_sampling_ratio)
            health.update(icepop)

        return health, truncated_flags, active_is_ratios

    def _log_eyvan_grpo_rl_metrics(
        self,
        *,
        cur_step: int,
        prompts: tp.Sequence[object],
        completions: tp.Sequence[object],
        rewards: jax.Array | np.ndarray,
        rewards_per_func: jax.Array | np.ndarray,
        advantages: jax.Array | np.ndarray,
        completion_length: jax.Array | np.ndarray,
        completion_mask: jax.Array | np.ndarray,
        reward_weights: jax.Array | np.ndarray | None = None,
        ref_per_token_logps: jax.Array | np.ndarray | None = None,
        old_per_token_logps: jax.Array | np.ndarray | None = None,
        rollout_logps: jax.Array | np.ndarray | None = None,
        truncated_flags: tp.Sequence[bool] = (),
        generation_factor: int = 1,
        has_environment_feedback: bool = False,
        active_is_ratios: np.ndarray | None = None,
        max_groups: int = 8,
    ) -> None:
        """Emit GRPO completion groups and RL distributions via :meth:`BaseTrainer.track_rl_batch`."""
        self.track_rl_batch(
            step=cur_step,
            prompts=prompts,
            completions=completions,
            rewards=rewards,
            rewards_per_func=rewards_per_func,
            reward_func_names=getattr(self, "reward_func_names", ()),
            reward_weights=reward_weights if reward_weights is not None else getattr(self, "reward_weights", None),
            advantages=advantages,
            completion_lengths=completion_length,
            completion_mask=completion_mask,
            ref_per_token_logps=ref_per_token_logps,
            old_per_token_logps=old_per_token_logps,
            rollout_logps=rollout_logps,
            kl_estimator=getattr(self, "kl_estimator", "k3"),
            truncated_flags=truncated_flags,
            generation_factor=generation_factor,
            has_environment_feedback=has_environment_feedback,
            active_is_ratios=active_is_ratios,
            policy_version=getattr(self, "_async_rollout_policy_version", None),
            max_groups=max_groups,
        )

    def _optimizer_steps_per_batch(self) -> int:
        """Each raw prompt batch contributes ``num_iterations`` optimizer steps."""
        return max(1, int(getattr(self, "num_iterations", getattr(self.arguments, "num_iterations", 1)) or 1))

    def _save_state(
        self,
        state: EasyDeLState,
        save_directory: str | None = None,
        *args,
        merge_lora_before_save: bool = False,
        **kwargs,
    ) -> str:
        """Save policy state and, when ``sync_ref_model=True``, persist ``ref_state`` alongside it."""
        directory = super()._save_state(
            state,
            save_directory,
            *args,
            merge_lora_before_save=merge_lora_before_save,
            **kwargs,
        )
        if bool(getattr(self.arguments, "sync_ref_model", False)) and getattr(self, "ref_state", None) is not None:
            ref_directory = ePath(directory) / "ref_state"
            self.ref_state.save_state(
                save_directory=ref_directory,
                float_dtype=self.ref_state.model.param_dtype,
                save_optimizer=False,
                merge_lora_before_save=False,
            )
        return directory

    def _load_auxiliary_states(self, checkpoint_path: str) -> None:
        """Restore persisted ``ref_state`` on resume when ``sync_ref_model=True``."""
        if not bool(getattr(self.arguments, "sync_ref_model", False)):
            return
        ref_directory = ePath(checkpoint_path) / "ref_state"
        if not ref_directory.exists():
            logger.warning(
                "Resuming `sync_ref_model=True` checkpoint at %s without a saved `ref_state` subdirectory; "
                "keeping the newly initialized reference model state.",
                checkpoint_path,
            )
            return
        meta = getattr(self, "_resume_model_meta", None)
        if meta is None:
            model_ref = getattr(getattr(self, "ref_state", None), "model", None) or getattr(
                getattr(self, "model_state", None), "model", None
            )
            if model_ref is None:
                return
            meta = {
                "dtype": model_ref.dtype,
                "param_dtype": model_ref.param_dtype,
                "precision": model_ref.precision,
                "partition_axis": model_ref.config.partition_axis,
                "sharding_axis_names": model_ref.config.sharding_axis_names,
                "sharding_axis_dims": model_ref.config.sharding_axis_dims,
                "sharding_dcn_axis_dims": model_ref.config.sharding_dcn_axis_dims,
                "model_task": model_ref.model_task,
            }
        loaded_ref = EasyDeLState.load_state(
            load_directory=str(ref_directory),
            dtype=meta["dtype"],
            param_dtype=meta["param_dtype"],
            precision=meta["precision"],
            auto_shard_model=True,
            partition_axis=meta["partition_axis"],
            sharding_axis_names=meta["sharding_axis_names"],
            sharding_axis_dims=meta["sharding_axis_dims"],
            sharding_dcn_axis_dims=meta["sharding_dcn_axis_dims"],
            model_task=meta["model_task"],
            verbose=False,
        )
        loaded_ref = drop_optimizer_state(loaded_ref)
        if getattr(self.arguments, "disable_dropout", False):
            (loaded_ref,) = self._disable_state_dropout(loaded_ref)
        self.ref_state = loaded_ref
        logger.info("Restored `ref_state` from %s.", ref_directory)

    def _check_startup_behavior_parity(self, metrics: MetricsType) -> None:
        """Enforce the one-shot first-step rollout/learner behaviour parity gate."""
        k3_max = getattr(self.arguments, "startup_behavior_k3_max", None)
        if k3_max is not None and not bool(getattr(self, "_startup_behavior_parity_checked", False)):
            self._startup_behavior_parity_checked = True
            other_metrics = getattr(metrics, "other_metrics", None)
            if other_metrics is None and isinstance(metrics, dict):
                other_metrics = metrics
            check_startup_behavior_parity(
                other_metrics,
                k3_max=float(k3_max),
                tail_fraction_max=float(self.arguments.startup_behavior_tail_fraction_max),
            )

    def on_step_skipped(
        self,
        state: EasyDeLState,
        metrics: MetricsType,
        step: int,
    ) -> tuple[EasyDeLState, MetricsType]:
        """Run fail-fast startup parity validation even when step 0's update was skipped."""
        self._check_startup_behavior_parity(metrics)
        return state, metrics

    def on_step_end(
        self,
        state: EasyDeLState,
        metrics: MetricsType,
        step: int,
    ) -> tuple[EasyDeLState, MetricsType]:
        """Post-step hook that optionally synchronizes the reference model.

        When ``sync_ref_model`` is enabled in the training arguments, this
        method performs an exponential moving average (EMA) update of the
        reference model parameters toward the current policy parameters
        every ``ref_model_sync_steps`` steps.

        Args:
            state: The current model state after the training step.
            metrics: Metrics collected during the training step.
            step: The current global training step number.

        Returns:
            tuple[EasyDeLState, MetricsType]: The (possibly unchanged) state
                and metrics, passed through for further processing.
        """
        self._check_startup_behavior_parity(metrics)
        if (
            self.arguments.sync_ref_model
            and self.ref_state is not None
            and (step % self.arguments.ref_model_sync_steps == 0)
        ):
            self.ref_state = self.ref_state.replace(
                graphstate=polyak_update_reference_graphstate(
                    self.ref_state.graphstate,
                    state.graphstate,
                    alpha=self.arguments.ref_model_mixup_alpha,
                )
            )
        if bool(getattr(self.arguments, "async_mode", False)) and not bool(
            getattr(self, "_async_loop_handles_eyvan_reclaim", False)
        ):
            check_eyvan_reclaim = getattr(self, "_should_save_eyvan_reclaim_checkpoint", None)
            if callable(check_eyvan_reclaim):
                eyvan_notice = check_eyvan_reclaim(step)
                if eyvan_notice is not None:
                    handle_reclaim = getattr(self, "_handle_eyvan_reclaim_preemption", None)
                    if callable(handle_reclaim):
                        raise handle_reclaim(state=state, step=step, notice=eyvan_notice)
        return state, metrics
