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
"""Group Relative Policy Optimization (GRPO) trainer."""

from __future__ import annotations

import collections.abc
import contextlib
import inspect
import json
import typing as tp
import weakref
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import numpy as np
from eformer.paths import UniversalPath, ePath, is_remote_path
from jax import numpy as jnp
from jax.sharding import NamedSharding
from transformers import AutoTokenizer

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.mixins.looping import bypass_loop_core
from easydel.infra.sharding import replicated_named_sharding
from easydel.infra.utils import ProcessingClassType
from easydel.utils import Registry
from easydel.utils.helpers import capture_time, get_logger  # pyright: ignore[reportPrivateLocalImportUsage]

from .._policy_gradient_base import (
    PolicyGradientTrainer,
    RewardFunc,
    bind_stopped_module,
    broadcast_object_from_host0,
    check_eyvan_reclaim,
    compute_rl_health_metrics,
    constrain_scorer_inputs,
)
from .._shared import copy_frozen_policy, polyak_update_reference_graphstate
from .._shared.environment import ToolEnvWrapper, create_tool_call_parser
from .._shared.esurge_generation import clamp_new_tokens_to_bound, generation_length_bound
from .._shared.off_policy import check_startup_behavior_parity
from .._shared.rollout_consistency import check_reward_rows
from .._shared.tools import function_to_json, make_tool
from ..base_trainer import BaseTrainer, GenerationResults
from ..metrics import _host_mean_float, _host_scalar_float
from ..model_loading import disable_state_dropout, reject_string_model_id
from ..prompt_utils import apply_chat_template
from ..reward_protocol import RewardProtocol
from ..trainer.trainer import Trainer  # noqa: F401
from ..trainer_protocol import TrainerConfigureFunctionOutput
from ..training_configurations import MetricsType
from ..training_utils import (
    compile_trainer_step,
    extract_generation_model_kwargs,
    normalize_generation_model_kwargs,
    repeat_prompt_aligned_model_kwargs,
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


class _ToolLike(tp.Protocol):
    """Protocol for executable tools used by GRPO environment feedback."""

    @property
    def name(self) -> str: ...

    @property
    def chat_schema(self) -> dict[str, object]: ...

    def execute(self, arguments: str) -> str: ...


class _CallableToolAdapter:
    """Adapt a plain Python callable to the GRPO executable-tool protocol."""

    def __init__(self, func: tp.Callable[..., object]):
        self._func = func

    @property
    def name(self) -> str:
        return getattr(self._func, "__name__", type(self._func).__name__)

    @property
    def chat_schema(self) -> dict[str, object]:
        return function_to_json(self._func)["function"]

    def execute(self, arguments: str) -> str:
        try:
            parsed = json.loads(arguments)
        except (TypeError, json.JSONDecodeError):
            parsed = arguments
        if isinstance(parsed, dict):
            return str(self._func(**parsed))
        first_param = next(iter(inspect.signature(self._func).parameters), None)
        return str(self._func(**{first_param: parsed}) if first_param is not None else self._func())


def _clip_rewards_if_configured(rewards: jax.Array, arguments: GRPOConfig) -> jax.Array:
    """Apply symmetric reward clipping when ``arguments.reward_clip_range`` is set."""
    reward_clip_range = getattr(arguments, "reward_clip_range", None)
    return rewards if reward_clip_range is None else jnp.clip(rewards, -reward_clip_range, reward_clip_range)


def _unscorable_group_rows(
    rewards_per_func: jax.Array,
    generation_factor: int,
    discard_columns: np.ndarray | jax.Array | None = None,
) -> jax.Array:
    """Flag every row of a prompt group holding an unscorable (NaN) reward in discarding columns."""
    nan = jnp.isnan(rewards_per_func)
    if discard_columns is not None:
        nan = nan & jnp.asarray(discard_columns, dtype=bool)[None, :]
    group_bad = jnp.any(jnp.any(nan, axis=-1).reshape(-1, generation_factor), axis=-1)
    return jnp.repeat(group_bad, generation_factor, axis=0)


def _feedback_unscorable(result: object | None) -> bool:
    """Whether an environment ``reset``/``step`` result carries no usable reward."""
    if result is None or not isinstance(getattr(result, "info", None), dict):
        return False
    from easydel.environments.auto import is_unscorable

    return is_unscorable(result)  # type: ignore[arg-type]


def _resolve_discard_columns(
    discard_unscorable_groups: bool | None,
    reward_funcs: tp.Sequence[object],
    num_columns: int,
) -> np.ndarray | None:
    """Return boolean mask of reward columns that drop their prompt group on a ``None`` (NaN) reward."""
    if discard_unscorable_groups is False:
        return None
    if discard_unscorable_groups is True:
        return np.ones((num_columns,), dtype=bool)
    marked = ([bool(getattr(func, "discard_unscorable", False)) for func in reward_funcs] + [True] * num_columns)[
        :num_columns
    ]
    columns = np.asarray(marked, dtype=bool)
    return columns if columns.any() else None


def _zero_out_rows(
    model_batch: dict[str, jax.Array],
    keep: jax.Array,
    *,
    ensure_weights: bool,
) -> dict[str, jax.Array]:
    """Zero completion mask, advantages, and (optionally) difficulty weights where ``keep`` is False."""
    model_batch = dict(model_batch)
    cm = model_batch["completion_mask"]
    model_batch["completion_mask"] = cm * keep[:, None].astype(cm.dtype)
    adv = model_batch["advantages"]
    model_batch["advantages"] = jnp.where(keep.reshape((-1,) + (1,) * (adv.ndim - 1)), adv, 0.0)
    model_batch["num_items_in_batch"] = jnp.sum(model_batch["completion_mask"])
    if ensure_weights:
        weights = model_batch.get("difficulty_weights")
        if weights is None:
            weights = jnp.ones((keep.shape[0],), dtype=jnp.float32)
        model_batch["difficulty_weights"] = weights * keep.reshape((-1,) + (1,) * (weights.ndim - 1)).astype(
            weights.dtype
        )
    return model_batch


def _apply_discarded_groups(
    model_batch: dict[str, jax.Array],
    discarded_rows: jax.Array,
    generation_factor: int,
) -> tuple[dict[str, jax.Array], dict[str, float]]:
    """Drop discarded groups from the loss and report discard metrics."""
    groups = discarded_rows.reshape(-1, max(int(generation_factor), 1))[:, 0]
    num_discarded = int(jax.device_get(jnp.sum(groups)))
    model_batch = _zero_out_rows(model_batch, ~discarded_rows, ensure_weights=num_discarded > 0)
    return model_batch, {
        "rewards/discarded_groups": num_discarded,
        "rewards/discarded_group_fraction": num_discarded / max(int(groups.shape[0]), 1),
    }


def _leave_one_out_group_baseline(grouped: jax.Array, *, axis: int) -> tuple[jax.Array, jax.Array]:
    """Compute NaN-aware leave-one-out group baseline and centered advantages."""
    valid_mask = ~jnp.isnan(grouped)
    valid_f = valid_mask.astype(grouped.dtype)
    safe_vals = jnp.where(valid_mask, grouped, 0.0)
    other_sum = jnp.sum(safe_vals, axis=axis, keepdims=True) - safe_vals
    other_count = jnp.sum(valid_f, axis=axis, keepdims=True) - valid_f
    baseline = jnp.where(other_count > 0, other_sum / jnp.maximum(other_count, 1.0), safe_vals)
    return baseline, jnp.where(valid_mask & (other_count > 0), grouped - baseline, 0.0)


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
    """Aggregate reward-function outputs and compute grouped advantages."""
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
    if multi_objective_aggregation == "sum_then_normalize":
        rewards = _clip_rewards_if_configured(jnp.nansum(rewards_per_func * reward_weights[None, :], axis=1), arguments)
        if discarded_rows is not None:
            rewards = jnp.where(discarded_rows, jnp.nan, rewards)
        adv_rewards = (
            jnp.where(jnp.asarray(advantage_valid_mask, dtype=jnp.bool_), rewards, jnp.nan)
            if advantage_valid_mask is not None
            else rewards
        )
        grouped_rewards = adv_rewards.reshape(-1, generation_factor)
        if advantage_estimator == "leave_one_out":
            if generation_factor <= 1:
                raise ValueError("RLOO leave-one-out advantages require `num_generations > 1`.")
            _, centered = _leave_one_out_group_baseline(grouped_rewards, axis=-1)
            advantages = centered.reshape(-1)
        else:
            baseline = (
                jnp.nansum(grouped_rewards, axis=-1)
                if group_reduction == "sum"
                else jnp.nanmean(grouped_rewards, axis=-1)
            )
            advantages = adv_rewards - baseline.repeat(generation_factor, axis=0)

        if scale_rewards in ("group", "none"):
            std_rewards = jnp.nanstd(grouped_rewards, axis=-1).repeat(generation_factor, axis=0)
        elif scale_rewards == "batch":
            std_rewards = jnp.broadcast_to(jnp.nanstd(adv_rewards), advantages.shape)
        else:  # "batch_advantage"
            std_rewards = jnp.broadcast_to(jnp.nanstd(advantages), advantages.shape)
            advantages = advantages - jnp.nanmean(advantages)
        is_std_zero = jnp.isnan(std_rewards) | jnp.isclose(std_rewards, 0.0)
        if scale_rewards != "none":
            advantages = advantages / (std_rewards + 1e-4)
        return rewards, jnp.nan_to_num(advantages), jnp.nan_to_num(std_rewards), is_std_zero

    if multi_objective_aggregation == "normalize_then_sum":
        if discarded_rows is not None:
            rewards_per_func = jnp.where(discarded_rows[:, None], jnp.nan, rewards_per_func)
        adv_rpf = (
            jnp.where(jnp.asarray(advantage_valid_mask, dtype=jnp.bool_)[:, None], rewards_per_func, jnp.nan)
            if advantage_valid_mask is not None
            else rewards_per_func
        )
        grouped = adv_rpf.reshape(-1, generation_factor, rewards_per_func.shape[-1])
        if advantage_estimator == "leave_one_out":
            if generation_factor <= 1:
                raise ValueError("RLOO leave-one-out advantages require `num_generations > 1`.")
            _, centered = _leave_one_out_group_baseline(grouped, axis=1)
        elif group_reduction == "sum":
            centered = grouped - jnp.nansum(grouped, axis=1, keepdims=True)
        else:
            centered = grouped - jnp.nanmean(grouped, axis=1, keepdims=True)
        norm_r = centered if scale_rewards == "none" else centered / (jnp.nanstd(grouped, axis=1, keepdims=True) + 1e-4)
        rewards = _clip_rewards_if_configured(
            jnp.nansum(norm_r.reshape(-1, rewards_per_func.shape[-1]) * reward_weights[None, :], axis=1),
            arguments,
        )
        if discarded_rows is not None:
            rewards = jnp.where(discarded_rows, jnp.nan, rewards)
        if advantage_valid_mask is not None:
            rewards = jnp.where(jnp.asarray(advantage_valid_mask, dtype=jnp.bool_), rewards, jnp.nan)
        std_rewards = jnp.broadcast_to(jnp.nanstd(rewards), rewards.shape)
        is_std_zero = jnp.isnan(std_rewards) | jnp.isclose(std_rewards, 0.0)
        advantages = rewards - jnp.nanmean(rewards)
        if scale_rewards != "none":
            advantages = advantages / (std_rewards + 1e-4)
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


class _ScoredRollout(tp.NamedTuple):
    """One generated and scored GRPO batch before batch-reuse buffering."""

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
    discard_columns: np.ndarray | None = None,
) -> np.ndarray:
    """Flag prompt groups whose aggregated reward is constant (DAPO dynamic-sampling filter)."""
    rewards, _, _, _ = _compute_rewards_and_advantages(
        rewards_per_func=rewards_per_func,
        reward_weights=reward_weights,
        generation_factor=generation_factor,
        scale_rewards="none",
        multi_objective_aggregation=multi_objective_aggregation,
        arguments=arguments,
        discard_columns=discard_columns,
    )
    group_std = jnp.nanstd(rewards.reshape(-1, generation_factor), axis=-1)
    return np.asarray(jax.device_get(jnp.isclose(group_std, 0.0) | jnp.isnan(group_std)), dtype=bool)


def delete_tree(pytree):
    """Eagerly free every JAX-array leaf inside ``pytree``."""
    return jax.tree_util.tree_map(
        lambda x: x.delete() if isinstance(x, jax.Array) else None,
        pytree,
        is_leaf=lambda x: isinstance(x, jax.Array),
    )


@Registry.register("trainer", "grpo")
class GRPOTrainer(PolicyGradientTrainer):
    """Group Relative Policy Optimization (GRPO) trainer for online RLHF."""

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
        """Initialize the GRPO trainer, reference state, reward functions, and tool setup."""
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
        self.importance_sampling_level = (
            arguments.importance_sampling_level.lower()
            if isinstance(arguments.importance_sampling_level, str)
            else arguments.importance_sampling_level
        )
        self.scale_rewards = (
            arguments.scale_rewards.lower() if isinstance(arguments.scale_rewards, str) else arguments.scale_rewards
        )
        self.multi_objective_aggregation = (
            arguments.multi_objective_aggregation.lower()
            if isinstance(arguments.multi_objective_aggregation, str)
            else arguments.multi_objective_aggregation
        )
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
            effective_selector = (
                model.trainable_selector
                if arguments.trainable_selector == "parameters"
                and getattr(model, "trainable_selector", "parameters") != "parameters"
                else arguments.trainable_selector
            )
            model = model.to_state(trainable_selector=effective_selector)

        self.ref_state = self._create_reference_state(model)
        if arguments.disable_dropout:
            if self.ref_state is not None:
                model, self.ref_state = self._disable_state_dropout(model, self.ref_state)
            else:
                (model,) = self._disable_state_dropout(model)

        if processing_class is None:
            processing_class = AutoTokenizer.from_pretrained(model.model.config._name_or_path, padding_side="left")
        self.processing_class = processing_class
        self.environment_factory = environment_factory or arguments.environment_factory
        self._environment_tools = self._normalize_environment_tools(tools or arguments.tools)
        self._environment_tool_parser = (
            create_tool_call_parser(arguments.tool_caller, tokenizer=processing_class)
            if self._environment_tools
            else None
        )
        self.padding_value = self._resolve_padding_value(self.processing_class)
        (
            self.reward_funcs,
            self.reward_processing_classes,
            self.reward_weights,
            self.reward_func_names,
        ) = self._prepare_reward_functions(
            reward_funcs,
            reward_processing_classes,
            mesh=model.model.mesh,
            arguments=arguments,
            compile_reward_apply_fn=True,
            disable_dropout=bool(arguments.disable_dropout),
            broadcast_single_processor=True,
            state_cls=EasyDeLState,
            replicated_sharding_fn=replicated_named_sharding,
            asarray_fn=jnp.asarray,
        )
        self._group_reduction = self._resolve_group_reduction(self.reward_funcs)
        self.num_generations = arguments.num_generations
        self.eval_num_generations = arguments.num_generations_eval or arguments.num_generations
        self._initialize_conversational_flags(train_dataset, eval_dataset)
        self.data_tokenize_fn = data_tokenize_fn

        super().__init__(
            model_state=model,
            arguments=arguments,
            dataset_train=train_dataset,
            dataset_eval=eval_dataset,
            data_collator=None,
            processing_class=processing_class,
        )
        self._setup_completion_hub_logging()

    def _uses_ref_bypass_loop_core(self) -> bool:
        """Return whether reference log-probs bypass the expanded PGLE loop core."""
        return bool(getattr(self.arguments, "ref_bypass_loop_core", False)) and float(self.arguments.beta) != 0.0

    def _create_reference_state(self, model: EasyDeLState) -> EasyDeLState | None:
        """Resolve the frozen reference state before auxiliary forwards are configured."""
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
    def _resolve_group_reduction(reward_funcs: list[RewardFunc]) -> str:
        """Resolve group-baseline reduction (``'mean'`` or ``'sum'``) across RewardProtocols."""
        reductions = {func.reduction for func in reward_funcs if isinstance(func, RewardProtocol)}
        if len(reductions) > 1:
            raise ValueError(
                f"Conflicting RewardProtocol.reduction values {sorted(reductions)}; "
                "all RewardProtocols passed together must use the same reduction."
            )
        return reductions.pop() if reductions else "mean"

    def _discard_columns(self, num_columns: int) -> np.ndarray | None:
        return _resolve_discard_columns(
            getattr(self.arguments, "discard_unscorable_groups", None),
            getattr(self, "reward_funcs", []),
            num_columns,
        )

    @staticmethod
    def _disable_state_dropout(*states: EasyDeLState | None) -> tuple[EasyDeLState | None, ...]:
        """Put GRPO policy, reference, or reward states into eval mode."""
        return tuple(disable_state_dropout(state) for state in states)

    def _generation_reuse_span(self) -> int:
        span = max(1, int(getattr(self, "steps_per_generation", 1) or 1) * int(getattr(self, "num_iterations", 1) or 1))
        return max(span, 2) if bool(getattr(self, "_async_grpo_force_old_logps", False)) else span

    def _concat_raw_prompt_batches(self, chunks: list[object]) -> object:
        """Concatenate ``steps_per_generation`` raw prompt batches into one generation batch."""
        if len(chunks) == 1:
            return chunks[0]
        if all(isinstance(c, list) for c in chunks):
            return [item for c in chunks for item in c]
        if not all(isinstance(c, dict) for c in chunks):
            return chunks[0]
        pad_token_id = int(getattr(self, "padding_value", 0) or 0)
        combined: dict[str, object] = {}
        for key in chunks[0]:
            values = [c[key] for c in chunks if key in c]
            if len(values) != len(chunks):
                continue
            first = values[0]
            if isinstance(first, (list, tuple)):
                merged = [item for val in values for item in val]
                combined[key] = merged if isinstance(first, list) else tuple(merged)
            elif isinstance(first, (np.ndarray, jax.Array)):
                arrays = [np.asarray(val) for val in values]
                if all(a.ndim == 2 for a in arrays) and len({a.shape[1] for a in arrays}) > 1:
                    max_w = max(a.shape[1] for a in arrays)
                    pad_val = 0 if "mask" in key else pad_token_id
                    arrays = [
                        np.concatenate([np.full((a.shape[0], max_w - a.shape[1]), pad_val, dtype=a.dtype), a], axis=1)
                        if a.shape[1] < max_w
                        else a
                        for a in arrays
                    ]
                combined[key] = np.concatenate(arrays, axis=0)
            else:
                combined[key] = first
        return combined

    def _get_next_batch(self, data_iter, dataloader):
        """Pause training dataloader advancement while reusing buffered GRPO steps."""
        if bool(getattr(self.arguments, "async_mode", False)):
            return super()._get_next_batch(data_iter, dataloader)
        train_loader = getattr(self, "dataloader_train", None)
        if train_loader is None or dataloader is not train_loader:
            return super()._get_next_batch(data_iter, dataloader)

        reuse_span = self._generation_reuse_span()
        active_span = max(reuse_span, int(getattr(self, "_grpo_active_reuse_span", 0) or 0))
        steps_per_gen = max(1, int(getattr(self, "steps_per_generation", 1) or 1))
        cycle_pos = int(getattr(self, "_grpo_fetch_cycle_pos", 0))
        cached_raw = getattr(self, "_grpo_cached_raw_batch", None)
        if active_span > 1 and cycle_pos > 0 and cached_raw is not None:
            next_pos = (cycle_pos + 1) % active_span
            self._grpo_fetch_cycle_pos = next_pos
            if next_pos == 0:
                self._grpo_active_reuse_span = reuse_span
            return cached_raw, data_iter

        self._grpo_active_reuse_span = reuse_span
        if reuse_span <= 1 or steps_per_gen <= 1:
            batch, data_iter = super()._get_next_batch(data_iter, dataloader)
            self._grpo_cached_raw_batch = batch
            self._grpo_fetch_cycle_pos = 0 if reuse_span <= 1 else (1 % reuse_span)
            return batch, data_iter

        chunks: list[object] = []
        for _ in range(steps_per_gen):
            chunk, data_iter = super()._get_next_batch(data_iter, dataloader)
            chunks.append(chunk)
        self._grpo_cached_raw_batch = chunks[0]
        self._grpo_fetch_cycle_pos = 1 % reuse_span
        return self._concat_raw_prompt_batches(chunks), data_iter

    @staticmethod
    def _slice_model_batch_chunks(model_batch: dict[str, jax.Array], num_chunks: int) -> list[dict[str, jax.Array]]:
        """Slice a multi-step generated ``model_batch`` into ``num_chunks`` distinct minibatches."""
        prompt_ids, completion_ids = model_batch.get("prompt_ids"), model_batch.get("completion_ids")
        if prompt_ids is None or completion_ids is None or num_chunks <= 1:
            return [model_batch]
        prompt_rows, completion_rows = int(prompt_ids.shape[0]), int(completion_ids.shape[0])
        if prompt_rows < num_chunks or prompt_rows % num_chunks != 0 or completion_rows % num_chunks != 0:
            return [model_batch]
        p_step, c_step = prompt_rows // num_chunks, completion_rows // num_chunks

        def _slice_leaf(val, ps, pe, cs, ce):
            if not hasattr(val, "shape") or len(val.shape) == 0:
                return val
            lead = int(val.shape[0])
            return val[cs:ce] if lead == completion_rows else (val[ps:pe] if lead == prompt_rows else val)

        chunks: list[dict[str, jax.Array]] = []
        for idx in range(num_chunks):
            ps, pe, cs, ce = idx * p_step, (idx + 1) * p_step, idx * c_step, (idx + 1) * c_step
            sub = {
                k: jax.tree_util.tree_map(
                    lambda leaf, _ps=ps, _pe=pe, _cs=cs, _ce=ce: _slice_leaf(leaf, _ps, _pe, _cs, _ce), v
                )
                for k, v in model_batch.items()
                if k != "num_items_in_batch"
            }
            if "completion_mask" in sub:
                sub["num_items_in_batch"] = jnp.sum(sub["completion_mask"])
            elif "num_items_in_batch" in model_batch:
                sub["num_items_in_batch"] = model_batch["num_items_in_batch"]
            chunks.append(sub)
        return chunks

    def _take_buffered_grpo_batch(self) -> tuple[dict[str, jax.Array], dict[str, float | int | str]] | None:
        """Return a cached generated/scored batch when GRPO reuse is active."""
        remaining = int(getattr(self, "_buffered_grpo_remaining", 0))
        if remaining <= 0:
            return None
        queued = getattr(self, "_buffered_grpo_queue", None)
        if isinstance(queued, list) and queued:
            model_batch, metrics = queued.pop(0)
            remaining = len(queued)
            self._buffered_grpo_remaining = remaining
            self._buffered_grpo_batch = queued[0] if queued else None
        else:
            buffered = getattr(self, "_buffered_grpo_batch", None)
            if buffered is None:
                return None
            remaining -= 1
            self._buffered_grpo_remaining = remaining
            model_batch, metrics = buffered
            if remaining <= 0:
                self._buffered_grpo_batch = None
        reused_metrics = {**metrics, "generation_reused": 1, "generation_reuse_remaining": remaining}
        refresh = getattr(self, "_refresh_cached_reference", None)
        batch_copy = dict(model_batch)
        return (refresh(batch_copy) if callable(refresh) else batch_copy), reused_metrics

    def _store_buffered_grpo_batch(
        self,
        model_batch: dict[str, jax.Array],
        metrics: dict[str, float | int | str],
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        """Cache a newly generated/scored GRPO batch for configured reuse."""
        metrics = dict(metrics)
        if bool(getattr(self, "_async_grpo_force_old_logps", False)):
            metrics.update({"generation_reused": 0, "generation_reuse_span": 1, "generation_reuse_remaining": 0})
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
        steps_per_gen = max(1, int(getattr(self, "steps_per_generation", 1) or 1))
        num_iterations = max(1, int(getattr(self, "num_iterations", 1) or 1))
        metrics["generation_reused"] = 0

        prompt_ids, completion_ids = model_batch.get("prompt_ids"), model_batch.get("completion_ids")
        args_obj = getattr(self, "arguments", None)
        expected_step_batch = max(1, int(getattr(args_obj, "total_batch_size", 1) or 1))
        num_generations = max(
            1, int(getattr(args_obj, "num_generations", None) or getattr(self, "num_return_sequences", None) or 1)
        )
        explicit_step_rows = getattr(self, "_pending_grpo_step_rows", None)
        if explicit_step_rows is not None:
            self._pending_grpo_step_rows = None

        num_chunks = 1
        if prompt_ids is not None and completion_ids is not None:
            p_rows, c_rows = int(prompt_ids.shape[0]), int(completion_ids.shape[0])
            if explicit_step_rows is not None and int(explicit_step_rows) > 0:
                sr = int(explicit_step_rows)
                if p_rows > sr and p_rows % sr == 0 and c_rows % (p_rows // sr) == 0:
                    num_chunks = p_rows // sr
            else:
                exp_comp = expected_step_batch * num_generations
                if p_rows == c_rows and c_rows > exp_comp and c_rows % exp_comp == 0:
                    num_chunks = c_rows // exp_comp
                elif (
                    steps_per_gen > 1
                    and p_rows >= steps_per_gen * expected_step_batch
                    and p_rows % steps_per_gen == 0
                    and c_rows % steps_per_gen == 0
                ):
                    num_chunks = steps_per_gen
        elif (
            steps_per_gen > 1
            and prompt_ids is not None
            and int(prompt_ids.shape[0]) >= steps_per_gen * expected_step_batch
            and int(prompt_ids.shape[0]) % steps_per_gen == 0
        ):
            num_chunks = steps_per_gen

        can_slice = num_chunks > 1
        effective_span = num_chunks * num_iterations if can_slice else reuse_span
        metrics["generation_reuse_span"] = effective_span
        if effective_span <= 1:
            self._buffered_grpo_batch = None
            self._buffered_grpo_queue = []
            self._buffered_grpo_remaining = 0
            self._grpo_active_reuse_span = 1
            metrics["generation_reuse_remaining"] = 0
            return model_batch, metrics

        if can_slice:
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
        return all(hasattr(tool, attr) for attr in ("name", "execute", "chat_schema")) and callable(tool.execute)

    @classmethod
    def _normalize_environment_tools(
        cls, tools: list[dict | str | tp.Callable[..., object] | _ToolLike] | None
    ) -> list[_ToolLike]:
        if not tools:
            return []
        normalized: list[_ToolLike] = []
        for tool in tools:
            if isinstance(tool, dict):
                continue
            if isinstance(tool, str):
                normalized.append(make_tool(tool))
            elif cls._is_tool_like(tool):
                normalized.append(tool)
            elif callable(tool):
                normalized.append(_CallableToolAdapter(tool))
        return normalized

    def _prompt_chat_template_tools(self) -> list[dict[str, object]] | list[dict | tp.Callable] | None:
        if self.arguments.tools is not None:
            return self.arguments.tools
        return [tool.chat_schema for tool in self._environment_tools] if self._environment_tools else None

    def _run_environment_feedback(
        self, *, action_texts: list[str], tool_calls: list[object | None]
    ) -> dict[str, list[object]] | None:
        """Step opt-in environments with generated completions."""
        if getattr(self, "environment_factory", None) is None:
            return None
        observations, rewards, terminated, truncated, infos = [], [], [], [], []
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
                    observations.append(getattr(reset_result, "observation", ""))
                    rewards.append(float("nan"))
                    terminated.append(True)
                    truncated.append(False)
                    infos.append(dict(getattr(reset_result, "info", None) or {}))
                    continue
                step_tc = getattr(env, "step_with_tool_calls", None)
                if callable(step_tc):
                    step_res = step_tc(action_text, tool_calls=tool_calls[idx] if idx < len(tool_calls) else None)
                else:
                    step = getattr(env, "step", None)
                    if not callable(step):
                        raise TypeError(
                            "GRPO environment_factory must create environments with step(action) "
                            "or step_with_tool_calls(action, tool_calls=...)."
                        )
                    step_res = step(action_text)
                observations.append(getattr(step_res, "observation", ""))
                rewards.append(
                    float("nan") if _feedback_unscorable(step_res) else float(getattr(step_res, "reward", 0.0))
                )
                terminated.append(bool(getattr(step_res, "terminated", False)))
                truncated.append(bool(getattr(step_res, "truncated", False)))
                infos.append(getattr(step_res, "info", {}))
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
        return bool(getattr(self, "_environment_tools", None)) and self.arguments.max_tool_calling_iterations != 0

    def _encode_tool_loop_fragment(self, text: str) -> list[int]:
        processor = self.processing_class
        if hasattr(processor, "encode"):
            return [int(t) for t in processor.encode(text, add_special_tokens=False)]
        return [int(t) for t in processor(text, add_special_tokens=False)["input_ids"]]

    @staticmethod
    def _completion_prompt_to_text(prompt: str | list[dict[str, object]] | object) -> str:
        if isinstance(prompt, str):
            return prompt
        if isinstance(prompt, list):
            return "\n".join(
                f"{m.get('role', 'user')}: {m.get('content', '')}" if isinstance(m, dict) else str(m) for m in prompt
            )
        return str(prompt)

    def _execute_tool_calls_as_observation(self, tool_calls: object | None) -> str | None:
        normalized_calls = self._normalize_tool_call_payloads(tool_calls)
        if not normalized_calls:
            return None
        tool_by_name = {tool.name: tool for tool in self._environment_tools}
        observations: list[str] = []
        for call in normalized_calls[: self.arguments.max_tool_calls_per_step]:
            fn = call.get("function")
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                continue
            name = fn["name"]
            tool = tool_by_name.get(name)
            if tool is None:
                observations.append(f"[{name}]: {{'error': 'Tool not found.'}}")
                continue
            args = fn.get("arguments", {})
            try:
                arg_text = json.dumps(args)
            except (TypeError, ValueError):
                arg_text = str(args)
            try:
                result = tool.execute(arg_text)
            except Exception as exc:
                result = {"error": str(exc)}
            observations.append(f"[{name}]: {result}")
        return "\n".join(observations) if observations else None

    def _generation_config_overrides_for_phase(self, is_train: bool, step: int | None = None) -> dict[str, int] | None:
        overrides: dict[str, int] = {}
        n_gen = getattr(self.arguments, "num_generations" if is_train else "num_generations_eval", None)
        if n_gen is not None:
            overrides["num_return_sequences"] = int(n_gen)
        if is_train and self._toggle_budget_active(step):
            overrides["max_new_tokens"] = int(self.arguments.toggle_max_completion_length)
        return overrides or None

    def _toggle_enabled(self) -> bool:
        return int(getattr(self.arguments, "toggle_budget_interval", 0) or 0) > 0

    def _toggle_budget_active(self, step: int | None) -> bool:
        interval = int(getattr(self.arguments, "toggle_budget_interval", 0) or 0)
        return interval > 0 and step is not None and ((int(step) // interval) % 2 == 1)

    def _full_completion_width(self) -> int:
        return int(getattr(self.arguments, "generation_max_new_tokens", None) or self.arguments.max_completion_length)

    def _pad_rollout_to_completion_width(self, results: GenerationResults, width: int) -> GenerationResults:
        pad = width - int(results.completion_ids.shape[1])
        if pad <= 0:
            return results
        pad_id = int(self._pad_token_id or 0)

        def rpad(val: jax.Array | None, fill: float) -> jax.Array | None:
            return None if val is None else jnp.pad(val, ((0, 0), (0, pad)), constant_values=fill)

        cm = (
            results.completion_mask
            if results.completion_mask is not None
            else jnp.ones_like(results.completion_ids, dtype=jnp.int32)
        )
        return results._replace(
            completion_ids=rpad(results.completion_ids, pad_id),
            completion_mask=rpad(cm, 0),
            sequences=rpad(results.sequences, pad_id),
            sampling_per_token_logps=rpad(results.sampling_per_token_logps, 0.0),
        )

    def _select_completion_log_rows(
        self,
        *,
        prompts: tp.Sequence[object],
        completions: tp.Sequence[object],
        completion_lengths: jax.Array | np.ndarray | tp.Sequence[float] | None,
    ) -> list[dict[str, object]]:
        args = self.arguments
        length_rows = (
            np.asarray(jax.device_get(completion_lengths)).reshape(-1).tolist()
            if completion_lengths is not None
            else None
        )
        rows: list[dict[str, object]] = []
        seen: set[str] = set()
        limit = getattr(args, "num_completions_to_print", None)
        unique_only = bool(getattr(args, "log_unique_prompts", False))
        for idx, (prompt, completion) in enumerate(zip(prompts, completions, strict=False)):
            prompt_text = self._wandb_stringify_generation_value(prompt) or "<prompt>"
            if unique_only:
                if prompt_text in seen:
                    continue
                seen.add(prompt_text)
            rows.append(
                {
                    "sample_idx": idx,
                    "prompt": prompt_text,
                    "completion": self._wandb_stringify_generation_value(completion) or "<completion>",
                    "completion_length": None
                    if length_rows is None or idx >= len(length_rows)
                    else float(length_rows[idx]),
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
        if not bool(getattr(self.arguments, "log_completions", False)):
            return []
        rows = self._select_completion_log_rows(
            prompts=prompts, completions=completions, completion_lengths=completion_lengths
        )
        if rows:
            logger.info("GRPO completion samples: %s", json.dumps(rows, ensure_ascii=False, default=str))
            self._write_completion_log_rows(rows, step=step)
        return rows

    @staticmethod
    def _cleanup_completion_hub_resources(scheduler: object | None, staging: TemporaryDirectory | None) -> None:
        if scheduler is not None:
            stop_fn = getattr(scheduler, "stop", None)
            if callable(stop_fn):
                with contextlib.suppress(Exception):
                    stop_fn()
            last_future = getattr(scheduler, "last_future", None)
            if last_future is not None and callable(getattr(last_future, "done", None)) and not last_future.done():
                with contextlib.suppress(Exception):
                    last_future.result(timeout=5.0)
        if staging is not None:
            with contextlib.suppress(Exception):
                staging.cleanup()

    def close_completion_hub_logging(self) -> None:
        finalizer = getattr(self, "_completion_hub_finalizer", None)
        self._completion_hub_finalizer = None
        if finalizer is not None:
            finalizer.detach()
        scheduler, staging = (
            getattr(self, "_completion_commit_scheduler", None),
            getattr(self, "_completion_hub_staging", None),
        )
        self._completion_commit_scheduler = self._completion_hub_staging = self._completion_hub_dir = None
        self._cleanup_completion_hub_resources(scheduler, staging)

    def finish(self, *, status: str | None = None) -> None:
        try:
            self.close_completion_hub_logging()
        finally:
            super().finish(status=status)

    def _prune_completion_hub_staging(self, *, max_staged_files: int = 32) -> None:
        staging, hub_dir = getattr(self, "_completion_hub_staging", None), getattr(self, "_completion_hub_dir", None)
        if staging is None or hub_dir is None:
            return
        scheduler = getattr(self, "_completion_commit_scheduler", None)
        lock = getattr(scheduler, "lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            resolved = hub_dir.resolve()
            last_uploaded = getattr(scheduler, "last_uploaded", None)
            if isinstance(last_uploaded, dict):
                for up_path in list(last_uploaded):
                    with contextlib.suppress(OSError):
                        cand = Path(up_path)
                        if cand.parent.resolve() == resolved and cand.exists():
                            cand.unlink(missing_ok=True)
                            last_uploaded.pop(up_path, None)
            try:
                staged = [p for p in hub_dir.glob("*.parquet") if p.is_file()]
            except OSError:
                return
            if len(staged) > max_staged_files:
                staged.sort(key=lambda p: (p.stat().st_mtime, p.name))
                for stale in staged[: len(staged) - max_staged_files]:
                    with contextlib.suppress(OSError):
                        stale.unlink(missing_ok=True)
                        if isinstance(last_uploaded, dict):
                            last_uploaded.pop(stale, None)

    def _setup_completion_hub_logging(self) -> None:
        if not bool(getattr(self.arguments, "log_completions", False)) or int(jax.process_index()) != 0:
            return
        save_root = self.arguments._get_save_directory(create=True) or getattr(self.arguments, "save_directory", None)
        if save_root is None:
            return
        log_dir = ePath(str(save_root)) / "completions"
        log_dir.mkdir(parents=True, exist_ok=True)
        self._completion_log_dir = log_dir
        repo_id = self.arguments.log_completions_hub_repo
        if repo_id is None or getattr(self, "_completion_commit_scheduler", None) is not None:
            return

        from huggingface_hub import CommitScheduler, create_repo

        staging = TemporaryDirectory(prefix="easydel-completions-") if is_remote_path(log_dir) else None
        hub_dir = Path(staging.name) if staging is not None else Path(str(log_dir))
        try:
            create_repo(repo_id, repo_type="dataset", exist_ok=True)
            scheduler = CommitScheduler(
                repo_id=repo_id, repo_type="dataset", folder_path=hub_dir, every=2, allow_patterns=["*.parquet"]
            )
        except BaseException:
            if staging is not None:
                with contextlib.suppress(Exception):
                    staging.cleanup()
            self._completion_hub_staging = self._completion_hub_dir = self._completion_commit_scheduler = None
            raise
        self._completion_hub_staging, self._completion_hub_dir, self._completion_commit_scheduler = (
            staging,
            hub_dir,
            scheduler,
        )
        self._completion_hub_finalizer = weakref.finalize(
            self, self._cleanup_completion_hub_resources, scheduler, staging
        )

    def _write_completion_log_rows(self, rows: list[dict[str, object]], *, step: int | None) -> UniversalPath | None:
        if int(jax.process_index()) != 0 or not rows:
            return None
        log_dir = getattr(self, "_completion_log_dir", None)
        if log_dir is None:
            self._setup_completion_hub_logging()
            log_dir = getattr(self, "_completion_log_dir", None)
        if log_dir is None:
            return None
        import pandas as pd

        step_val = -1 if step is None else int(step)
        proc_idx = int(jax.process_index())
        enriched = [{"step": step_val, "process_index": proc_idx, **row} for row in rows]
        filename = f"step-{step_val:08d}-process-{proc_idx:05d}.parquet"
        path = ePath(str(log_dir)) / filename
        parquet_bytes = pd.DataFrame(enriched).to_parquet(index=False)
        path.write_bytes(parquet_bytes)
        hub_dir, scheduler = (
            getattr(self, "_completion_hub_dir", None),
            getattr(self, "_completion_commit_scheduler", None),
        )
        if hub_dir is not None and is_remote_path(path):
            self._prune_completion_hub_staging()
            lock = getattr(scheduler, "lock", None)
            with lock if lock is not None else contextlib.nullcontext():
                (hub_dir / filename).write_bytes(parquet_bytes)
            self._prune_completion_hub_staging()
        trigger = getattr(scheduler, "trigger", None)
        if callable(trigger):
            trigger()
        return path

    @staticmethod
    def _broadcast_host_object(obj: tp.Any) -> tp.Any:
        return broadcast_object_from_host0(obj)

    def _append_tool_observation_to_row(
        self,
        tokens: list[int],
        mask: list[int],
        logps: list[float] | None,
        raw_t: str,
        vis_t: str,
        fin_r: tp.Any,
        observation: str,
        max_completion_length: int,
    ) -> tuple[str, str, tp.Any, int]:
        """Append a tool observation with mask=0, respecting ``max_completion_length``."""
        obs_text = f"\n{observation}\n"
        obs_tokens = self._encode_tool_loop_fragment(obs_text)
        remaining = max_completion_length - len(tokens)
        if remaining <= 0:
            return raw_t, vis_t, "length", 0
        if len(obs_tokens) >= remaining:
            obs_tokens = obs_tokens[:remaining]
            fin_r = "length"
        tokens.extend(obs_tokens)
        mask.extend([0] * len(obs_tokens))
        if logps is not None:
            logps.extend([0.0] * len(obs_tokens))
        raw_t, vis_t = f"{raw_t}{obs_text}", f"{vis_t}{obs_text}"
        remaining = max_completion_length - len(tokens)
        if remaining <= 0:
            fin_r = "length"
        return raw_t, vis_t, fin_r, max(remaining, 0)

    def _maybe_run_tool_call_generation_loop(self, *, state: EasyDeLState, results, completion_mask: jax.Array):
        """Execute GRPO tools and regenerate until calls stop or budget is exhausted."""
        if not self._tool_call_loop_enabled():
            return results, completion_mask
        raw_texts = self._coerce_generation_texts(results.raw_text, fallback=results.text)
        visible_texts = self._coerce_generation_texts(results.text, fallback=raw_texts)
        target_len = int(results.completion_ids.shape[0])
        tool_call_records = self._coerce_generation_metadata_list(results.tool_calls, target_len=target_len)
        finish_reason_records = self._coerce_generation_metadata_list(
            getattr(results, "finish_reason", None), target_len=target_len
        )
        is_multihost = int(jax.process_count()) > 1
        is_primary = int(jax.process_index()) == 0
        if is_multihost:
            tool_call_records = self._broadcast_host_object(tool_call_records)
            finish_reason_records = self._broadcast_host_object(finish_reason_records)
        if not any(tool_call_records):
            return results, completion_mask

        host_comp_ids = np.asarray(jax.device_get(results.completion_ids), dtype=np.int32)
        host_comp_mask = np.asarray(jax.device_get(completion_mask), dtype=np.int32)
        max_comp_len = (
            max(int(host_comp_ids.shape[1]), self._full_completion_width())
            if self.supports_dynamic_sequence_buckets()
            else int(host_comp_ids.shape[1])
        )
        pad_id = int(self._pad_token_id or 0)
        sampling_logps = getattr(results, "sampling_per_token_logps", None)
        sampling_rows = (
            [
                row[m.astype(bool)].tolist()
                for row, m in zip(
                    np.asarray(jax.device_get(sampling_logps), dtype=np.float32), host_comp_mask, strict=True
                )
            ]
            if sampling_logps is not None
            else None
        )
        completion_rows = [
            [int(t) for t, keep in zip(ids.tolist(), m.tolist(), strict=True) if keep]
            for ids, m in zip(host_comp_ids, host_comp_mask, strict=True)
        ]
        completion_mask_rows = [[1] * len(row) for row in completion_rows]
        raw_texts = (raw_texts + [""] * target_len)[:target_len]
        visible_texts = (visible_texts + raw_texts[len(visible_texts) : target_len])[:target_len]
        comp_prompts = list(results.completion_prompts or [])
        comp_prompts = (comp_prompts + [None] * target_len)[:target_len]

        host_p_ids = np.asarray(jax.device_get(results.prompt_ids), dtype=np.int32)
        host_p_mask = np.asarray(jax.device_get(results.prompt_mask), dtype=np.int32)
        if host_p_ids.ndim == 1:
            host_p_ids, host_p_mask = host_p_ids[None, :], host_p_mask[None, :]
        rows_per_prompt = max(target_len // max(host_p_ids.shape[0], 1), 1)
        prompt_token_rows = [
            [int(t) for t in ids[keep.astype(bool)]] for ids, keep in zip(host_p_ids, host_p_mask, strict=True)
        ]
        active_indices = [idx for idx, calls in enumerate(tool_call_records) if calls]
        max_iters = (
            self.arguments.max_tool_calling_iterations
            if self.arguments.max_tool_calling_iterations is not None
            else max_comp_len
        )
        uses_default = (
            "rollout" not in getattr(self, "__dict__", {})
            and getattr(type(self), "rollout", None) is BaseTrainer.rollout
        )
        can_cb = getattr(self, "can_use_continuous_rollout", None)
        use_continuous = (
            uses_default
            and state is not None
            and callable(can_cb)
            and bool(can_cb(state))
            and callable(getattr(self, "run_continuous_rollout_session", None))
        )

        ran_followup = False
        try:
            if use_continuous and active_indices:
                import concurrent.futures
                import copy
                import threading

                from .._shared.esurge_generation import extract_completion_tokens_and_logps

                ran_followup = True
                length_bound = generation_length_bound(self.arguments)
                base_sp = self.resolve_rollout_sampling_params(
                    config_overrides={"num_return_sequences": 1}, require_logprobs=True, detokenize=True
                )

                def _continuous_tool_leader(session: tp.Any) -> dict[str, tp.Any]:
                    done_count, done_lock, total_active = 0, threading.Lock(), len(active_indices)
                    row_has_logps = sampling_rows is not None

                    def _run_sequence(idx: int):
                        nonlocal done_count
                        c_tok, c_m = list(completion_rows[idx]), list(completion_mask_rows[idx])
                        c_lp = list(sampling_rows[idx]) if (row_has_logps and sampling_rows is not None) else None
                        raw_t, vis_t, fin_r, t_calls = (
                            raw_texts[idx],
                            visible_texts[idx],
                            finish_reason_records[idx],
                            tool_call_records[idx],
                        )
                        p_tok, p_text = (
                            prompt_token_rows[idx // rows_per_prompt],
                            self._completion_prompt_to_text(comp_prompts[idx]),
                        )
                        local_iter = 0
                        while t_calls and local_iter < max_iters and not session.stop_event.is_set():
                            obs = self._execute_tool_calls_as_observation(t_calls)
                            if not obs:
                                break
                            raw_t, vis_t, fin_r, remaining = self._append_tool_observation_to_row(
                                c_tok, c_m, c_lp, raw_t, vis_t, fin_r, obs, max_comp_len
                            )
                            if remaining <= 0:
                                break
                            ctx = p_tok + c_tok
                            if length_bound > 1 and len(ctx) > (length_bound - 1):
                                ctx = ctx[-(length_bound - 1) :]
                            turn_max = clamp_new_tokens_to_bound(
                                self.arguments, prompt_len=len(ctx), max_new_tokens=remaining
                            )
                            if turn_max <= 0:
                                fin_r = "length"
                                break
                            turn_sp = copy.copy(base_sp)
                            turn_sp.n, turn_sp.max_tokens = 1, int(turn_max)
                            req_out = session.generate_request_output(
                                f"{p_text}{raw_t}", prompt_token_ids=ctx, sampling_params=turn_sp
                            )
                            tok_ids, lps, row_finish = extract_completion_tokens_and_logps(
                                req_out, max_new_tokens=turn_max
                            )
                            comp0 = (getattr(req_out, "outputs", None) or [None])[0]
                            active_tok = tok_ids[:remaining]
                            c_tok.extend(active_tok)
                            c_m.extend([1] * len(active_tok))
                            if c_lp is not None:
                                c_lp = (
                                    c_lp + lps[: len(active_tok)]
                                    if (lps is not None and len(lps) >= len(active_tok))
                                    else None
                                )
                            if comp0 is not None:
                                c_vis = str(getattr(comp0, "text", "") or "")
                                raw_t += str(getattr(comp0, "raw_text", None) or c_vis)
                                vis_t += c_vis
                                t_calls = getattr(comp0, "tool_calls", None)
                            else:
                                t_calls = None
                            if len(tok_ids) > remaining or row_finish == "length":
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
                            cur_done, total_active, unfinished_count_fn=lambda: max(0, total_active - done_count)
                        )
                        return idx, {
                            "tokens": c_tok,
                            "mask": c_m,
                            "logps": c_lp,
                            "raw_text": raw_t,
                            "visible_text": vis_t,
                            "finish_reason": fin_r,
                            "tool_calls": t_calls,
                        }

                    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(total_active, 32))) as pool:
                        futs = [pool.submit(_run_sequence, idx) for idx in active_indices]
                        return {str(i): p for i, p in (f.result() for f in concurrent.futures.as_completed(futs))}

                synced = self.run_continuous_rollout_session(
                    state=state,
                    prompt_len=int(results.prompt_ids.shape[-1]),
                    max_new_tokens=max_comp_len,
                    sampling_params=base_sp,
                    leader_fn=_continuous_tool_leader,
                    serialize_fn=lambda obj: json.dumps(obj, default=str).encode("utf-8"),
                    deserialize_fn=lambda raw: json.loads(raw.decode("utf-8")) if raw else {},
                    request_prefix="ed-grpo-tool",
                )
                for k_str, upd in synced.items():
                    idx = int(k_str)
                    completion_rows[idx] = [int(t) for t in upd["tokens"]]
                    completion_mask_rows[idx] = [int(m) for m in upd["mask"]]
                    if sampling_rows is not None:
                        if upd["logps"] is None:
                            sampling_rows = None
                        else:
                            sampling_rows[idx] = [float(x) for x in upd["logps"]]
                    raw_texts[idx], visible_texts[idx] = str(upd["raw_text"]), str(upd["visible_text"])
                    finish_reason_records[idx], tool_call_records[idx] = upd["finish_reason"], upd["tool_calls"]
                active_indices = []

            iteration = 0
            while active_indices and iteration < max_iters:
                obs_by_idx = (
                    {
                        idx: obs
                        for idx in active_indices
                        if (obs := self._execute_tool_calls_as_observation(tool_call_records[idx]))
                    }
                    if (not is_multihost or is_primary)
                    else {}
                )
                if is_multihost:
                    obs_by_idx = self._broadcast_host_object(obs_by_idx)
                loop_prompts, loop_indices = [], []
                for idx in active_indices:
                    obs = obs_by_idx.get(idx)
                    if not obs:
                        continue
                    raw_texts[idx], visible_texts[idx], finish_reason_records[idx], rem = (
                        self._append_tool_observation_to_row(
                            completion_rows[idx],
                            completion_mask_rows[idx],
                            sampling_rows[idx] if sampling_rows is not None else None,
                            raw_texts[idx],
                            visible_texts[idx],
                            finish_reason_records[idx],
                            obs,
                            max_comp_len,
                        )
                    )
                    if rem <= 0:
                        continue
                    loop_prompts.append(f"{self._completion_prompt_to_text(comp_prompts[idx])}{raw_texts[idx]}")
                    loop_indices.append(idx)

                loop_tok_rows = [
                    prompt_token_rows[idx // rows_per_prompt] + completion_rows[idx] for idx in loop_indices
                ]
                max_new = max((max_comp_len - len(completion_rows[idx]) for idx in loop_indices), default=0)
                if is_multihost:
                    loop_indices, loop_prompts, loop_tok_rows, max_new = self._broadcast_host_object(
                        (loop_indices, loop_prompts, loop_tok_rows, max_new)
                    )
                if not loop_prompts or max_new <= 0:
                    break
                length_bound = generation_length_bound(self.arguments)
                if length_bound > 1:
                    loop_tok_rows = [
                        row[-(length_bound - 1) :] if len(row) > length_bound - 1 else row for row in loop_tok_rows
                    ]
                loop_w = max(len(r) for r in loop_tok_rows)
                max_new = clamp_new_tokens_to_bound(self.arguments, prompt_len=loop_w, max_new_tokens=max_new)
                loop_ids = np.asarray([[pad_id] * (loop_w - len(r)) + r for r in loop_tok_rows], dtype=np.int32)
                loop_mask = np.asarray([[0] * (loop_w - len(r)) + [1] * len(r) for r in loop_tok_rows], dtype=np.int32)
                ran_followup = True
                fup = self.rollout(
                    input_ids=loop_ids,
                    attention_mask=loop_mask,
                    prompts=loop_prompts,
                    state=state,
                    apply_chat_template=False,
                    shard_inputs=True,
                    all_gather=False,
                    release_runtime_after_generation=False,
                    config_overrides={"max_new_tokens": max_new, "num_return_sequences": 1},
                )
                f_mask = np.asarray(jax.device_get(fup.completion_mask), dtype=np.int32)
                f_ids = np.asarray(jax.device_get(fup.completion_ids), dtype=np.int32)
                f_raw = self._coerce_generation_texts(fup.raw_text, fallback=fup.text)
                f_vis = self._coerce_generation_texts(fup.text, fallback=f_raw)
                f_tc = self._coerce_generation_metadata_list(fup.tool_calls, target_len=len(loop_indices))
                f_fin = self._coerce_generation_metadata_list(
                    getattr(fup, "finish_reason", None), target_len=len(loop_indices)
                )
                if is_multihost:
                    f_tc, f_fin = self._broadcast_host_object(f_tc), self._broadcast_host_object(f_fin)
                f_lp = getattr(fup, "sampling_per_token_logps", None)
                if f_lp is None:
                    sampling_rows = None
                else:
                    f_lp = np.asarray(jax.device_get(f_lp), dtype=np.float32)
                next_active: list[int] = []
                for row, idx in enumerate(loop_indices):
                    rem = max_comp_len - len(completion_rows[idx])
                    if rem <= 0:
                        finish_reason_records[idx] = "length"
                        continue
                    raw_toks = [int(t) for t, k in zip(f_ids[row].tolist(), f_mask[row].tolist(), strict=True) if k]
                    active_toks = raw_toks[:rem]
                    completion_rows[idx].extend(active_toks)
                    completion_mask_rows[idx].extend([1] * len(active_toks))
                    if sampling_rows is not None:
                        sampling_rows[idx].extend(f_lp[row][f_mask[row].astype(bool)][:rem].tolist())
                    if row < len(f_raw):
                        raw_texts[idx] += f_raw[row]
                    if row < len(f_vis):
                        visible_texts[idx] += f_vis[row]
                    tool_call_records[idx] = f_tc[row]
                    r_fin = f_fin[row] if row < len(f_fin) else None
                    if len(raw_toks) > rem or r_fin == "length":
                        finish_reason_records[idx] = "length"
                    elif r_fin is not None:
                        finish_reason_records[idx] = r_fin
                    if f_tc[row] and len(completion_rows[idx]) < max_comp_len:
                        next_active.append(idx)
                active_indices = next_active
                iteration += 1
        finally:
            if ran_followup and state is not None and callable(getattr(self, "release_generation_runtime", None)):
                self.release_generation_runtime(state=state)

        target_len_w = max_comp_len
        if self.supports_dynamic_sequence_buckets():
            _, target_len_w = self.resolve_dynamic_sequence_widths(
                prompt_width=int(results.prompt_ids.shape[-1]),
                max_comp_width=max_comp_len,
                max_observed_comp_len=max((len(ids) for ids in completion_rows), default=0),
                sync_multihost=True,
            )
        padded_ids, padded_masks, padded_attn = [], [], []
        for ids, m in zip(completion_rows, completion_mask_rows, strict=True):
            ids, m = ids[:target_len_w], m[:target_len_w]
            pad_len = target_len_w - len(ids)
            padded_ids.append([*ids, *([pad_id] * pad_len)])
            padded_masks.append([*m, *([0] * pad_len)])
            padded_attn.append([*([1] * len(ids)), *([0] * pad_len)])

        completion_ids = jnp.asarray(np.asarray(padded_ids, dtype=np.int32))
        completion_mask = jnp.asarray(np.asarray(padded_masks, dtype=np.int32))
        gen_factor = max(completion_ids.shape[0] // max(results.prompt_ids.shape[0], 1), 1)
        sequences = jnp.concatenate([results.prompt_ids.repeat(gen_factor, 0), completion_ids], axis=-1)
        extra: dict[str, tp.Any] = {}
        if hasattr(results, "finish_reason"):
            extra["finish_reason"] = finish_reason_records
        if hasattr(results, "sampling_per_token_logps"):
            extra["sampling_per_token_logps"] = (
                None
                if sampling_rows is None
                else jnp.asarray(
                    np.asarray(
                        [[*r[:target_len_w], *([0.0] * max(0, target_len_w - len(r)))] for r in sampling_rows],
                        dtype=np.float32,
                    )
                )
            )
        return (
            results._replace(
                sequences=sequences,
                completion_ids=completion_ids,
                completion_mask=jnp.asarray(np.asarray(padded_attn, dtype=np.int32)),
                text=visible_texts,
                raw_text=raw_texts,
                tool_calls=tool_call_records,
                **extra,
            ),
            completion_mask,
        )

    @property
    def step_sharding(self):
        return NamedSharding(mesh=self.model.mesh, spec=self.arguments.step_partition_spec)

    def _grpo_step_static_args(
        self,
        *,
        num_generations: int,
        is_train: bool,
        straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None,
    ) -> tuple[tp.Any, ...]:
        """Positional static arguments bound to :func:`grpo_step` after ``(state, batch)``."""
        args = self.arguments
        return (
            num_generations,
            args.beta,
            args.loss_config,
            self.scheduler,
            args.step_partition_spec,
            args.gradient_accumulation_steps if is_train else 1,
            is_train,
            self.loss_type,
            self.epsilon,
            self.epsilon_high,
            self.delta,
            self.importance_sampling_level,
            self.top_entropy_quantile,
            args.completion_chunk_size,
            args.max_loss_completion_tokens,
            args.logprob_vocab_chunk_size,
            args.sapo_temperature_pos,
            args.sapo_temperature_neg,
            args.vespo_k_pos,
            args.vespo_lambda_pos,
            args.vespo_k_neg,
            args.vespo_lambda_neg,
            args.off_policy_mask_threshold,
            args.use_bias_correction_kl,
            straight_through_emulator,
            getattr(args, "divergence_type", None) if self.loss_type == "dppo" else None,
            getattr(args, "clip_ratio_c", 20.0),
            self.kl_estimator,
            args.off_policy_k3_threshold,
            args.off_policy_min_acceptance,
            args.startup_behavior_k3_max,
            args.startup_behavior_tail_fraction_max,
            bool(getattr(args, "prefix_shared_forward", False)),
            float(getattr(args, "loop_rltt_aux_weight", 0.0) or 0.0),
            float(getattr(args, "sn_bridge_gamma", 0.5)),
            float(
                args.generation_temperature
                if getattr(args, "generation_temperature", None) is not None
                else getattr(args, "temperature", 1.0)
            ),
        )

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Build JIT-compiled GRPO train/eval steps and sharded log-prob scorers."""
        mesh = self.model.mesh
        empty_sharding = replicated_named_sharding(mesh)
        ste = self._resolve_ste()
        self._train_shared_fn_static_args = self._grpo_step_static_args(
            num_generations=self.num_generations, is_train=True, straight_through_emulator=ste
        )
        static_argnames = tuple(range(2, 2 + len(self._train_shared_fn_static_args)))
        self._runtime_trace("train.compile_wrapper.begin")
        sharded_training_step_function = compile_trainer_step(
            grpo_step,
            in_shardings=(self.state_shardings, empty_sharding),
            out_shardings=(self.state_shardings, empty_sharding),
            donate_argnums=(0,),
            static_argnums=static_argnames,
            mesh=mesh,
            schedule=self.arguments.mpmd_scheduler,
            arguments=self.arguments,
        )
        self._runtime_trace("train.compile_wrapper.end")

        self._eval_shared_fn_static_args = self._grpo_step_static_args(
            num_generations=self.eval_num_generations, is_train=False, straight_through_emulator=ste
        )
        self._runtime_trace("eval.compile_wrapper.begin")
        sharded_evaluation_step_function = compile_trainer_step(
            grpo_step,
            in_shardings=(self.eval_state_shardings, empty_sharding),
            out_shardings=empty_sharding,
            static_argnums=static_argnames,
            mesh=mesh,
            schedule=self.arguments.mpmd_scheduler,
            arguments=self.arguments,
        )
        self._runtime_trace("eval.compile_wrapper.end")

        def _prep_inputs(module, ids, mask, model_kwargs):
            ids, mask = constrain_scorer_inputs(module, ids, mask, self.arguments.step_partition_spec)
            return (
                ids,
                mask,
                normalize_generation_model_kwargs(model_kwargs, model_callable=getattr(module, "forward", module)),
            )

        use_ref_bypass = self._uses_ref_bypass_loop_core()
        if self.ref_state is not None or use_ref_bypass:
            ref_src = self.model_state if use_ref_bypass else self.ref_state
            assert ref_src is not None
            ref_graphdef = ref_src.graphdef
            ref_callable = getattr(self.model, "forward", self.model)

            def _compute_refmodel_logps(graphtree, graphother, ids, mask, model_kwargs, prompt_length: int):
                graphtree = jax.tree_util.tree_map(
                    lambda x: jax.lax.stop_gradient(x) if hasattr(x, "shape") else x, graphtree
                )
                apply = bind_stopped_module(ref_graphdef, graphtree, graphother)
                with apply.mesh:
                    ids, mask, norm_kw = _prep_inputs(apply, ids, mask, model_kwargs)
                    with bypass_loop_core(True) if use_ref_bypass else contextlib.nullcontext():
                        return get_per_token_logps(
                            apply,
                            ids,
                            mask,
                            prompt_length,
                            model_kwargs=norm_kw,
                            logprob_vocab_chunk_size=self.arguments.logprob_vocab_chunk_size,
                        )

            compiled_ref = compile_trainer_step(
                _compute_refmodel_logps,
                mesh=mesh,
                static_argnums=(5,),
                in_shardings=(
                    ref_src.shardings.graphstate,
                    ref_src.shardings.graphother,
                    empty_sharding,
                    empty_sharding,
                    {key: None for key in normalize_generation_model_kwargs(None)},
                ),
                out_shardings=empty_sharding,
            )

            def _call_refmodel_logps(
                graphtree, graphother, ids, mask, model_kwargs=None, prompt_length: int | None = None
            ):
                return compiled_ref(
                    graphtree,
                    graphother,
                    ids,
                    mask,
                    normalize_generation_model_kwargs(model_kwargs, model_callable=ref_callable),
                    self.arguments.max_prompt_length if prompt_length is None else int(prompt_length),
                )

            self.compute_refmodel_logps = _call_refmodel_logps
        else:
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
            module = model_state.model
            with module.mesh:
                ids, mask, norm_kw = _prep_inputs(module, ids, mask, model_kwargs)
                return get_per_token_logps(
                    module,
                    ids,
                    mask,
                    prompt_length,
                    model_kwargs=norm_kw,
                    logprob_vocab_chunk_size=logprob_vocab_chunk_size,
                )

        def _compute_state_logps_and_topk(
            model_state: EasyDeLState, ids, mask, model_kwargs=None, *, prompt_length: int, topk: int
        ):
            module = model_state.model
            with module.mesh:
                ids, mask, norm_kw = _prep_inputs(module, ids, mask, model_kwargs)
                return get_per_token_logps_and_topk(module, ids, mask, prompt_length, topk, model_kwargs=norm_kw)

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
            module = model_state.model
            with module.mesh:
                ids, mask, norm_kw = _prep_inputs(module, ids, mask, model_kwargs)
                return get_per_token_logps_and_sn_bridge_shadows(
                    module,
                    ids,
                    mask,
                    prompt_length,
                    jax.random.fold_in(jax.random.PRNGKey(int(seed)), rng_step),
                    num_shadows=num_shadows,
                    temperature=temperature,
                    model_kwargs=norm_kw,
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
        return TrainerConfigureFunctionOutput(
            sharded_training_step_function=sharded_training_step_function,
            sharded_evaluation_step_function=sharded_evaluation_step_function,
            mesh=mesh,
            checkpoint_manager=self.arguments.get_streaming_checkpointer(),
        )

    def _esurge_importance_sampling_ratio(self, policy_logps, sampling_logps, completion_mask):
        """Correct rollout/learner drift at token or sequence granularity."""
        policy_f32, sampling_f32 = policy_logps.astype(jnp.float32), sampling_logps.astype(jnp.float32)
        log_ratio = policy_f32 - sampling_f32
        mode = self.arguments.esurge_importance_sampling_mode
        cap = float(self.arguments.esurge_importance_sampling_cap)
        cap_low = getattr(self.arguments, "esurge_importance_sampling_cap_low", None)
        log_cap = jnp.log(cap)
        if mode.endswith("_kpop"):
            kpop_thresh = float(getattr(self.arguments, "esurge_importance_sampling_kpop_threshold", 2.0))
            finite_tok = jnp.isfinite(policy_f32) & jnp.isfinite(sampling_f32)
            eps = jnp.float32(1e-7)
            p = jnp.clip(jnp.exp(jnp.where(finite_tok, jnp.clip(policy_f32, -80.0, 0.0), 0.0)), eps, 1.0 - eps)
            q = jnp.clip(jnp.exp(jnp.where(finite_tok, jnp.clip(sampling_f32, -80.0, 0.0), 0.0)), eps, 1.0 - eps)
            lp, lq, l1p, l1q = jnp.log(p), jnp.log(q), jnp.log1p(-p), jnp.log1p(-q)
            kpop_kl = jnp.maximum(p * (lp - lq) + (1.0 - p) * (l1p - l1q), q * (lq - lp) + (1.0 - q) * (l1q - l1p))
            safe_lr = jnp.where(finite_tok, log_ratio, 0.0)
            if mode.startswith("sequence_"):
                cnt = jnp.maximum(jnp.sum((completion_mask > 0).astype(jnp.float32), axis=-1, keepdims=True), 1.0)
                seq_kl = jnp.sum(jnp.where(completion_mask > 0, kpop_kl, 0.0), axis=-1, keepdims=True) / cnt
                seq_fin = jnp.all(jnp.where(completion_mask > 0, finite_tok, True), axis=-1, keepdims=True)
                seq_lr = jnp.sum(jnp.where(completion_mask > 0, safe_lr, 0.0), axis=-1, keepdims=True)
                ratio = jnp.where(seq_fin & (seq_kl <= kpop_thresh), jnp.exp(jnp.clip(seq_lr, -80.0, log_cap)), 0.0)
            else:
                ratio = jnp.where(finite_tok & (kpop_kl <= kpop_thresh), jnp.exp(jnp.clip(safe_lr, -80.0, log_cap)), 0.0)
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
        return bool(getattr(self.arguments, "rkl_advantage", False))

    def _select_rollout_indices(self, completion_ids, completion_mask, rewards, generation_factor):
        return None

    def _should_compute_old_per_token_logps(
        self, *, is_train: bool, needs_dppo: bool, needs_esurge_correction: bool, needs_off_policy_mask: bool
    ) -> bool:
        return bool(
            is_train
            and (self._generation_reuse_span() > 1 or needs_dppo or needs_esurge_correction or needs_off_policy_mask)
        )

    def _call_compute_refmodel_logps(self, graphstate, graphother, ids, mask, model_kwargs, *, prompt_length: int):
        """Invoke ``compute_refmodel_logps`` positionally when supported, with safe fallbacks."""
        fn = self.compute_refmodel_logps
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            sig = None
        call_mode, has_var_pos = "positional", False
        if sig is not None:
            params = list(sig.parameters.values())
            pos_params = [
                p
                for p in params
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            has_var_pos = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params)
            has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params)
            p_param = sig.parameters.get("prompt_length")
            if p_param is not None:
                if len(pos_params) == 5 and pos_params[4].name == "prompt_length":
                    call_mode = "no_kwargs"
                elif p_param.kind is inspect.Parameter.KEYWORD_ONLY:
                    call_mode = "keyword"
                elif len(pos_params) >= 6 and pos_params[5].name == "prompt_length":
                    call_mode = "positional"
                else:
                    call_mode = "keyword"
            elif has_var_kw:
                call_mode = "keyword"
            elif has_var_pos:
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
                if "positional argument" in str(exc) or "prompt_length" in str(exc):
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
                return (
                    fn(graphstate, graphother, ids, mask, model_kwargs, prompt_length)
                    if has_var_pos
                    else fn(graphstate, graphother, ids, mask, model_kwargs)
                )
            raise

    def _resolve_state_logps_chunk_size(self) -> int | None:
        raw = getattr(self, "ref_logps_chunk_size", None)
        if raw is None:
            raw = getattr(getattr(self, "arguments", None), "completion_chunk_size", None)
        return int(raw) if (raw is not None and int(raw) > 0) else None

    def _call_compute_state_logps(
        self, state: EasyDeLState, ids, mask, model_kwargs, *, prompt_length: int, logprob_vocab_chunk_size: int | None
    ):
        return self._run_chunked_batch_call(
            ids,
            mask,
            model_kwargs,
            chunk_size=self._resolve_state_logps_chunk_size(),
            call_fn=lambda _i, c_ids, c_m, c_kw: self.compute_state_logps(
                state, c_ids, c_m, c_kw, prompt_length=prompt_length, logprob_vocab_chunk_size=logprob_vocab_chunk_size
            ),
        )

    def _call_compute_state_logps_and_topk(
        self, state: EasyDeLState, ids, mask, model_kwargs, *, prompt_length: int, topk: int
    ):
        return self._run_chunked_batch_call(
            ids,
            mask,
            model_kwargs,
            chunk_size=self._resolve_state_logps_chunk_size(),
            call_fn=lambda _i, c_ids, c_m, c_kw: self.compute_state_logps_and_topk(
                state, c_ids, c_m, c_kw, prompt_length=prompt_length, topk=topk
            ),
        )

    def _reference_logps(
        self,
        active_ref_state,
        prompt_completion_ids,
        prompt_completion_mask,
        repeated_prompt_model_kwargs,
        prompt_length,
    ):
        norm_kw = normalize_generation_model_kwargs(
            repeated_prompt_model_kwargs,
            model_callable=getattr(active_ref_state.model, "forward", active_ref_state.model),
        )
        return self._run_chunked_batch_call(
            prompt_completion_ids,
            prompt_completion_mask,
            norm_kw,
            chunk_size=self.ref_logps_chunk_size,
            call_fn=lambda _i, c_ids, c_m, c_kw: self._call_compute_refmodel_logps(
                active_ref_state.graphstate, active_ref_state.graphother, c_ids, c_m, c_kw, prompt_length=prompt_length
            ),
        )

    def _refresh_cached_reference(self, batch):
        if (
            batch.get("ref_per_token_logps") is None
            or not getattr(getattr(self, "arguments", None), "sync_ref_model", False)
            or self.ref_state is None
        ):
            return batch
        prompts, completions = batch["prompt_ids"], batch["completion_ids"]
        repeats = completions.shape[0] // prompts.shape[0]
        ids = jnp.concatenate([prompts.repeat(repeats, 0), completions], axis=-1)
        attn = batch.get("completion_attention_mask", batch["completion_mask"])
        mask = jnp.concatenate([batch["prompt_mask"].repeat(repeats, 0), attn], axis=-1)
        model = self.ref_state.model
        kw = extract_generation_model_kwargs(batch, model_callable=getattr(model, "forward", model))
        repeated = repeat_prompt_aligned_model_kwargs(
            strip_prompt_only_scoring_model_kwargs(kw), repeats, prompt_batch_size=prompts.shape[0]
        )
        return {
            **batch,
            "ref_per_token_logps": self._reference_logps(self.ref_state, ids, mask, repeated, prompts.shape[-1]),
        }

    def _make_replicated_uint32_scalar(self, value: int) -> jax.Array:
        host = np.asarray(int(value) & 0xFFFFFFFF, dtype=np.uint32)
        mesh = getattr(getattr(self, "model", None), "mesh", None)
        if mesh is None:
            return jnp.asarray(host, dtype=jnp.uint32)
        return jax.make_array_from_callback(host.shape, replicated_named_sharding(mesh), lambda index: host[index])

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
        base_step = int(draw_counter) * 1024
        return self._run_chunked_batch_call(
            ids,
            mask,
            model_kwargs,
            chunk_size=self._resolve_state_logps_chunk_size(),
            call_fn=lambda chunk_idx, c_ids, c_m, c_kw: self.compute_state_logps_and_sn_bridge_shadows(
                state,
                c_ids,
                c_m,
                self._make_replicated_uint32_scalar(base_step + chunk_idx),
                c_kw,
                prompt_length=prompt_length,
                num_shadows=num_shadows,
                temperature=temperature,
                seed=seed,
                logprob_vocab_chunk_size=logprob_vocab_chunk_size,
            ),
        )

    def _preprocess_batch_input(
        self, state: EasyDeLState, batch: dict[str, jax.Array], is_train: bool
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        """Run online generation, score completions, and assemble the GRPO batch."""
        if is_train:
            cached = self._take_buffered_grpo_batch()
            if cached is not None:
                return self._with_behavior_parity_gate(*cached)
        scored = self._generate_and_score_batch(state, batch, is_train)
        if is_train and bool(getattr(self.arguments, "dynamic_sampling", False)):
            scored = self._apply_dynamic_sampling(state, batch, scored)
        if is_train:
            return self._with_behavior_parity_gate(*self._store_buffered_grpo_batch(scored.model_batch, scored.metrics))
        return scored.model_batch, scored.metrics

    def _accepts_batch_key(self, key: str) -> bool:
        known = getattr(self, "_replay_known_batch_keys", None)
        if known is not None and key not in known():
            return False
        if key == "behavior_per_token_logps":
            return any(
                getattr(self.arguments, knob, None) is not None
                for knob in ("off_policy_k3_threshold", "off_policy_min_acceptance", "startup_behavior_k3_max")
            )
        return True

    def _with_behavior_parity_gate(
        self, model_batch: dict[str, jax.Array], metrics: dict[str, float | int | str]
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        if getattr(self.arguments, "startup_behavior_k3_max", None) is None:
            return model_batch, metrics
        pending = not bool(getattr(self, "_startup_behavior_parity_checked", False))
        return {**model_batch, "behavior_parity_gate": jnp.asarray(int(pending), dtype=jnp.int32)}, metrics

    def _refresh_behavior_parity_gate_for_step(self, batch: dict[str, jax.Array]) -> dict[str, jax.Array]:
        if (
            not isinstance(batch, collections.abc.Mapping)
            or getattr(self.arguments, "startup_behavior_k3_max", None) is None
        ):
            return batch
        pending = int(not bool(getattr(self, "_startup_behavior_parity_checked", False)))
        existing = batch.get("behavior_parity_gate")
        val = (
            jnp.full_like(existing, pending, dtype=jnp.int32)
            if isinstance(existing, jax.Array)
            else jnp.asarray(pending, dtype=jnp.int32)
        )
        return {**batch, "behavior_parity_gate": val}

    def _advantage_valid_mask(self, completion_mask: jax.Array | None) -> jax.Array | None:
        if completion_mask is None or not (
            bool(getattr(self.arguments, "mask_truncated_completions", False))
            and bool(getattr(self.arguments, "exclude_truncated_from_advantage", False))
        ):
            return None
        return jnp.any(completion_mask > 0, axis=-1)

    def _apply_dynamic_sampling(
        self, state: EasyDeLState, batch: dict[str, jax.Array], scored: _ScoredRollout
    ) -> _ScoredRollout:
        """Re-sample prompt groups with zero reward variance (DAPO dynamic sampling)."""
        model_batch, metrics = dict(scored.model_batch), dict(scored.metrics)
        rewards_per_func, reward_weights = scored.rewards_per_func, scored.reward_weights
        num_rows = int(model_batch["completion_ids"].shape[0])
        gen_factor = max(num_rows // max(int(model_batch["prompt_ids"].shape[0]), 1), 1)
        aggregation = self.multi_objective_aggregation
        discard_columns = self._discard_columns(int(rewards_per_func.shape[-1]))

        def zero_variance(rewards: jax.Array) -> np.ndarray:
            return _zero_variance_groups(
                rewards_per_func=rewards,
                reward_weights=reward_weights,
                generation_factor=gen_factor,
                multi_objective_aggregation=aggregation,
                arguments=self.arguments,
                discard_columns=discard_columns,
            )

        zero = zero_variance(rewards_per_func)
        num_groups, initial_zero, attempts = max(int(zero.size), 1), int(zero.sum()), 1
        max_attempts = int(self.arguments.dynamic_sampling_max_attempts)
        while zero.any() and attempts < max_attempts:
            if check_eyvan_reclaim(self, state, raise_on_notice=False):
                break
            candidate = self._generate_and_score_batch(state, batch, True)
            attempts += 1
            metrics["generation_time"] = float(metrics.get("generation_time", 0.0)) + float(
                candidate.metrics.get("generation_time", 0.0)
            )
            if (
                candidate.model_batch["completion_ids"].shape != model_batch["completion_ids"].shape
                or candidate.rewards_per_func.shape != rewards_per_func.shape
            ):
                continue
            take = zero & ~zero_variance(candidate.rewards_per_func)
            if not take.any():
                continue
            row_take = jnp.asarray(np.repeat(take, gen_factor))
            for key in _COMPLETION_ALIGNED_BATCH_KEYS:
                cur, repl = model_batch.get(key), candidate.model_batch.get(key)
                if key == "difficulty_weights" and cur is not None and repl is None:
                    repl = jnp.ones_like(cur)
                if cur is None or repl is None or cur.shape != repl.shape:
                    continue
                model_batch[key] = jnp.where(row_take.reshape((num_rows,) + (1,) * (cur.ndim - 1)), repl, cur)
            rewards_per_func = jnp.where(row_take[:, None], candidate.rewards_per_func, rewards_per_func)
            zero = zero & ~take

        resampled = initial_zero - int(zero.sum())
        if resampled > 0:
            rewards, advantages, std_rewards, is_std_zero = _compute_rewards_and_advantages(
                rewards_per_func=rewards_per_func,
                reward_weights=reward_weights,
                generation_factor=gen_factor,
                scale_rewards=self.scale_rewards,
                multi_objective_aggregation=aggregation,
                arguments=self.arguments,
                group_reduction=getattr(self, "_group_reduction", "mean"),
                discard_columns=discard_columns,
                advantage_valid_mask=self._advantage_valid_mask(model_batch.get("completion_mask")),
            )
            model_batch["advantages"] = advantages
            metrics["reward_mean"] = _host_mean_float(jnp.nanmean(rewards, -1))
            metrics["reward_std"] = _host_scalar_float(jnp.nanmean(std_rewards))
            metrics["frac_reward_zero_std"] = _host_mean_float(is_std_zero.astype(jnp.float32))
            rew_np = np.asarray(jax.device_get(rewards), dtype=np.float32).reshape(-1)
            fin = rew_np[np.isfinite(rew_np)]
            metrics["rl/pass_rate"] = float(np.mean(fin > 0.0)) if fin.size > 0 else 0.0
            metrics["rl/zero_var_group_frac"] = float(metrics["frac_reward_zero_std"])
            if discard_columns is not None:
                disc = _unscorable_group_rows(rewards_per_func, gen_factor, discard_columns)
                disc_g = disc.reshape(-1, max(int(gen_factor), 1))[:, 0]
                n_disc = int(jax.device_get(jnp.sum(disc_g)))
                metrics["rewards/discarded_groups"] = n_disc
                metrics["rewards/discarded_group_fraction"] = n_disc / max(int(disc_g.shape[0]), 1)
        if zero.any():
            model_batch = _zero_out_rows(model_batch, jnp.asarray(np.repeat(~zero, gen_factor)), ensure_weights=True)
        model_batch["num_items_in_batch"] = jnp.sum(model_batch["completion_mask"])
        metrics.update(
            {
                "dynamic_sampling/attempts": attempts,
                "dynamic_sampling/initial_zero_std_group_frac": initial_zero / num_groups,
                "dynamic_sampling/resampled_group_frac": resampled / num_groups,
                "dynamic_sampling/filtered_group_frac": int(zero.sum()) / num_groups,
            }
        )
        return _ScoredRollout(model_batch, metrics, rewards_per_func, reward_weights)

    def _render_grpo_reward_texts(
        self, is_conv: bool, prompts: list, completions: list, reward_proc: tp.Any
    ) -> list[str]:
        if is_conv:
            return [
                apply_chat_template({"messages": p + c}, reward_proc, tools=self._reward_chat_template_tools())["text"]
                for p, c in zip(prompts, completions, strict=False)
            ]
        return [p + c for p, c in zip(prompts, completions, strict=False)]

    def _generate_and_score_batch(
        self, state: EasyDeLState, batch: dict[str, jax.Array], is_train: bool
    ) -> _ScoredRollout:
        """Generate, score, and pack one GRPO rollout of ``batch`` without batch reuse."""
        batch = self._apply_user_data_collator(batch)
        reward_sidechannels = self._extract_reward_batch_sidechannels(batch)
        batch = self._purify_batch(batch)
        reward_batch = {**batch, **reward_sidechannels} if reward_sidechannels else batch

        with capture_time() as preprocessing_time_fn:
            prompt_ids, prompt_mask = batch["input_ids"], batch["attention_mask"]
            prompt_model_kwargs = extract_generation_model_kwargs(
                batch, model_callable=getattr(state.model, "forward", state.model)
            )
            scoring_prompt_model_kwargs = strip_prompt_only_scoring_model_kwargs(prompt_model_kwargs)
            validate_prompt_aligned_generation_model_kwargs(
                scoring_prompt_model_kwargs, prompt_batch_size=prompt_ids.shape[0]
            )

            rollout_step = int(jax.device_get(state.step)) if is_train and self._toggle_enabled() else None
            with capture_time() as generation_time_fn:
                results = self.rollout(
                    input_ids=prompt_ids,
                    attention_mask=prompt_mask,
                    model_kwargs=prompt_model_kwargs,
                    state=state,
                    apply_chat_template=False,
                    shard_inputs=False,
                    all_gather=False,
                    config_overrides=self._generation_config_overrides_for_phase(is_train, step=rollout_step),
                )
                toggle_constrained = self._toggle_budget_active(rollout_step)
                if toggle_constrained and not self.supports_dynamic_sequence_buckets():
                    results = self._pad_rollout_to_completion_width(results, self._full_completion_width())
                prompt_ids, prompt_mask = results.prompt_ids, results.prompt_mask
                completion_ids, completion_prompts = results.completion_ids, results.completion_prompts
            generation_time = generation_time_fn()

            completion_mask = self._make_attn_mask(completion_ids)
            if results.completion_mask is not None:
                completion_mask = completion_mask * results.completion_mask
            results, completion_mask = self._maybe_run_tool_call_generation_loop(
                state=state, results=results, completion_mask=completion_mask
            )
            completion_ids, completion_prompts = results.completion_ids, results.completion_prompts
            completion_attention_mask = (
                results.completion_mask if results.completion_mask is not None else self._make_attn_mask(completion_ids)
            )
            unmasked_completion_mask = completion_mask
            if self.arguments.mask_truncated_completions:
                eos_tokens = jnp.asarray(self._eos_token_id).reshape(-1)
                active_bool = completion_mask > 0
                positions = jnp.arange(completion_ids.shape[1], dtype=jnp.int32)[None, :]
                last_idx = jnp.max(jnp.where(active_bool, positions, 0), axis=1)
                last_tok = jnp.take_along_axis(completion_ids, last_idx[:, None], axis=1).squeeze(-1)
                ends_with_eos = jnp.any(active_bool, axis=1) & jnp.isin(last_tok, eos_tokens)
                fin_raw = self._coerce_generation_metadata_list(
                    getattr(results, "finish_reason", None), target_len=int(completion_ids.shape[0])
                )
                not_trunc = ends_with_eos & (~jnp.asarray([r == "length" for r in fin_raw], dtype=jnp.bool_))
                completion_mask = completion_mask * not_trunc[:, None].astype(completion_mask.dtype)

            generation_factor = completion_ids.shape[0] // max(prompt_mask.shape[0], 1)
            if completion_ids.shape[0] != prompt_mask.shape[0] * generation_factor or generation_factor < 1:
                raise ValueError("Rollouts must contain equally sized, nonempty prompt groups.")
            if is_train and generation_factor < 2 and not self._has_independent_advantages():
                raise ValueError(
                    "Group-relative rewards require at least two completions per prompt. Check num_generations."
                )
            prompt_length = int(prompt_ids.shape[-1])
            prompt_completion_ids = jnp.concatenate([prompt_ids.repeat(generation_factor, 0), completion_ids], axis=-1)
            difficulty_weights = None
            diff_key = getattr(self.arguments, "difficulty_key", None)
            if getattr(self.arguments, "difficulty_loss_weight", False) and diff_key is not None:
                diff_vals = batch.get(diff_key)
                if diff_vals is None:
                    diff_vals = reward_batch.get(diff_key)
                if diff_vals is not None:
                    difficulty_weights = (
                        jnp.asarray(diff_vals, dtype=jnp.float32).reshape(-1).repeat(generation_factor, axis=0)
                    )

            repeated_prompt_model_kwargs = repeat_prompt_aligned_model_kwargs(
                scoring_prompt_model_kwargs, generation_factor, prompt_batch_size=prompt_mask.shape[0]
            )
            policy_repeated_kw = normalize_generation_model_kwargs(
                repeated_prompt_model_kwargs, model_callable=getattr(state.model, "forward", state.model)
            )
            prompt_completion_mask = jnp.concatenate(
                [prompt_mask.repeat(generation_factor, 0), completion_attention_mask], -1
            )

            with capture_time() as token_logps_time_fn:
                active_ref = state if self._uses_ref_bypass_loop_core() else self.ref_state
                ref_per_token_logps = (
                    jnp.zeros((completion_ids.shape[0], completion_ids.shape[1]), dtype=jnp.float32)
                    if active_ref is None
                    else self._reference_logps(
                        active_ref,
                        prompt_completion_ids,
                        prompt_completion_mask,
                        repeated_prompt_model_kwargs,
                        prompt_length,
                    )
                )
            token_logps_time = token_logps_time_fn()

            old_per_token_logps = sampling_topk_indices = sampling_topk_logps = None
            sn_bridge_shadow_ids = sn_bridge_shadow_deltas = None
            old_token_logps_time = 0.0
            loss_type = getattr(self, "loss_type", getattr(self.arguments, "loss_type", None))
            dppo_div = getattr(self.arguments, "divergence_type", None) if loss_type == "dppo" else None
            needs_dppo_topk = dppo_div in {"topk_tv", "topk_kl"}
            rollout_logps = getattr(results, "sampling_per_token_logps", None)
            needs_esurge_corr = (
                bool(getattr(self.arguments, "esurge_importance_sampling_correction", False))
                and rollout_logps is not None
            )
            needs_off_policy = getattr(self.arguments, "off_policy_mask_threshold", None) is not None
            if loss_type == "sn_bridge":
                with capture_time() as old_lp_t:
                    draw_c = int(getattr(self, "_sn_bridge_draw_counter", 0))
                    self._sn_bridge_draw_counter = draw_c + 1
                    sn_temp = float(
                        self.arguments.generation_temperature
                        if getattr(self.arguments, "generation_temperature", None) is not None
                        else getattr(self.arguments, "temperature", 1.0)
                    )
                    old_per_token_logps, sn_bridge_shadow_ids, sn_bridge_shadow_deltas = (
                        self._call_compute_state_logps_and_sn_bridge_shadows(
                            state,
                            prompt_completion_ids,
                            prompt_completion_mask,
                            draw_c,
                            policy_repeated_kw,
                            prompt_length=prompt_length,
                            num_shadows=int(getattr(self.arguments, "sn_bridge_num_shadows", 8)),
                            temperature=sn_temp,
                            seed=int(getattr(self.arguments, "seed", 0) or 0),
                            logprob_vocab_chunk_size=self.arguments.logprob_vocab_chunk_size,
                        )
                    )
                old_token_logps_time = old_lp_t()
            elif needs_dppo_topk or self._should_compute_old_per_token_logps(
                is_train=is_train,
                needs_dppo=dppo_div is not None,
                needs_esurge_correction=needs_esurge_corr,
                needs_off_policy_mask=needs_off_policy,
            ):
                with capture_time() as old_lp_t:
                    if needs_dppo_topk:
                        old_per_token_logps, sampling_topk_indices, sampling_topk_logps = (
                            self._call_compute_state_logps_and_topk(
                                state,
                                prompt_completion_ids,
                                prompt_completion_mask,
                                policy_repeated_kw,
                                prompt_length=prompt_length,
                                topk=int(getattr(self.arguments, "divergence_topk", 20)),
                            )
                        )
                    else:
                        old_per_token_logps = self._call_compute_state_logps(
                            state,
                            prompt_completion_ids,
                            prompt_completion_mask,
                            policy_repeated_kw,
                            prompt_length=prompt_length,
                            logprob_vocab_chunk_size=self.arguments.logprob_vocab_chunk_size,
                        )
                old_token_logps_time = old_lp_t()

            importance_sampling_ratio = behavior_per_token_logps = None
            if is_train and needs_esurge_corr:
                importance_sampling_ratio = self._esurge_importance_sampling_ratio(
                    old_per_token_logps, rollout_logps, completion_mask
                )
                behavior_per_token_logps = jnp.asarray(rollout_logps, dtype=jnp.float32)

            decoded = self._decode_and_structure_completions(
                results,
                completion_ids,
                unmasked_completion_mask,
                is_train=is_train,
                completion_prompts=completion_prompts,
                verify_prompt_is_list=False,
            )
            target_len = len(decoded.texts) or len(decoded.raw_texts) or int(completion_ids.shape[0])
            finish_reason_records = self._coerce_generation_metadata_list(results.finish_reason, target_len=target_len)
            truncated_records = [(r == "length") if isinstance(r, str) else None for r in finish_reason_records]
            host_unmasked = np.asarray(jax.device_get(unmasked_completion_mask), dtype=np.int32)
            host_comp_ids = np.asarray(jax.device_get(completion_ids), dtype=np.int64)
            completion_length_records = self._coerce_generation_metadata_list(
                [int(x) for x in host_unmasked.sum(axis=-1).tolist()], target_len=target_len
            )
            completion_ids_records = self._coerce_generation_metadata_list(
                [row[m.astype(bool)].tolist() for row, m in zip(host_comp_ids, host_unmasked, strict=True)],
                target_len=target_len,
            )
            self._warn_on_ungradeable_completions(
                clean_texts=decoded.texts, raw_texts=decoded.raw_texts, truncated=truncated_records
            )
            environment_feedback = self._run_environment_feedback(
                action_texts=decoded.raw_texts or decoded.texts, tool_calls=decoded.tool_calls
            )
            reward_batch = self._completion_aligned_reward_batch(
                reward_batch,
                reward_sidechannels,
                prompt_count=prompt_ids.shape[0],
                completion_count=prompt_ids.shape[0] * generation_factor,
            )
            with capture_time() as rewarding_time_fn:
                rewards_per_func = self._score_reward_functions(
                    decoded,
                    reward_batch=reward_batch,
                    completion_prompts=completion_prompts,
                    completion_count=prompt_ids.shape[0] * generation_factor,
                    reward_max_length=self.arguments.max_length,
                    extra_reward_kwargs={
                        "finish_reason": finish_reason_records,
                        "truncated": truncated_records,
                        "completion_length": completion_length_records,
                        "completion_ids": completion_ids_records,
                        **(environment_feedback or {}),
                    },
                    render_texts_fn=self._render_grpo_reward_texts,
                    check_rows=False,
                )
                if environment_feedback is not None:
                    env_rew = jnp.asarray(environment_feedback["environment_rewards"], dtype="f4").reshape(-1, 1)
                    rewards_per_func = jnp.concatenate([rewards_per_func, env_rew], axis=1)
            check_reward_rows(self, rewards_per_func)
            rewarding_time = rewarding_time_fn()
            log_completion_length = jnp.sum(unmasked_completion_mask, -1)

            gathered = self._all_gather_dict(
                {
                    "prompt_ids": prompt_ids,
                    "prompt_mask": prompt_mask,
                    "completion_ids": completion_ids,
                    "completion_mask": completion_mask,
                    "completion_attention_mask": completion_attention_mask,
                    "ref_per_token_logps": ref_per_token_logps,
                    "old_per_token_logps": old_per_token_logps,
                    "rollout_logps": rollout_logps,
                    "importance_sampling_ratio": importance_sampling_ratio,
                    "behavior_per_token_logps": behavior_per_token_logps,
                    "sampling_topk_indices": sampling_topk_indices,
                    "sampling_topk_logps": sampling_topk_logps,
                    "sn_bridge_shadow_ids": sn_bridge_shadow_ids,
                    "sn_bridge_shadow_deltas": sn_bridge_shadow_deltas,
                    "rewards_per_func": rewards_per_func,
                    "difficulty_weights": difficulty_weights,
                }
            )
            scoring_prompt_model_kwargs = jax.tree_util.tree_map(
                lambda x: self._all_gather(x) if isinstance(x, jax.Array) else x, scoring_prompt_model_kwargs
            )

            with capture_time() as grouped_comp_time_fn:
                generation_factor = max(
                    gathered["completion_ids"].shape[0] // max(gathered["prompt_mask"].shape[0], 1), 1
                )
                reward_weights = (
                    jnp.concatenate([self.reward_weights, jnp.ones((1,), dtype=self.reward_weights.dtype)])
                    if environment_feedback is not None
                    else self.reward_weights
                )
                discard_columns = self._discard_columns(int(gathered["rewards_per_func"].shape[-1]))
                discarded_rows = (
                    _unscorable_group_rows(gathered["rewards_per_func"], generation_factor, discard_columns)
                    if discard_columns is not None
                    else None
                )

                def _compute_adv(rpf, cm, gf):
                    return _compute_rewards_and_advantages(
                        rewards_per_func=rpf,
                        reward_weights=reward_weights,
                        generation_factor=gf,
                        scale_rewards=self.scale_rewards,
                        multi_objective_aggregation=self.multi_objective_aggregation,
                        arguments=self.arguments,
                        group_reduction=getattr(self, "_group_reduction", "mean"),
                        discard_columns=discard_columns,
                        advantage_valid_mask=self._advantage_valid_mask(cm),
                    )

                rewards, advantages, std_rewards, is_std_zero = _compute_adv(
                    gathered["rewards_per_func"], gathered["completion_mask"], generation_factor
                )
                with capture_time() as filter_time_fn:
                    selected_indices = self._select_rollout_indices(
                        gathered["completion_ids"], gathered["completion_mask"], rewards, generation_factor
                    )
                    if selected_indices is not None:
                        for key in tuple(gathered):
                            if key not in ("prompt_ids", "prompt_mask") and gathered[key] is not None:
                                gathered[key] = gathered[key][selected_indices]
                        if discarded_rows is not None:
                            discarded_rows = discarded_rows[selected_indices]
                            gathered["rewards_per_func"] = jnp.where(
                                discarded_rows[:, None] & jnp.asarray(discard_columns, dtype=bool)[None, :],
                                jnp.nan,
                                gathered["rewards_per_func"],
                            )
                        generation_factor = gathered["completion_ids"].shape[0] // max(
                            gathered["prompt_mask"].shape[0], 1
                        )
                        rewards, advantages, std_rewards, is_std_zero = _compute_adv(
                            gathered["rewards_per_func"], gathered["completion_mask"], generation_factor
                        )
                filter_time = filter_time_fn()
            grouped_comp_time = grouped_comp_time_fn()
        preprocessing_time = preprocessing_time_fn()

        prompt_ids, prompt_mask = gathered["prompt_ids"], gathered["prompt_mask"]
        completion_ids, completion_mask = gathered["completion_ids"], gathered["completion_mask"]
        completion_attention_mask = gathered["completion_attention_mask"]
        ref_per_token_logps = gathered["ref_per_token_logps"]
        old_per_token_logps, rollout_logps = gathered["old_per_token_logps"], gathered["rollout_logps"]
        importance_sampling_ratio = gathered["importance_sampling_ratio"]
        behavior_per_token_logps = gathered["behavior_per_token_logps"]
        sampling_topk_indices, sampling_topk_logps = gathered["sampling_topk_indices"], gathered["sampling_topk_logps"]
        sn_bridge_shadow_ids = gathered["sn_bridge_shadow_ids"]
        sn_bridge_shadow_deltas = gathered["sn_bridge_shadow_deltas"]
        rewards_per_func, difficulty_weights = gathered["rewards_per_func"], gathered["difficulty_weights"]

        completion_length = jnp.sum(completion_mask, -1)
        cur_step = int(jax.device_get(state.step))
        effective_prompts, effective_completions, effective_finish_reasons = (
            completion_prompts,
            decoded.texts,
            finish_reason_records,
        )
        if selected_indices is not None:
            host_sel = np.asarray(jax.device_get(selected_indices), dtype=np.int64).reshape(-1).tolist()
            max_sel = max(host_sel, default=-1)
            effective_completions = (
                [effective_completions[i] for i in host_sel]
                if effective_completions and max_sel < len(effective_completions)
                else effective_completions
            )
            effective_prompts = (
                [effective_prompts[i] for i in host_sel]
                if effective_prompts and max_sel < len(effective_prompts)
                else effective_prompts
            )
            effective_finish_reasons = (
                [effective_finish_reasons[i] for i in host_sel]
                if effective_finish_reasons and max_sel < len(effective_finish_reasons)
                else effective_finish_reasons
            )

        rl_health_metrics, truncated_flags, active_is_ratios = self._compute_grpo_rl_health_metrics(
            rewards=rewards,
            is_std_zero=is_std_zero,
            completion_ids=completion_ids,
            completion_mask=completion_mask,
            completion_attention_mask=completion_attention_mask,
            finish_reasons=effective_finish_reasons,
            importance_sampling_ratio=importance_sampling_ratio,
        )
        metrics_dict: dict[str, float | int | str] = {
            "reward_mean": _host_mean_float(jnp.nanmean(rewards, -1)),
            "reward_std": _host_scalar_float(jnp.nanmean(std_rewards)),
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
        for i, name in enumerate(self.reward_func_names):
            metrics_dict[name] = _host_scalar_float(jnp.nanmean(rewards_per_func[:, i]))
        if environment_feedback is not None:
            metrics_dict["environment_reward"] = _host_scalar_float(jnp.nanmean(rewards_per_func[:, -1]))
        if difficulty_weights is not None:
            metrics_dict["difficulty_weight_mean"] = _host_mean_float(difficulty_weights)
        if getattr(self.arguments, "eyvan_tracking_enabled", False):
            self._log_eyvan_grpo_rl_metrics(
                cur_step=cur_step,
                prompts=effective_prompts,
                completions=effective_completions,
                rewards=rewards,
                rewards_per_func=rewards_per_func,
                reward_weights=reward_weights,
                advantages=advantages,
                completion_length=completion_length,
                completion_mask=completion_mask,
                ref_per_token_logps=(
                    ref_per_token_logps if (self.ref_state is not None or self._uses_ref_bypass_loop_core()) else None
                ),
                old_per_token_logps=old_per_token_logps,
                rollout_logps=rollout_logps,
                truncated_flags=truncated_flags,
                generation_factor=generation_factor,
                has_environment_feedback=environment_feedback is not None,
                active_is_ratios=active_is_ratios,
            )
        self._maybe_log_grpo_completions(
            prompts=completion_prompts,
            completions=decoded.texts,
            completion_lengths=log_completion_length,
            step=cur_step,
        )
        self._log_training_generations_to_wandb(
            state=state,
            prompts=completion_prompts,
            completions=decoded.texts,
            completion_lengths=log_completion_length,
            generation_time=generation_time,
            reasoning=decoded.reasoning,
            tool_calls=decoded.tool_calls,
            source="policy",
        )

        model_batch = {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "completion_attention_mask": completion_attention_mask,
            "ref_per_token_logps": ref_per_token_logps,
            "advantages": advantages,
            "num_items_in_batch": jnp.sum(completion_mask),
            **scoring_prompt_model_kwargs,
        }
        optional_fields = {
            "importance_sampling_ratio": importance_sampling_ratio,
            "old_per_token_logps": old_per_token_logps,
            "sampling_per_token_logps": rollout_logps if rollout_logps is not None else old_per_token_logps,
            "difficulty_weights": difficulty_weights,
        }
        for key, val in optional_fields.items():
            if val is not None:
                model_batch[key] = val
        if sampling_topk_indices is not None and sampling_topk_logps is not None:
            model_batch["sampling_topk_indices"] = sampling_topk_indices
            model_batch["sampling_topk_logps"] = sampling_topk_logps
        if sn_bridge_shadow_ids is not None and sn_bridge_shadow_deltas is not None:
            model_batch["sn_bridge_shadow_ids"] = sn_bridge_shadow_ids
            model_batch["sn_bridge_shadow_deltas"] = sn_bridge_shadow_deltas
        if behavior_per_token_logps is not None and self._accepts_batch_key("behavior_per_token_logps"):
            model_batch["behavior_per_token_logps"] = behavior_per_token_logps
        if discarded_rows is not None:
            model_batch, discard_metrics = _apply_discarded_groups(model_batch, discarded_rows, generation_factor)
            metrics_dict.update(discard_metrics)
        if self._toggle_enabled() and is_train:
            metrics_dict["toggle/budget_constrained"] = int(toggle_constrained)
        return _ScoredRollout(model_batch, metrics_dict, rewards_per_func, reward_weights)

    def _compute_grpo_rl_health_metrics(
        self, **kwargs: tp.Any
    ) -> tuple[dict[str, float], list[bool], np.ndarray | None]:
        """Compute unified GRPO RL health and IcePop masking diagnostics on host arrays."""
        eos_raw = getattr(self, "_eos_token_id", None)
        if eos_raw is None:
            eos_raw = getattr(getattr(self, "processing_class", None), "eos_token_id", None)
        return compute_rl_health_metrics(
            max_completion_length=getattr(self.arguments, "max_completion_length", None),
            eos_token_id=eos_raw,
            **kwargs,
        )

    def _log_eyvan_grpo_rl_metrics(
        self, *, cur_step: int, completion_length, reward_weights=None, **kwargs: tp.Any
    ) -> None:
        """Emit GRPO completion groups and RL distributions via :meth:`BaseTrainer.track_rl_batch`."""
        self.track_rl_batch(
            step=cur_step,
            completion_lengths=completion_length,
            reward_func_names=getattr(self, "reward_func_names", ()),
            reward_weights=reward_weights if reward_weights is not None else getattr(self, "reward_weights", None),
            kl_estimator=getattr(self, "kl_estimator", "k3"),
            policy_version=getattr(self, "_async_rollout_policy_version", None),
            **kwargs,
        )

    def on_step_end(self, state: EasyDeLState, metrics: MetricsType, step: int) -> tuple[EasyDeLState, MetricsType]:
        """Run startup parity check, optional EMA reference sync, and async reclaim check."""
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
        if (
            self.arguments.sync_ref_model
            and self.ref_state is not None
            and (step % self.arguments.ref_model_sync_steps == 0)
        ):
            self.ref_state = self.ref_state.replace(
                graphstate=polyak_update_reference_graphstate(
                    self.ref_state.graphstate, state.graphstate, alpha=self.arguments.ref_model_mixup_alpha
                )
            )
        if bool(getattr(self.arguments, "async_mode", False)):
            check_eyvan_reclaim(self, state, step=step, raise_on_notice=True)
        return state, metrics
