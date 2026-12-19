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

"""Shared separate-state actor/critic trainer implementation."""

from __future__ import annotations

import json
import threading
import time
import typing as tp
from collections import deque
from contextlib import contextmanager

import jax
import numpy as np
import spectrax as spx
from eformer.paths import ePath
from jax import numpy as jnp
from spectrax.serialization import AsyncCheckpointManager
from spectrax.serialization import Checkpointer as _SpectraxCheckpointer

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.errors import EasyDeLBreakRequest, EasyDeLTimerError
from easydel.infra.loss_utils import LossMetrics
from easydel.infra.sharding import replicated_named_sharding
from easydel.infra.utils import ProcessingClassType
from easydel.utils.helpers import get_logger
from easydel.utils.traversals import deepcopy_model

from .._policy_gradient_base import bind_stopped_module, compute_masked_kl_penalty, constrain_scorer_inputs
from .._shared import OwnedPolicySnapshot
from ..proximal_policy_optimization_trainer import PPOTrainer
from ..proximal_policy_optimization_trainer.modeling_value_head import CausalLMWithValueHead
from ..trainer_protocol import TrainerConfigureFunctionOutput, TrainerConfigureModelOutput
from ..training_utils import compile_trainer_step
from .actor_critic import (
    actor_step,
    build_critic_optimizer,
    build_critic_trainable_selector,
    critic_step,
    recover_rewards_from_gae,
    score_actor_tokens,
    score_critic_values,
)
from .async_rollout import AsyncRolloutCancelled, BoundedAsyncRolloutCoordinator, PolicySnapshot
from .config import OnlineActorCriticConfig
from .math import length_adaptive_lambda, skip_observation_gae, target_aligned_action_mask
from .trajectory import OnlineRLTrajectory, OnlineRLTrajectoryCollator

if tp.TYPE_CHECKING:
    from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]

    from easydel.data.core.protocols import ShardedDataSource
    from easydel.trainers.proximal_policy_optimization_trainer.ppo_trainer import RewardFunc

logger = get_logger(__name__)
Checkpointer = _SpectraxCheckpointer


class _PreparedOnlineBatch(dict):
    """Learner-thread-normalized rollout with its collection diagnostics."""

    def __init__(self, batch, information):
        super().__init__(batch)
        self.information = information


class RolloutProvider(tp.Protocol):
    """Callable contract for externally orchestrated online trajectories."""

    def __call__(
        self,
        *,
        trainer: OnlineActorCriticTrainer,
        state: EasyDeLState,
        batch: dict[str, tp.Any],
        is_train: bool,
    ) -> dict[str, tp.Any] | tuple[dict[str, tp.Any], dict[str, float | int | str]]: ...


class OnlineActorCriticTrainer(PPOTrainer):
    """PPO rollout plumbing with independently optimized actor and critic."""

    supports_async_rollout: tp.ClassVar[bool] = False
    actor_algorithm: tp.ClassVar[tp.Literal["sao", "ppo"]] = "ppo"
    requires_value_head: tp.ClassVar[bool] = False
    _RUNTIME_MODEL_OVERRIDE_STATE_ATTRS: tp.ClassVar[frozenset[str]] = PPOTrainer._RUNTIME_MODEL_OVERRIDE_STATE_ATTRS | {
        "critic_state"
    }

    arguments: OnlineActorCriticConfig
    critic_state: EasyDeLState

    def __init__(
        self,
        *,
        arguments: OnlineActorCriticConfig,
        model: EasyDeLBaseModule | EasyDeLState | None,
        reward_funcs: RewardFunc | list[RewardFunc] | None,
        critic_model: EasyDeLBaseModule | None = None,
        critic_state: EasyDeLState | None = None,
        critic_trainable_selector: spx.SelectorSugar | None = None,
        rollout_provider: RolloutProvider | None = None,
        train_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        eval_dataset: Dataset | IterableDataset | ShardedDataSource | dict[str, Dataset] | None = None,
        processing_class: ProcessingClassType | None = None,
        reward_processing_classes: ProcessingClassType | None = None,
        data_tokenize_fn: tp.Callable | None = None,
    ) -> None:
        if model is None:
            raise ValueError("Online actor/critic trainers require `model`.")
        if isinstance(model, EasyDeLState) and isinstance(model.model, CausalLMWithValueHead):
            raise ValueError(
                "Online actor/critic trainers require a plain causal-LM actor state; "
                "pass the underlying base model instead of a PPO value-head state."
            )
        if isinstance(model, CausalLMWithValueHead):
            model = model.model
        if critic_model is not None and critic_state is not None:
            raise ValueError("Pass at most one of `critic_model` and `critic_state`.")
        if critic_state is not None and not hasattr(critic_state.model, "value_head"):
            raise ValueError("`critic_state` must contain a model with a `value_head`.")
        self.arguments = arguments
        self.rollout_provider = rollout_provider
        self._critic_pretraining_complete = False
        self.critic_state = self._prepare_critic_state(
            actor=model,
            critic_model=critic_model,
            critic_state=critic_state,
            selector=critic_trainable_selector,
            arguments=arguments,
        )
        super().__init__(
            arguments=arguments,
            model=model,
            reward_funcs=reward_funcs,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            reward_processing_classes=reward_processing_classes,
            data_tokenize_fn=data_tokenize_fn,
        )

    @staticmethod
    def _unwrap_value_model(module: EasyDeLBaseModule) -> EasyDeLBaseModule:
        return module.model if isinstance(module, CausalLMWithValueHead) else module

    @classmethod
    def _prepare_critic_state(
        cls,
        *,
        actor: EasyDeLBaseModule | EasyDeLState,
        critic_model: EasyDeLBaseModule | None,
        critic_state: EasyDeLState | None,
        selector: spx.SelectorSugar | None,
        arguments: OnlineActorCriticConfig,
    ) -> EasyDeLState:
        if critic_state is not None:
            return critic_state
        if critic_model is not None:
            base_critic = critic_model
        else:
            actor_module = actor.model if isinstance(actor, EasyDeLState) else actor
            base_critic = deepcopy_model(cls._unwrap_value_model(actor_module))
        if not hasattr(base_critic, "value_head"):
            base_critic = CausalLMWithValueHead(base_critic, rngs=spx.Rngs(0))
        return base_critic.to_state(
            trainable_selector=selector or build_critic_trainable_selector(arguments.critic_trainable_mode)
        )

    def configure_model(self) -> TrainerConfigureModelOutput:
        actor_output = super().configure_model()
        critic_steps = int(self.arguments.critic_pretrain_steps)
        if self.max_training_steps is not None:
            critic_steps += int(self.max_training_steps) * int(self.arguments.critic_updates_per_actor_update)
        self.critic_tx, self.critic_scheduler = build_critic_optimizer(self.arguments, critic_steps)
        return actor_output

    def _configure_state(self) -> None:
        if self._resumed_from_checkpoint and self.critic_state.opt_state is not None:
            self.critic_state = self.critic_state.replace(tx=self.critic_tx, step=self.critic_state.step)
        elif self.critic_state.opt_state is None and self.arguments.init_tx:
            self.critic_state = self.critic_state.init_tx(self.critic_tx)
        elif self.critic_state.tx is None:
            self.critic_state = self.critic_state.replace(tx=self.critic_tx)
        super()._configure_state()
        self.critic_state_shardings = self.critic_state.shardings

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Compile policy-only actor, critic, and full-row scoring functions."""
        inherited = super().configure_functions()
        mesh = self.model.mesh
        empty_sharding = replicated_named_sharding(mesh)
        ste = self._resolve_ste()
        actor_static_args = (
            self.actor_algorithm,
            float(getattr(self.arguments, "dis_epsilon_low", 0.0)),
            float(getattr(self.arguments, "dis_epsilon_high", 0.0)),
            float(self.arguments.cliprange),
            0.0 if self.arguments.entropy_coef is None else float(self.arguments.entropy_coef),
            self.arguments.logprob_vocab_chunk_size,
            self.arguments.loss_config,
            self.scheduler,
            self.arguments.step_partition_spec,
            int(self.arguments.gradient_accumulation_steps),
            bool(self.arguments.global_token_normalization),
            True,
            ste,
        )
        self._train_shared_fn_static_args = actor_static_args
        actor_static_argnums = tuple(range(2, 15))
        sharded_actor_step = compile_trainer_step(
            actor_step,
            in_shardings=(self.state_shardings, empty_sharding),
            out_shardings=(self.state_shardings, empty_sharding),
            donate_argnums=(0,),
            static_argnums=actor_static_argnums,
            mesh=mesh,
            schedule=self.arguments.mpmd_scheduler,
            arguments=self.arguments,
        )
        self._eval_shared_fn_static_args = (
            *actor_static_args[:-4],
            1,
            bool(self.arguments.global_token_normalization),
            False,
            ste,
        )
        sharded_actor_eval_step = compile_trainer_step(
            actor_step,
            in_shardings=(self.eval_state_shardings, empty_sharding),
            out_shardings=empty_sharding,
            static_argnums=actor_static_argnums,
            mesh=mesh,
            schedule=self.arguments.mpmd_scheduler,
            arguments=self.arguments,
        )

        self._critic_shared_fn_static_args = (
            float(self.arguments.critic_cliprange_value),
            self.arguments.loss_config,
            self.critic_scheduler,
            self.arguments.step_partition_spec,
            int(self.arguments.gradient_accumulation_steps),
            bool(self.arguments.global_token_normalization),
            True,
        )
        self.sharded_critic_step_function = compile_trainer_step(
            critic_step,
            in_shardings=(self.critic_state_shardings, empty_sharding),
            out_shardings=(self.critic_state_shardings, empty_sharding),
            donate_argnums=(0,),
            static_argnums=tuple(range(2, 9)),
            mesh=self.critic_state.model.mesh,
            schedule=self.arguments.mpmd_scheduler,
            arguments=self.arguments,
        )

        def _score_values(graphtree, graphother, ids, mask, graphdef):
            module = bind_stopped_module(graphdef, graphtree, graphother)
            ids, mask = constrain_scorer_inputs(module, ids, mask, self.arguments.step_partition_spec)
            return score_critic_values(module, ids, mask)

        def _score_logps(graphtree, graphother, ids, mask, graphdef):
            module = bind_stopped_module(graphdef, graphtree, graphother)
            ids, mask = constrain_scorer_inputs(module, ids, mask, self.arguments.step_partition_spec)
            logps, _ = score_actor_tokens(
                module, ids, mask, logprob_vocab_chunk_size=self.arguments.logprob_vocab_chunk_size, return_entropy=False
            )
            return logps

        self.compute_critic_values = self._compile_sharded_scorer(
            _score_values,
            graphdef=self.critic_state.graphdef,
            state_shardings=self.critic_state.shardings,
            mesh=self.critic_state.model.mesh,
        )
        self.compute_actor_logps_full = self._compile_sharded_scorer(
            _score_logps,
            graphdef=self.model_state.graphdef,
            state_shardings=self.model_state.shardings,
            mesh=mesh,
        )
        self.compute_reference_logps_full = (
            None
            if self.ref_state is None
            else self._compile_sharded_scorer(
                _score_logps,
                graphdef=self.ref_state.graphdef,
                state_shardings=self.ref_state.shardings,
                mesh=mesh,
            )
        )
        return TrainerConfigureFunctionOutput(
            sharded_training_step_function=sharded_actor_step,
            sharded_evaluation_step_function=sharded_actor_eval_step,
            mesh=mesh,
            checkpoint_manager=inherited.checkpoint_manager,
        )

    @staticmethod
    def _skip_observation_gae(
        rewards: jax.Array,
        values: jax.Array,
        action_mask: jax.Array,
        done_mask: jax.Array,
        *,
        gamma: float,
        gae_lambda: float | jax.Array,
        bootstrap_value: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        return skip_observation_gae(
            rewards,
            values,
            action_mask,
            gamma=gamma,
            lam=gae_lambda,
            transition_mask=action_mask.astype(jnp.bool_) & ~done_mask.astype(jnp.bool_),
            bootstrap_values=jnp.zeros(rewards.shape[:-1], dtype=jnp.float32)
            if bootstrap_value is None
            else bootstrap_value,
        )

    def _policy_lambdas(self, batch: dict[str, jax.Array]) -> jax.Array:
        batch_size = int(batch["action_mask"].shape[0])
        if self.arguments.policy_gae_mode == "fixed":
            return jnp.full((batch_size,), float(self.arguments.lam), dtype=jnp.float32)
        action_counts = np.asarray(jax.device_get(jnp.sum(batch["action_mask"], axis=1)), dtype=np.float32)
        traj_ids = batch.get("trajectory_ids")
        if traj_ids is not None:
            host_ids = np.asarray(jax.device_get(traj_ids)).reshape(-1)
            totals: dict[int, float] = {}
            for tid, cnt in zip(host_ids.tolist(), action_counts.tolist(), strict=True):
                totals[int(tid)] = totals.get(int(tid), 0.0) + cnt
            action_counts = np.asarray([totals[int(v)] for v in host_ids], dtype=np.float32)
        return length_adaptive_lambda(
            jnp.asarray(action_counts, dtype=jnp.float32), alpha=float(self.arguments.length_adaptive_alpha)
        )

    def _transform_policy_advantages(
        self, advantages: jax.Array, batch: dict[str, jax.Array], lambdas: jax.Array
    ) -> jax.Array:
        del batch, lambdas
        return advantages

    def _compute_policy_advantages(
        self, batch: dict[str, jax.Array], values: jax.Array, action_mask: jax.Array, done_mask: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        policy_lambdas = self._policy_lambdas(batch)
        advantages, _ = self._skip_observation_gae(
            batch["rewards"],
            values,
            action_mask,
            done_mask,
            gamma=float(self.arguments.gamma),
            gae_lambda=policy_lambdas,
            bootstrap_value=batch.get("bootstrap_value"),
        )
        advantages = self._transform_policy_advantages(advantages, batch, policy_lambdas)
        if self.arguments.whiten_advantages:
            advantages = self._masked_whiten(advantages, action_mask, shift_mean=True) * action_mask
        return advantages, policy_lambdas

    def _prepare_target_batch(self, batch: dict[str, jax.Array]) -> dict[str, jax.Array]:
        action_mask = batch["action_mask"].astype(jnp.float32)
        done_mask = batch.get("done_mask", jnp.zeros_like(action_mask)).astype(jnp.float32)
        old_values = self.compute_critic_values(
            self.critic_state.graphstate, self.critic_state.graphother, batch["input_ids"], batch["attention_mask"]
        )
        advantages, policy_lambdas = self._compute_policy_advantages(batch, old_values, action_mask, done_mask)
        critic_lam: float | jax.Array = (
            policy_lambdas
            if self.arguments.critic_gae_mode == "match_policy"
            else float(self.arguments.critic_gae_lambda)
        )
        _, critic_returns = self._skip_observation_gae(
            batch["rewards"],
            old_values,
            action_mask,
            done_mask,
            gamma=float(self.arguments.gamma),
            gae_lambda=critic_lam,
            bootstrap_value=batch.get("bootstrap_value"),
        )
        return {
            **batch,
            "action_mask": action_mask,
            "done_mask": done_mask,
            "old_values": old_values,
            "critic_returns": critic_returns,
            "advantages": advantages,
            "num_items_in_batch": jnp.sum(action_mask),
        }

    def _adapt_ppo_rollout_batch(self, ppo_batch: dict[str, jax.Array]) -> dict[str, jax.Array]:
        input_ids = ppo_batch["input_ids"]
        batch_size, seq_len = input_ids.shape
        comp_mask = ppo_batch["completion_mask"].astype(jnp.float32)
        comp_len = int(comp_mask.shape[1])
        start = seq_len - comp_len - 1
        action_mask = (
            jnp.zeros((batch_size, seq_len - 1), dtype=jnp.float32).at[:, start : start + comp_len].set(comp_mask)
        )
        behavior_logps = jnp.zeros_like(action_mask).at[:, start : start + comp_len].set(ppo_batch["old_logps"])
        critic_lam = getattr(self.arguments, "gae_lambda_critic", None)
        comp_rewards = recover_rewards_from_gae(
            ppo_batch["returns"] - ppo_batch["old_values"],
            ppo_batch["old_values"],
            comp_mask,
            gamma=float(self.arguments.gamma),
            gae_lambda=float(critic_lam if critic_lam is not None else self.arguments.lam),
        )
        rewards = jnp.zeros_like(action_mask).at[:, start : start + comp_len].set(comp_rewards)
        lengths = jnp.sum(comp_mask, axis=1).astype(jnp.int32)
        done_mask = (
            jnp.zeros_like(action_mask)
            .at[jnp.arange(batch_size), start + jnp.maximum(lengths - 1, 0)]
            .set((lengths > 0).astype(jnp.float32))
        )
        return self._prepare_target_batch(
            {
                "input_ids": input_ids,
                "attention_mask": ppo_batch["attention_mask"],
                "action_mask": action_mask,
                "action_end_mask": done_mask,
                "done_mask": done_mask,
                "rewards": rewards,
                "behavior_logps": behavior_logps,
            }
        )

    def _score_rollout_policy_and_values(
        self, state: EasyDeLState, input_ids: jax.Array, attention_mask: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        logps = self.compute_actor_logps_full(state.graphstate, state.graphother, input_ids, attention_mask)
        ctx = getattr(self, "_online_rollout_context", None)
        values = (
            jnp.zeros_like(logps)
            if ctx is not None and getattr(ctx, "defer_critic", False)
            else self.compute_critic_values(
                self.critic_state.graphstate, self.critic_state.graphother, input_ids, attention_mask
            )
        )
        completion_start = int(self.arguments.max_prompt_length) - 1
        return logps[:, completion_start:], values[:, completion_start:]

    def _normalize_provider_batch(
        self,
        provider_batch: dict[str, tp.Any] | tp.Sequence[OnlineRLTrajectory],
        *,
        scoring_state: EasyDeLState,
        learner_step: int | None = None,
        is_train: bool = True,
    ) -> dict[str, jax.Array]:
        """Validate and enrich a provider-supplied target-aligned batch."""
        self._last_provider_policy_lag: float | None = None
        if isinstance(provider_batch, (list, tuple)) and all(isinstance(t, OnlineRLTrajectory) for t in provider_batch):
            trajectories = provider_batch
            proc = getattr(self, "processing_class", None)
            pad_id = getattr(proc, "pad_token_id", None)
            if pad_id is None and proc is not None:
                pad_id = getattr(getattr(proc, "tokenizer", None), "pad_token_id", None)
            if pad_id is None:
                pad_id = getattr(self, "padding_value", 0)
            provider_batch = OnlineRLTrajectoryCollator(
                max_length=self.arguments.max_length, pad_token_id=0 if pad_id is None else int(pad_id)
            )(trajectories)
            if all(t.behavior_logps is None for t in trajectories):
                provider_batch.pop("behavior_logps", None)
                provider_batch.pop("target_behavior_logps", None)

        provider_batch = dict(provider_batch)
        rewards_include_kl = bool(provider_batch.pop("rewards_include_kl", False))
        missing = [k for k in ("input_ids", "attention_mask") if k not in provider_batch]
        if "action_mask" not in provider_batch and "target_action_mask" not in provider_batch:
            missing.append("action_mask or target_action_mask")
        if missing:
            raise ValueError(f"Rollout provider batch is missing required fields: {missing}.")

        normalized: dict[str, jax.Array] = {}
        for key, value in provider_batch.items():
            if value is None:
                continue
            try:
                normalized[key] = jnp.asarray(value)
            except (TypeError, ValueError):
                continue

        input_ids, attention_mask = normalized["input_ids"], normalized["attention_mask"]
        if input_ids.ndim != 2:
            raise ValueError(f"`input_ids` must have shape [batch, sequence], got {input_ids.shape}.")
        if attention_mask.shape != input_ids.shape:
            raise ValueError(f"`attention_mask` must have shape {input_ids.shape}, got {attention_mask.shape}.")
        expected_shape = (input_ids.shape[0], input_ids.shape[1] - 1)

        action_mask = normalized.get("target_action_mask", normalized.get("action_mask"))
        assert action_mask is not None
        if action_mask.shape == input_ids.shape:
            action_mask = target_aligned_action_mask(action_mask, attention_mask)
        action_mask = action_mask.astype(jnp.float32)
        if action_mask.shape != expected_shape:
            raise ValueError(
                f"`action_mask` must align with input_ids[:, 1:] and have shape {expected_shape}, got {action_mask.shape}."
            )
        valid_pair = attention_mask[:, :-1].astype(jnp.bool_) & attention_mask[:, 1:].astype(jnp.bool_)
        if np.any(np.asarray(jax.device_get(action_mask.astype(jnp.bool_) & ~valid_pair), dtype=np.bool_)):
            raise ValueError("`action_mask` cannot select a target outside the attended causal context.")
        host_action_mask = np.asarray(jax.device_get(action_mask), dtype=np.bool_)

        behavior_logps = normalized.get("target_behavior_logps", normalized.get("behavior_logps"))
        if behavior_logps is not None:
            if behavior_logps.shape == input_ids.shape:
                behavior_logps = behavior_logps[:, 1:]
            if behavior_logps.shape != expected_shape:
                raise ValueError(f"`behavior_logps` must have shape {expected_shape}, got {behavior_logps.shape}.")
            host_b_logps = np.asarray(jax.device_get(behavior_logps))
            if np.all(np.isnan(host_b_logps)):
                behavior_logps = None
        if behavior_logps is None:
            if self.arguments.rollout_logprob_source == "engine":
                raise ValueError(
                    "`rollout_logprob_source='engine'` requires token-aligned `behavior_logps` from the provider."
                )
            behavior_logps = self.compute_actor_logps_full(
                scoring_state.graphstate, scoring_state.graphother, input_ids, attention_mask
            )
            if behavior_logps.shape != expected_shape:
                raise ValueError(f"`behavior_logps` must have shape {expected_shape}, got {behavior_logps.shape}.")
            host_b_logps = np.asarray(jax.device_get(behavior_logps))
        if not np.all(np.isfinite(host_b_logps[host_action_mask])):
            raise ValueError("`behavior_logps` must be finite at every optimized action token.")
        behavior_logps = jnp.where(action_mask.astype(jnp.bool_), behavior_logps.astype(jnp.float32), 0.0)

        rewards = normalized.get("target_rewards", normalized.get("rewards"))
        rewards = (
            jnp.zeros(expected_shape, dtype=jnp.float32)
            if rewards is None
            else (rewards[:, 1:] if rewards.shape == input_ids.shape else rewards)
        )
        if rewards.shape != expected_shape:
            raise ValueError(f"`rewards` must have shape {expected_shape}, got {rewards.shape}.")
        host_rewards = np.asarray(jax.device_get(rewards))
        if not np.all(np.isfinite(host_rewards[host_action_mask])):
            raise ValueError("`rewards` must be finite at every optimized action token.")
        rewards = jnp.where(action_mask.astype(jnp.bool_), rewards.astype(jnp.float32), 0.0)

        done_mask = normalized.get("done_mask", normalized.get("action_end_mask"))
        if done_mask is not None and done_mask.shape == input_ids.shape:
            done_mask = done_mask[:, 1:]
        transition_mask = normalized.get("target_transition_mask", normalized.get("transition_mask"))
        if done_mask is None and transition_mask is not None:
            if transition_mask.shape == input_ids.shape:
                transition_mask = transition_mask[:, 1:]
            if transition_mask.shape != expected_shape:
                raise ValueError(f"`transition_mask` must have shape {expected_shape}, got {transition_mask.shape}.")
            done_mask = action_mask * (1.0 - transition_mask.astype(jnp.bool_).astype(jnp.float32))

        seg_ids = normalized.get("target_segment_ids", normalized.get("segment_ids"))
        if seg_ids is not None:
            if seg_ids.shape == input_ids.shape:
                seg_ids = seg_ids[:, 1:]
            if seg_ids.shape == expected_shape:
                host_segs = np.asarray(jax.device_get(seg_ids))
                if np.any(host_segs[host_action_mask] < 0):
                    raise ValueError("Every optimized action token must have a non-negative `segment_id`.")
                row_segs = []
                for r_segs, r_acts in zip(host_segs, host_action_mask, strict=True):
                    uniq = np.unique(r_segs[r_acts])
                    uniq = uniq[uniq >= 0]
                    if uniq.size > 1:
                        raise ValueError(
                            "Each provider row may optimize only one segment. Compacted segments use "
                            "different causal contexts and must be returned as separate full-context rows."
                        )
                    row_segs.append(int(uniq[0]) if uniq.size else 0)
                seg_ids = jnp.asarray(row_segs, dtype=jnp.int32)
            elif seg_ids.shape == (input_ids.shape[0],):
                seg_ids = seg_ids.astype(jnp.int32)
                if np.any(np.asarray(jax.device_get(seg_ids)) < 0):
                    raise ValueError("Row-level `segment_ids` must be non-negative.")
            else:
                raise ValueError(
                    "`segment_ids` must be target-token aligned with shape "
                    f"{expected_shape} or have one value per provider row; got {seg_ids.shape}."
                )
            normalized["segment_ids"] = seg_ids

        if done_mask is not None:
            if done_mask.shape != expected_shape:
                raise ValueError(f"`done_mask` must have shape {expected_shape}, got {done_mask.shape}.")
            normalized["done_mask"] = done_mask.astype(jnp.float32) * action_mask

        traj_ids = normalized.get("trajectory_ids")
        if traj_ids is not None:
            traj_ids = traj_ids.reshape(-1)
            if traj_ids.shape != (input_ids.shape[0],):
                raise ValueError(f"`trajectory_ids` must have one value per provider row, got {traj_ids.shape}.")
            normalized["trajectory_ids"] = traj_ids

        policy_versions = normalized.get("policy_versions")
        host_versions: np.ndarray | None = None
        resolved_learner_version: int | None = None
        if policy_versions is not None:
            policy_versions = policy_versions.reshape(-1)
            if policy_versions.shape != (input_ids.shape[0],):
                raise ValueError(f"`policy_versions` must have one value per provider row, got {policy_versions.shape}.")
            host_versions = np.asarray(jax.device_get(policy_versions), dtype=np.int64)
            if np.any(host_versions < 0):
                raise ValueError("`policy_versions` must be non-negative.")
            if learner_step is not None:
                resolved_learner_version = int(learner_step)
            elif hasattr(scoring_state, "step"):
                resolved_learner_version = int(np.asarray(jax.device_get(scoring_state.step)))
            max_staleness = getattr(self.arguments, "max_policy_staleness", None)
            if max_staleness is not None:
                if resolved_learner_version is None:
                    raise ValueError(
                        "`max_policy_staleness` requires the scoring actor state to expose its update step."
                    )
                if np.any(host_versions > resolved_learner_version):
                    raise ValueError(
                        "Rollout provider returned a policy version newer than the learner actor "
                        f"(current={resolved_learner_version}, newest={int(host_versions.max())})."
                    )
                if np.any(resolved_learner_version - host_versions > int(max_staleness)):
                    raise ValueError(
                        "Rollout provider batch exceeds `max_policy_staleness`: "
                        f"current={resolved_learner_version}, oldest={int(host_versions.min())}, "
                        f"allowed={int(max_staleness)}."
                    )
            if resolved_learner_version is not None and host_versions.size > 0:
                self._last_provider_policy_lag = float(np.mean(resolved_learner_version - host_versions))

        scores = normalized.get("scores")
        host_scores: np.ndarray | None = None
        if scores is not None:
            scores = scores.reshape(-1).astype(jnp.float32)
            if scores.shape != (input_ids.shape[0],):
                raise ValueError(f"`scores` must have one value per provider row, got {scores.shape}.")
            host_scores = np.asarray(jax.device_get(scores), dtype=np.float32)
            if not np.all(np.isfinite(host_scores)):
                raise ValueError("`scores` must contain only finite values.")
            endpoints = np.zeros(expected_shape, dtype=np.bool_)
            for row, row_acts in enumerate(host_action_mask):
                pos = np.flatnonzero(row_acts)
                if pos.size:
                    endpoints[row, pos[-1]] = True
            rewards = rewards + scores[:, None] * jnp.asarray(endpoints, dtype=jnp.float32)

        host_traj_ids = (
            np.asarray(jax.device_get(normalized["trajectory_ids"]), dtype=np.int64).reshape(-1)
            if "trajectory_ids" in normalized
            else None
        )
        if host_versions is not None and getattr(self.arguments, "eyvan_tracking_enabled", False):
            self._log_eyvan_provider_episodes(
                host_versions=host_versions,
                host_rewards=host_rewards,
                host_action_mask=host_action_mask,
                host_scores=host_scores,
                host_traj_ids=host_traj_ids,
                learner_version=resolved_learner_version,
                is_train=is_train,
            )

        if not rewards_include_kl and float(self.arguments.kl_coef) != 0.0:
            ref_logps = normalized.get("reference_logps")
            if ref_logps is None:
                ref_logps = self.compute_reference_logps_full(
                    self.ref_state.graphstate, self.ref_state.graphother, input_ids, attention_mask
                )
            elif ref_logps.shape == input_ids.shape:
                ref_logps = ref_logps[:, 1:]
            if ref_logps.shape != expected_shape:
                raise ValueError(f"`reference_logps` must have shape {expected_shape}, got {ref_logps.shape}.")
            if not np.all(np.isfinite(np.asarray(jax.device_get(ref_logps))[host_action_mask])):
                raise ValueError("`reference_logps` must be finite at every optimized action token.")
            kl = compute_masked_kl_penalty(
                ref_logps, behavior_logps, action_mask.astype(jnp.bool_), kl_estimator=self.arguments.kl_estimator
            )
            rewards = rewards - float(self.arguments.kl_coef) * kl * action_mask

        if "done_mask" not in normalized:
            act_bool = action_mask.astype(jnp.bool_)
            last_idx = jnp.maximum(
                jnp.max(jnp.where(act_bool, jnp.arange(action_mask.shape[1])[None, :], -1), axis=1), 0
            )
            normalized["done_mask"] = (
                jnp.zeros_like(action_mask)
                .at[jnp.arange(action_mask.shape[0]), last_idx]
                .set(jnp.any(act_bool, axis=1).astype(jnp.float32))
            )
        if getattr(self.arguments, "whiten_rewards", False):
            rewards = self._masked_whiten(rewards, action_mask, shift_mean=False)
        learner_batch = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "action_mask": action_mask,
            "behavior_logps": behavior_logps,
            "rewards": rewards * action_mask,
            "done_mask": normalized["done_mask"],
            **{k: normalized[k] for k in ("bootstrap_value", "trajectory_ids", "segment_ids") if k in normalized},
        }
        return self._prepare_target_batch(learner_batch)

    def _log_eyvan_provider_episodes(self, **kwargs) -> None:
        self.track_provider_episodes(**kwargs)

    @staticmethod
    def _process_count() -> int:
        try:
            return int(jax.process_count())
        except Exception:
            return 1

    def _sync_multihost(self, name: str) -> None:
        if self._process_count() > 1:
            from jax.experimental import multihost_utils

            multihost_utils.sync_global_devices(name)

    def _get_online_eval_condition(self) -> threading.Condition:
        cond = getattr(self, "_online_eval_condition", None)
        if cond is None:
            cond = self._online_eval_condition = threading.Condition()
        return cond

    def _apply_randomized_yarn_to_batch(self, batch: tp.Any, step: int) -> tp.Any:
        result = super()._apply_randomized_yarn_to_batch(batch, step)
        if isinstance(batch, _PreparedOnlineBatch) and not isinstance(result, _PreparedOnlineBatch):
            return _PreparedOnlineBatch(result, batch.information)
        return result

    @contextmanager
    def _pause_online_rollout_workers(self, *, operation: str) -> tp.Iterator[None]:
        cond = self._get_online_eval_condition()
        timeout = getattr(self.arguments, "rollout_timeout", None)
        with cond:
            self._online_eval_active = int(getattr(self, "_online_eval_active", 0)) + 1
            deadline = None if timeout is None else time.monotonic() + float(timeout)
            try:
                while getattr(self, "_online_running_train_workers", 0) > 0:
                    rem = None if deadline is None else deadline - time.monotonic()
                    if rem is not None and rem <= 0:
                        raise TimeoutError(
                            f"Timed out waiting for active online-RL rollout workers to finish before {operation}."
                        )
                    cond.wait(timeout=rem)
            except BaseException:
                self._online_eval_active = max(0, int(getattr(self, "_online_eval_active", 1)) - 1)
                cond.notify_all()
                raise
        try:
            yield
        finally:
            with cond:
                self._online_eval_active = max(0, int(getattr(self, "_online_eval_active", 1)) - 1)
                cond.notify_all()

    def eval(self, model_state: EasyDeLState) -> tp.Iterator[dict]:
        with self._pause_online_rollout_workers(operation="eval"):
            yield from super().eval(model_state)

    def maybe_generate(self, state: EasyDeLState, step: int, metrics: tp.Any = None) -> None:
        interval = getattr(getattr(self, "arguments", None), "generation_interval", None)
        if interval is None or interval <= 0 or step % interval != 0:
            return
        with self._pause_online_rollout_workers(operation="maybe_generate"):
            super().maybe_generate(state=state, step=step, metrics=metrics)

    def maybe_benchmark(self, state: EasyDeLState, step: int) -> None:
        interval = getattr(getattr(self, "arguments", None), "benchmark_interval", None)
        if interval is None or interval <= 0 or step % interval != 0:
            return
        with self._pause_online_rollout_workers(operation="maybe_benchmark"):
            super().maybe_benchmark(state=state, step=step)

    def collect_rollouts(
        self,
        state: EasyDeLState,
        batches: tp.Iterable[dict[str, tp.Any]],
        *,
        is_train: bool = True,
        learner_state: tp.Callable[[], EasyDeLState] | None = None,
    ) -> tp.Iterator[tuple[dict[str, jax.Array], dict[str, float | int | str]]]:
        """Collect bounded, completion-ordered batches from a frozen behavior policy."""
        live_state = learner_state or (lambda: state)
        gen_lock = getattr(self, "_online_generation_lock", None)
        if gen_lock is None:
            gen_lock = self._online_generation_lock = threading.Lock()
        ctx = getattr(self, "_online_rollout_context", None)
        if ctx is None:
            ctx = self._online_rollout_context = threading.local()

        def _collect_once(policy: PolicySnapshot[EasyDeLState], payload: dict[str, tp.Any]):
            if self.rollout_provider is not None:
                return self.rollout_provider(trainer=self, state=policy.state, batch=payload, is_train=is_train)
            with gen_lock:
                ctx.defer_critic = True
                try:
                    return super(OnlineActorCriticTrainer, self)._preprocess_batch_input(
                        state=policy.state, batch=payload, is_train=is_train
                    )
                finally:
                    ctx.defer_critic = False

        def _unpack_and_prepare(
            output, *, scoring_state: EasyDeLState, learner_step: int, policy_ver: int, queue_t: float, exec_t: float
        ):
            p_batch, info = (
                output
                if (isinstance(output, tuple) and len(output) == 2 and isinstance(output[1], dict))
                else (output, {})
            )
            self._last_provider_policy_lag = None
            prepared = (
                self._adapt_ppo_rollout_batch(p_batch)
                if self.rollout_provider is None
                else self._normalize_provider_batch(
                    p_batch, scoring_state=scoring_state, learner_step=learner_step, is_train=is_train
                )
            )
            prov_lag = getattr(self, "_last_provider_policy_lag", None)
            lag: float | int = (
                float(prov_lag)
                if (self.rollout_provider is not None and prov_lag is not None)
                else max(0, int(learner_step) - int(policy_ver))
            )
            return prepared, {
                **info,
                "rollout/policy_version": policy_ver,
                "rl/policy_lag": lag,
                "rollout/queue_time": queue_t,
                "rollout/execution_time": exec_t,
            }

        if not is_train:
            for payload in batches:
                eval_state = live_state()
                cur_step = int(jax.device_get(eval_state.step))
                t0 = time.monotonic()
                out = _collect_once(PolicySnapshot(version=cur_step, state=eval_state), payload)
                yield _unpack_and_prepare(
                    out,
                    scoring_state=eval_state,
                    learner_step=cur_step,
                    policy_ver=cur_step,
                    queue_t=0.0,
                    exec_t=max(0.0, time.monotonic() - t0),
                )
            return

        if not getattr(self, "_online_rollout_idle", True):
            raise RuntimeError("A previous rollout worker is still retiring; wait for it before collecting again.")
        snapshot = getattr(self, "_online_rollout_snapshot", None)
        sync_interval = int(self.arguments.weight_sync_steps)
        max_lag = self.arguments.max_policy_staleness
        capacity = int(self.arguments.max_inflight_rollouts)
        if self.arguments.rollout_queue_size:
            capacity = min(capacity, int(self.arguments.rollout_queue_size))
        requested_async = bool(getattr(self.arguments, "asynchronous_rollouts", True))
        proc_count = self._process_count()
        async_enabled = requested_async and proc_count <= 1
        if requested_async and proc_count > 1 and not getattr(self, "_online_multihost_async_warned", False):
            self._online_multihost_async_warned = True
            logger.warning(
                "Disabling concurrent background rollout workers on multi-host mesh (process_count=%d) "
                "to prevent SPMD collective-order deadlocks; collecting rollouts synchronously on the learner thread.",
                proc_count,
            )

        def _needs_refresh(snap, step: int) -> bool:
            return (
                snap is None
                or step - snap.policy_step >= sync_interval
                or (max_lag is not None and step - snap.policy_step > max_lag)
            )

        if not async_enabled:
            completed_normally = False
            try:
                for payload in batches:
                    cur_step = int(jax.device_get(live_state().step))
                    if _needs_refresh(snapshot, cur_step):
                        if snapshot is not None:
                            snapshot.release()
                        snapshot = OwnedPolicySnapshot.from_training_state(
                            live_state(), policy_step=cur_step, cache_scope_key=state.esurge_cache_scope_key
                        )
                        self._online_rollout_snapshot = snapshot
                    t0 = time.monotonic()
                    out = _collect_once(PolicySnapshot(version=snapshot.policy_step, state=snapshot.state), payload)
                    yield _unpack_and_prepare(
                        out,
                        scoring_state=snapshot.state,
                        learner_step=cur_step,
                        policy_ver=snapshot.policy_step,
                        queue_t=0.0,
                        exec_t=max(0.0, time.monotonic() - t0),
                    )
                completed_normally = True
            finally:
                if not completed_normally:
                    if snapshot is not None:
                        snapshot.release()
                    self._online_rollout_snapshot = None
            return

        workers = capacity if self.rollout_provider is not None else 1
        eval_cond = self._get_online_eval_condition()

        def collect(policy, payload):
            with eval_cond:
                while getattr(self, "_online_eval_active", False):
                    eval_cond.wait()
                self._online_running_train_workers = getattr(self, "_online_running_train_workers", 0) + 1
            try:
                return _collect_once(policy, payload)
            finally:
                with eval_cond:
                    self._online_running_train_workers = max(0, getattr(self, "_online_running_train_workers", 1) - 1)
                    eval_cond.notify_all()

        step_inc = max(int(getattr(self.arguments, "num_ppo_epochs", 1)), 1)

        def snapshot_batch_budget(step: int, snap: OwnedPolicySnapshot, *, after_current: bool = False) -> int:
            if learner_state is None:
                return capacity
            expiry = snap.policy_step + sync_interval
            if max_lag is not None:
                expiry = min(expiry, snap.policy_step + int(max_lag) + 1)
            rem_steps = max(0, expiry - (step + step_inc if after_current else step))
            return 0 if rem_steps <= 0 else min(capacity, (rem_steps + step_inc - 1) // step_inc)

        coordinator = BoundedAsyncRolloutCoordinator(collect, max_workers=workers, max_outstanding=capacity)
        source, pending, retry = iter(batches), {}, deque()
        exhausted = completed_normally = False
        try:
            while True:
                cur_step = int(jax.device_get(live_state().step))
                if _needs_refresh(snapshot, cur_step):
                    if coordinator.outstanding_count:
                        coordinator.cancel_pending()
                        retry.extendleft(reversed(list(pending.values())))
                        while coordinator.outstanding_count:
                            try:
                                coordinator.next_completed(timeout=self.arguments.rollout_timeout)
                            except AsyncRolloutCancelled:
                                pass
                        pending.clear()
                    if not retry and not exhausted:
                        try:
                            retry.append(next(source))
                        except StopIteration:
                            exhausted = True
                    if not retry and exhausted:
                        completed_normally = True
                        break
                    if snapshot is not None:
                        snapshot.release()
                    snapshot = OwnedPolicySnapshot.from_training_state(
                        live_state(), policy_step=cur_step, cache_scope_key=state.esurge_cache_scope_key
                    )
                    self._online_rollout_snapshot = snapshot
                policy = PolicySnapshot(version=snapshot.policy_step, state=snapshot.state)

                def fill(max_out: int, policy=policy):
                    nonlocal exhausted
                    while (retry or not exhausted) and coordinator.outstanding_count < max_out:
                        if retry:
                            payload = retry.popleft()
                        else:
                            try:
                                payload = next(source)
                            except StopIteration:
                                exhausted = True
                                break
                        ticket = coordinator.submit(payload, snapshot=policy, timeout=self.arguments.rollout_timeout)
                        pending[ticket.submission_id] = payload

                fill(snapshot_batch_budget(cur_step, snapshot, after_current=False))
                if not coordinator.outstanding_count:
                    completed_normally = True
                    break
                comp = coordinator.next_completed(timeout=self.arguments.rollout_timeout)
                pending.pop(comp.ticket.submission_id)
                result = _unpack_and_prepare(
                    comp.value,
                    scoring_state=snapshot.state,
                    learner_step=cur_step,
                    policy_ver=snapshot.policy_step,
                    queue_t=comp.queue_time,
                    exec_t=comp.execution_time,
                )
                fill(snapshot_batch_budget(cur_step, snapshot, after_current=True))
                yield result
        finally:
            idle_event = getattr(self, "_online_rollout_idle_event", None)
            if idle_event is None:
                idle_event = self._online_rollout_idle_event = threading.Event()
            if not completed_normally:
                self._online_rollout_idle = False
                idle_event.clear()
                self._online_rollout_snapshot = None

                def release_when_idle(owner=snapshot, event=idle_event):
                    if owner is not None:
                        owner.release()
                    self._online_rollout_idle = True
                    event.set()

                coordinator.close(wait=False, cancel_pending=True, on_idle=release_when_idle)
            else:
                coordinator.close(wait=True, cancel_pending=True)
                self._online_rollout_idle = True
                idle_event.set()

    def _preprocess_batch_input(
        self, state: EasyDeLState, batch: dict[str, jax.Array], is_train: bool
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        if is_train and isinstance(batch, _PreparedOnlineBatch):
            return dict(batch), batch.information
        prior_snapshot = getattr(self, "_online_rollout_snapshot", None)
        rollouts = self.collect_rollouts(state, [batch], is_train=is_train)
        try:
            result = next(rollouts)
            next(rollouts, None)
            return result
        finally:
            rollouts.close()
            if (
                is_train
                and getattr(self, "_online_epoch_state", None) is None
                and not getattr(self, "_online_critic_pretrain_active", False)
                and getattr(self, "_online_rollout_idle", True)
            ):
                snap = getattr(self, "_online_rollout_snapshot", None)
                if snap is not None and snap is not prior_snapshot:
                    snap.release()
                    self._online_rollout_snapshot = None

    def _train_epoch(
        self,
        state,
        train_dataset,
        train_iter,
        metrics_tracker,
        step_metrics,
        pbar,
        epoch,
        epoch_start_step=None,
        epoch_end_step=None,
    ):
        if epoch_start_step is None or epoch_end_step is None:
            epoch_start_step, epoch_end_step = self._get_epoch_step_bounds(epoch)
        self._online_epoch_state = state
        raw_iter = train_iter
        collator, prefetch, has_buckets = (
            self.data_collator,
            getattr(self.arguments, "dataloader_prefetch", False),
            getattr(self, "_has_buckets", False),
        )
        pose, ryarn, encoder = (
            self._apply_pose_to_batch,
            self._apply_randomized_yarn_to_batch,
            self._apply_process_encoder_to_batch,
        )
        start_step, end_step = int(jax.device_get(state.step)), min(self.max_training_steps, epoch_end_step)
        ppo_epochs = max(int(getattr(self.arguments, "num_ppo_epochs", 1)), 1)
        self._online_epoch_end_step = end_step

        def prompts():
            nonlocal raw_iter
            for p_step in range(start_step, end_step, ppo_epochs):
                if has_buckets:
                    bucket = self._bucket_rule.select(p_step)
                    raw, self._bucket_iters[bucket] = self._get_next_batch(
                        self._bucket_iters[bucket], self._bucket_loaders[bucket]
                    )
                    batch = self._bucket_collators[bucket](raw)
                else:
                    raw, raw_iter = self._get_next_batch(raw_iter, train_dataset)
                    batch = collator(raw) if collator is not None else raw
                yield encoder(ryarn(pose(batch, p_step), p_step), p_step)

        rollouts = self.collect_rollouts(state, prompts(), learner_state=lambda: self._online_epoch_state)
        prepared = (_PreparedOnlineBatch(b, info) for b, info in rollouts)
        self.data_collator = lambda b: b if isinstance(b, _PreparedOnlineBatch) or collator is None else collator(b)
        self.arguments.dataloader_prefetch = False
        self._has_buckets = False
        self._apply_pose_to_batch = lambda b, s: b if isinstance(b, _PreparedOnlineBatch) else pose(b, s)
        self._apply_randomized_yarn_to_batch = lambda b, s: b if isinstance(b, _PreparedOnlineBatch) else ryarn(b, s)
        self._apply_process_encoder_to_batch = lambda b, s: b if isinstance(b, _PreparedOnlineBatch) else encoder(b, s)
        clean = False
        try:
            updated_state, error, _ = super()._train_epoch(
                state,
                prepared,
                prepared,
                metrics_tracker,
                step_metrics,
                pbar,
                epoch,
                epoch_start_step=epoch_start_step,
                epoch_end_step=epoch_end_step,
            )
            clean = error is None
            return updated_state, error, raw_iter
        finally:
            prepared.close()
            rollouts.close()
            if clean and not getattr(self, "_online_rollout_idle", True):
                idle_ev = getattr(self, "_online_rollout_idle_event", None)
                if idle_ev is not None:
                    idle_ev.wait(timeout=self.arguments.rollout_timeout)
            self.data_collator, self.arguments.dataloader_prefetch, self._has_buckets = collator, prefetch, has_buckets
            self._apply_pose_to_batch, self._apply_randomized_yarn_to_batch, self._apply_process_encoder_to_batch = (
                pose,
                ryarn,
                encoder,
            )
            self._online_epoch_state = self._online_epoch_end_step = None
            snap = getattr(self, "_online_rollout_snapshot", None)
            if snap is not None:
                snap.release()
                self._online_rollout_snapshot = None

    def _refresh_policy_advantages(self, batch: dict[str, jax.Array]) -> dict[str, jax.Array]:
        values = self.compute_critic_values(
            self.critic_state.graphstate, self.critic_state.graphother, batch["input_ids"], batch["attention_mask"]
        )
        advantages, _ = self._compute_policy_advantages(batch, values, batch["action_mask"], batch["done_mask"])
        return {**batch, "advantages": advantages}

    def _execute_train_step(self, state: EasyDeLState, batch) -> tuple[EasyDeLState, LossMetrics, BaseException | None]:
        if getattr(self, "_online_epoch_state", None) is not None:
            self._online_epoch_state = state
        metrics = LossMetrics()
        try:
            batch, information = self._preprocess_batch_input(state=state, batch=batch, is_train=True)
            critic_updates = int(self.arguments.critic_updates_per_actor_update)
            critic_metrics = LossMetrics()
            for _ in range(critic_updates):
                self.critic_state, critic_metrics = jax.block_until_ready(
                    self.sharded_critic_step_function(self.critic_state, batch, *self._critic_shared_fn_static_args)
                )
            batch = self._refresh_policy_advantages(batch)
            prev_step = int(jax.device_get(state.step))
            self._last_train_step_prev = prev_step
            epochs = max(int(self.arguments.num_ppo_epochs), 1)
            limits = [
                lim
                for lim in (getattr(self, "max_training_steps", None), getattr(self, "_online_epoch_end_step", None))
                if lim is not None
            ]
            if limits:
                step_limit = min(int(lim) for lim in limits)
                if prev_step < step_limit:
                    epochs = min(epochs, step_limit - prev_step)
            for _ in range(epochs):
                state, metrics = jax.block_until_ready(
                    self.sharded_training_step_function(
                        state, batch, *self._train_shared_fn_extra_args, *self._train_shared_fn_static_args
                    )
                )
            combined: dict[str, tp.Any] = dict(information)
            if critic_metrics.other_metrics is not None:
                combined.update(critic_metrics.other_metrics)
            if metrics.other_metrics is not None:
                combined.update(metrics.other_metrics)
            combined["critic/updates_this_actor_step"] = jnp.asarray(critic_updates)
            combined["critic/step"] = self.critic_state.step
            metrics = metrics.replace(other_metrics=combined)
            if getattr(self, "_online_epoch_state", None) is not None:
                self._online_epoch_state = state
            return state, metrics, None
        except (KeyboardInterrupt, EasyDeLTimerError, EasyDeLBreakRequest, TypeError) as exc:
            return state, metrics, exc
        except Exception as exc:
            if self._is_memory_oom_exception(exc):
                return state, metrics, self._augment_memory_oom_exception(exc)
            raise

    def start_training_hook(self) -> None:
        super().start_training_hook()
        pretrain_steps = int(self.arguments.critic_pretrain_steps)
        if self._critic_pretraining_complete or pretrain_steps == 0:
            self._critic_pretraining_complete = True
            return
        if self.dataloader_train is None:
            raise ValueError("Critic pretraining requires a training dataset.")
        logger.info("Starting %d critic-only value-pretraining steps.", pretrain_steps)
        train_iter = iter(self.dataloader_train)
        collator = self.data_collator or (lambda b: b)
        self._online_critic_pretrain_active = True
        try:
            for step in range(pretrain_steps):
                raw_batch, train_iter = self._get_next_batch(train_iter, self.dataloader_train)
                prepared, _ = self._preprocess_batch_input(
                    state=self.model_state, batch=collator(raw_batch), is_train=True
                )
                self.critic_state, metrics = jax.block_until_ready(
                    self.sharded_critic_step_function(self.critic_state, prepared, *self._critic_shared_fn_static_args)
                )
                if (step + 1) % 10 == 0 or step + 1 == pretrain_steps:
                    logger.info(
                        "Critic value pretraining: %d/%d, loss=%s.",
                        step + 1,
                        pretrain_steps,
                        jax.device_get(metrics.loss),
                    )
            self._critic_pretraining_complete = True
        finally:
            self._online_critic_pretrain_active = False
            close_iter = getattr(train_iter, "close", None)
            if callable(close_iter):
                close_iter()
            snap = getattr(self, "_online_rollout_snapshot", None)
            if snap is not None and getattr(self, "_online_rollout_idle", True):
                snap.release()
                self._online_rollout_snapshot = None

    def _save_state(
        self,
        state: EasyDeLState,
        save_directory: str | None = None,
        *args,
        merge_lora_before_save: bool = False,
        **kwargs,
    ) -> str:
        intended = (
            self.arguments._get_save_directory_milestone(step=self._get_current_step(state), create=False)
            if save_directory is None
            else save_directory
        )
        if jax.process_index() == 0:
            p = ePath(intended)
            p.mkdir(parents=True, exist_ok=True)
            (p / "online_rl_checkpoint.json").write_text(
                json.dumps(
                    {
                        "format": "easydel-online-actor-critic-v1",
                        "actor_step": int(jax.device_get(state.step)),
                        "critic_step": None,
                        "actor_algorithm": self.actor_algorithm,
                        "complete": False,
                    },
                    indent=2,
                )
            )
        self._sync_multihost("easydel.online_rl.save_state.after_manifest_init")
        directory = super()._save_state(
            state, save_directory, *args, merge_lora_before_save=merge_lora_before_save, **kwargs
        )
        self.critic_state.save_state(
            save_directory=ePath(directory) / "critic",
            float_dtype=self.critic_state.model.param_dtype,
            save_optimizer=self.arguments.save_optimizer_state,
            merge_lora_before_save=False,
        )
        self._sync_multihost("easydel.online_rl.save_state.before_manifest_complete")
        if jax.process_index() == 0:
            (ePath(directory) / "online_rl_checkpoint.json").write_text(
                json.dumps(
                    {
                        "format": "easydel-online-actor-critic-v1",
                        "actor_step": int(jax.device_get(state.step)),
                        "critic_step": int(jax.device_get(self.critic_state.step)),
                        "actor_algorithm": self.actor_algorithm,
                        "complete": True,
                    },
                    indent=2,
                )
            )
        self._sync_multihost("easydel.online_rl.save_state.after_manifest_complete")
        return directory

    def _load_auxiliary_states(self, checkpoint_path: str) -> None:
        manifest_path = ePath(checkpoint_path) / "online_rl_checkpoint.json"
        if not manifest_path.exists():
            raise ValueError(
                f"Online-RL checkpoint {checkpoint_path} has no completion manifest; "
                "refusing to resume the actor without its paired critic."
            )
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("format") != "easydel-online-actor-critic-v1" or manifest.get("complete") is not True:
            raise ValueError(f"Online-RL checkpoint {checkpoint_path} has an invalid or incomplete manifest.")
        if manifest.get("actor_algorithm") != self.actor_algorithm:
            raise ValueError(
                f"Online-RL checkpoint algorithm {manifest.get('actor_algorithm')!r} does not match "
                f"trainer algorithm {self.actor_algorithm!r}."
            )
        actor_meta_path = ePath(checkpoint_path) / "metadata.json"
        if not actor_meta_path.exists():
            raise ValueError(f"Online-RL checkpoint {checkpoint_path} has no actor metadata.")
        actor_step = int(json.loads(actor_meta_path.read_text()).get("step", -1))
        if actor_step != int(manifest["actor_step"]):
            raise ValueError(
                f"Actor checkpoint step {actor_step} does not match paired manifest step {manifest['actor_step']}."
            )
        critic_dir = ePath(checkpoint_path) / "critic"
        if not critic_dir.exists():
            raise ValueError(
                f"Online-RL checkpoint {checkpoint_path} has no critic subdirectory; refusing a partially paired resume."
            )
        template_state = self.critic_state
        template_model = template_state.model
        critic_tx, _ = build_critic_optimizer(
            self.arguments,
            int(self.arguments.critic_pretrain_steps)
            + int(self.arguments.max_training_steps or 0) * int(self.arguments.critic_updates_per_actor_update),
        )
        full_template = template_state.graphstate.merge(template_state.graphother, copy=False)
        raw_template = jax.eval_shape(lambda: full_template.raw())
        if Checkpointer is _SpectraxCheckpointer:
            loaded_raw, _ = AsyncCheckpointManager().load_pytree(
                mesh=template_model.mesh,
                path=str(critic_dir),
                prefix="model",
                template=raw_template,
                sharding_rules=template_model.resolve_shardings_regex(),
            )
        else:
            loaded_raw, _ = Checkpointer(base_path=str(critic_dir), save_interval=None, step_policies=[]).load_pytree(
                mesh=template_model.mesh,
                path=str(critic_dir),
                prefix="model",
                discover_latest=False,
                template=raw_template,
                sharding_rules=template_model.resolve_shardings_regex(),
            )
        loaded_full = spx.State(loaded_raw)
        expected_paths, loaded_paths = set(full_template.paths()), set(loaded_full.paths())
        if loaded_paths != expected_paths:
            raise ValueError(
                f"Critic checkpoint tree does not match its template; "
                f"missing={sorted(expected_paths - loaded_paths)[:8]}, "
                f"unexpected={sorted(loaded_paths - expected_paths)[:8]}."
            )
        trainable_paths = set(template_state.graphstate.paths())
        trainable_raw: dict[str, dict[str, tp.Any]] = {}
        frozen_raw: dict[str, dict[str, tp.Any]] = {}
        for col, path, val in loaded_full.items():
            (trainable_raw if (col, path) in trainable_paths else frozen_raw).setdefault(col, {})[path] = val

        loaded = template_state.replace(
            graphstate=spx.State(trainable_raw), graphother=spx.State(frozen_raw), tx=critic_tx, opt_state=None
        )
        meta_path = critic_dir / "metadata.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        if meta.get("has_optimizer_state", False):
            loaded = loaded.load_optimizer(load_directory=critic_dir, tx_template=critic_tx, verbose=True)
        else:
            loaded = loaded.replace(step=jnp.asarray(int(meta.get("step", manifest["critic_step"])), dtype=jnp.int32))
        critic_step = int(jax.device_get(loaded.step))
        if critic_step != int(manifest["critic_step"]):
            raise ValueError(
                f"Critic checkpoint step {critic_step} does not match paired manifest step {manifest['critic_step']}."
            )
        self.critic_state = loaded
        self._critic_pretraining_complete = critic_step >= int(self.arguments.critic_pretrain_steps)


__all__ = ("OnlineActorCriticTrainer", "RolloutProvider")
