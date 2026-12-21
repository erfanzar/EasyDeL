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
from functools import partial

import jax
import numpy as np
import spectrax as spx
from eformer.paths import ePath
from jax import numpy as jnp
from spectrax import with_sharding_constraint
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

from .._shared import OwnedPolicySnapshot
from .._shared.policy_losses import _MAX_SAFE_LOG_RATIO, _MIN_SAFE_LOG_RATIO
from ..proximal_policy_optimization_trainer import PPOTrainer
from ..proximal_policy_optimization_trainer.modeling_value_head import CausalLMWithValueHead
from ..trainer_protocol import TrainerConfigureFunctionOutput, TrainerConfigureModelOutput
from ..training_utils import compile_trainer_step, resolve_straight_through_emulator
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
    """Callable contract for externally orchestrated online trajectories.

    Providers may run synchronous or asynchronous agent/environment loops.
    They return target-aligned arrays; the trainer owns critic scoring,
    advantage construction, and actor/critic updates.
    """

    def __call__(
        self,
        *,
        trainer: OnlineActorCriticTrainer,
        state: EasyDeLState,
        batch: dict[str, tp.Any],
        is_train: bool,
    ) -> dict[str, tp.Any] | tuple[dict[str, tp.Any], dict[str, float | int | str]]:
        """Collect and collate trajectories for one learner batch."""
        ...


class OnlineActorCriticTrainer(PPOTrainer):
    """PPO rollout plumbing with independently optimized actor and critic.

    Public algorithms subclass this internal implementation and select the
    actor loss through :attr:`actor_algorithm`.  PPO's mature prompt
    tokenization, generation, reward routing, reference-policy KL, and logging
    are reused, but its joint policy/value loss is replaced completely:

    * ``model_state`` is the actor and advances once per learner update;
    * ``critic_state`` has its own optimizer, scheduler, step, and checkpoint;
    * masks align with ``input_ids[:, 1:]`` and keep attended observations
      separate from generated actions;
    * critic updates run before actor advantage estimation;
    * actor and critic losses use one global action-token denominator.

    A ``rollout_provider`` can supply full multi-turn or segmented agentic
    batches.  Without one, the inherited single-turn prompt rollout path is
    adapted into the same target-aligned schema.
    """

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
        """Initialize distinct actor, reference, and critic states.

        Args:
            arguments: Algorithm-specific online actor/critic configuration.
            model: Actor module or state.
            reward_funcs: One or more reward functions/models.
            critic_model: Optional independently initialized critic base model.
            critic_state: Optional prebuilt value-head critic state. Mutually
                exclusive with ``critic_model``.
            critic_trainable_selector: Optional exact SpectraX selector. When
                omitted, ``arguments.critic_trainable_mode`` is used.
            rollout_provider: Optional callable producing target-aligned
                multi-turn or segmented batches.
            train_dataset: Prompt-only training dataset.
            eval_dataset: Optional evaluation dataset(s).
            processing_class: Tokenizer/processor.
            reward_processing_classes: Optional reward-model processors.
            data_tokenize_fn: Optional tokenizer override.
        """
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
        """Return the causal LM inside an existing value-head wrapper."""
        if isinstance(module, CausalLMWithValueHead):
            return module.model
        return module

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
        """Create or normalize a value-head critic before base initialization."""
        if critic_state is not None:
            return critic_state

        if critic_model is not None:
            base_critic = critic_model
        else:
            actor_module = actor.model if isinstance(actor, EasyDeLState) else actor
            base_critic = deepcopy_model(cls._unwrap_value_model(actor_module))

        if not hasattr(base_critic, "value_head"):
            base_critic = CausalLMWithValueHead(base_critic, rngs=spx.Rngs(0))
        trainable_selector = selector or build_critic_trainable_selector(arguments.critic_trainable_mode)
        return base_critic.to_state(trainable_selector=trainable_selector)

    def configure_model(self) -> TrainerConfigureModelOutput:
        """Configure independent actor and critic optimizers/schedulers."""
        actor_output = super().configure_model()
        critic_training_steps = int(self.arguments.critic_pretrain_steps)
        if self.max_training_steps is not None:
            critic_training_steps += int(self.max_training_steps) * int(self.arguments.critic_updates_per_actor_update)
        self.critic_tx, self.critic_scheduler = build_critic_optimizer(
            self.arguments,
            critic_training_steps,
        )
        return actor_output

    def _configure_state(self) -> None:
        """Initialize optimizer slots and shard both actor and critic states."""
        if self._resumed_from_checkpoint and self.critic_state.opt_state is not None:
            current_step = self.critic_state.step
            self.critic_state = self.critic_state.replace(
                tx=self.critic_tx,
                step=current_step,
            )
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
        straight_through_emulator = resolve_straight_through_emulator(
            quantization_mode=self.arguments.quantization_mode,
            quantization_group_size=self.arguments.quantization_group_size,
            quantization_bits=self.arguments.quantization_bits,
            tensor_straight_through=self.arguments.tensor_straight_through,
            straight_through_emulator=self.arguments.straight_through_emulator,
        )
        epsilon_low = float(getattr(self.arguments, "dis_epsilon_low", 0.0))
        epsilon_high = float(getattr(self.arguments, "dis_epsilon_high", 0.0))
        entropy_coef = 0.0 if self.arguments.entropy_coef is None else float(self.arguments.entropy_coef)
        actor_static_args = (
            self.actor_algorithm,
            epsilon_low,
            epsilon_high,
            float(self.arguments.cliprange),
            entropy_coef,
            self.arguments.logprob_vocab_chunk_size,
            self.arguments.loss_config,
            self.scheduler,
            self.arguments.step_partition_spec,
            int(self.arguments.gradient_accumulation_steps),
            bool(self.arguments.global_token_normalization),
            True,
            straight_through_emulator,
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
            straight_through_emulator,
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
        critic_static_argnums = tuple(range(2, 9))
        self.sharded_critic_step_function = compile_trainer_step(
            critic_step,
            in_shardings=(self.critic_state_shardings, empty_sharding),
            out_shardings=(self.critic_state_shardings, empty_sharding),
            donate_argnums=(0,),
            static_argnums=critic_static_argnums,
            mesh=self.critic_state.model.mesh,
            schedule=self.arguments.mpmd_scheduler,
            arguments=self.arguments,
        )

        def _score_values(graphtree, graphother, ids, mask, graphdef):
            """Bind a critic state and score all target-aligned values."""
            graphother = jax.tree_util.tree_map(
                lambda value: jax.lax.stop_gradient(value) if hasattr(value, "shape") else value,
                graphother,
            )
            module = spx.bind(graphdef, graphtree.merge(graphother, copy=False))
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
            return score_critic_values(module, ids, mask)

        self.compute_critic_values = compile_trainer_step(
            partial(_score_values, graphdef=self.critic_state.graphdef),
            mesh=self.critic_state.model.mesh,
            static_argnames=("graphdef",),
            in_shardings=(
                self.critic_state.shardings.graphstate,
                self.critic_state.shardings.graphother,
                empty_sharding,
                empty_sharding,
            ),
            out_shardings=empty_sharding,
        )

        def _score_logps(graphtree, graphother, ids, mask, graphdef):
            """Bind a policy state and score all target-aligned log-probabilities."""
            graphother = jax.tree_util.tree_map(
                lambda value: jax.lax.stop_gradient(value) if hasattr(value, "shape") else value,
                graphother,
            )
            module = spx.bind(graphdef, graphtree.merge(graphother, copy=False))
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
            logps, _ = score_actor_tokens(
                module,
                ids,
                mask,
                logprob_vocab_chunk_size=self.arguments.logprob_vocab_chunk_size,
                return_entropy=False,
            )
            return logps

        self.compute_actor_logps_full = compile_trainer_step(
            partial(_score_logps, graphdef=self.model_state.graphdef),
            mesh=mesh,
            static_argnames=("graphdef",),
            in_shardings=(
                self.model_state.shardings.graphstate,
                self.model_state.shardings.graphother,
                empty_sharding,
                empty_sharding,
            ),
            out_shardings=empty_sharding,
        )
        if self.ref_state is None:
            # kl_coef == 0: PPO skips the reference model entirely, so there is
            # nothing to score against (the KL term is already gated below).
            self.compute_reference_logps_full = None
        else:
            self.compute_reference_logps_full = compile_trainer_step(
                partial(_score_logps, graphdef=self.ref_state.graphdef),
                mesh=mesh,
                static_argnames=("graphdef",),
                in_shardings=(
                    self.ref_state.shardings.graphstate,
                    self.ref_state.shardings.graphother,
                    empty_sharding,
                    empty_sharding,
                ),
                out_shardings=empty_sharding,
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
        """Compute GAE while bridging across non-action observation tokens."""
        if bootstrap_value is None:
            bootstrap_value = jnp.zeros_like(rewards[..., 0], dtype=jnp.float32)
        transition_mask = action_mask.astype(jnp.bool_) & ~done_mask.astype(jnp.bool_)
        return skip_observation_gae(
            rewards,
            values,
            action_mask,
            gamma=gamma,
            lam=gae_lambda,
            transition_mask=transition_mask,
            bootstrap_values=bootstrap_value,
        )

    def _policy_lambdas(self, batch: dict[str, jax.Array]) -> jax.Array:
        """Resolve one fixed or length-adaptive lambda per trajectory row."""
        from .._shared.rollout_consistency import match_array_sharding

        action_mask = batch["action_mask"]
        batch_size = int(action_mask.shape[0])
        if self.arguments.policy_gae_mode == "fixed":
            return match_array_sharding(action_mask, np.full((batch_size,), float(self.arguments.lam), dtype=np.float32))

        action_counts = np.asarray(jax.device_get(jnp.sum(action_mask, axis=1)), dtype=np.float32)
        trajectory_ids = batch.get("trajectory_ids")
        if trajectory_ids is not None:
            host_ids = np.asarray(jax.device_get(trajectory_ids)).reshape(-1)
            total_by_trajectory: dict[int, float] = {}
            for trajectory_id, count in zip(host_ids.tolist(), action_counts.tolist(), strict=True):
                total_by_trajectory[int(trajectory_id)] = total_by_trajectory.get(int(trajectory_id), 0.0) + count
            action_counts = np.asarray([total_by_trajectory[int(value)] for value in host_ids], dtype=np.float32)
        return length_adaptive_lambda(
            match_array_sharding(action_mask, action_counts, dtype=jnp.float32),
            alpha=float(self.arguments.length_adaptive_alpha),
        )

    def _transform_policy_advantages(
        self,
        advantages: jax.Array,
        batch: dict[str, jax.Array],
        lambdas: jax.Array,
    ) -> jax.Array:
        """Algorithm hook for post-GAE advantage transformations."""
        del batch, lambdas
        return advantages

    def _prepare_target_batch(
        self,
        batch: dict[str, jax.Array],
    ) -> dict[str, jax.Array]:
        """Score critic values and construct critic plus actor targets."""
        action_mask = batch["action_mask"].astype(jnp.float32)
        done_mask = batch.get("done_mask", jnp.zeros_like(action_mask)).astype(jnp.float32)
        old_values = self.compute_critic_values(
            self.critic_state.graphstate,
            self.critic_state.graphother,
            batch["input_ids"],
            batch["attention_mask"],
        )
        bootstrap_value = batch.get("bootstrap_value")
        policy_lambdas = self._policy_lambdas(batch)
        critic_lambdas: float | jax.Array
        if self.arguments.critic_gae_mode == "match_policy":
            critic_lambdas = policy_lambdas
        else:
            critic_lambdas = float(self.arguments.critic_gae_lambda)
        _, critic_returns = self._skip_observation_gae(
            batch["rewards"],
            old_values,
            action_mask,
            done_mask,
            gamma=float(self.arguments.gamma),
            gae_lambda=critic_lambdas,
            bootstrap_value=bootstrap_value,
        )
        advantages, _ = self._skip_observation_gae(
            batch["rewards"],
            old_values,
            action_mask,
            done_mask,
            gamma=float(self.arguments.gamma),
            gae_lambda=policy_lambdas,
            bootstrap_value=bootstrap_value,
        )
        if self.arguments.whiten_advantages:
            advantages = self._masked_whiten(advantages, action_mask, shift_mean=True) * action_mask
        advantages = self._transform_policy_advantages(advantages, batch, policy_lambdas)
        batch = {
            **batch,
            "action_mask": action_mask,
            "done_mask": done_mask,
            "old_values": old_values,
            "critic_returns": critic_returns,
            "advantages": advantages,
            "num_items_in_batch": jnp.sum(action_mask),
        }
        return batch

    def _adapt_ppo_rollout_batch(
        self,
        ppo_batch: dict[str, jax.Array],
    ) -> dict[str, jax.Array]:
        """Convert the inherited contiguous PPO batch to full-row target masks."""
        from .._shared.rollout_consistency import match_array_sharding

        input_ids = ppo_batch["input_ids"]
        batch_size, sequence_length = input_ids.shape
        completion_mask = ppo_batch["completion_mask"].astype(jnp.float32)
        completion_length = int(completion_mask.shape[1])
        prompt_length = sequence_length - completion_length
        target_length = sequence_length - 1
        start = prompt_length - 1
        action_mask = match_array_sharding(input_ids, np.zeros((batch_size, target_length), dtype=np.float32))
        action_mask = action_mask.at[:, start : start + completion_length].set(completion_mask)
        behavior_logps = jnp.zeros_like(action_mask)
        behavior_logps = behavior_logps.at[:, start : start + completion_length].set(ppo_batch["old_logps"])

        contiguous_advantages = ppo_batch["returns"] - ppo_batch["old_values"]
        critic_lam = getattr(self.arguments, "gae_lambda_critic", None)
        completion_rewards = recover_rewards_from_gae(
            contiguous_advantages,
            ppo_batch["old_values"],
            completion_mask,
            gamma=float(self.arguments.gamma),
            gae_lambda=float(critic_lam if critic_lam is not None else self.arguments.lam),
        )
        rewards = jnp.zeros_like(action_mask)
        rewards = rewards.at[:, start : start + completion_length].set(completion_rewards)
        done_mask = jnp.zeros_like(action_mask)
        lengths = jnp.sum(completion_mask, axis=1).astype(jnp.int32)
        rows = match_array_sharding(input_ids, np.arange(batch_size, dtype=np.int32))
        last_targets = start + jnp.maximum(lengths - 1, 0)
        done_mask = done_mask.at[rows, last_targets].set((lengths > 0).astype(jnp.float32))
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
        self,
        state: EasyDeLState,
        input_ids: jax.Array,
        attention_mask: jax.Array,
        *,
        prompt_length: int | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Score a synchronous rollout with the plain actor and critic.

        Args:
            state: Exact actor snapshot used for generation.
            input_ids: Full prompt-plus-completion token IDs.
            attention_mask: Full attention mask.
            prompt_length: Runtime prompt sequence length. Defaults to
                ``self.arguments.max_prompt_length`` when omitted.

        Returns:
            Completion-aligned actor log-probabilities and critic values.
        """
        logps = self.compute_actor_logps_full(
            state.graphstate,
            state.graphother,
            input_ids,
            attention_mask,
        )
        context = getattr(self, "_online_rollout_context", None)
        if context is not None and getattr(context, "defer_critic", False):
            # Inherited PPO needs values to encode rewards as GAE returns, but
            # _adapt_ppo_rollout_batch inverts that encoding before constructing
            # real targets on the learner thread. Zero baselines are sufficient
            # for this transport and never read concurrently donated critic
            # buffers. The learner scores its current critic exactly once in
            # _prepare_target_batch.
            values = jnp.zeros_like(logps)
        else:
            values = self.compute_critic_values(
                self.critic_state.graphstate,
                self.critic_state.graphother,
                input_ids,
                attention_mask,
            )
        resolved_prompt_len = int(self.arguments.max_prompt_length) if prompt_length is None else int(prompt_length)
        completion_start = resolved_prompt_len - 1
        return logps[:, completion_start:], values[:, completion_start:]

    def _normalize_provider_batch(
        self,
        provider_batch: dict[str, tp.Any] | tp.Sequence[OnlineRLTrajectory],
        *,
        scoring_state: EasyDeLState,
        learner_step: int | None = None,
        is_train: bool = True,
    ) -> dict[str, jax.Array]:
        """Validate and enrich a provider-supplied target-aligned batch.

        Args:
            provider_batch: Full-token or target-aligned rollout arrays.
            scoring_state: Actor snapshot whose log-probabilities are used
                when the provider requests synchronous recomputation.
            learner_step: Optional learner step used for policy-lag accounting.
            is_train: Whether this batch belongs to training or evaluation.

        Returns:
            A target-aligned actor/critic learner batch.
        """
        self._last_provider_policy_lag: float | None = None
        if isinstance(provider_batch, (list, tuple)) and all(
            isinstance(trajectory, OnlineRLTrajectory) for trajectory in provider_batch
        ):
            trajectories = provider_batch
            processing_class = getattr(self, "processing_class", None)
            pad_token_id = getattr(processing_class, "pad_token_id", None)
            if pad_token_id is None and processing_class is not None:
                pad_token_id = getattr(getattr(processing_class, "tokenizer", None), "pad_token_id", None)
            if pad_token_id is None:
                pad_token_id = getattr(self, "padding_value", 0)
            provider_batch = OnlineRLTrajectoryCollator(
                max_length=self.arguments.max_length,
                pad_token_id=0 if pad_token_id is None else int(pad_token_id),
            )(trajectories)
            if all(trajectory.behavior_logps is None for trajectory in trajectories):
                provider_batch.pop("behavior_logps", None)
                provider_batch.pop("target_behavior_logps", None)
        provider_batch = dict(provider_batch)
        rewards_include_kl = bool(provider_batch.pop("rewards_include_kl", False))
        required = ("input_ids", "attention_mask")
        missing = [name for name in required if name not in provider_batch]
        if "action_mask" not in provider_batch and "target_action_mask" not in provider_batch:
            missing.append("action_mask or target_action_mask")
        if missing:
            raise ValueError(f"Rollout provider batch is missing required fields: {missing}.")
        from .._shared.rollout_consistency import match_array_sharding

        has_mesh = getattr(getattr(self, "model", None), "mesh", None) is not None and callable(
            getattr(self, "_all_gather", None)
        )
        normalized: dict[str, jax.Array] = {}
        for key, value in provider_batch.items():
            if value is None:
                continue
            try:
                arr = jnp.asarray(value)
                normalized[key] = self._all_gather(arr) if has_mesh else arr
            except (TypeError, ValueError):
                continue
        input_ids = normalized["input_ids"]
        attention_mask = normalized["attention_mask"]
        if input_ids.ndim != 2:
            raise ValueError(f"`input_ids` must have shape [batch, sequence], got {input_ids.shape}.")
        if attention_mask.shape != input_ids.shape:
            raise ValueError(f"`attention_mask` must have shape {input_ids.shape}, got {attention_mask.shape}.")
        expected_shape = (input_ids.shape[0], input_ids.shape[1] - 1)
        action_mask = normalized.get("target_action_mask", normalized.get("action_mask"))
        if action_mask is None:  # pragma: no cover - guarded above
            raise AssertionError("missing action mask")
        if action_mask.shape == input_ids.shape:
            action_mask = target_aligned_action_mask(action_mask, attention_mask)
        action_mask = action_mask.astype(jnp.float32)
        if action_mask.shape != expected_shape:
            raise ValueError(
                f"`action_mask` must align with input_ids[:, 1:] and have shape {expected_shape}, "
                f"got {action_mask.shape}."
            )
        valid_target_pair = attention_mask[:, :-1].astype(jnp.bool_) & attention_mask[:, 1:].astype(jnp.bool_)
        if np.any(
            np.asarray(
                jax.device_get(action_mask.astype(jnp.bool_) & ~valid_target_pair),
                dtype=np.bool_,
            )
        ):
            raise ValueError("`action_mask` cannot select a target outside the attended causal context.")

        host_action_mask = np.asarray(jax.device_get(action_mask), dtype=np.bool_)
        has_any_action = bool(np.any(host_action_mask))
        behavior_logps = normalized.get("target_behavior_logps", normalized.get("behavior_logps"))
        if behavior_logps is not None:
            if behavior_logps.shape == input_ids.shape:
                behavior_logps = behavior_logps[:, 1:]
            if behavior_logps.shape != expected_shape:
                raise ValueError(f"`behavior_logps` must have shape {expected_shape}, got {behavior_logps.shape}.")
            host_behavior_logps = np.asarray(jax.device_get(behavior_logps))
            # OnlineRLTrajectoryCollator fills absent behavior_logps with NaN; treat
            # all-NaN arrays as absent only when active action tokens exist (0-action
            # provider batches have no tokens to score and should step with zero loss).
            if np.all(np.isnan(host_behavior_logps)):
                if has_any_action:
                    behavior_logps = None
                else:
                    behavior_logps = jnp.zeros_like(action_mask, dtype=jnp.float32)
                    host_behavior_logps = np.zeros(expected_shape, dtype=np.float32)
        if behavior_logps is None:
            if self.arguments.rollout_logprob_source == "engine":
                raise ValueError(
                    "`rollout_logprob_source='engine'` requires token-aligned `behavior_logps` from the provider."
                )
            behavior_logps = self.compute_actor_logps_full(
                scoring_state.graphstate,
                scoring_state.graphother,
                input_ids,
                normalized["attention_mask"],
            )
            if behavior_logps.shape != expected_shape:
                raise ValueError(f"`behavior_logps` must have shape {expected_shape}, got {behavior_logps.shape}.")
            host_behavior_logps = np.asarray(jax.device_get(behavior_logps))
        if has_any_action and not np.all(np.isfinite(host_behavior_logps[host_action_mask])):
            raise ValueError("`behavior_logps` must be finite at every optimized action token.")
        behavior_logps = jnp.where(
            action_mask.astype(jnp.bool_),
            behavior_logps.astype(jnp.float32),
            0.0,
        )

        rewards = normalized.get("target_rewards", normalized.get("rewards"))
        if rewards is None:
            rewards = jnp.zeros_like(action_mask, dtype=jnp.float32)
        elif rewards.shape == input_ids.shape:
            rewards = rewards[:, 1:]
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
        if done_mask is None:
            if transition_mask is not None:
                if transition_mask.shape == input_ids.shape:
                    transition_mask = transition_mask[:, 1:]
                if transition_mask.shape != expected_shape:
                    raise ValueError(f"`transition_mask` must have shape {expected_shape}, got {transition_mask.shape}.")
                done_mask = action_mask * (1.0 - transition_mask.astype(jnp.bool_).astype(jnp.float32))

        segment_ids = normalized.get("target_segment_ids", normalized.get("segment_ids"))
        if segment_ids is not None:
            if segment_ids.shape == input_ids.shape:
                segment_ids = segment_ids[:, 1:]
            if segment_ids.shape == expected_shape:
                host_segments = np.asarray(jax.device_get(segment_ids))
                if np.any(host_segments[host_action_mask] < 0):
                    raise ValueError("Every optimized action token must have a non-negative `segment_id`.")
                row_segment_ids = []
                for row_segments, row_actions in zip(host_segments, host_action_mask, strict=True):
                    action_segments = np.unique(row_segments[row_actions])
                    action_segments = action_segments[action_segments >= 0]
                    if action_segments.size > 1:
                        raise ValueError(
                            "Each provider row may optimize only one segment. Compacted segments use "
                            "different causal contexts and must be returned as separate full-context rows."
                        )
                    row_segment_ids.append(int(action_segments[0]) if action_segments.size else 0)
                segment_ids = jnp.asarray(row_segment_ids, dtype=jnp.int32)
            elif segment_ids.shape == (input_ids.shape[0],):
                segment_ids = segment_ids.astype(jnp.int32)
                if np.any(np.asarray(jax.device_get(segment_ids)) < 0):
                    raise ValueError("Row-level `segment_ids` must be non-negative.")
            else:
                raise ValueError(
                    "`segment_ids` must be target-token aligned with shape "
                    f"{expected_shape} or have one value per provider row; got {segment_ids.shape}."
                )
            normalized["segment_ids"] = segment_ids

        if done_mask is not None:
            if done_mask.shape != expected_shape:
                raise ValueError(f"`done_mask` must have shape {expected_shape}, got {done_mask.shape}.")
            normalized["done_mask"] = done_mask.astype(jnp.float32) * action_mask

        trajectory_ids = normalized.get("trajectory_ids")
        if trajectory_ids is not None:
            trajectory_ids = trajectory_ids.reshape(-1)
            if trajectory_ids.shape != (input_ids.shape[0],):
                raise ValueError(f"`trajectory_ids` must have one value per provider row, got {trajectory_ids.shape}.")
            normalized["trajectory_ids"] = trajectory_ids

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
                stale_by = resolved_learner_version - host_versions
                if np.any(stale_by > int(max_staleness)):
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
            reward_endpoints = np.zeros(expected_shape, dtype=np.bool_)
            for row, row_actions in enumerate(host_action_mask):
                positions = np.flatnonzero(row_actions)
                if positions.size:
                    reward_endpoints[row, positions[-1]] = True
            rewards = rewards + scores[:, None] * match_array_sharding(rewards, reward_endpoints, dtype=jnp.float32)

        host_traj_ids: np.ndarray | None = None
        if "trajectory_ids" in normalized:
            host_traj_ids = np.asarray(jax.device_get(normalized["trajectory_ids"]), dtype=np.int64).reshape(-1)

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
            reference_logps = normalized.get("reference_logps")
            if reference_logps is None:
                reference_logps = self.compute_reference_logps_full(
                    self.ref_state.graphstate,
                    self.ref_state.graphother,
                    input_ids,
                    normalized["attention_mask"],
                )
            elif reference_logps.shape == input_ids.shape:
                reference_logps = reference_logps[:, 1:]
            if reference_logps.shape != expected_shape:
                raise ValueError(f"`reference_logps` must have shape {expected_shape}, got {reference_logps.shape}.")
            host_reference_logps = np.asarray(jax.device_get(reference_logps))
            if not np.all(np.isfinite(host_reference_logps[host_action_mask])):
                raise ValueError("`reference_logps` must be finite at every optimized action token.")
            mask_bool = action_mask.astype(jnp.bool_)
            reference_logps = jnp.where(
                mask_bool,
                reference_logps.astype(jnp.float32),
                0.0,
            )
            log_ref_over_behavior = jnp.where(mask_bool, reference_logps - behavior_logps, 0.0)
            if self.arguments.kl_estimator == "k1":
                kl = -log_ref_over_behavior
            else:
                safe_logr = jnp.clip(log_ref_over_behavior, _MIN_SAFE_LOG_RATIO, _MAX_SAFE_LOG_RATIO)
                kl = jnp.where(mask_bool, jnp.exp(safe_logr) - 1.0 - log_ref_over_behavior, 0.0)
            rewards = rewards - float(self.arguments.kl_coef) * kl * action_mask

        if "done_mask" not in normalized:
            if "bootstrap_value" in normalized:
                # Explicit bootstrap value indicates non-terminal truncation at the last action token;
                # keep done_mask=0 so skip_observation_gae bootstraps from bootstrap_value instead of zeroing it.
                normalized["done_mask"] = jnp.zeros_like(action_mask)
            else:
                last_mask = jnp.zeros_like(action_mask)
                rows = match_array_sharding(action_mask, np.arange(int(action_mask.shape[0]), dtype=np.int32))
                positions = match_array_sharding(action_mask, np.arange(int(action_mask.shape[1]), dtype=np.int32))
                last_indices = jnp.maximum(
                    jnp.max(
                        jnp.where(
                            action_mask.astype(jnp.bool_),
                            positions[None, :],
                            -1,
                        ),
                        axis=1,
                    ),
                    0,
                )
                has_action = jnp.any(action_mask.astype(jnp.bool_), axis=1)
                last_mask = last_mask.at[rows, last_indices].set(has_action.astype(jnp.float32))
                normalized["done_mask"] = last_mask
        if getattr(self.arguments, "whiten_rewards", False):
            rewards = self._masked_whiten(rewards, action_mask, shift_mean=False)
        learner_batch = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "action_mask": action_mask,
            "behavior_logps": behavior_logps,
            "rewards": rewards * action_mask,
            "done_mask": normalized["done_mask"],
        }
        for key in ("bootstrap_value", "trajectory_ids", "segment_ids"):
            if key in normalized:
                learner_batch[key] = normalized[key]
        return self._prepare_target_batch(learner_batch)

    def _log_eyvan_provider_episodes(
        self,
        *,
        host_versions: np.ndarray,
        host_rewards: np.ndarray,
        host_action_mask: np.ndarray,
        host_scores: np.ndarray | None = None,
        host_traj_ids: np.ndarray | None = None,
        learner_version: int | None = None,
        is_train: bool = True,
    ) -> None:
        """Emit per-row Eyvan episode records via :meth:`BaseTrainer.track_provider_episodes`."""
        self.track_provider_episodes(
            host_versions=host_versions,
            host_rewards=host_rewards,
            host_action_mask=host_action_mask,
            host_scores=host_scores,
            host_traj_ids=host_traj_ids,
            learner_version=learner_version,
            is_train=is_train,
        )

    @staticmethod
    def _process_count() -> int:
        """Return the JAX host count without failing on uninitialized CPU-only host stubs."""
        try:
            return int(jax.process_count())
        except Exception:
            return 1

    def _get_online_eval_condition(self) -> threading.Condition:
        """Lazily initialize the condition coordinating mid-epoch eval with rollout workers."""
        cond = getattr(self, "_online_eval_condition", None)
        if cond is None:
            cond = self._online_eval_condition = threading.Condition()
        return cond

    def _apply_randomized_yarn_to_batch(self, batch: tp.Any, step: int) -> tp.Any:
        """Apply randomized YaRN while preserving ``_PreparedOnlineBatch`` metadata."""
        result = super()._apply_randomized_yarn_to_batch(batch, step)
        if isinstance(batch, _PreparedOnlineBatch) and not isinstance(result, _PreparedOnlineBatch):
            return _PreparedOnlineBatch(result, batch.information)
        return result

    @contextmanager
    def _pause_online_rollout_workers(self, *, operation: str) -> tp.Iterator[None]:
        """Serialize eval/preview/benchmark against active async rollout workers."""
        cond = self._get_online_eval_condition()
        timeout = getattr(self.arguments, "rollout_timeout", None)
        with cond:
            self._online_eval_active = int(getattr(self, "_online_eval_active", 0)) + 1
            deadline = None if timeout is None else time.monotonic() + float(timeout)
            try:
                while getattr(self, "_online_running_train_workers", 0) > 0:
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        raise TimeoutError(
                            f"Timed out waiting for active online-RL rollout workers to finish before {operation}."
                        )
                    cond.wait(timeout=remaining)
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
        """Run evaluation cleanly without colliding with active training rollout workers."""
        with self._pause_online_rollout_workers(operation="eval"):
            yield from super().eval(model_state)

    def maybe_generate(
        self,
        state: EasyDeLState,
        step: int,
        metrics: tp.Any = None,
    ) -> None:
        """Gate periodic preview generation against active async rollout workers."""
        args = getattr(self, "arguments", None)
        interval = getattr(args, "generation_interval", None) if args is not None else None
        if interval is None or interval <= 0 or step % interval != 0:
            return
        with self._pause_online_rollout_workers(operation="maybe_generate"):
            super().maybe_generate(state=state, step=step, metrics=metrics)

    def maybe_benchmark(
        self,
        state: EasyDeLState,
        step: int,
    ) -> None:
        """Gate periodic benchmark runs against active async rollout workers."""
        args = getattr(self, "arguments", None)
        interval = getattr(args, "benchmark_interval", None) if args is not None else None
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
        """Collect bounded, completion-ordered batches from a frozen behavior policy.

        The provider may collect independent environment batches concurrently.
        The inherited single-turn collector is serialized because PPO keeps
        mutable generation buffers. Normalization/critic scoring always runs
        on the consuming learner thread. Closing the iterator cancels queued
        work; a timed-out running provider cannot be killed by Python, so its
        snapshot remains alive until it returns.

        Evaluation rollouts (``is_train=False``) execute synchronously directly
        against ``state`` without allocating an extra snapshot or touching
        training worker retirement state. On multi-host meshes
        (``jax.process_count() > 1``) or when ``asynchronous_rollouts=False``,
        training rollouts also execute synchronously on the learner thread to
        avoid concurrent SPMD collective-order deadlocks and prefetching.

        Args:
            state: Current learner state.
            batches: Prompt batches; at most the configured queue/inflight
                bound are requested ahead of the consumer.
            is_train: Whether to collect training or evaluation rollouts.
            learner_state: Optional live-state accessor for epoch lookahead.
                Refresh and staleness checks run on the consuming learner thread.

        Yields:
            Target-aligned learner batches and rollout diagnostics.
        """
        live_state = learner_state or (lambda: state)
        generation_lock = getattr(self, "_online_generation_lock", None)
        if generation_lock is None:
            generation_lock = self._online_generation_lock = threading.Lock()
        context = getattr(self, "_online_rollout_context", None)
        if context is None:
            context = self._online_rollout_context = threading.local()

        def _collect_once(policy: PolicySnapshot[EasyDeLState], payload: dict[str, tp.Any]):
            if self.rollout_provider is not None:
                return self.rollout_provider(trainer=self, state=policy.state, batch=payload, is_train=is_train)
            with generation_lock:
                context.defer_critic = True
                try:
                    return super(OnlineActorCriticTrainer, self)._preprocess_batch_input(
                        state=policy.state, batch=payload, is_train=is_train
                    )
                finally:
                    context.defer_critic = False

        def _unpack_output(output):
            if isinstance(output, tuple) and len(output) == 2 and isinstance(output[1], dict):
                return output
            return output, {}

        def _prepare_output(provider_batch, *, scoring_state: EasyDeLState, learner_step: int):
            self._last_provider_policy_lag = None
            if self.rollout_provider is None:
                return self._adapt_ppo_rollout_batch(provider_batch)
            return self._normalize_provider_batch(
                provider_batch,
                scoring_state=scoring_state,
                learner_step=learner_step,
                is_train=is_train,
            )

        def _resolve_policy_lag(learner_step: int, fallback_policy_version: int) -> float | int:
            provider_lag = getattr(self, "_last_provider_policy_lag", None)
            if self.rollout_provider is not None and provider_lag is not None:
                return float(provider_lag)
            return max(0, int(learner_step) - int(fallback_policy_version))

        if not is_train:
            # Evaluation never donates `state`; run synchronously on `state`
            # directly to avoid doubling snapshot HBM or colliding with
            # training `_online_rollout_idle` / worker retirement.
            for payload in batches:
                eval_state = live_state()
                current_step = int(jax.device_get(eval_state.step))
                policy = PolicySnapshot(version=current_step, state=eval_state)
                started_at = time.monotonic()
                output = _collect_once(policy, payload)
                execution_time = max(0.0, time.monotonic() - started_at)
                provider_batch, information = _unpack_output(output)
                prepared = _prepare_output(provider_batch, scoring_state=eval_state, learner_step=current_step)
                yield (
                    prepared,
                    {
                        **information,
                        "rollout/policy_version": current_step,
                        "rl/policy_lag": _resolve_policy_lag(current_step, current_step),
                        "rollout/queue_time": 0.0,
                        "rollout/execution_time": execution_time,
                    },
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
        process_count = self._process_count()
        async_enabled = requested_async and process_count <= 1
        if requested_async and process_count > 1 and not getattr(self, "_online_multihost_async_warned", False):
            self._online_multihost_async_warned = True
            logger.warning(
                "Disabling concurrent background rollout workers on multi-host mesh "
                "(process_count=%d) to prevent SPMD collective-order deadlocks; "
                "collecting rollouts synchronously on the learner thread.",
                process_count,
            )

        if not async_enabled:
            completed_normally = False
            try:
                for payload in batches:
                    current_step = int(jax.device_get(live_state().step))
                    refresh = (
                        snapshot is None
                        or current_step - snapshot.policy_step >= sync_interval
                        or (max_lag is not None and current_step - snapshot.policy_step > max_lag)
                    )
                    if refresh:
                        if snapshot is not None:
                            snapshot.release()
                        snapshot = OwnedPolicySnapshot.from_training_state(
                            live_state(),
                            policy_step=current_step,
                            cache_scope_key=state.esurge_cache_scope_key,
                        )
                        self._online_rollout_snapshot = snapshot
                    policy = PolicySnapshot(version=snapshot.policy_step, state=snapshot.state)
                    started_at = time.monotonic()
                    output = _collect_once(policy, payload)
                    execution_time = max(0.0, time.monotonic() - started_at)
                    provider_batch, information = _unpack_output(output)
                    prepared = _prepare_output(provider_batch, scoring_state=snapshot.state, learner_step=current_step)
                    yield (
                        prepared,
                        {
                            **information,
                            "rollout/policy_version": snapshot.policy_step,
                            "rl/policy_lag": _resolve_policy_lag(current_step, snapshot.policy_step),
                            "rollout/queue_time": 0.0,
                            "rollout/execution_time": execution_time,
                        },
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

        step_increment = max(int(getattr(self.arguments, "num_ppo_epochs", 1)), 1)

        def snapshot_batch_budget(step: int, snap: OwnedPolicySnapshot, *, after_current: bool = False) -> int:
            if learner_state is None:
                return capacity
            expiry_step = snap.policy_step + sync_interval
            if max_lag is not None:
                expiry_step = min(expiry_step, snap.policy_step + int(max_lag) + 1)
            effective_step = step + step_increment if after_current else step
            remaining_steps = max(0, expiry_step - effective_step)
            if remaining_steps <= 0:
                return 0
            remaining_batches = (remaining_steps + step_increment - 1) // step_increment
            return min(capacity, remaining_batches)

        coordinator = BoundedAsyncRolloutCoordinator(collect, max_workers=workers, max_outstanding=capacity)
        source = iter(batches)
        pending: dict[int, dict[str, tp.Any]] = {}
        retry: deque[dict[str, tp.Any]] = deque()
        exhausted = False
        completed_normally = False
        try:
            while True:
                current_step = int(jax.device_get(live_state().step))
                refresh = (
                    snapshot is None
                    or current_step - snapshot.policy_step >= sync_interval
                    or (max_lag is not None and current_step - snapshot.policy_step > max_lag)
                )
                if refresh:
                    # Cancel queued rollouts before draining running readers so
                    # unstarted work is never executed only to be discarded.
                    if coordinator.outstanding_count:
                        coordinator.cancel_pending()
                        retry.extendleft(reversed(list(pending.values())))
                        while coordinator.outstanding_count:
                            try:
                                coordinator.next_completed(timeout=self.arguments.rollout_timeout)
                            except AsyncRolloutCancelled:
                                pass
                        pending.clear()
                    # Avoid allocating a fresh snapshot if the prompt source is already exhausted.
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
                        live_state(),
                        policy_step=current_step,
                        cache_scope_key=state.esurge_cache_scope_key,
                    )
                    self._online_rollout_snapshot = snapshot
                policy = PolicySnapshot(version=snapshot.policy_step, state=snapshot.state)

                def fill(max_outstanding: int, policy=policy):
                    nonlocal exhausted
                    while (retry or not exhausted) and coordinator.outstanding_count < max_outstanding:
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

                fill(snapshot_batch_budget(current_step, snapshot, after_current=False))
                if not coordinator.outstanding_count:
                    completed_normally = True
                    break
                completion = coordinator.next_completed(timeout=self.arguments.rollout_timeout)
                pending.pop(completion.ticket.submission_id)
                provider_batch, information = _unpack_output(completion.value)
                prepared = _prepare_output(provider_batch, scoring_state=snapshot.state, learner_step=current_step)
                # Refill only up to the remaining batches that can be consumed
                # before the current snapshot expires, avoiding wasted rollouts
                # when weight_sync_steps=1 or at sync boundaries.
                fill(snapshot_batch_budget(current_step, snapshot, after_current=True))
                yield (
                    prepared,
                    {
                        **information,
                        "rollout/policy_version": snapshot.policy_step,
                        "rl/policy_lag": _resolve_policy_lag(current_step, snapshot.policy_step),
                        "rollout/queue_time": completion.queue_time,
                        "rollout/execution_time": completion.execution_time,
                    },
                )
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
        self,
        state: EasyDeLState,
        batch: dict[str, jax.Array],
        is_train: bool,
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        """Consume epoch lookahead, or collect a standalone batch."""
        if is_train and isinstance(batch, _PreparedOnlineBatch):
            return dict(batch), batch.information
        prior_snapshot = getattr(self, "_online_rollout_snapshot", None)
        rollouts = self.collect_rollouts(state, [batch], is_train=is_train)
        try:
            result = next(rollouts)
            # Exhaust the singleton iterator so normal cleanup joins workers.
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
                snapshot = getattr(self, "_online_rollout_snapshot", None)
                if snapshot is not None and snapshot is not prior_snapshot:
                    snapshot.release()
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
        """Feed bounded asynchronous rollouts into the inherited learner loop.

        Only providers/generation run in workers. Snapshot copies, normalization,
        critic scoring and learner updates remain on the learner thread. The
        rollout source owns host lookahead too, avoiding a second prefetch thread
        reading a live state while the compiled update donates it.
        """
        if epoch_start_step is None or epoch_end_step is None:
            epoch_start_step, epoch_end_step = self._get_epoch_step_bounds(epoch)
        self._online_epoch_state = state
        raw_iter = train_iter
        collator = self.data_collator
        prefetch = getattr(self.arguments, "dataloader_prefetch", False)
        has_buckets = getattr(self, "_has_buckets", False)
        pose = self._apply_pose_to_batch
        ryarn = self._apply_randomized_yarn_to_batch
        encoder = self._apply_process_encoder_to_batch
        start_step = int(jax.device_get(state.step))
        end_step = min(self.max_training_steps, epoch_end_step)
        ppo_epochs = max(int(getattr(self.arguments, "num_ppo_epochs", 1)), 1)
        self._online_epoch_end_step = end_step

        def prompts():
            nonlocal raw_iter
            for prompt_step in range(start_step, end_step, ppo_epochs):
                if has_buckets:
                    bucket = self._bucket_rule.select(prompt_step)
                    raw, self._bucket_iters[bucket] = self._get_next_batch(
                        self._bucket_iters[bucket], self._bucket_loaders[bucket]
                    )
                    batch = self._bucket_collators[bucket](raw)
                else:
                    raw, raw_iter = self._get_next_batch(raw_iter, train_dataset)
                    batch = collator(raw) if collator is not None else raw
                yield encoder(ryarn(pose(batch, prompt_step), prompt_step), prompt_step)

        rollouts = self.collect_rollouts(state, prompts(), learner_state=lambda: self._online_epoch_state)
        prepared = (_PreparedOnlineBatch(batch, info) for batch, info in rollouts)
        self.data_collator = lambda batch: (
            batch if isinstance(batch, _PreparedOnlineBatch) or collator is None else collator(batch)
        )
        self.arguments.dataloader_prefetch = False
        self._has_buckets = False
        self._apply_pose_to_batch = lambda batch, step: (
            batch if isinstance(batch, _PreparedOnlineBatch) else pose(batch, step)
        )
        self._apply_randomized_yarn_to_batch = lambda batch, step: (
            batch if isinstance(batch, _PreparedOnlineBatch) else ryarn(batch, step)
        )
        self._apply_process_encoder_to_batch = lambda batch, step: (
            batch if isinstance(batch, _PreparedOnlineBatch) else encoder(batch, step)
        )
        epoch_completed_cleanly = False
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
            epoch_completed_cleanly = error is None
            return updated_state, error, raw_iter
        finally:
            prepared.close()
            rollouts.close()
            if epoch_completed_cleanly and not getattr(self, "_online_rollout_idle", True):
                idle_event = getattr(self, "_online_rollout_idle_event", None)
                if idle_event is not None:
                    idle_event.wait(timeout=self.arguments.rollout_timeout)
            self.data_collator = collator
            self.arguments.dataloader_prefetch = prefetch
            self._has_buckets = has_buckets
            self._apply_pose_to_batch = pose
            self._apply_randomized_yarn_to_batch = ryarn
            self._apply_process_encoder_to_batch = encoder
            self._online_epoch_state = None
            self._online_epoch_end_step = None
            snapshot = getattr(self, "_online_rollout_snapshot", None)
            if snapshot is not None:
                snapshot.release()
                self._online_rollout_snapshot = None

    def _refresh_policy_advantages(self, batch: dict[str, jax.Array]) -> dict[str, jax.Array]:
        """Re-score the updated critic before the actor update."""
        values = self.compute_critic_values(
            self.critic_state.graphstate,
            self.critic_state.graphother,
            batch["input_ids"],
            batch["attention_mask"],
        )
        lambdas = self._policy_lambdas(batch)
        advantages, _ = self._skip_observation_gae(
            batch["rewards"],
            values,
            batch["action_mask"],
            batch["done_mask"],
            gamma=float(self.arguments.gamma),
            gae_lambda=lambdas,
            bootstrap_value=batch.get("bootstrap_value"),
        )
        if self.arguments.whiten_advantages:
            advantages = (
                self._masked_whiten(
                    advantages,
                    batch["action_mask"],
                    shift_mean=True,
                )
                * batch["action_mask"]
            )
        advantages = self._transform_policy_advantages(advantages, batch, lambdas)
        return {**batch, "advantages": advantages}

    def _execute_train_step(
        self,
        state: EasyDeLState,
        batch,
    ) -> tuple[EasyDeLState, LossMetrics, BaseException | None]:
        """Run the per-batch critic updates, refresh advantages, then update actor."""
        if getattr(self, "_online_epoch_state", None) is not None:
            self._online_epoch_state = state
        metrics = LossMetrics()
        try:
            batch, information = self._preprocess_batch_input(
                state=state,
                batch=batch,
                is_train=True,
            )
            critic_updates = int(self.arguments.critic_updates_per_actor_update)
            critic_metrics = LossMetrics()
            for _ in range(critic_updates):
                self.critic_state, critic_metrics = jax.block_until_ready(
                    self.sharded_critic_step_function(
                        self.critic_state,
                        batch,
                        *self._critic_shared_fn_static_args,
                    )
                )
            batch = self._refresh_policy_advantages(batch)

            prev_step = int(jax.device_get(state.step))
            self._last_train_step_prev = prev_step
            epochs_to_run = max(int(self.arguments.num_ppo_epochs), 1)
            limits = [
                limit
                for limit in (
                    getattr(self, "max_training_steps", None),
                    getattr(self, "_online_epoch_end_step", None),
                )
                if limit is not None
            ]
            if limits:
                step_limit = min(int(limit) for limit in limits)
                if prev_step < step_limit:
                    epochs_to_run = min(epochs_to_run, step_limit - prev_step)

            for _ in range(epochs_to_run):
                state, metrics = jax.block_until_ready(
                    self.sharded_training_step_function(
                        state,
                        batch,
                        *self._train_shared_fn_extra_args,
                        *self._train_shared_fn_static_args,
                    )
                )

            combined_metrics: dict[str, tp.Any] = dict(information)
            if critic_metrics.other_metrics is not None:
                combined_metrics.update(critic_metrics.other_metrics)
            if metrics.other_metrics is not None:
                combined_metrics.update(metrics.other_metrics)
            combined_metrics["critic/updates_this_actor_step"] = jnp.asarray(critic_updates)
            combined_metrics["critic/step"] = self.critic_state.step
            metrics = metrics.replace(other_metrics=combined_metrics)
            if getattr(self, "_online_epoch_state", None) is not None:
                self._online_epoch_state = state
            return state, metrics, None
        except (
            KeyboardInterrupt,
            EasyDeLTimerError,
            EasyDeLBreakRequest,
            TypeError,
        ) as run_exception:
            return state, metrics, run_exception
        except Exception as run_exception:
            if self._is_memory_oom_exception(run_exception):
                return state, metrics, self._augment_memory_oom_exception(run_exception)
            raise

    def start_training_hook(self) -> None:
        """Run an optional distinct-batch critic pretraining phase.

        ``critic_pretrain_steps`` counts value updates on separate rollout
        batches while the actor remains frozen. This is intentionally outside
        :meth:`_execute_train_step`: repeating a single first batch would not
        implement value pretraining on the training dataset.
        """
        super().start_training_hook()
        pretrain_steps = int(self.arguments.critic_pretrain_steps)
        if self._critic_pretraining_complete or pretrain_steps == 0:
            self._critic_pretraining_complete = True
            return
        if self.dataloader_train is None:
            raise ValueError("Critic pretraining requires a training dataset.")

        logger.info("Starting %d critic-only value-pretraining steps.", pretrain_steps)
        train_iter = iter(self.dataloader_train)
        data_collator = self.data_collator or (lambda batch: batch)
        self._online_critic_pretrain_active = True
        try:
            for pretrain_step in range(pretrain_steps):
                raw_batch, train_iter = self._get_next_batch(train_iter, self.dataloader_train)
                batch = data_collator(raw_batch)
                prepared, _ = self._preprocess_batch_input(
                    state=self.model_state,
                    batch=batch,
                    is_train=True,
                )
                self.critic_state, metrics = jax.block_until_ready(
                    self.sharded_critic_step_function(
                        self.critic_state,
                        prepared,
                        *self._critic_shared_fn_static_args,
                    )
                )
                if (pretrain_step + 1) % 10 == 0 or pretrain_step + 1 == pretrain_steps:
                    logger.info(
                        "Critic value pretraining: %d/%d, loss=%s.",
                        pretrain_step + 1,
                        pretrain_steps,
                        jax.device_get(metrics.loss),
                    )
            self._critic_pretraining_complete = True
        finally:
            self._online_critic_pretrain_active = False
            close_iter = getattr(train_iter, "close", None)
            if callable(close_iter):
                close_iter()
            snapshot = getattr(self, "_online_rollout_snapshot", None)
            if snapshot is not None and getattr(self, "_online_rollout_idle", True):
                snapshot.release()
                self._online_rollout_snapshot = None

    def _save_state(
        self,
        state: EasyDeLState,
        save_directory: str | None = None,
        *args,
        merge_lora_before_save: bool = False,
        **kwargs,
    ) -> str:
        """Save a paired actor checkpoint plus a nested critic checkpoint."""
        if save_directory is None:
            step = self._get_current_step(state)
            intended_directory = self.arguments._get_save_directory_milestone(step=step, create=False)
        else:
            intended_directory = save_directory
        if jax.process_index() == 0:
            intended_path = ePath(intended_directory)
            intended_path.mkdir(parents=True, exist_ok=True)
            (intended_path / "online_rl_checkpoint.json").write_text(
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
        if self._process_count() > 1:
            from jax.experimental import multihost_utils

            multihost_utils.sync_global_devices("easydel.online_rl.save_state.after_manifest_init")
        directory = super()._save_state(
            state,
            save_directory,
            *args,
            merge_lora_before_save=merge_lora_before_save,
            **kwargs,
        )
        critic_directory = ePath(directory) / "critic"
        self.critic_state.save_state(
            save_directory=critic_directory,
            float_dtype=self.critic_state.model.param_dtype,
            save_optimizer=self.arguments.save_optimizer_state,
            merge_lora_before_save=False,
        )
        if self._process_count() > 1:
            from jax.experimental import multihost_utils

            multihost_utils.sync_global_devices("easydel.online_rl.save_state.before_manifest_complete")
        if jax.process_index() == 0:
            manifest = {
                "format": "easydel-online-actor-critic-v1",
                "actor_step": int(jax.device_get(state.step)),
                "critic_step": int(jax.device_get(self.critic_state.step)),
                "actor_algorithm": self.actor_algorithm,
                "complete": True,
            }
            (ePath(directory) / "online_rl_checkpoint.json").write_text(json.dumps(manifest, indent=2))
        if self._process_count() > 1:
            from jax.experimental import multihost_utils

            multihost_utils.sync_global_devices("easydel.online_rl.save_state.after_manifest_complete")
        return directory

    def _load_auxiliary_states(self, checkpoint_path: str) -> None:
        """Restore ``checkpoint/critic`` into the existing wrapper template.

        ``CausalLMWithValueHead`` deliberately cannot be reconstructed from a
        config alone, so the generic :meth:`EasyDeLState.load_state` path is
        not valid for critics. The saved SpectraX model tree is instead loaded
        into the already constructed critic graph and repartitioned using the
        template's trainable/frozen paths.

        Args:
            checkpoint_path: Paired online-RL checkpoint directory.
        """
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
        actor_metadata_path = ePath(checkpoint_path) / "metadata.json"
        if not actor_metadata_path.exists():
            raise ValueError(f"Online-RL checkpoint {checkpoint_path} has no actor metadata.")
        actor_metadata = json.loads(actor_metadata_path.read_text())
        actor_step = int(actor_metadata.get("step", -1))
        if actor_step != int(manifest["actor_step"]):
            raise ValueError(
                f"Actor checkpoint step {actor_step} does not match paired manifest step {manifest['actor_step']}."
            )

        critic_directory = ePath(checkpoint_path) / "critic"
        if not critic_directory.exists():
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
            # Load directly via AsyncCheckpointManager so resume does not instantiate
            # a one-off Checkpointer and leak its permanent cleanup daemon thread.
            loaded_raw, _ = AsyncCheckpointManager().load_pytree(
                mesh=template_model.mesh,
                path=str(critic_directory),
                prefix="model",
                template=raw_template,
                sharding_rules=template_model.resolve_shardings_regex(),
            )
        else:
            loaded_raw, _ = Checkpointer(
                base_path=str(critic_directory),
                save_interval=None,
                step_policies=[],
            ).load_pytree(
                mesh=template_model.mesh,
                path=str(critic_directory),
                prefix="model",
                discover_latest=False,
                template=raw_template,
                sharding_rules=template_model.resolve_shardings_regex(),
            )
        loaded_full = spx.State(loaded_raw)
        expected_paths = set(full_template.paths())
        loaded_paths = set(loaded_full.paths())
        if loaded_paths != expected_paths:
            missing = sorted(expected_paths - loaded_paths)
            unexpected = sorted(loaded_paths - expected_paths)
            raise ValueError(
                f"Critic checkpoint tree does not match its template; missing={missing[:8]}, "
                f"unexpected={unexpected[:8]}."
            )

        trainable_paths = set(template_state.graphstate.paths())
        trainable_raw: dict[str, dict[str, tp.Any]] = {}
        frozen_raw: dict[str, dict[str, tp.Any]] = {}
        for collection, path, value in loaded_full.items():
            target = trainable_raw if (collection, path) in trainable_paths else frozen_raw
            target.setdefault(collection, {})[path] = value

        loaded = template_state.replace(
            graphstate=spx.State(trainable_raw),
            graphother=spx.State(frozen_raw),
            tx=critic_tx,
            opt_state=None,
        )
        metadata_path = critic_directory / "metadata.json"
        metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        if metadata.get("has_optimizer_state", False):
            loaded = loaded.load_optimizer(
                load_directory=critic_directory,
                tx_template=critic_tx,
                verbose=True,
            )
        else:
            loaded = loaded.replace(
                step=jnp.asarray(int(metadata.get("step", manifest["critic_step"])), dtype=jnp.int32)
            )
        critic_step = int(jax.device_get(loaded.step))
        if critic_step != int(manifest["critic_step"]):
            raise ValueError(
                f"Critic checkpoint step {critic_step} does not match paired manifest step {manifest['critic_step']}."
            )
        self.critic_state = loaded
        self._critic_pretraining_complete = critic_step >= int(self.arguments.critic_pretrain_steps)


__all__ = ("OnlineActorCriticTrainer", "RolloutProvider")
