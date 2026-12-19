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

"""Proximal Policy Optimization (PPO) trainer for RLHF."""

from __future__ import annotations

import typing as tp
from functools import partial

import jax
import numpy as np
import spectrax as spx
from jax import numpy as jnp
from transformers import AutoTokenizer

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.errors import EasyDeLBreakRequest, EasyDeLTimerError
from easydel.infra.loss_utils import LossMetrics
from easydel.infra.sharding import replicated_named_sharding
from easydel.infra.utils import ProcessingClassType
from easydel.utils import Registry
from easydel.utils.helpers import capture_time, get_logger  # pyright: ignore[reportPrivateLocalImportUsage]

from .._policy_gradient_base import (
    PolicyGradientTrainer,
    RewardFunc,
    bind_stopped_module,
    compute_masked_kl_penalty,
    compute_masked_whiten,
    constrain_scorer_inputs,
    extract_last_hidden_state,
    run_scoring_forward,
    score_completion_logps_and_entropies,
)
from .._shared import copy_frozen_policy
from ..metrics import _host_mean_float, _host_scalar_float
from ..model_loading import reject_string_model_id
from ..trainer.trainer import Trainer  # noqa: F401
from ..trainer_protocol import TrainerConfigureFunctionOutput
from ..training_utils import compile_trainer_step
from ._fn import compute_gae, length_adaptive_gae_lambda, ppo_step
from .modeling_value_head import CausalLMWithValueHead
from .ppo_config import PPOConfig

if tp.TYPE_CHECKING:
    from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]

    from easydel.data.core.protocols import ShardedDataSource

logger = get_logger(__name__)


def _materialize_like_rollout(host: np.ndarray, template: jax.Array | np.ndarray) -> jax.Array:
    """Place a host mask array onto ``template``'s global replicated mesh sharding when present."""
    mesh = getattr(getattr(template, "sharding", None), "mesh", None)
    if mesh is not None and not getattr(mesh, "empty", False):
        return jax.make_array_from_callback(host.shape, replicated_named_sharding(mesh), lambda index: host[index])
    return jnp.asarray(host)


def _ppo_rollout_masks(
    completion_ids: jax.Array,
    rollout_mask: jax.Array | None,
    eos_ids: jax.Array | tp.Sequence[int],
    finish_reasons: list[str | None],
) -> tuple[jax.Array, jax.Array]:
    """Keep generated tokens through the first active stop, excluding EOS-valued padding."""
    comp_np = np.asarray(jax.device_get(completion_ids))
    active_np = (
        np.ones(comp_np.shape, dtype=bool) if rollout_mask is None else np.asarray(jax.device_get(rollout_mask)) > 0
    )
    eos_np = np.asarray(jax.device_get(eos_ids), dtype=comp_np.dtype).reshape(-1)
    stops_np = active_np & np.isin(comp_np, eos_np) if eos_np.size > 0 else np.zeros(comp_np.shape, dtype=bool)
    engine_stop_np = np.asarray([reason == "stop" for reason in finish_reasons], dtype=bool)
    length_limit_np = np.asarray([reason == "length" for reason in finish_reasons], dtype=bool)
    ended_np = (np.any(stops_np, axis=1) | engine_stop_np) & ~length_limit_np & np.any(active_np, axis=1)
    prev_stops = np.cumsum(stops_np.astype(np.int32), axis=1) - stops_np.astype(np.int32)
    mask_np = (active_np & (prev_stops == 0)).astype(np.int32)
    return _materialize_like_rollout(mask_np, completion_ids), _materialize_like_rollout(ended_np, completion_ids)


@Registry.register("trainer", "ppo")
class PPOTrainer(PolicyGradientTrainer):
    """Proximal Policy Optimization trainer for online RLHF."""

    requires_value_head: tp.ClassVar[bool] = True
    config_class: tp.ClassVar[type[PPOConfig]] = PPOConfig
    arguments: PPOConfig

    def __init__(
        self,
        arguments: PPOConfig,
        model: EasyDeLBaseModule | EasyDeLState | None,
        reward_funcs: RewardFunc | list[RewardFunc] | None,
        train_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        eval_dataset: Dataset | IterableDataset | ShardedDataSource | dict[str, Dataset] | None = None,
        processing_class: ProcessingClassType | None = None,
        reward_processing_classes: ProcessingClassType | None = None,
        data_tokenize_fn: tp.Callable | None = None,
    ):
        """Initialize PPO trainer with value-head wrapping, reference model, and rewards."""
        if arguments is None:
            raise ValueError("PPOTrainer requires `arguments`.")
        if not isinstance(arguments, self.config_class):
            raise TypeError(
                f"{type(self).__name__} requires {self.config_class.__name__}, got {type(arguments).__name__}."
            )
        self.arguments = arguments
        model = self._resolve_policy_model(model, arguments)

        if isinstance(model, EasyDeLState):
            module = model.model
            if self.requires_value_head and not hasattr(module, "value_head"):
                model = CausalLMWithValueHead(module, rngs=spx.Rngs(0)).to_state(
                    trainable_selector=arguments.trainable_selector
                )
        else:
            if self.requires_value_head and not hasattr(model, "value_head"):
                model = CausalLMWithValueHead(model, rngs=spx.Rngs(0))
            model = model.to_state(trainable_selector=arguments.trainable_selector)

        self.ref_state = copy_frozen_policy(model) if float(arguments.kl_coef) != 0.0 else None

        if processing_class is None:
            processing_class = AutoTokenizer.from_pretrained(model.model.config._name_or_path, padding_side="left")
        self.processing_class = processing_class
        self.padding_value = self._resolve_padding_value(self.processing_class)

        if reward_funcs is None:
            raise ValueError("`reward_funcs` must be provided for PPO training.")
        (
            self.reward_funcs,
            self.reward_processing_classes,
            self.reward_weights,
            self.reward_func_names,
        ) = self._prepare_reward_functions(
            reward_funcs,
            reward_processing_classes,
            mesh=getattr(getattr(model, "model", None), "mesh", None),
            arguments=arguments,
            compile_reward_apply_fn=False,
            disable_dropout=False,
            broadcast_single_processor=False,
            state_cls=EasyDeLState,
            replicated_sharding_fn=replicated_named_sharding,
            asarray_fn=jnp.asarray,
        )
        self.num_generations = arguments.num_generations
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

    @staticmethod
    def _resolve_policy_model(
        model: EasyDeLBaseModule | EasyDeLState | None, arguments: PPOConfig
    ) -> EasyDeLBaseModule | EasyDeLState:
        if model is None:
            raise ValueError("`model` must be provided for PPO training.")
        if isinstance(model, str):
            reject_string_model_id(model, role="policy model")
        return model

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Build and JIT-compile PPO train/eval steps plus reference & rollout scorers."""
        mesh = self.model.mesh
        empty_sharding = replicated_named_sharding(mesh)
        ste = self._resolve_ste()
        prompt_length = int(self.arguments.max_prompt_length)
        entropy_coef = 0.0 if self.arguments.entropy_coef is None else float(self.arguments.entropy_coef)
        common_head = (
            prompt_length,
            float(self.arguments.cliprange),
            float(self.arguments.vf_coef),
            float(self.arguments.cliprange_value),
            entropy_coef,
            self.arguments.logprob_vocab_chunk_size,
            self.arguments.loss_config,
            self.scheduler,
            self.arguments.step_partition_spec,
        )
        vapo_tail = self._vapo_static_args()
        self._train_shared_fn_static_args = (
            *common_head,
            self.arguments.gradient_accumulation_steps,
            True,
            ste,
            *vapo_tail,
        )
        self._eval_shared_fn_static_args = (*common_head, 1, False, ste, *vapo_tail)
        static_argnums = tuple(range(2, 2 + len(self._train_shared_fn_static_args)))

        self._runtime_trace("train.compile_wrapper.begin")
        sharded_training_step_function = compile_trainer_step(
            ppo_step,
            in_shardings=(self.state_shardings, empty_sharding),
            out_shardings=(self.state_shardings, empty_sharding),
            donate_argnums=(0,),
            static_argnums=static_argnums,
            mesh=mesh,
            schedule=self.arguments.mpmd_scheduler,
            arguments=self.arguments,
        )
        self._runtime_trace("train.compile_wrapper.end")

        self._runtime_trace("eval.compile_wrapper.begin")
        sharded_evaluation_step_function = compile_trainer_step(
            ppo_step,
            in_shardings=(self.eval_state_shardings, empty_sharding),
            out_shardings=empty_sharding,
            static_argnums=static_argnums,
            mesh=mesh,
            schedule=self.arguments.mpmd_scheduler,
            arguments=self.arguments,
        )
        self._runtime_trace("eval.compile_wrapper.end")

        def _score_logps(graphtree, graphother, ids, mask, graphdef, *, with_values: bool):
            apply = bind_stopped_module(graphdef, graphtree, graphother)
            with apply.mesh:
                ids, mask = constrain_scorer_inputs(apply, ids, mask, self.arguments.step_partition_spec)
                outputs, targets, lmhead_chunksize = run_scoring_forward(
                    apply, ids, mask, prompt_length, allow_headless=True, need_hidden_states=with_values
                )
                hidden_states = extract_last_hidden_state(outputs, context="value outputs") if with_values else None
                token_logps, _, _ = score_completion_logps_and_entropies(
                    apply,
                    outputs,
                    lmhead_chunksize,
                    targets,
                    start_idx=prompt_length - 1,
                    vocab_chunk_size=self.arguments.logprob_vocab_chunk_size,
                    return_entropy=False,
                    context="PPO scoring",
                )
                if not with_values:
                    return token_logps
                values = apply.value_head(hidden_states).squeeze(-1)[:, prompt_length - 1 : -1]
                return token_logps, values

        self.compute_refmodel_logps = (
            None
            if self.ref_state is None
            else self._compile_sharded_scorer(
                partial(_score_logps, with_values=False),
                graphdef=self.ref_state.graphdef,
                state_shardings=self.ref_state.shardings,
                mesh=mesh,
                num_outputs=1,
            )
        )
        self.compute_rollout_logps_values = self._compile_sharded_scorer(
            partial(_score_logps, with_values=True),
            graphdef=self.model_state.graphdef,
            state_shardings=self.model_state.shardings,
            mesh=mesh,
            num_outputs=2,
        )
        self.arguments.ensure_checkpoint_path()
        return TrainerConfigureFunctionOutput(
            sharded_training_step_function=sharded_training_step_function,
            sharded_evaluation_step_function=sharded_evaluation_step_function,
            mesh=mesh,
            checkpoint_manager=self.arguments.get_streaming_checkpointer(),
        )

    def _optimizer_steps_per_rollout(self) -> int:
        return max(1, int(self.arguments.num_ppo_epochs))

    def _should_run_evaluation(self, current_step: int) -> bool:
        eval_steps = self.arguments.evaluation_steps
        if eval_steps is None or eval_steps <= 0 or current_step <= 0:
            return False
        prev_step = getattr(self, "_last_train_step_prev", None)
        if prev_step is not None and current_step > prev_step:
            return (current_step // eval_steps) > (prev_step // eval_steps)
        return (current_step % eval_steps) == 0

    def _save_checkpoint_for_step(
        self, state: EasyDeLState, *, step: int, force: bool = False, merge_lora_before_save: bool = False
    ) -> str | None:
        if not force:
            save_steps = getattr(self.arguments, "save_steps", None)
            prev_step = getattr(self, "_last_train_step_prev", None)
            if (
                save_steps is not None
                and save_steps > 0
                and step > 0
                and prev_step is not None
                and step > prev_step
                and (step % save_steps) != 0
                and (step // save_steps) > (prev_step // save_steps)
            ):
                force = True
        return super()._save_checkpoint_for_step(
            state=state, step=step, force=force, merge_lora_before_save=merge_lora_before_save
        )

    def _execute_train_step(self, state: EasyDeLState, batch) -> tuple[EasyDeLState, LossMetrics, BaseException | None]:
        if self.arguments.num_ppo_epochs == 1:
            self._last_train_step_prev = int(jax.device_get(state.step))
            return super()._execute_train_step(state=state, batch=batch)
        return self._run_ppo_epochs(state=state, batch=batch, informations=None)

    def _execute_preprocessed_train_step(
        self, state: EasyDeLState, batch: dict[str, jax.Array], informations: dict[str, float | int | str]
    ) -> tuple[EasyDeLState, LossMetrics, BaseException | None]:
        return self._run_ppo_epochs(state=state, batch=batch, informations=informations)

    def _run_ppo_epochs(
        self, state: EasyDeLState, batch, informations: dict[str, tp.Any] | None
    ) -> tuple[EasyDeLState, LossMetrics, BaseException | None]:
        """Replay one rollout batch for ``num_ppo_epochs`` compiled PPO updates."""
        if self.pruning_module is not None:
            state = state.replace(graphstate=self.pruning_module.pre_forward_update(state.graphstate, state.opt_state))
        metrics = LossMetrics()
        try:
            if informations is None:
                self._runtime_trace("execute_train_step.preprocess.begin", batch=self._runtime_batch_summary(batch))
                batch, informations = self._preprocess_batch_input(state=state, batch=batch, is_train=True)
                self._runtime_trace(
                    "execute_train_step.preprocess.end",
                    batch=self._runtime_batch_summary(batch),
                    information_keys=tuple(informations.keys()) if isinstance(informations, dict) else None,
                )
            informations = dict(informations)
            prev_step = int(jax.device_get(state.step))
            self._last_train_step_prev = prev_step
            epochs = max(int(self.arguments.num_ppo_epochs), 1)
            max_steps = getattr(self, "max_training_steps", None)
            if max_steps is not None and prev_step < int(max_steps):
                epochs = min(epochs, int(max_steps) - prev_step)

            for ppo_epoch in range(epochs):
                self._runtime_trace("execute_train_step.compiled_call.begin", ppo_epoch=ppo_epoch)
                state, metrics = jax.block_until_ready(
                    self.sharded_training_step_function(
                        state, batch, *self._train_shared_fn_extra_args, *self._train_shared_fn_static_args
                    )
                )
                self._runtime_trace(
                    "execute_train_step.compiled_call.end",
                    step=int(jax.device_get(state.step)),
                    metrics_type=type(metrics).__name__,
                    ppo_epoch=ppo_epoch,
                )
            if informations:
                if metrics.other_metrics is not None:
                    informations.update(metrics.other_metrics)
                metrics = metrics.replace(other_metrics=informations)
            if self.pruning_module is not None:
                state = state.replace(
                    graphstate=self.pruning_module.post_gradient_update(state.graphstate, state.opt_state)
                )
            return state, metrics, None
        except (KeyboardInterrupt, EasyDeLTimerError, EasyDeLBreakRequest, TypeError) as exc:
            self._runtime_trace("execute_train_step.control_exception", exc_type=type(exc).__name__, exc=str(exc))
            return state, metrics, exc
        except Exception as exc:
            self._runtime_trace("execute_train_step.exception", exc_type=type(exc).__name__, exc=str(exc))
            if self._is_memory_oom_exception(exc):
                annotated = self._augment_memory_oom_exception(exc)
                logger.error(str(annotated))
                return state, metrics, annotated
            raise

    def _masked_whiten(self, x: jax.Array, mask: jax.Array, *, shift_mean: bool) -> jax.Array:
        return compute_masked_whiten(x, mask, shift_mean=shift_mean)

    def _compute_gae(
        self, rewards: jax.Array, values: jax.Array, mask: jax.Array, lam: float | jax.Array | None = None
    ) -> tuple[jax.Array, jax.Array]:
        return compute_gae(
            rewards,
            values,
            mask,
            gamma=float(self.arguments.gamma),
            lam=float(self.arguments.lam) if lam is None else lam,
        )

    def _compute_advantages_and_returns(
        self, rewards: jax.Array, values: jax.Array, mask: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        lam = float(self.arguments.lam)
        policy_lam: float | jax.Array = (
            length_adaptive_gae_lambda(
                jnp.sum(mask.astype(jnp.float32), axis=1), alpha=float(self.arguments.length_adaptive_gae_alpha)
            )
            if self.arguments.length_adaptive_gae
            else lam
        )
        advantages, returns = self._compute_gae(rewards, values, mask, lam=policy_lam)
        critic_lam = lam if self.arguments.gae_lambda_critic is None else float(self.arguments.gae_lambda_critic)
        if self.arguments.length_adaptive_gae or critic_lam != lam:
            _, returns = self._compute_gae(rewards, values, mask, lam=critic_lam)
        return advantages, returns, jnp.broadcast_to(jnp.asarray(policy_lam, dtype=jnp.float32), (rewards.shape[0],))

    def _vapo_static_args(self) -> tuple[float | None, bool, float, int]:
        ch = self.arguments.cliprange_high
        return (
            None if ch is None else float(ch),
            bool(self.arguments.token_level_loss),
            float(self.arguments.positive_nll_coef),
            int(self.arguments.value_pretrain_steps),
        )

    def _score_rollout_policy_and_values(
        self, state: EasyDeLState, input_ids: jax.Array, attention_mask: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return self.compute_rollout_logps_values(state.graphstate, state.graphother, input_ids, attention_mask)

    def _preprocess_batch_input(
        self, state: EasyDeLState, batch: dict[str, jax.Array], is_train: bool
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        """Roll out a PPO batch: generate, score rewards, compute KL + GAE, and gather."""
        batch = self._apply_user_data_collator(batch)
        reward_sidechannels = self._extract_reward_batch_sidechannels(batch)
        batch = self._purify_batch(batch)
        reward_batch = {**batch, **reward_sidechannels} if reward_sidechannels else batch

        with capture_time() as preprocessing_time_fn:
            prompt_ids, prompt_mask = batch["input_ids"], batch["attention_mask"]
            with capture_time() as generation_time_fn:
                results = self.rollout(
                    input_ids=prompt_ids,
                    attention_mask=prompt_mask,
                    state=state,
                    apply_chat_template=False,
                    shard_inputs=False,
                    all_gather=False,
                )
                input_ids, prompt_ids, prompt_mask = results.sequences, results.prompt_ids, results.prompt_mask
                completion_ids, completion_prompts = results.completion_ids, results.completion_prompts
            generation_time = generation_time_fn()

            stop_ids = list(self._eos_token_id)
            if self.arguments.stop_token_id is not None:
                stop_ids.append(self.arguments.stop_token_id)
            finish_reasons = self._coerce_generation_metadata_list(
                getattr(results, "finish_reason", None), target_len=int(completion_ids.shape[0])
            )
            completion_mask, ended = _ppo_rollout_masks(
                completion_ids, getattr(results, "completion_mask", None), stop_ids, finish_reasons
            )
            if self.arguments.mask_truncated_completions:
                completion_mask = completion_mask * ended[:, None].astype(completion_mask.dtype)

            gen_factor = max(completion_ids.shape[0] // max(prompt_mask.shape[0], 1), 1)
            attention_mask = jnp.concatenate([prompt_mask.repeat(gen_factor, 0), completion_mask], axis=1)

            if self.ref_state is None:
                ref_per_token_logps, ref_logps_time = None, 0.0
            else:
                with capture_time() as ref_t:
                    ref_per_token_logps = self.compute_refmodel_logps(
                        self.ref_state.graphstate, self.ref_state.graphother, input_ids, attention_mask
                    )
                ref_logps_time = ref_t()

            with capture_time() as rollout_t:
                old_logps, old_values = self._score_rollout_policy_and_values(state, input_ids, attention_mask)
            rollout_stats_time = rollout_t()

            decoded = self._decode_and_structure_completions(
                results,
                completion_ids,
                completion_mask,
                is_train=is_train,
                completion_prompts=completion_prompts,
                verify_prompt_is_list=True,
            )
            reward_batch = self._completion_aligned_reward_batch(
                reward_batch,
                reward_sidechannels,
                prompt_count=prompt_ids.shape[0],
                completion_count=completion_ids.shape[0],
            )
            with capture_time() as rewarding_t:
                rewards_per_func = self._score_reward_functions(
                    decoded,
                    reward_batch=reward_batch,
                    completion_prompts=completion_prompts,
                    completion_count=int(completion_ids.shape[0]),
                    reward_max_length=self.arguments.max_length,
                )
            rewarding_time = rewarding_t()
            log_completion_length = jnp.sum(completion_mask, axis=1)

            g = self._all_gather_dict(
                {
                    "prompt_ids": prompt_ids,
                    "prompt_mask": prompt_mask,
                    "completion_ids": completion_ids,
                    "completion_mask": completion_mask,
                    "ended": ended,
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "old_logps": old_logps,
                    "old_values": old_values,
                    "ref_per_token_logps": ref_per_token_logps,
                    "rewards_per_func": rewards_per_func,
                }
            )
            completion_mask, ended, input_ids, attention_mask = (
                g["completion_mask"],
                g["ended"],
                g["input_ids"],
                g["attention_mask"],
            )
            old_logps, old_values, ref_per_token_logps, rewards_per_func = (
                g["old_logps"],
                g["old_values"],
                g["ref_per_token_logps"],
                g["rewards_per_func"],
            )

            scores = jnp.nansum(rewards_per_func * self.reward_weights[None, :], axis=1)
            if self.arguments.missing_eos_penalty is not None:
                scores = scores - (~ended).astype(scores.dtype) * float(self.arguments.missing_eos_penalty)

            mask_bool = completion_mask.astype(jnp.bool_)
            old_logps = jnp.where(mask_bool, old_logps.astype(jnp.float32), 0.0)
            old_values = jnp.where(mask_bool, old_values.astype(jnp.float32), 0.0)
            kl = (
                jnp.zeros_like(old_logps)
                if ref_per_token_logps is None
                else compute_masked_kl_penalty(
                    ref_per_token_logps, old_logps, mask_bool, kl_estimator=self.arguments.kl_estimator
                )
            )
            rewards = -float(self.arguments.kl_coef) * kl
            last_idx = jnp.max(jnp.where(mask_bool, jnp.arange(completion_mask.shape[1]), 0), axis=1)
            rewards = (
                rewards.at[jnp.arange(rewards.shape[0]), last_idx].add(scores.astype(rewards.dtype)) * completion_mask
            )
            if self.arguments.whiten_rewards:
                rewards = self._masked_whiten(rewards, completion_mask, shift_mean=False) * completion_mask

            advantages, returns, policy_lambdas = self._compute_advantages_and_returns(
                rewards, old_values, completion_mask
            )
            if self.arguments.whiten_advantages:
                advantages = self._masked_whiten(advantages, completion_mask, shift_mean=True) * completion_mask

            vapo_batch: dict[str, jax.Array] = {}
            if self.arguments.token_level_loss:
                vapo_batch["num_items_in_batch"] = jnp.sum(completion_mask.astype(jnp.float32))
            if self.arguments.positive_nll_coef > 0.0:
                pos_mask = (scores > float(self.arguments.positive_reward_threshold)).astype(jnp.float32)
                vapo_batch["positive_mask"] = pos_mask
                vapo_batch["num_positive_tokens"] = jnp.sum(completion_mask.astype(jnp.float32) * pos_mask[:, None])
        preprocessing_time = preprocessing_time_fn()

        token_count = jnp.maximum(jnp.sum(completion_mask), 1.0)
        scores_np = np.asarray(jax.device_get(scores), dtype=np.float32).reshape(-1)
        finite_scores = scores_np[np.isfinite(scores_np)]
        truncated_flags = np.asarray(jax.device_get(~ended), dtype=bool).tolist()
        metrics_dict: dict[str, float | int | str] = {
            "score_mean": _host_scalar_float(jnp.nanmean(scores)),
            "reward_mean": _host_scalar_float(jnp.sum(rewards) / token_count),
            "mean_kl": _host_scalar_float(jnp.sum(kl * completion_mask) / token_count),
            "completion_length": _host_mean_float(jnp.sum(completion_mask, axis=1)),
            "rewarding_time": rewarding_time,
            "rollout_stats_time": rollout_stats_time,
            "ref_logps_time": ref_logps_time,
            "generation_time": generation_time,
            "preprocessing_time": preprocessing_time,
            "rl/pass_rate": float(np.mean(finite_scores > 0.0)) if finite_scores.size > 0 else 0.0,
            "rl/truncation_rate": float(np.mean(truncated_flags)) if truncated_flags else 0.0,
        }
        if self.arguments.length_adaptive_gae:
            metrics_dict["policy_gae_lambda_mean"] = _host_scalar_float(jnp.mean(policy_lambdas))
        if "positive_mask" in vapo_batch:
            metrics_dict["positive_fraction"] = _host_scalar_float(jnp.mean(vapo_batch["positive_mask"]))
        for i, name in enumerate(self.reward_func_names):
            metrics_dict[name] = _host_scalar_float(jnp.nanmean(rewards_per_func[:, i]))

        cur_step = int(jax.device_get(state.step))
        if getattr(self.arguments, "eyvan_tracking_enabled", False):
            self._log_eyvan_ppo_rl_metrics(
                cur_step=cur_step,
                prompts=completion_prompts,
                completions=decoded.texts,
                scores=scores,
                rewards_per_func=rewards_per_func,
                reward_weights=self.reward_weights,
                advantages=advantages,
                kl=kl,
                old_values=old_values,
                completion_mask=completion_mask,
                truncated_flags=truncated_flags,
                generation_factor=gen_factor,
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
        return (
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "completion_mask": completion_mask,
                "old_logps": old_logps,
                "old_values": old_values,
                "advantages": advantages,
                "returns": returns,
                **vapo_batch,
            },
            metrics_dict,
        )

    def _log_eyvan_ppo_rl_metrics(
        self, *, cur_step: int, scores, old_values, reward_weights=None, **kwargs: tp.Any
    ) -> None:
        self.track_rl_batch(
            step=cur_step,
            rewards=scores,
            values=old_values,
            reward_func_names=getattr(self, "reward_func_names", ()),
            reward_weights=reward_weights if reward_weights is not None else getattr(self, "reward_weights", None),
            policy_version=getattr(self, "_async_rollout_policy_version", None),
            reward_dist_key="rl/score_dist",
            **kwargs,
        )
