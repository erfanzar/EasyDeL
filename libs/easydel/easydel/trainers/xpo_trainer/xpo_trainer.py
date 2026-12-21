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
"""Exploratory Preference Optimization (XPO) trainer."""

from __future__ import annotations

import collections.abc
import sys
import typing as tp

import jax
import numpy as np
from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.sharding import replicated_named_sharding
from easydel.infra.utils import ProcessingClassType
from easydel.utils import Registry
from easydel.utils.helpers import capture_time

from .._preference_base import (
    OnlinePreferenceMixin,
    compile_preference_step_pair,
    ensure_model_state,
    resolve_ref_eval_extra_args,
    resolve_ste,
)
from .._shared import copy_frozen_policy, drop_optimizer_state
from .._shared.preference_forward_helpers import require_scored_pairs
from ..group_relative_policy_optimization.grpo_trainer import GRPOTrainer
from ..metrics import _host_mean_float
from ..trainer_protocol import TrainerConfigureFunctionOutput
from ..training_utils import compile_trainer_step, resolve_straight_through_emulator
from ._fn import xpo_step
from .xpo_config import XPOConfig


def _ensure_state(
    model: EasyDeLBaseModule | EasyDeLState | None, *, trainable_selector: tp.Any = "parameters"
) -> EasyDeLState | None:
    return ensure_model_state(model, trainable_selector=trainable_selector, state_cls=EasyDeLState)


@Registry.register("trainer", "xpo")
class XPOTrainer(OnlinePreferenceMixin, GRPOTrainer):
    """Online Exploratory Preference Optimization trainer."""

    arguments: XPOConfig

    def __init__(
        self,
        arguments: XPOConfig,
        model: EasyDeLBaseModule | EasyDeLState,
        reward_funcs: collections.abc.Sequence[tp.Callable] | tp.Callable,
        *,
        reference_model: EasyDeLBaseModule | EasyDeLState | None = None,
        train_dataset: Dataset | IterableDataset | None = None,
        eval_dataset: Dataset | dict[str, Dataset] | IterableDataset | None = None,
        processing_class: ProcessingClassType,
        reward_processing_classes: ProcessingClassType | list[ProcessingClassType] | None = None,
    ):
        """Initialize the XPO trainer."""
        self._provided_reference_state = _ensure_state(reference_model, trainable_selector=arguments.trainable_selector)
        self._beta_schedule, self._alpha_schedule = arguments.beta, arguments.alpha
        if arguments.loss_type not in ("sigmoid", "ipo"):
            raise ValueError(f"Unsupported XPO `loss_type`: {arguments.loss_type!r}. Expected 'sigmoid' or 'ipo'.")
        self.loss_type_id = 0 if arguments.loss_type == "sigmoid" else 1
        self._current_step = 0
        self._eval_ref_graphdef = None
        reward_funcs = self._normalize_single_reward_func(reward_funcs, "XPOTrainer", allow_none=True)
        super().__init__(
            arguments=arguments,
            model=model,
            reward_funcs=reward_funcs,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            reward_processing_classes=reward_processing_classes,
        )
        self._provided_reference_state = None
        self._sync_current_step(getattr(self, "model_state", None))

    def _create_reference_state(self, model: EasyDeLState) -> EasyDeLState:
        if self._provided_reference_state is not None:
            return self._share_esurge_cache_scope_if_compatible(
                drop_optimizer_state(self._provided_reference_state), primary_state=model
            )
        return copy_frozen_policy(model)

    def _configure_eval_config_override(self):
        super()._configure_eval_config_override()
        self._configure_online_ref_eval_override()

    def _current_beta_value(self) -> float:
        return self._schedule_value(self._beta_schedule, 0.1)

    def _current_alpha_value(self) -> float:
        return self._schedule_value(self._alpha_schedule, 1e-5)

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Compile XPO training and evaluation step functions."""
        mod = sys.modules[__name__]
        empty_sharding = replicated_named_sharding(self.model.mesh)
        args = self.arguments
        ste = resolve_ste(args, module=mod)
        shared = (args.logprob_vocab_chunk_size, args.loss_config, self.scheduler, args.step_partition_spec)
        self._train_shared_fn_static_args = (*shared, args.gradient_accumulation_steps, True, ste)
        self._eval_shared_fn_static_args = (*shared, 1, False, ste)
        eval_ref_state = self._eval_shared_fn_extra_args[0]
        return compile_preference_step_pair(
            self,
            train_fn=xpo_step,
            eval_fn=xpo_step,
            train_in_shardings=(self.state_shardings, empty_sharding, self.ref_state.shardings),
            eval_in_shardings=(self.eval_state_shardings, empty_sharding, eval_ref_state.shardings),
            train_static_argnums=tuple(range(3, 10)),
            eval_static_argnums=tuple(range(3, 10)),
            module=mod,
        )

    def _score_rewards(
        self,
        prompt_ids: jax.Array,
        prompt_mask: jax.Array,
        completion_ids: jax.Array,
        completion_mask: jax.Array,
        *,
        prompt_texts: list[str] | None,
        completion_texts: list[str] | None,
        raw_text: list[str] | None = None,
        reasoning: list[str | None] | None = None,
        tool_calls: list[tp.Any | None] | None = None,
        batch: dict[str, tp.Any] | None = None,
    ) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
        return self._score_online_rewards(
            prompt_texts=prompt_texts,
            completion_texts=completion_texts,
            prompt_ids=prompt_ids,
            prompt_mask=prompt_mask,
            completion_ids=completion_ids,
            completion_mask=completion_mask,
            raw_text=raw_text,
            reasoning=reasoning,
            tool_calls=tool_calls,
            batch=batch,
            allow_token_direct_rm=True,
        )

    def _gather_scalar(self, value: float, batch_size: int) -> jnp.ndarray:
        return self._all_gather(jnp.full((batch_size,), value, dtype=jnp.float32))

    def _preprocess_batch_input(
        self, state: EasyDeLState, batch: dict[str, jax.Array], is_train: bool
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        """Generate policy and reference completions, score rewards, and assemble XPO batch."""
        batch, reward_batch = self._prepare_online_batch(state, batch)
        with capture_time() as prep_time_fn:
            prompt_ids, prompt_mask = batch["input_ids"], batch["attention_mask"]
            with capture_time() as pol_time_fn:
                policy_results = self._rollout_single(prompt_ids, prompt_mask, state=state)
                prompt_ids, prompt_mask = policy_results.prompt_ids, policy_results.prompt_mask
                pol_cids, pol_cmask = policy_results.completion_ids, policy_results.completion_mask
            policy_gen_time = pol_time_fn()

            beta_value, alpha_value = self._current_beta_value(), self._current_alpha_value()
            if beta_value == 0.0 and alpha_value == 0.0:
                ref_results, ref_cids, ref_cmask, ref_gen_time = policy_results, pol_cids, pol_cmask, 0.0
            else:
                with capture_time() as ref_time_fn:
                    ref_results = self._rollout_single(
                        prompt_ids, prompt_mask, state=self._resolve_active_ref_state(is_train)
                    )
                    ref_cids, ref_cmask = ref_results.completion_ids, ref_results.completion_mask
                ref_gen_time = ref_time_fn()
        preprocessing_time = prep_time_fn()

        needs_text = any(
            not isinstance(rf, EasyDeLState) or (rpc is not None and rpc is not self.processing_class)
            for rf, rpc in zip(self.reward_funcs, self._get_reward_processing_classes(), strict=False)
        )
        prompt_texts = (
            list(self.processing_class.batch_decode(np.asarray(jax.device_get(prompt_ids)), skip_special_tokens=True))
            if needs_text
            else None
        )
        pol_texts, pol_raw, pol_reason, pol_tools = self._extract_rollout_text_metadata(
            policy_results, pol_cids, decode_if_missing=needs_text
        )
        ref_texts, ref_raw, ref_reason, ref_tools = self._extract_rollout_text_metadata(
            ref_results, ref_cids, decode_if_missing=needs_text
        )

        policy_scores, reward_breakdown = self._score_rewards(
            prompt_ids,
            prompt_mask,
            pol_cids,
            pol_cmask,
            prompt_texts=prompt_texts,
            completion_texts=pol_texts,
            raw_text=pol_raw,
            reasoning=pol_reason,
            tool_calls=pol_tools,
            batch=reward_batch,
        )
        ref_scores, _ = self._score_rewards(
            prompt_ids,
            prompt_mask,
            ref_cids,
            ref_cmask,
            prompt_texts=prompt_texts,
            completion_texts=ref_texts,
            raw_text=ref_raw,
            reasoning=ref_reason,
            tool_calls=ref_tools,
            batch=reward_batch,
        )

        eos_id = getattr(self, "_eos_token_id", None)
        if eos_id is None or (isinstance(eos_id, (list, tuple)) and len(eos_id) == 0):
            eos_id = getattr(self.processing_class, "eos_token_id", None)
        penalty = self.arguments.missing_eos_penalty
        policy_scores = self._apply_missing_eos_penalty(policy_scores, pol_cids, pol_cmask, eos_id, penalty)
        ref_scores = self._apply_missing_eos_penalty(ref_scores, ref_cids, ref_cmask, eos_id, penalty)
        require_scored_pairs(policy_scores, ref_scores)
        is_tie = jnp.isclose(policy_scores, ref_scores, rtol=0.0, atol=1e-8)
        pair_valid_mask = (~is_tie).astype(jnp.float32)
        chosen_mask = policy_scores >= ref_scores
        chosen_scores = jnp.where(chosen_mask, policy_scores, ref_scores)
        rejected_scores = jnp.where(chosen_mask, ref_scores, policy_scores)

        metrics_dict: dict[str, float | int | str] = {
            "rewards/chosen": _host_mean_float(chosen_scores),
            "rewards/rejected": _host_mean_float(rejected_scores),
            "rewards/policy": _host_mean_float(policy_scores),
            "rewards/reference": _host_mean_float(ref_scores),
            "rewards/margins": _host_mean_float(policy_scores - ref_scores),
            "rewards/chosen_margins": _host_mean_float(chosen_scores - rejected_scores),
            "policy_generation_time": policy_gen_time,
            "reference_generation_time": ref_gen_time,
            "preprocessing_time": preprocessing_time,
            "beta": beta_value,
            "alpha": alpha_value,
            **{f"reward/{name}": _host_mean_float(val) for name, val in reward_breakdown.items()},
        }
        if is_train:
            self._log_generation_sources(
                state,
                prompt_texts if prompt_texts is not None else prompt_ids,
                None if prompt_texts is not None else prompt_mask,
                (
                    ("policy", pol_texts, pol_cids, pol_cmask, policy_gen_time, pol_reason, pol_tools),
                    ("reference", ref_texts, ref_cids, ref_cmask, ref_gen_time, ref_reason, ref_tools),
                ),
            )
        bs = prompt_ids.shape[0]
        return {
            "prompt_ids": self._all_gather(prompt_ids),
            "prompt_mask": self._all_gather(prompt_mask),
            "policy_completion_ids": self._all_gather(pol_cids),
            "policy_completion_mask": self._all_gather(pol_cmask),
            "ref_completion_ids": self._all_gather(ref_cids),
            "ref_completion_mask": self._all_gather(ref_cmask),
            "chosen_mask": self._all_gather(chosen_mask),
            "pair_valid_mask": self._all_gather(pair_valid_mask),
            "beta": self._gather_scalar(beta_value, bs),
            "alpha": self._gather_scalar(alpha_value, bs),
            "loss_type": self._gather_scalar(float(self.loss_type_id), bs),
        }, metrics_dict

    @property
    def _train_shared_fn_extra_args(self) -> tuple[tp.Any, ...]:
        return (self.ref_state,)

    @property
    def _eval_shared_fn_extra_args(self) -> tuple[tp.Any, ...]:
        return resolve_ref_eval_extra_args(self, ref_attr="ref_state", graphdef_attr="_eval_ref_graphdef")

    def on_step_end(self, state: EasyDeLState, metrics, step: int):
        self._current_step = int(step)
        return super().on_step_end(state=state, metrics=metrics, step=step)


_ = (compile_trainer_step, resolve_straight_through_emulator)
