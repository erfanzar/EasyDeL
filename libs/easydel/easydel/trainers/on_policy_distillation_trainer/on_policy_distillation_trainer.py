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
"""On-policy knowledge distillation trainer."""

from __future__ import annotations

import typing as tp

from eformer.loggings import get_logger
from jax import numpy as jnp

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.sharding import replicated_named_sharding
from easydel.infra.utils import ProcessingClassType
from easydel.utils import Registry
from easydel.utils.helpers import capture_time

from .._distillation_base import (
    PromptDistillationMixin,
    build_rollout_completion_batch,
    prepare_student_and_teacher_states,
    resolve_distillation_ste,
    resolve_tokenizer_pad_value,
)
from ..async_rollout_mixin import AsyncRolloutMixin
from ..metrics import _host_mean_float
from ..trainer import Trainer
from ..trainer_protocol import TrainerConfigureFunctionOutput
from ..training_utils import compile_trainer_step, resolve_straight_through_emulator
from ._fn import on_policy_distillation_step
from .on_policy_distillation_config import OnPolicyDistillationConfig

if tp.TYPE_CHECKING:
    from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]

    from easydel.data.core.protocols import ShardedDataSource

logger = get_logger(__name__)


@Registry.register("trainer", "on_policy_distillation")
class OnPolicyDistillationTrainer(AsyncRolloutMixin, PromptDistillationMixin, Trainer):
    """On-policy knowledge distillation trainer over student or teacher rollouts."""

    supports_sequence_packing: tp.ClassVar[bool] = False

    teacher_state: EasyDeLState
    arguments: OnPolicyDistillationConfig

    def __init__(
        self,
        arguments: OnPolicyDistillationConfig,
        processing_class: ProcessingClassType,
        student_model: EasyDeLBaseModule | EasyDeLState | None = None,
        teacher_model: EasyDeLBaseModule | EasyDeLState | None = None,
        train_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        eval_dataset: Dataset | IterableDataset | ShardedDataSource | dict[str, Dataset] | None = None,
    ):
        self.padding_value = resolve_tokenizer_pad_value(processing_class, set_pad_to_eos=True)
        if not isinstance(arguments, OnPolicyDistillationConfig):
            raise TypeError("passed argument must be an `OnPolicyDistillationConfig`.")

        self.arguments = arguments
        student_state, self.teacher_state = prepare_student_and_teacher_states(
            trainer=self,
            arguments=arguments,
            student_model=student_model,
            teacher_model=teacher_model,
            trainer_name="OnPolicyDistillationTrainer",
            require_teacher=True,
        )
        self._eval_teacher_graphdef = None
        self.processing_class = processing_class

        super().__init__(
            arguments=arguments,
            dataset_train=train_dataset,
            dataset_eval=eval_dataset,
            model_state=student_state,
            data_collator=None,
            processing_class=processing_class,
        )
        self._sync_teacher_esurge_scope()

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Compile train and eval on-policy distillation step functions."""
        args = self.arguments
        ste = resolve_distillation_ste(args, resolve_straight_through_emulator)
        tail = (
            args.temperature,
            args.alpha,
        )
        adv = (
            args.logits_chunk_size,
            args.beta,
            args.cakld_gamma,
            args.loss_top_k,
            args.loss_add_tail,
            args.distillation_mode,
            args.trust_region_top_k,
            args.trust_region_seed,
            args.trust_region_sampling_temperature,
        )
        train_static = (
            args.loss_config,
            self.scheduler,
            args.step_partition_spec,
            args.gradient_accumulation_steps,
            True,
            *tail,
            ste,
            *adv,
        )
        eval_static = (
            args.loss_config,
            self.scheduler,
            args.step_partition_spec,
            1,
            False,
            *tail,
            None,
            *adv,
        )
        return self._compile_distillation_step_pair(
            on_policy_distillation_step,
            train_static_args=train_static,
            eval_static_args=eval_static,
            include_teacher_sharding=True,
            record_teacher_flops=True,
            compile_fn=compile_trainer_step,
            replicated_sharding_fn=replicated_named_sharding,
        )

    def _preprocess_batch_input(
        self,
        state: EasyDeLState,
        batch: dict[str, tp.Any],
        is_train: bool,
    ) -> tuple[dict[str, tp.Any], dict[str, float | int | str]]:
        """Generate completions from prompts and assemble the on-policy distillation batch."""
        batch = self._apply_user_data_collator(batch)
        batch = self._purify_batch(batch)

        with capture_time() as preprocessing_time_fn:
            prompt_ids, prompt_mask = batch["input_ids"], batch["attention_mask"]
            if self.arguments.generate_with_teacher:
                gen_state = self.teacher_state
                eval_teacher_graphdef = getattr(self, "_eval_teacher_graphdef", None)
                if not is_train and eval_teacher_graphdef is not None and gen_state is not None:
                    gen_state = gen_state.replace(graphdef=eval_teacher_graphdef)
            else:
                gen_state = state

            rollout_overrides = None
            if getattr(self.arguments, "distillation_mode", None) == "trust_region":
                rollout_overrides = {"temperature": self.arguments.trust_region_sampling_temperature, "do_sample": True}
            with capture_time() as generation_time_fn:
                results = self.rollout(
                    config_overrides=rollout_overrides,
                    input_ids=prompt_ids,
                    attention_mask=prompt_mask,
                    state=gen_state,
                    apply_chat_template=False,
                    shard_inputs=False,
                    all_gather=False,
                )
            generation_time = generation_time_fn()

            (
                expanded_prompt_ids,
                expanded_prompt_mask,
                completion_mask,
                input_ids_full,
                attention_mask_full,
                loss_mask,
            ) = build_rollout_completion_batch(
                self,
                prompt_ids=results.prompt_ids,
                prompt_mask=results.prompt_mask,
                completion_ids=results.completion_ids,
                rollout_completion_mask=results.completion_mask,
            )
            input_ids_full = self._all_gather(input_ids_full)
            attention_mask_full = self._all_gather(attention_mask_full)
            loss_mask = self._all_gather(loss_mask)

        preprocessing_time = preprocessing_time_fn()
        metrics_dict: dict[str, float | int | str] = {
            "completion_length": _host_mean_float(jnp.sum(completion_mask, -1)),
            "generation_time": generation_time,
            "preprocessing_time": preprocessing_time,
        }
        if is_train:
            completion_ids = results.completion_ids
            self._log_training_generations_to_wandb(
                state=state,
                prompts=expanded_prompt_ids,
                prompt_mask=expanded_prompt_mask,
                completions=self._coerce_generation_texts(results.text, fallback=results.raw_text) or None,
                completion_ids=completion_ids,
                completion_mask=completion_mask,
                generation_time=generation_time,
                reasoning=self._coerce_optional_generation_texts(
                    results.reasoning, target_len=int(completion_ids.shape[0])
                ),
                tool_calls=self._coerce_generation_metadata_list(
                    results.tool_calls, target_len=int(completion_ids.shape[0])
                ),
                source="teacher" if self.arguments.generate_with_teacher else "policy",
            )

        return (
            {
                "input_ids": input_ids_full,
                "attention_mask": attention_mask_full,
                "completion_mask": loss_mask,
            },
            metrics_dict,
        )
