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
"""Triple Preference Optimization (TPO) trainer."""

from __future__ import annotations

import sys
import typing as tp
from functools import partial

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.sharding import replicated_named_sharding
from easydel.infra.utils import ProcessingClassType
from easydel.utils import Registry

from .._preference_base import compile_preference_auxiliary, compile_preference_step_pair, resolve_ste
from ..base_trainer import TrainerConfigureFunctionOutput
from ..direct_preference_optimization_trainer import DPOTrainer
from ..model_loading import reject_string_model_id
from ..training_utils import compile_trainer_auxiliary, compile_trainer_step, resolve_straight_through_emulator
from ._fn import tpo_concatenated_forward, tpo_evaluation_step, tpo_training_step
from .tpo_config import TPOConfig
from .tpo_preprocess import (
    DataCollatorForTriplePreferenceGrain,
    DataCollatorForTriplePreferenceTFDS,
    TPOPreprocessTransform,
)

if tp.TYPE_CHECKING:
    from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]

    from easydel.data.core.protocols import ShardedDataSource

_TPO_AUX_STATIC_ARGNAMES = (
    "is_encoder_decoder",
    "label_pad_token_id",
    "padding_value",
    "max_length",
    "truncation_mode",
    "aux_loss_enabled",
    "loss_type",
    "tpo_alpha",
    "logprob_vocab_chunk_size",
    "vocab_shard_stage",
)


@Registry.register("trainer", "tpo")
class TPOTrainer(DPOTrainer):
    """DPO-style trainer for triple preference optimization batches."""

    _uses_reference_state: tp.ClassVar[bool] = False
    arguments: TPOConfig

    def __init__(
        self,
        arguments: TPOConfig | None,
        model: EasyDeLBaseModule | EasyDeLState,
        reference_model: EasyDeLBaseModule | EasyDeLState | None = None,
        processing_class: ProcessingClassType = None,
        train_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        eval_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        data_collator: tp.Callable | None = None,
    ) -> None:
        """Initialize TPO with DPO model setup and triple-preference collators."""
        if arguments is None:
            raise ValueError("arguments cannot be None")
        if not isinstance(arguments, TPOConfig):
            raise TypeError(f"arguments must be TPOConfig, got {type(arguments)}")
        if isinstance(model, str):
            reject_string_model_id(model, role="policy model")
        self._tpo_user_data_collator = data_collator
        del reference_model
        super().__init__(
            arguments=arguments,
            model=model,
            reference_model=None,
            processing_class=processing_class,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
        )

    def _build_triple_collator(self, collator_cls: type) -> tp.Callable:
        if self._tpo_user_data_collator is not None:
            return self._tpo_user_data_collator
        args = self.arguments
        return collator_cls(
            max_prompt_length=args.max_prompt_length,
            max_completion_length=args.max_completion_length,
            pad_token_id=self.padding_value,
            label_pad_token_id=args.label_pad_token_id,
            is_encoder_decoder=args.is_encoder_decoder,
            pad_to_multiple_of=args.pad_to_multiple_of,
            include_reference=args.tpo_alpha != 0.0,
        )

    def create_grain_collect_function(
        self, max_sequence_length: int, truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end"
    ) -> tp.Callable:
        del max_sequence_length, truncation_mode
        self.input_data_collator_grain = self._build_triple_collator(DataCollatorForTriplePreferenceGrain)
        return self.input_data_collator_grain

    def create_tfds_collect_function(
        self, max_sequence_length: int, truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end"
    ) -> tp.Callable:
        del max_sequence_length, truncation_mode
        self.input_data_collator_tfds = self._build_triple_collator(DataCollatorForTriplePreferenceTFDS)
        return self.input_data_collator_tfds

    def _build_preprocess_transform(self) -> TPOPreprocessTransform:
        return TPOPreprocessTransform(
            tokenizer=self.processing_class,
            max_prompt_length=self.arguments.max_prompt_length,
            max_completion_length=self.arguments.max_completion_length,
            tools=getattr(self.arguments, "tools", None),
            label_pad_token_id=self.arguments.label_pad_token_id,
        )

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Compile TPO train/eval steps and auxiliary concatenated forward."""
        mod = sys.modules[__name__]
        mesh = self.model.mesh
        empty_sharding = replicated_named_sharding(mesh)
        args = self.arguments
        ste = resolve_ste(args, module=mod)
        partial_forward = partial(
            tpo_concatenated_forward,
            is_encoder_decoder=args.is_encoder_decoder,
            label_pad_token_id=args.label_pad_token_id,
            padding_value=self.padding_value,
            max_length=args.max_length,
            truncation_mode=args.truncation_mode,
            aux_loss_enabled=args.aux_loss_enabled,
            loss_type=args.loss_type,
            tpo_alpha=args.tpo_alpha,
            logprob_vocab_chunk_size=args.logprob_vocab_chunk_size,
        )
        jited_forward = compile_preference_auxiliary(
            partial_forward,
            mesh=mesh,
            static_argnames=_TPO_AUX_STATIC_ARGNAMES,
            out_shardings=empty_sharding,
            module=mod,
        )
        shared_core = (
            partial_forward,
            args.beta,
            args.label_smoothing,
            args.loss_type,
            args.tpo_alpha,
            args.tpo_l_gamma,
        )
        self._train_shared_fn_static_args = (
            self.scheduler,
            *shared_core,
            args.loss_config,
            args.step_partition_spec,
            args.gradient_accumulation_steps,
            ste,
        )
        self._eval_shared_fn_static_args = (*shared_core, args.step_partition_spec)
        output = compile_preference_step_pair(
            self,
            train_fn=tpo_training_step,
            eval_fn=tpo_evaluation_step,
            train_in_shardings=(self.state_shardings, empty_sharding),
            eval_in_shardings=(self.eval_state_shardings, empty_sharding),
            train_static_argnums=tuple(range(2, 13)),
            eval_static_argnums=tuple(range(2, 9)),
            module=mod,
        )
        self.concatenated_forward = jited_forward
        self._extra_forward_flops_per_token = 0.0
        self._extra_backward_flops_per_token = 0.0
        return output


_ = (compile_trainer_auxiliary, compile_trainer_step, resolve_straight_through_emulator)
