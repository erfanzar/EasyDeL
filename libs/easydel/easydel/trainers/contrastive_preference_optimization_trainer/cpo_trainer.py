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
"""Contrastive Preference Optimization (CPO / SimPO / AlphaPO) trainer."""

from __future__ import annotations

import sys
import typing as tp
from functools import cached_property, partial

from eformer.loggings import get_logger

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.sharding import replicated_named_sharding
from easydel.infra.utils import ProcessingClassType
from easydel.utils import Registry

from .._preference_base import (
    PreferenceTrainerMixin,
    compile_preference_auxiliary,
    compile_preference_step_pair,
    resolve_ste,
)
from ..base_trainer import TrainerConfigureFunctionOutput  # pyright: ignore[reportPrivateLocalImportUsage]
from ..prompt_transforms import CPOPreprocessTransform
from ..trainer.trainer import Trainer
from ..training_configurations import MetricsType
from ..training_utils import compile_trainer_auxiliary, compile_trainer_step, resolve_straight_through_emulator
from ..utils import DataCollatorForPreferenceGrain, DataCollatorForPreferenceTFDS
from ._fn import concatenated_forward, evaluation_step, training_step
from .cpo_config import CPOConfig

if tp.TYPE_CHECKING:
    from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]

    from easydel.data.core.protocols import ShardedDataSource

logger = get_logger(__name__)

_CPO_AUX_STATIC_ARGNAMES = (
    "is_encoder_decoder",
    "label_pad_token_id",
    "padding_value",
    "max_length",
    "truncation_mode",
    "aux_loss_enabled",
    "loss_type",
    "logprob_vocab_chunk_size",
    "vocab_shard_stage",
)


@Registry.register("trainer", "cpo")
class CPOTrainer(PreferenceTrainerMixin, Trainer):
    """Trainer for Contrastive Preference Optimization (CPO, SimPO, AlphaPO)."""

    supports_sequence_packing: tp.ClassVar[bool] = False
    arguments: CPOConfig

    def __init__(
        self,
        arguments: CPOConfig,
        model: EasyDeLBaseModule | EasyDeLState | None,
        processing_class: ProcessingClassType,
        train_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        eval_dataset: Dataset | IterableDataset | ShardedDataSource | dict[str, Dataset] | None = None,
        data_collator: DataCollatorForPreferenceTFDS | DataCollatorForPreferenceGrain | None = None,
    ):
        """Initialize the CPO trainer."""
        model_state, _ = self._init_preference_common(
            arguments=arguments,
            config_cls=CPOConfig,
            model=model,
            processing_class=processing_class,
            data_collator=data_collator,
            tfds_cls=DataCollatorForPreferenceTFDS,
            grain_cls=DataCollatorForPreferenceGrain,
            allow_eos_fallback=True,
            require_model=True,
        )
        self.model_state = model_state
        super().__init__(
            model_state=model_state,
            arguments=arguments,
            dataset_train=train_dataset,
            dataset_eval=eval_dataset,
            data_collator=None,
            processing_class=processing_class,
        )

    def _build_preprocess_transform(self) -> CPOPreprocessTransform:
        return CPOPreprocessTransform(
            tokenizer=self.processing_class,
            max_prompt_length=self.arguments.max_prompt_length,
            max_completion_length=self.arguments.max_completion_length,
            tools=getattr(self.arguments, "tools", None),
            label_pad_token_id=self.arguments.label_pad_token_id,
        )

    @cached_property
    def concatenated_forward(self) -> tp.Callable:
        """Lazily compile stand-alone paired scoring when requested."""
        return compile_preference_auxiliary(
            self._concatenated_forward_fn,
            mesh=self.model.mesh,
            static_argnames=_CPO_AUX_STATIC_ARGNAMES,
            module=sys.modules[__name__],
        )

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Compile CPO train and eval steps."""
        mod = sys.modules[__name__]
        mesh = self.model.mesh
        empty_sharding = replicated_named_sharding(mesh)
        args = self.arguments
        ste = resolve_ste(args, module=mod)
        partial_forward = partial(
            concatenated_forward,
            is_encoder_decoder=args.is_encoder_decoder,
            label_pad_token_id=args.label_pad_token_id,
            padding_value=self.padding_value,
            max_length=args.max_length,
            truncation_mode=args.truncation_mode,
            aux_loss_enabled=args.aux_loss_enabled,
            loss_type=args.loss_type,
            logprob_vocab_chunk_size=args.logprob_vocab_chunk_size,
        )
        self._concatenated_forward_fn = partial_forward
        self.__dict__.pop("concatenated_forward", None)

        shared_core = (
            partial_forward,
            args.beta,
            args.label_smoothing,
            args.loss_type,
            args.cpo_alpha,
            args.simpo_gamma,
            args.alpha,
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
            train_fn=training_step,
            eval_fn=evaluation_step,
            train_in_shardings=(self.state_shardings, empty_sharding),
            eval_in_shardings=(self.eval_state_shardings, empty_sharding),
            train_static_argnums=tuple(range(2, 14)),
            eval_static_argnums=tuple(range(2, 10)),
            module=mod,
        )
        self.sharded_training_step_function = output.sharded_training_step_function
        self.sharded_evaluation_step_function = output.sharded_evaluation_step_function
        self._extra_forward_flops_per_token = 0
        self._extra_backward_flops_per_token = 0
        return output

    def on_step_end(self, state: EasyDeLState, metrics: MetricsType, step: int) -> tuple[EasyDeLState, MetricsType]:
        return state, metrics


_ = (compile_trainer_auxiliary, compile_trainer_step, resolve_straight_through_emulator)
