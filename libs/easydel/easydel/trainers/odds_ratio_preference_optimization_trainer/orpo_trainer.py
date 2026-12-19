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
"""Odds Ratio Preference Optimization (ORPO) trainer."""

from __future__ import annotations

import sys
import typing as tp
from functools import partial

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
from ..prompt_transforms import ORPOPreprocessTransform
from ..trainer.trainer import Trainer
from ..training_utils import compile_trainer_auxiliary, compile_trainer_step, resolve_straight_through_emulator
from ..utils import DPODataCollatorWithPaddingGrain, DPODataCollatorWithPaddingTFDS
from ._fn import concatenated_forward, orpo_step, orpo_training_step
from .orpo_config import ORPOConfig

if tp.TYPE_CHECKING:
    from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]

    from easydel.data.core.protocols import ShardedDataSource

logger = get_logger(__name__)

_ORPO_AUX_STATIC_ARGNAMES = (
    "is_encoder_decoder",
    "label_pad_token_id",
    "padding_value",
    "max_length",
    "logprob_vocab_chunk_size",
    "vocab_shard_stage",
)


@Registry.register("trainer", "orpo")
class ORPOTrainer(PreferenceTrainerMixin, Trainer):
    """Odds Ratio Preference Optimization trainer."""

    supports_sequence_packing: tp.ClassVar[bool] = False
    arguments: ORPOConfig

    def __init__(
        self,
        arguments: ORPOConfig | None,
        model: EasyDeLBaseModule | EasyDeLState | None = None,
        data_collator: DPODataCollatorWithPaddingTFDS | DPODataCollatorWithPaddingGrain | None = None,
        train_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        eval_dataset: Dataset | IterableDataset | ShardedDataSource | dict[str, Dataset] | None = None,
        processing_class: ProcessingClassType = None,
    ):
        """Initialize an ORPO trainer."""
        model_state, _ = self._init_preference_common(
            arguments=arguments,
            config_cls=ORPOConfig,
            model=model,
            processing_class=processing_class,
            data_collator=data_collator,
            tfds_cls=DPODataCollatorWithPaddingTFDS,
            grain_cls=DPODataCollatorWithPaddingGrain,
            collator_extra_kwargs={"prepadded": True},
        )
        super().__init__(
            model_state=model_state,
            arguments=arguments,
            dataset_train=train_dataset,
            dataset_eval=eval_dataset,
            data_collator=None,
            processing_class=processing_class,
        )

    def _build_preprocess_transform(self) -> ORPOPreprocessTransform:
        return ORPOPreprocessTransform(
            tokenizer=self.processing_class,
            max_prompt_length=self.arguments.max_prompt_length,
            max_completion_length=self.arguments.max_completion_length,
            tools=getattr(self.arguments, "tools", None),
            label_pad_token_id=self.arguments.label_pad_token_id,
        )

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Compile ORPO train/eval steps and auxiliary concatenated forward."""
        mod = sys.modules[__name__]
        mesh = self.model.mesh
        empty_sharding = replicated_named_sharding(mesh)
        args = self.arguments
        ste = resolve_ste(args, module=mod)
        partial_forward = partial(
            concatenated_forward,
            is_encoder_decoder=args.is_encoder_decoder,
            label_pad_token_id=args.label_pad_token_id,
            padding_value=args.padding_value,
            max_length=args.max_length,
            logprob_vocab_chunk_size=args.logprob_vocab_chunk_size,
        )
        jited_forward = compile_preference_auxiliary(
            partial_forward, mesh=mesh, static_argnames=_ORPO_AUX_STATIC_ARGNAMES, module=mod
        )
        self._train_shared_fn_static_args = (
            partial_forward,
            args.beta,
            self.scheduler,
            args.loss_config,
            args.step_partition_spec,
            args.gradient_accumulation_steps,
            ste,
        )
        self._eval_shared_fn_static_args = (
            partial_forward,
            args.beta,
            self.scheduler,
            "eval",
            args.loss_config,
            args.step_partition_spec,
            args.gradient_accumulation_steps,
            None,
        )
        output = compile_preference_step_pair(
            self,
            train_fn=orpo_training_step,
            eval_fn=orpo_step,
            train_in_shardings=(self.state_shardings, empty_sharding),
            eval_in_shardings=(self.eval_state_shardings, empty_sharding),
            train_static_argnums=tuple(range(2, 9)),
            eval_static_argnums=tuple(range(2, 10)),
            module=mod,
        )
        self._extra_forward_flops_per_token = 0
        self._extra_backward_flops_per_token = 0
        self.concatenated_forward = jited_forward
        return output


_ = (compile_trainer_auxiliary, compile_trainer_step, resolve_straight_through_emulator)
