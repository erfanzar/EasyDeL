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
"""Pairwise preference-driven scalar reward-model trainer."""

from __future__ import annotations

import typing as tp

from eformer.loggings import get_logger

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.sharding import replicated_named_sharding
from easydel.infra.utils import ProcessingClassType
from easydel.trainers.trainer_protocol import TrainerConfigureFunctionOutput
from easydel.utils import Registry

from .._step_engine import StepEngine
from ..model_loading import apply_chat_template_path, apply_tokenizer_overrides
from ..prompt_transforms import RewardPreprocessTransform
from ..trainer import Trainer
from ..training_utils import compile_trainer_step
from ..utils import RewardDataCollatorWithPaddingGrain, RewardDataCollatorWithPaddingTFDS
from ._fn import evaluation_step, training_step
from .reward_config import RewardConfig

if tp.TYPE_CHECKING:
    from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]

    from easydel.data.core.protocols import ShardedDataSource

logger = get_logger(__name__)


@Registry.register("trainer", "reward")
class RewardTrainer(Trainer):
    """Reward model trainer optimizing Bradley-Terry pairwise preferences."""

    supports_sequence_packing: tp.ClassVar[bool] = False

    def __init__(
        self,
        arguments: RewardConfig,
        processing_class: ProcessingClassType,
        model: EasyDeLBaseModule | EasyDeLState | None = None,
        train_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        eval_dataset: Dataset | IterableDataset | ShardedDataSource | dict[str, Dataset] | None = None,
        data_collator: RewardDataCollatorWithPaddingTFDS | RewardDataCollatorWithPaddingGrain | None = None,
    ):
        """Initialize the reward-model trainer."""
        if not isinstance(arguments, RewardConfig):
            raise TypeError("passed argument must be a `RewardConfig`.")
        if processing_class is None:
            raise ValueError("processing_class must be specified.")

        _, model_state = StepEngine.prepare_tokenizer_and_state(
            arguments,
            processing_class,
            model,
            role="reward model",
            trainer_name="RewardTrainer",
            disable_dropout=bool(arguments.disable_dropout),
        )

        self.arguments = arguments
        self._has_custom_collator = data_collator is not None
        if data_collator is None:
            collator_kwargs = {
                "max_length": arguments.max_length,
                "truncation_mode": arguments.truncation_mode,
                "pad_to_multiple_of": arguments.pad_to_multiple_of,
            }
            self.input_data_collator_tfds = RewardDataCollatorWithPaddingTFDS(processing_class, **collator_kwargs)
            self.input_data_collator_grain = RewardDataCollatorWithPaddingGrain(processing_class, **collator_kwargs)
        else:
            self.input_data_collator_tfds = data_collator
            self.input_data_collator_grain = data_collator

        super().__init__(
            arguments=arguments,
            dataset_train=train_dataset,
            dataset_eval=eval_dataset,
            model_state=model_state,
            data_collator=None,
            processing_class=processing_class,
        )

    @staticmethod
    def _apply_tokenizer_overrides(tokenizer: object, *, eos_token: str | None, pad_token: str | None) -> None:
        """Apply token overrides through the shared helper (compatibility API)."""
        apply_tokenizer_overrides(tokenizer, eos_token=eos_token, pad_token=pad_token)

    @staticmethod
    def _apply_chat_template_path(tokenizer: object, chat_template_path: str) -> None:
        """Assign a chat template through the shared helper (compatibility API)."""
        apply_chat_template_path(tokenizer, chat_template_path)

    def _get_preprocess_transform(self) -> RewardPreprocessTransform | None:
        """Build the lazy preference-pair preprocessing transform, or ``None`` if pretokenized."""
        if self._is_pretokenized():
            return None
        return RewardPreprocessTransform(
            tokenizer=self.processing_class,
            max_length=self.arguments.max_length,
            pad_to_multiple_of=self.arguments.pad_to_multiple_of,
        )

    def _is_pretokenized(self) -> bool:
        """Return whether the bound training source already exposes ``input_ids_chosen``."""
        if self._train_source is None:
            return False
        try:
            sample = next(iter(self._train_source.open_shard(self._train_source.shard_names[0])))
            return "input_ids_chosen" in sample
        except (StopIteration, IndexError):
            return False

    def _configure_eval_config_override(self):
        """Freeze evaluation mode into the eval graphdef outside the readonly JIT."""
        super()._configure_eval_config_override()
        StepEngine.freeze_eval_graphdef(self)

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Compile the reward-model training and evaluation steps."""
        ste = StepEngine.resolve_ste(self.arguments)
        return StepEngine.compile_steps(
            self,
            train_fn=training_step,
            eval_fn=evaluation_step,
            train_static_args=(
                self.arguments.loss_config,
                self.scheduler,
                self.arguments.step_partition_spec,
                self.arguments.gradient_accumulation_steps,
                self.arguments.center_rewards_coefficient,
                ste,
            ),
            eval_static_args=(
                self.arguments.loss_config,
                self.arguments.step_partition_spec,
                self.arguments.center_rewards_coefficient,
            ),
            train_static_argnums=(2, 3, 4, 5, 6, 7),
            eval_static_argnums=(2, 3, 4),
            set_static_argnums_attr=True,
            use_model_mesh=True,
            trace=True,
            compile_fn=compile_trainer_step,
            replicated_sharding_fn=replicated_named_sharding,
        )

    def create_grain_collect_function(
        self,
        max_sequence_length: int | None,
        truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end",
    ) -> tp.Callable:
        """Return a Grain collator that pads chosen/rejected pairs safely."""
        if getattr(self, "_has_custom_collator", False):
            return self.input_data_collator_grain

        grain_collator = self.input_data_collator_grain
        tfds_collator = self.input_data_collator_tfds
        resolved_max_length = (
            max_sequence_length
            if max_sequence_length is not None
            else getattr(grain_collator, "max_length", self.arguments.max_length)
        )
        if resolved_max_length is not None:
            return grain_collator

        def _dynamic_grain_collator(features: dict[str, tp.Any] | list[dict[str, tp.Any]]):
            if isinstance(features, (list, tuple)):
                return tfds_collator(list(features))
            chosen = features.get("input_ids_chosen")
            rejected = features.get("input_ids_rejected")
            if chosen is not None and rejected is not None:
                row_collator = RewardDataCollatorWithPaddingGrain(
                    tokenizer=grain_collator.tokenizer,
                    padding="max_length",
                    max_length=max(len(chosen), len(rejected)),
                    truncation_mode=getattr(grain_collator, "truncation_mode", truncation_mode),
                    pad_to_multiple_of=getattr(grain_collator, "pad_to_multiple_of", None),
                )
                return row_collator(features)
            return grain_collator(features)

        return _dynamic_grain_collator

    def create_tfds_collect_function(
        self,
        max_sequence_length: int,
        truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end",
    ) -> tp.Callable:
        """Return the cached TFDS reward collator."""
        del max_sequence_length, truncation_mode
        return self.input_data_collator_tfds
