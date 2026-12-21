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
"""Supervised Fine-Tuning (SFT) trainer."""

from __future__ import annotations

import typing as tp

from eformer.loggings import get_logger

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.sharding import replicated_named_sharding
from easydel.infra.utils import ProcessingClassType
from easydel.utils import Registry

from .._step_engine import StepEngine
from ..assistant_only_mask import AssistantOnlyMaskMixin
from ..model_loading import apply_chat_template_path, apply_tokenizer_overrides
from ..prompt_transforms import SFTPreprocessTransform
from ..trainer import Trainer
from ..trainer._fn import evaluation_step, training_step
from ..trainer_protocol import TrainerConfigureFunctionOutput
from ..training_utils import compile_trainer_step, mask_input_labels, resolve_mask_prompt
from ..utils import DataCollatorForCompletionOnlyLM, get_formatting_func_from_dataset
from .sft_config import SFTConfig

if tp.TYPE_CHECKING:
    from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]

    from easydel.data.core.protocols import ShardedDataSource

logger = get_logger(__name__)


@Registry.register("trainer", "sft")
class SFTTrainer(AssistantOnlyMaskMixin, Trainer):
    """Supervised Fine-Tuning trainer for causal language models."""

    def __init__(
        self,
        arguments: SFTConfig,
        processing_class: ProcessingClassType,
        model: EasyDeLBaseModule | EasyDeLState | None = None,
        train_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        eval_dataset: Dataset | IterableDataset | ShardedDataSource | dict[str, Dataset] | None = None,
        formatting_func: tp.Callable | None = None,
        data_collator: DataCollatorForCompletionOnlyLM | None = None,
    ):
        """Initialize the SFT trainer, configuring tokenizer overrides, formatting, and state."""
        if not isinstance(arguments, SFTConfig):
            raise TypeError("passed argument must be a `SFTConfig`.")

        tokenizer, model_state = StepEngine.prepare_tokenizer_and_state(
            arguments,
            processing_class,
            model,
            role="policy model",
            trainer_name="SFTTrainer",
            preserve_model_selector=True,
        )
        if formatting_func is None and arguments.dataset_text_field is None and train_dataset is not None:
            formatting_func = get_formatting_func_from_dataset(train_dataset, processing_class)

        self.arguments = arguments
        self.tokenizer = tokenizer
        self._formatting_func = formatting_func
        self._dataset_text_field = arguments.dataset_text_field

        super().__init__(
            arguments=arguments,
            dataset_train=train_dataset,
            dataset_eval=eval_dataset,
            model_state=model_state,
            data_collator=data_collator,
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

    def _should_pack_split(self, *, is_eval: bool) -> bool:
        """Return whether sequence packing is active for the train or eval split."""
        train_packing = bool(
            getattr(self.arguments, "packing", False)
            or getattr(self.arguments, "sequence_packing", False)
            or getattr(self.arguments, "padding_free", False)
        )
        if not is_eval:
            return train_packing
        eval_packing = getattr(self.arguments, "eval_packing", None)
        return train_packing if eval_packing is None else bool(eval_packing)

    def _get_preprocess_transform(self, *, is_eval: bool = False) -> SFTPreprocessTransform | None:
        """Build the lazy SFT preprocessing transform, or ``None`` when skipped/pretokenized."""
        dataset_kwargs = self.arguments.dataset_kwargs or {}
        if bool(dataset_kwargs.get("skip_prepare_dataset", False)) or self._is_pretokenized():
            return None
        return SFTPreprocessTransform(
            tokenizer=self.processing_class,
            max_length=self.arguments.max_length,
            text_field=self._dataset_text_field or "text",
            mask_prompt=resolve_mask_prompt(self.arguments),
            padding=False if self._should_pack_split(is_eval=is_eval) else "max_length",
            truncation_mode=self.arguments.truncation_mode,
            pad_to_multiple_of=self.arguments.pad_to_multiple_of,
            formatting_func=self._formatting_func,
        )

    def _apply_preprocess_transforms(self) -> None:
        """Preprocess train/eval independently and honor per-split packing settings."""
        self._dataset_preprocess_workers()
        for attr, is_eval in (("_train_source", False), ("_eval_source", True)):
            source = getattr(self, attr)
            if source is not None:
                prev_train_source = self._train_source
                try:
                    self._train_source = source
                    transform = self._get_preprocess_transform(is_eval=is_eval)
                finally:
                    self._train_source = prev_train_source
                if transform is not None:
                    setattr(self, attr, self._preprocess_source(source, transform))

        self._unpacked_train_source = self._train_source
        train_pack = self._should_pack_split(is_eval=False)
        eval_pack = self._should_pack_split(is_eval=True)
        if train_pack or eval_pack:
            self._apply_sequence_packing_to_sources(train_enabled=train_pack, eval_enabled=eval_pack)

    def _configure_eval_config_override(self):
        """Freeze evaluation mode into the eval graphdef outside the readonly JIT."""
        super()._configure_eval_config_override()
        StepEngine.freeze_eval_graphdef(self, use_resolved_selector=True)

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Compile SFT train/eval steps with the active sharding, QAT, and loss-type config."""
        ste = StepEngine.resolve_ste(self.arguments)
        self._straight_through_emulator = ste
        return StepEngine.compile_steps(
            self,
            train_fn=training_step,
            eval_fn=evaluation_step,
            train_static_args=(
                self.arguments.loss_config,
                self.scheduler,
                self.arguments.step_partition_spec,
                self.arguments.gradient_accumulation_steps,
                ste,
                self.arguments.loss_type,
            ),
            eval_static_args=(
                self.arguments.loss_config,
                self.arguments.step_partition_spec,
                self.arguments.loss_type,
            ),
            train_static_argnums=(2, 3, 4, 5, 6, 7),
            eval_static_argnums=(2, 3, 4),
            set_bucket_static_argnums=True,
            compile_fn=compile_trainer_step,
            replicated_sharding_fn=replicated_named_sharding,
        )

    def _resolve_bucket_step_args(self, i: int) -> tuple[tuple, tuple]:
        """Preserve SFT's ``straight_through_emulator`` and ``loss_type`` under buckets."""
        extra, static = super()._resolve_bucket_step_args(i)
        return extra, (*static, self.arguments.loss_type)

    def _preprocess_batch_input(
        self,
        state: EasyDeLState,
        batch: dict[str, tp.Any],
        is_train: bool,
    ) -> tuple[dict[str, tp.Any], dict[str, float | int | str]]:
        """Normalize completion masks and labels after the base preprocessor."""
        batch, infos = super()._preprocess_batch_input(state=state, batch=batch, is_train=is_train)
        batch = self._apply_assistant_supervision(batch, infos)
        args = getattr(self, "arguments", None)
        if not getattr(args, "train_on_inputs", True):
            batch = mask_input_labels(batch)
        return batch, infos
