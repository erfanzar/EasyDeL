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
"""Process reward model trainer."""

from __future__ import annotations

import typing as tp

from easydel.utils import Registry

from .._step_engine import StepEngine
from ..trainer import Trainer
from .prm_config import PRMConfig
from .prm_preprocess import PRMPreprocessTransform


@Registry.register("trainer", "prm")
class PRMTrainer(Trainer):
    """Token-classification trainer for process reward model supervision."""

    arguments: PRMConfig

    def __init__(
        self,
        arguments: PRMConfig,
        model: tp.Any,
        processing_class: tp.Any,
        train_dataset: tp.Any = None,
        eval_dataset: tp.Any = None,
        data_collator: tp.Callable | None = None,
    ) -> None:
        """Initialize process-reward token-classification training."""
        if not isinstance(arguments, PRMConfig):
            raise TypeError(f"arguments must be PRMConfig, got {type(arguments)}")
        if processing_class is None:
            raise ValueError("processing_class must be specified.")
        _, model_state = StepEngine.prepare_tokenizer_and_state(
            arguments,
            processing_class,
            model,
            role="token-classification model",
            trainer_name="PRMTrainer",
            disable_dropout=bool(arguments.disable_dropout),
        )
        self.arguments = arguments
        self.processing_class = processing_class
        self.data_collator = data_collator
        super().__init__(
            arguments=arguments,
            model_state=model_state,
            dataset_train=train_dataset,
            dataset_eval=eval_dataset,
            data_collator=data_collator,
            processing_class=processing_class,
        )

    def _get_preprocess_transform(self, is_eval: bool = False) -> PRMPreprocessTransform:
        """Return PRM preprocessing configured for train or eval supervision."""
        return PRMPreprocessTransform(
            tokenizer=getattr(self.processing_class, "tokenizer", self.processing_class),
            step_separator=self.arguments.step_separator,
            max_length=self.arguments.max_length,
            max_completion_length=self.arguments.max_completion_length,
            train_on_last_step_only=self.arguments.train_on_last_step_only,
            is_eval=is_eval,
            pad_to_multiple_of=self.arguments.pad_to_multiple_of,
            padding=False if getattr(self.arguments, "sequence_packing", False) else "max_length",
        )

    def _apply_preprocess_transforms(self) -> None:
        """Apply independent training and evaluation label policies to PRM sources."""
        self._dataset_preprocess_workers()
        if self._train_source is not None:
            self._train_source = self._preprocess_source(self._train_source, self._get_preprocess_transform())
        if self._eval_source is not None:
            self._eval_source = self._preprocess_source(self._eval_source, self._get_preprocess_transform(is_eval=True))
        if getattr(self.arguments, "sequence_packing", False):
            self._apply_sequence_packing_to_sources()

    @staticmethod
    def tokenize_row(
        features: dict[str, tp.Any],
        tokenizer: tp.Any,
        step_separator: str = "\n",
        max_length: int | None = 1024,
        max_completion_length: int | None = None,
        train_on_last_step_only: bool = False,
        is_eval: bool = False,
        pad_to_multiple_of: int | None = None,
        padding: bool | str = "max_length",
    ) -> dict[str, list[int]]:
        """Convenience wrapper around :meth:`PRMPreprocessTransform.tokenize_row`."""
        return PRMPreprocessTransform.tokenize_row(
            features,
            tokenizer=tokenizer,
            step_separator=step_separator,
            max_length=max_length,
            max_completion_length=max_completion_length,
            train_on_last_step_only=train_on_last_step_only,
            is_eval=is_eval,
            pad_token_id=getattr(tokenizer, "pad_token_id", None),
            pad_to_multiple_of=pad_to_multiple_of,
            padding=padding,
        )
