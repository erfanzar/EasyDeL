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
"""Contrastive embedding model trainer (InfoNCE, MNRL, Triplet, Matryoshka)."""

from __future__ import annotations

import typing as tp
from functools import partial

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.sharding import replicated_named_sharding
from easydel.infra.utils import ProcessingClassType
from easydel.utils import Registry
from easydel.utils.helpers import get_logger

from .._step_engine import StepEngine
from ..prompt_transforms import EmbeddingPreprocessTransform
from ..trainer import Trainer
from ..trainer.trainer import TrainerConfigureFunctionOutput
from ..training_utils import compile_trainer_step
from ..utils import EmbeddingDataCollatorGrain, EmbeddingDataCollatorTFDS
from ._fn import embedding_evaluation_step, embedding_training_step
from .embedding_config import EmbeddingConfig

if tp.TYPE_CHECKING:
    from datasets import Dataset, IterableDataset

    from easydel.data.core.protocols import ShardedDataSource

logger = get_logger(__name__)


@Registry.register("trainer", "embedding")
class EmbeddingTrainer(Trainer):
    """Contrastive embedding trainer for dense text representations."""

    supports_sequence_packing: tp.ClassVar[bool] = False
    arguments: EmbeddingConfig

    def __init__(
        self,
        arguments: EmbeddingConfig,
        model: EasyDeLBaseModule | EasyDeLState | None,
        train_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        eval_dataset: Dataset | IterableDataset | ShardedDataSource | dict | None = None,
        processing_class: ProcessingClassType | None = None,
        data_collator: tp.Callable | None = None,
    ):
        """Initialize the contrastive embedding trainer."""
        if not isinstance(arguments, EmbeddingConfig):
            raise TypeError(f"arguments must be EmbeddingConfig, got {type(arguments)}")

        tokenizer = getattr(processing_class, "tokenizer", processing_class) if processing_class is not None else None
        if tokenizer is not None:
            if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
                tokenizer.pad_token = tokenizer.eos_token
            if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
                tokenizer.pad_token_id = tokenizer.eos_token_id

        pad_token_id = getattr(tokenizer, "pad_token_id", None) if tokenizer is not None else None
        if pad_token_id is None and processing_class is not None:
            pad_token_id = getattr(processing_class, "pad_token_id", None)

        self._embedding_config = arguments
        self._apply_pooling_strategy(model, arguments.pooling_strategy, pad_token_id=pad_token_id)
        self.padding_value = 0 if pad_token_id is None else int(pad_token_id)

        model_kw = {"model_state": model} if isinstance(model, EasyDeLState) else {"model": model}
        super().__init__(
            **model_kw,
            arguments=arguments,
            dataset_train=train_dataset,
            dataset_eval=eval_dataset,
            processing_class=processing_class,
            data_collator=data_collator,
        )

    @staticmethod
    def _apply_pooling_strategy(
        model: EasyDeLBaseModule | EasyDeLState | None,
        pooling_strategy: str | None,
        pad_token_id: int | None = None,
    ) -> None:
        """Apply a requested embedding pooling strategy to a mutable module."""
        if pooling_strategy is None:
            return
        if model is None:
            raise ValueError("`pooling_strategy` was set, but no embedding model was provided.")
        if isinstance(model, EasyDeLState):
            raise ValueError(
                "`pooling_strategy` overrides must be applied before converting the embedding model to EasyDeLState."
            )
        pooling_feature = getattr(model, "_pooling_feature", None)
        if pooling_feature is None:
            raise ValueError(
                "`pooling_strategy` was set, but the provided embedding model does not expose a pooling feature."
            )
        resolved_pad_token_id = getattr(getattr(model, "config", None), "pad_token_id", None)
        if resolved_pad_token_id is None:
            resolved_pad_token_id = getattr(pooling_feature, "pad_token_id", None)
        if resolved_pad_token_id is None:
            resolved_pad_token_id = pad_token_id
        if resolved_pad_token_id is None and pooling_strategy == "last":
            resolved_pad_token_id = -1
        model._pooling_feature = pooling_feature.__class__(
            strategy=pooling_strategy,
            pad_token_id=resolved_pad_token_id,
        )

    def _get_preprocess_transform(self) -> EmbeddingPreprocessTransform | None:
        """Build the lazy tokenization transform unless the source is already pretokenized."""
        if self._is_pretokenized():
            return None
        tokenizer = (
            getattr(self.processing_class, "tokenizer", self.processing_class)
            if self.processing_class is not None
            else None
        )
        return EmbeddingPreprocessTransform(
            tokenizer=tokenizer,
            max_length=self.arguments.max_length or 512,
            query_field=self.arguments.query_field,
            positive_field=self.arguments.positive_field,
            negative_field=self.arguments.negative_field,
        )

    def _has_negatives(self) -> bool:
        """Return whether hard-negative columns are configured or present in pretokenized sources."""
        if getattr(self.arguments, "negative_field", None) is not None:
            return True
        for source in (getattr(self, "_train_source", None), getattr(self, "_eval_source", None)):
            if source is None:
                continue
            try:
                shard_names = getattr(source, "shard_names", None)
                if shard_names:
                    sample = next(iter(source.open_shard(shard_names[0])))
                    if isinstance(sample, tp.Mapping) and "negative_input_ids" in sample:
                        return True
            except Exception:
                continue
        for dataset in (getattr(self, "dataset_train", None), getattr(self, "dataset_eval", None)):
            column_names = getattr(dataset, "column_names", None) if dataset is not None else None
            if column_names and "negative_input_ids" in column_names:
                return True
        return False

    def _is_pretokenized(self) -> bool:
        """Return whether the training source already exposes ``query_input_ids``."""
        try:
            sample = next(iter(self._train_source.open_shard(self._train_source.shard_names[0])))
            return "query_input_ids" in sample
        except Exception:
            return False

    def _configure_eval_config_override(self):
        """Freeze evaluation mode into a graphdef outside the readonly JIT."""
        super()._configure_eval_config_override()
        StepEngine.freeze_eval_graphdef(self)

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Build JIT-compiled contrastive training and evaluation step functions."""
        ste = StepEngine.resolve_ste(self.arguments)
        self._straight_through_emulator = ste
        shared_objective = {
            "loss_type": self._embedding_config.loss_type,
            "temperature": self._embedding_config.temperature,
            "margin": self._embedding_config.margin,
            "normalize": self._embedding_config.normalize_embeddings,
            "matryoshka_dims": self._embedding_config.matryoshka_dims,
            "partition_spec": self.arguments.step_partition_spec,
        }
        train_step_fn = partial(
            embedding_training_step,
            **shared_objective,
            learning_rate_fn=self.scheduler,
            gradient_accumulation_steps=self.arguments.gradient_accumulation_steps,
            loss_config=getattr(self.arguments, "loss_config", None),
            straight_through_emulator=ste,
        )
        eval_step_fn = partial(embedding_evaluation_step, **shared_objective)
        return StepEngine.compile_steps(
            self,
            train_fn=train_step_fn,
            eval_fn=eval_step_fn,
            set_extra_args_empty=True,
            use_model_mesh=True,
            trace=True,
            compile_fn=compile_trainer_step,
            replicated_sharding_fn=replicated_named_sharding,
        )

    def _make_collator(self, cls):
        return cls(
            pad_token_id=self.padding_value,
            max_length=self.arguments.max_length or 512,
            has_negatives=self._has_negatives(),
        )

    def create_tfds_collect_function(
        self,
        max_sequence_length: int,
        truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end",
    ) -> tp.Callable:
        """Build the TFDS contrastive collator."""
        del max_sequence_length, truncation_mode
        return self._make_collator(EmbeddingDataCollatorTFDS)

    def create_grain_collect_function(
        self,
        max_sequence_length: int,
        truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end",
    ) -> tp.Callable:
        """Build the Grain contrastive collator."""
        del max_sequence_length, truncation_mode
        return self._make_collator(EmbeddingDataCollatorGrain)
