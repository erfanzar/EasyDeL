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
"""Kahneman-Tversky Optimization (KTO) trainer."""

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
    RefLogprobPrecomputerMixin,
    compile_preference_auxiliary,
    compile_preference_step_pair,
    resolve_ste,
    strip_encoder_decoder_prefix_labels,
)
from ..binary_classifier_optimization_trainer._fn import concatenated_forward
from ..prompt_transforms import KTOPreprocessTransform
from ..prompt_utils import maybe_apply_chat_template, maybe_extract_prompt, maybe_unpair_preference_dataset
from ..trainer.trainer import Trainer
from ..trainer_protocol import TrainerConfigureFunctionOutput
from ..training_utils import compile_trainer_auxiliary, compile_trainer_step, resolve_straight_through_emulator
from ..utils import BCODataCollatorGrain, BCODataCollatorTFDS
from ._fn import _build_kl_batch, evaluation_step, training_step
from .kto_config import KTOConfig

if tp.TYPE_CHECKING:
    from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]

    from easydel.data.core.protocols import ShardedDataSource

logger = get_logger(__name__)

_KTO_AUX_STATIC_ARGNAMES = (
    "is_encoder_decoder",
    "label_pad_token_id",
    "padding_value",
    "max_length",
    "truncation_mode",
    "aux_loss_enabled",
    "logprob_vocab_chunk_size",
    "vocab_shard_stage",
)


class _EncoderDecoderKTOPreprocessTransform(KTOPreprocessTransform):
    """Keep encoder prompts separate from completion-only decoder targets."""

    def __call__(self, example):
        already_tokenized = "prompt_input_ids" in example
        row = super().__call__(example)
        return row if already_tokenized else strip_encoder_decoder_prefix_labels(row, self._label_pad_token_id)


@Registry.register("trainer", "kto")
class KTOTrainer(PreferenceTrainerMixin, RefLogprobPrecomputerMixin, Trainer):
    """Trainer for Kahneman-Tversky Optimization (KTO)."""

    supports_sequence_packing: tp.ClassVar[bool] = False
    _uses_reference_state: tp.ClassVar[bool] = True
    _ref_logps_columns: tp.ClassVar[tuple[tuple[str, ...], ...]] = (("reference_logps",),)
    arguments: KTOConfig

    def __init__(
        self,
        arguments: KTOConfig,
        model: EasyDeLBaseModule | EasyDeLState | None,
        reference_model: EasyDeLBaseModule | EasyDeLState | None = None,
        processing_class: ProcessingClassType | None = None,
        train_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        eval_dataset: Dataset | IterableDataset | ShardedDataSource | dict[str, Dataset] | None = None,
        data_collator: BCODataCollatorTFDS | BCODataCollatorGrain | None = None,
    ):
        """Initialize the KTO trainer."""
        if (
            isinstance(arguments, KTOConfig)
            and arguments.max_completion_length is None
            and arguments.max_length is not None
            and arguments.max_prompt_length is not None
        ):
            arguments.max_completion_length = max(arguments.max_length - arguments.max_prompt_length, 1)

        model_state, _ = self._init_preference_common(
            arguments=arguments,
            config_cls=KTOConfig,
            model=model,
            reference_model=reference_model,
            processing_class=processing_class,
            data_collator=data_collator,
            tfds_cls=BCODataCollatorTFDS,
            grain_cls=BCODataCollatorGrain,
            with_reference=True,
            allow_eos_fallback=True,
            require_model=True,
            require_train_dataset=True,
            train_dataset=train_dataset,
        )
        self.calculate_kl = arguments.loss_type == "kto"
        self.aux_loss_enabled = getattr(model_state.model, "output_router_logits", False)
        self.aux_loss_coef = getattr(model_state.model, "router_aux_loss_coef", 0.0)

        train_dataset = self._preprocess_kto_dataset(train_dataset, processing_class, arguments)
        if eval_dataset is not None:
            eval_dataset = self._preprocess_kto_dataset(eval_dataset, processing_class, arguments)

        super().__init__(
            arguments=arguments,
            model_state=model_state,
            dataset_train=train_dataset,
            dataset_eval=eval_dataset,
            data_collator=None,
            processing_class=processing_class,
        )

    @staticmethod
    def _preprocess_kto_dataset(dataset, processing_class, arguments):
        """Extract prompts, unpair chosen/rejected pairs, and apply chat templates."""
        if dataset is None:
            return None
        if isinstance(dataset, dict):
            return {k: KTOTrainer._preprocess_kto_dataset(v, processing_class, arguments) for k, v in dataset.items()}

        from datasets import Dataset, IterableDataset

        from easydel.data.core.protocols import ShardedDataSource

        if not isinstance(dataset, Dataset):

            def preprocess_rows(rows):
                for row in rows:
                    if "prompt_input_ids" in row:
                        yield row
                        continue
                    row = {**row, **maybe_extract_prompt(row)}
                    if "chosen" in row and "rejected" in row:
                        base = {k: v for k, v in row.items() if k not in {"chosen", "rejected"}}
                        examples = [
                            {**base, "completion": row["chosen"], "label": True},
                            {**base, "completion": row["rejected"], "label": False},
                        ]
                    else:
                        examples = [row]
                    for ex in examples:
                        if not getattr(arguments, "skip_apply_chat_template", False):
                            ex = {
                                **ex,
                                **maybe_apply_chat_template(
                                    ex, tokenizer=processing_class, tools=getattr(arguments, "tools", None)
                                ),
                            }
                        yield ex

            if isinstance(dataset, ShardedDataSource):

                class PreprocessedKTOSource(ShardedDataSource):
                    @property
                    def shard_names(self):
                        return dataset.shard_names

                    def num_shards(self):
                        return dataset.num_shards()

                    def open_shard(self, shard_name):
                        yield from preprocess_rows(dataset.open_shard(shard_name))

                return PreprocessedKTOSource()
            if isinstance(dataset, IterableDataset):
                return IterableDataset.from_generator(lambda: preprocess_rows(iter(dataset)))
            raise TypeError(f"Unsupported KTO dataset type: {type(dataset)}")

        map_kwargs = {"writer_batch_size": 10, "num_proc": getattr(arguments, "dataset_num_proc", None)}
        dataset = maybe_unpair_preference_dataset(
            dataset.map(maybe_extract_prompt, **map_kwargs), num_proc=map_kwargs["num_proc"]
        )
        if not getattr(arguments, "skip_apply_chat_template", False):
            dataset = dataset.map(
                maybe_apply_chat_template,
                fn_kwargs={"tokenizer": processing_class, "tools": getattr(arguments, "tools", None)},
                **map_kwargs,
            )
        return dataset

    def _build_preprocess_transform(self) -> KTOPreprocessTransform:
        cls = (
            _EncoderDecoderKTOPreprocessTransform
            if getattr(self.arguments, "is_encoder_decoder", False)
            else KTOPreprocessTransform
        )
        return cls(
            tokenizer=self.processing_class,
            max_prompt_length=self.arguments.max_prompt_length,
            max_completion_length=self.arguments.max_completion_length,
            label_pad_token_id=self.arguments.label_pad_token_id,
            tools=getattr(self.arguments, "tools", None),
        )

    @staticmethod
    def _source_has_reference_logps(source: ShardedDataSource | None, *, require_kl: bool = False) -> bool:
        if source is None:
            return False
        try:
            sample = next(iter(source.open_shard(source.shard_names[0])))
        except (StopIteration, IndexError):
            return False
        return "reference_logps" in sample and (not require_kl or "reference_KL_logps" in sample)

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Compile KTO train/eval steps and auxiliary concatenated forward."""
        mod = sys.modules[__name__]
        mesh = self.model.mesh
        empty_sharding = replicated_named_sharding(mesh)
        args = self.arguments
        ste = resolve_ste(args, module=mod)
        forward_fn = partial(
            concatenated_forward,
            is_encoder_decoder=args.is_encoder_decoder,
            label_pad_token_id=args.label_pad_token_id,
            padding_value=self.padding_value,
            max_length=args.max_length,
            truncation_mode=args.truncation_mode,
            aux_loss_enabled=self.aux_loss_enabled,
            logprob_vocab_chunk_size=args.logprob_vocab_chunk_size,
        )
        self.concatenated_forward = compile_preference_auxiliary(
            forward_fn, mesh=mesh, static_argnames=_KTO_AUX_STATIC_ARGNAMES, module=mod
        )
        shared_tail = (args.is_encoder_decoder, args.label_pad_token_id, self.padding_value, args.truncation_mode)
        shared_core = (
            forward_fn,
            args.beta,
            args.desirable_weight,
            args.undesirable_weight,
            args.loss_type,
            self.calculate_kl,
            self.aux_loss_coef,
        )
        self._train_shared_fn_static_args = (
            self.scheduler,
            *shared_core,
            args.loss_config,
            args.step_partition_spec,
            args.gradient_accumulation_steps,
            ste,
            *shared_tail,
        )
        self._eval_shared_fn_static_args = (*shared_core, args.step_partition_spec, *shared_tail)
        ref_sharding = self.reference_state.shardings if self.reference_state is not None else empty_sharding
        eval_ref_state = self._eval_shared_fn_extra_args[0]
        eval_ref_sharding = eval_ref_state.shardings if eval_ref_state is not None else empty_sharding

        output = compile_preference_step_pair(
            self,
            train_fn=training_step,
            eval_fn=evaluation_step,
            train_in_shardings=(self.state_shardings, empty_sharding, ref_sharding),
            eval_in_shardings=(self.eval_state_shardings, empty_sharding, eval_ref_sharding),
            train_static_argnums=tuple(range(3, 19)),
            eval_static_argnums=tuple(range(3, 15)),
            module=mod,
        )
        self.sharded_training_step_function = output.sharded_training_step_function
        self.sharded_evaluation_step_function = output.sharded_evaluation_step_function
        return output

    def configure_dataloaders(self):
        """Precompute optional KTO reference log-probs before building dataloaders."""
        self._run_precompute_dataloaders(
            keep_reference_state=bool(self.calculate_kl),
            train_batch_size=self.arguments.precompute_ref_batch_size or self.training_batch_size,
            eval_batch_size=self.arguments.precompute_ref_batch_size or self.evaluation_batch_size,
            track_flags=False,
        )
        return super().configure_dataloaders()

    def _precompute_reference_log_probs_for_split(
        self, *, dataset_attr: str, source_attr: str, batch_size: int, is_train: bool, desc: str
    ) -> bool:
        return self._precompute_ref_log_probs_for_dataset_split(
            dataset_attr=dataset_attr,
            source_attr=source_attr,
            batch_size=batch_size,
            is_train=is_train,
            desc=desc,
            columns_fn=lambda batch: {"reference_logps": self.compute_reference_log_probs(batch)},
            existing_column_guard="reference_logps",
            label="KTO reference",
        )

    def compute_reference_log_probs(self, padded_batch: dict, *, include_kl: bool = False) -> tp.Any:
        """Compute KTO reference completion log-probs for a padded batch."""
        reference_model = self.model_state.model if self.reference_state is None else self.reference_state.model
        reference_model.eval()
        forward_fn = getattr(self, "concatenated_forward", None)
        args = self.arguments

        def _score(batch_in: dict):
            if forward_fn is not None:
                return forward_fn(reference_model, batch_in)["completion_logps"]
            return concatenated_forward(
                reference_model,
                batch_in,
                is_encoder_decoder=args.is_encoder_decoder,
                label_pad_token_id=args.label_pad_token_id,
                padding_value=self.padding_value,
                max_length=args.max_length,
                truncation_mode=args.truncation_mode,
                aux_loss_enabled=self.aux_loss_enabled,
                logprob_vocab_chunk_size=args.logprob_vocab_chunk_size,
            )["completion_logps"]

        completion_logps = _score(padded_batch)
        if not include_kl:
            return completion_logps
        return completion_logps, _score(
            _build_kl_batch(
                padded_batch,
                is_encoder_decoder=bool(args.is_encoder_decoder),
                label_pad_token_id=args.label_pad_token_id,
                padding_value=self.padding_value,
                truncation_mode=args.truncation_mode,
            )
        )


_ = (compile_trainer_auxiliary, compile_trainer_step, resolve_straight_through_emulator)
