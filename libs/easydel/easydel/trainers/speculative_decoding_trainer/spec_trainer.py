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
"""Speculative-decoding trainer for target-matched draft models."""

from __future__ import annotations

import dataclasses
import typing as tp

import jax
import spectrax as spx
from eformer.loggings import get_logger

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.sharding import replicated_named_sharding
from easydel.infra.utils import ProcessingClassType
from easydel.utils import Registry

from .._shared import drop_optimizer_state
from ..assistant_only_mask import AssistantOnlyMaskMixin
from ..batch_placement import release_batch_slot, replicated_batch_slot_spec, wrap_batch_placed
from ..model_loading import disable_state_dropout, reject_string_model_id
from ..prompt_transforms import SFTPreprocessTransform
from ..trainer import Trainer
from ..trainer_protocol import TrainerConfigureFunctionOutput
from ..training_utils import compile_trainer_step, resolve_mask_prompt, resolve_straight_through_emulator
from ..utils import DataCollatorForCompletionOnlyLM
from ._fn import speculative_decoding_step
from .spec_config import SpeculativeDecodingConfig

if tp.TYPE_CHECKING:
    from datasets import Dataset  # pyright: ignore[reportMissingTypeStubs]

logger = get_logger(__name__)


def _selector_matching_graphstate(reference_graphstate: tp.Any) -> tp.Any:
    paths_fn = getattr(reference_graphstate, "paths", None)
    if not callable(paths_fn):
        return None
    selected = frozenset(paths_fn())
    return lambda variable, path: (getattr(variable, "kind", None), path) in selected


@Registry.register("trainer", ["speculative_decoding", "spec_decoding", "spec"])
class SpeculativeDecodingTrainer(AssistantOnlyMaskMixin, Trainer):
    """Train a speculative-decoding drafter against a frozen verifier model."""

    target_state: EasyDeLState
    arguments: SpeculativeDecodingConfig
    _assistant_mask_fallback_on_empty: tp.ClassVar[bool] = False

    def __init__(
        self,
        arguments: SpeculativeDecodingConfig,
        processing_class: ProcessingClassType,
        drafter_model: EasyDeLBaseModule | EasyDeLState | None = None,
        target_model: EasyDeLBaseModule | EasyDeLState | None = None,
        train_dataset: Dataset | None = None,
        eval_dataset: Dataset | dict[str, Dataset] | None = None,
        data_collator: DataCollatorForCompletionOnlyLM | None = None,
        model: EasyDeLBaseModule | EasyDeLState | None = None,
    ):
        tokenizer = getattr(processing_class, "tokenizer", processing_class)
        if getattr(tokenizer, "pad_token", None) is None and hasattr(tokenizer, "eos_token"):
            tokenizer.pad_token = tokenizer.eos_token
        if not isinstance(arguments, SpeculativeDecodingConfig):
            raise TypeError("passed argument must be a `SpeculativeDecodingConfig`.")
        if drafter_model is not None and model is not None and drafter_model is not model:
            raise ValueError("Pass only one of `drafter_model` or `model`.")
        drafter_model = model if drafter_model is None else drafter_model

        self.arguments = arguments
        drafter_model = self._resolve_model(drafter_model, role="drafter model")
        target_model = self._resolve_target_model(
            target_model=target_model, target_model_revision=arguments.target_model_revision
        )

        drafter_module = drafter_model.model if isinstance(drafter_model, EasyDeLState) else drafter_model
        expected_selector = self._expected_drafter_selector(arguments, drafter_module)
        if expected_selector is not arguments.trainable_selector:
            arguments = dataclasses.replace(arguments, trainable_selector=expected_selector)
            self.arguments = arguments

        if isinstance(drafter_model, EasyDeLState):
            self._validate_pre_split_drafter_state(drafter_state=drafter_model, trainable_selector=expected_selector)
        else:
            drafter_model = drafter_model.to_state(trainable_selector=arguments.trainable_selector)
        if isinstance(target_model, EasyDeLState):
            target_model = disable_state_dropout(target_model)
        else:
            target_model.eval()
            target_model = target_model.to_state()
        if arguments.disable_dropout:
            drafter_model = disable_state_dropout(drafter_model)
            target_model = disable_state_dropout(target_model)
        self.target_state = drop_optimizer_state(target_model)

        super().__init__(
            arguments=arguments,
            dataset_train=train_dataset,
            dataset_eval=eval_dataset,
            model_state=drafter_model,
            data_collator=data_collator,
            processing_class=processing_class,
        )
        if self._resumed_from_checkpoint:
            self._check_resumed_drafter_vocab_io_against_target()

    def _check_resumed_drafter_vocab_io_against_target(self) -> None:
        drafter = self.model_state.model
        if callable(gate := getattr(drafter, "check_embeddings_and_head_against_target", None)):
            logger.info(
                "Resumed drafter state: re-checking the vocab IO of %s against the live target %s.",
                type(drafter).__name__,
                type(self.target_state.model).__name__,
            )
            gate(self.target_state.model)

    @staticmethod
    def _expected_drafter_selector(arguments: SpeculativeDecodingConfig, drafter_module: tp.Any) -> tp.Any:
        selector = arguments.trainable_selector
        if selector is None or (isinstance(selector, str) and selector == "parameters"):
            return getattr(drafter_module, "trainable_selector", selector)
        return selector

    @staticmethod
    def _validate_pre_split_drafter_state(*, drafter_state: EasyDeLState, trainable_selector: tp.Any) -> None:
        _, expected_gs, _ = drafter_state.model.split_module(trainable_selector=trainable_selector)
        actual_paths, expected_paths = set(drafter_state.graphstate.paths()), set(expected_gs.paths())
        same_tree = jax.tree_util.tree_structure(drafter_state.graphstate) == jax.tree_util.tree_structure(expected_gs)
        if actual_paths == expected_paths and same_tree:
            return

        def _preview(paths: set[tuple[str, str]]) -> str:
            ordered = sorted(paths)
            head = ", ".join(f"{col}/{p}" for col, p in ordered[:5])
            return (f"{head}, ... +{len(ordered) - 5} more" if len(ordered) > 5 else head) or "none"

        raise ValueError(
            "Pre-split drafter EasyDeLState does not match `trainable_selector`; "
            f"expected {len(expected_paths)} trainable leaves but found {len(actual_paths)}. "
            f"Missing from state: {_preview(expected_paths - actual_paths)}. "
            f"Unexpected in state: {_preview(actual_paths - expected_paths)}. "
            f"Pytree structures match: {same_tree}."
        )

    @staticmethod
    def _resolve_model(model: EasyDeLBaseModule | EasyDeLState | None, *, role: str) -> EasyDeLBaseModule | EasyDeLState:
        if model is None:
            raise ValueError(f"`{role}` must be provided for speculative-decoding training.")
        if isinstance(model, str):
            reject_string_model_id(model, role=role)
        return model

    @staticmethod
    def _resolve_target_model(
        *, target_model: EasyDeLBaseModule | EasyDeLState | None, target_model_revision: str | None
    ) -> EasyDeLBaseModule | EasyDeLState:
        if target_model_revision is not None:
            raise ValueError("`target_model_revision` is only metadata for externally loaded targets.")
        return SpeculativeDecodingTrainer._resolve_model(target_model, role="target model")

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        self._runtime_trace(
            "configure_functions.speculative_decoding",
            mpmd_scheduler=self.arguments.mpmd_scheduler,
            gradient_accumulation_steps=self.arguments.gradient_accumulation_steps,
        )
        mesh = self.model.mesh
        empty_sharding = replicated_named_sharding(mesh)
        ste = resolve_straight_through_emulator(
            quantization_mode=self.arguments.quantization_mode,
            quantization_group_size=self.arguments.quantization_group_size,
            quantization_bits=self.arguments.quantization_bits,
            tensor_straight_through=self.arguments.tensor_straight_through,
            straight_through_emulator=self.arguments.straight_through_emulator,
        )
        args = self.arguments
        head = (args.loss_config, self.scheduler, args.step_partition_spec)
        mid = (
            args.temperature,
            args.alpha,
            args.target_logits_attr,
            args.draft_logits_attr,
            args.draft_chain_method,
            args.drafter_forward_method,
            args.target_forward_method,
            args.num_draft_tokens,
            args.draft_target_offset,
            bool(args.target_output_hidden_states),
            bool(args.pass_target_outputs),
        )
        self._train_shared_fn_static_args = (
            *head,
            args.gradient_accumulation_steps,
            True,
            *mid,
            ste,
            args.draft_logits_layout,
        )
        self._eval_shared_fn_static_args = (*head, 1, False, *mid, None, args.draft_logits_layout)

        static_argnums = tuple(range(3, 21))
        in_shardings = (self.state_shardings, empty_sharding, self.target_state.shardings)
        _step_jit_options: dict = (
            {"compiler_options": dict(args.xla_compiler_options)} if getattr(args, "xla_compiler_options", None) else {}
        )

        self._runtime_trace("train.compile_wrapper.begin")
        batch_spec = replicated_batch_slot_spec(args, mesh, in_shardings)
        if args.mpmd_scheduler is None:
            sharded_training_step_function = spx.jit(
                speculative_decoding_step,
                in_shardings=release_batch_slot(in_shardings, batch_spec),
                out_shardings=(self.state_shardings, empty_sharding),
                donate_argnums=(0,),
                static_argnums=static_argnums,
                **_step_jit_options,
            )
            sharded_training_step_function = wrap_batch_placed(sharded_training_step_function, batch_spec, mesh)
        else:
            sharded_training_step_function = compile_trainer_step(
                speculative_decoding_step,
                in_shardings=in_shardings,
                out_shardings=(self.state_shardings, empty_sharding),
                donate_argnums=(0,),
                static_argnums=static_argnums,
                mesh=mesh,
                schedule=args.mpmd_scheduler,
                arguments=self.arguments,
            )
        self._runtime_trace("train.compile_wrapper.end")

        eval_target = getattr(self, "_eval_target_state", None) or self.target_state
        eval_in = (self.eval_state_shardings, empty_sharding, eval_target.shardings)
        eval_batch_spec = replicated_batch_slot_spec(args, mesh, eval_in)
        self._runtime_trace("eval.compile_wrapper.begin")
        if args.mpmd_scheduler is None:
            sharded_evaluation_step_function = spx.jit(
                speculative_decoding_step,
                in_shardings=release_batch_slot(eval_in, eval_batch_spec),
                out_shardings=empty_sharding,
                static_argnums=static_argnums,
                **_step_jit_options,
            )
            sharded_evaluation_step_function = wrap_batch_placed(sharded_evaluation_step_function, eval_batch_spec, mesh)
        else:
            sharded_evaluation_step_function = compile_trainer_step(
                speculative_decoding_step,
                in_shardings=eval_in,
                out_shardings=empty_sharding,
                static_argnums=static_argnums,
                mesh=mesh,
                schedule=args.mpmd_scheduler,
                arguments=self.arguments,
            )
        self._runtime_trace("eval.compile_wrapper.end")

        sharded_training_step_function.static_argnums_ = static_argnums
        sharded_evaluation_step_function.static_argnums_ = static_argnums
        try:
            self._extra_forward_flops_per_token = self.target_state.model.flops_per_token(
                include_loss=False, include_backward=False
            )
        except Exception:
            self._extra_forward_flops_per_token = 0.0
        self._extra_backward_flops_per_token = 0.0
        args.ensure_checkpoint_path()
        return TrainerConfigureFunctionOutput(
            sharded_training_step_function=sharded_training_step_function,
            sharded_evaluation_step_function=sharded_evaluation_step_function,
            mesh=mesh,
            checkpoint_manager=args.get_streaming_checkpointer(),
        )

    def _get_preprocess_transform(self) -> SFTPreprocessTransform | None:
        if self._is_pretokenized():
            return None
        return SFTPreprocessTransform(
            tokenizer=self.processing_class,
            max_length=self.arguments.max_length,
            text_field=getattr(self.arguments, "dataset_text_field", None) or "text",
            mask_prompt=resolve_mask_prompt(self.arguments),
            padding=False
            if getattr(self.arguments, "sequence_packing", False) or self._user_data_collator
            else "max_length",
            truncation_mode=self.arguments.truncation_mode,
        )

    def _is_pretokenized(self) -> bool:
        if self._train_source is None or self._source_requires_row_preprocessing(self._train_source):
            return False
        try:
            return "input_ids" in next(iter(self._train_source.open_shard(self._train_source.shard_names[0])))
        except (StopIteration, IndexError):
            return False

    @staticmethod
    def _source_requires_row_preprocessing(source: tp.Any) -> bool:
        cur, seen = source, set()
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            if type(cur).__name__ in {"MixedShardedSource", "ShuffledShardedSource"}:
                return True
            cur = getattr(cur, "_source", None)
        return False

    def _preprocess_batch_input(
        self, state: EasyDeLState, batch: dict[str, tp.Any], is_train: bool
    ) -> tuple[dict[str, tp.Any], dict[str, float | int | str]]:
        batch, infos = super()._preprocess_batch_input(state=state, batch=batch, is_train=is_train)
        return self._apply_assistant_supervision(batch, infos), infos

    @property
    def _train_shared_fn_extra_args(self) -> tuple[EasyDeLState]:
        return (self.target_state,)

    def _configure_eval_config_override(self):
        super()._configure_eval_config_override()
        self._eval_target_state = None
        overrides = getattr(self.arguments, "eval_config_overrides", None)
        if self._eval_graphdef is None or not overrides or self.target_state is None:
            return
        target_gd = self._build_config_override_graphdef(
            model=self.target_state.model,
            overrides=overrides,
            reference_graphstate=self.target_state.graphstate,
            trainable_selector=_selector_matching_graphstate(self.target_state.graphstate),
            label="eval_config_overrides (target)",
            eval_mode=True,
        )
        self._eval_target_state = self.target_state.replace(graphdef=target_gd)

    @property
    def _eval_shared_fn_extra_args(self) -> tuple[EasyDeLState]:
        eval_t = getattr(self, "_eval_target_state", None)
        return (eval_t if eval_t is not None else self.target_state,)
