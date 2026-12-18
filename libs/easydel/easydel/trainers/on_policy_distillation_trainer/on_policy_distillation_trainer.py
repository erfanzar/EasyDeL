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
"""On-policy knowledge distillation trainer.

Wires :class:`OnPolicyDistillationTrainer`, an extension of
:class:`Trainer` that rolls out the *student's* (or, optionally, the
teacher's) own completions during training and applies a temperature-
softened KL-divergence distillation loss on the generated tokens.
Compared to offline distillation this keeps the training distribution
on-policy and avoids stale teacher caches.
"""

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

from .._shared import drop_optimizer_state
from ..async_rollout_mixin import AsyncRolloutMixin
from ..metrics import _host_mean_float
from ..model_loading import disable_state_dropout, reject_string_model_id
from ..prompt_transforms import GRPOPreprocessTransform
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
class OnPolicyDistillationTrainer(AsyncRolloutMixin, Trainer):
    """On-policy knowledge distillation trainer.

    Unlike standard (offline) distillation which distills on a fixed dataset,
    this trainer generates completions from prompts during training and then
    distills teacher knowledge on the generated sequences. This ensures the
    distillation signal is always on-policy with respect to the student.

    Training loop:
        1. Sample prompts from the dataset
        2. Student (or teacher) generates completions from prompts
        3. Both teacher and student score the generated sequences (forward pass)
        4. KL divergence loss is computed on the generated tokens
        5. Student is updated via gradient descent

    Attributes:
        teacher_state: State of the teacher model (frozen during training).
        arguments: OnPolicyDistillationConfig with training hyperparameters.

    Example:
        >>> config = OnPolicyDistillationConfig(
        ...     temperature=3.0,
        ...     alpha=0.9,
        ...     max_prompt_length=512,
        ...     max_completion_length=256,
        ...     learning_rate=2e-5,
        ... )
        >>> trainer = OnPolicyDistillationTrainer(
        ...     arguments=config,
        ...     student_model=student,
        ...     teacher_model=teacher,
        ...     train_dataset=dataset,
        ...     processing_class=tokenizer,
        ... )
        >>> trainer.train()
    """

    supports_sequence_packing: tp.ClassVar[bool] = False  # RL/online or paired-preference: warn-and-ignore packing

    teacher_state: EasyDeLState
    arguments: OnPolicyDistillationConfig  # type hinting

    def __init__(
        self,
        arguments: OnPolicyDistillationConfig,
        processing_class: ProcessingClassType,
        student_model: EasyDeLBaseModule | EasyDeLState | None = None,
        teacher_model: EasyDeLBaseModule | EasyDeLState | None = None,
        train_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        eval_dataset: Dataset | IterableDataset | ShardedDataSource | dict[str, Dataset] | None = None,
    ):
        """Initialize the on-policy distillation trainer.

        Args:
            arguments (OnPolicyDistillationConfig): Training configuration.
            processing_class (ProcessingClassType): Tokenizer or processor
                used for both prompt encoding and generation.
            student_model (EasyDeLBaseModule | EasyDeLState | None): The
                student model to be trained. Plain modules are converted to
                a state via ``model.to_state(...)``.
            teacher_model (EasyDeLBaseModule | EasyDeLState | None): The
                frozen teacher model. Plain modules are converted to a
                state.
            train_dataset (Dataset | IterableDataset | ShardedDataSource | None):
                Prompt-only training dataset.
            eval_dataset (Dataset | IterableDataset | ShardedDataSource |
                dict[str, Dataset] | None): Optional evaluation dataset(s).

        Raises:
            TypeError: If ``arguments`` is not an
                :class:`OnPolicyDistillationConfig`.
        """
        tokenizer = processing_class
        if hasattr(processing_class, "tokenizer"):
            tokenizer = processing_class.tokenizer
        if getattr(tokenizer, "pad_token", None) is None and hasattr(tokenizer, "eos_token"):
            tokenizer.pad_token = tokenizer.eos_token
        if not isinstance(arguments, OnPolicyDistillationConfig):
            raise TypeError("passed argument must be an `OnPolicyDistillationConfig`.")

        self.arguments = arguments

        if isinstance(student_model, str):
            reject_string_model_id(student_model, role="student model")
        if student_model is None:
            raise ValueError("`student_model` must be provided for OnPolicyDistillationTrainer.")
        if isinstance(teacher_model, str):
            reject_string_model_id(teacher_model, role="teacher model")
        if teacher_model is None:
            raise ValueError("`teacher_model` must be provided for OnPolicyDistillationTrainer.")

        if not isinstance(student_model, EasyDeLState):
            student_model = student_model.to_state(trainable_selector=arguments.trainable_selector)
        if not isinstance(teacher_model, EasyDeLState):
            teacher_model.eval()
            teacher_model = teacher_model.to_state()
        if getattr(arguments, "disable_dropout", False):
            student_model = disable_state_dropout(student_model)
        teacher_model = disable_state_dropout(teacher_model)

        self.teacher_state = self._share_esurge_cache_scope_if_compatible(
            drop_optimizer_state(teacher_model),
            primary_state=student_model,
        )
        self._eval_teacher_graphdef = None
        self.processing_class = processing_class

        pad_token_id = getattr(processing_class, "pad_token_id", None)
        if pad_token_id is None and hasattr(processing_class, "tokenizer"):
            pad_token_id = getattr(processing_class.tokenizer, "pad_token_id", None)
        self.padding_value = 0 if pad_token_id is None else int(pad_token_id)

        super().__init__(
            arguments=arguments,
            dataset_train=train_dataset,
            dataset_eval=eval_dataset,
            model_state=student_model,
            data_collator=None,
            processing_class=processing_class,
        )
        if self.teacher_state is not None:
            self.teacher_state = self._share_esurge_cache_scope_if_compatible(
                self.teacher_state,
                primary_state=self.model_state,
            )

    def _get_preprocess_transform(self) -> GRPOPreprocessTransform | None:
        """Build the lazy prompt-only preprocessing transform for the training source.

        On-policy distillation trains on the *student's own generations*,
        so the dataset only needs to provide prompts. The transform
        reuses the GRPO-style :class:`GRPOPreprocessTransform`, which
        applies the chat template (when ``skip_apply_chat_template`` is
        False), tokenises the prompt, and left-pads / truncates it to
        ``arguments.max_prompt_length``. It is intentionally lazy so the
        per-sample work happens inside the data loader instead of an
        eager ``Dataset.map``.

        Returns:
            A configured :class:`GRPOPreprocessTransform`, or ``None``
            when :meth:`_is_pretokenized` reports that the source already
            emits ``input_ids`` and the transform would be a no-op.
        """
        if self._is_pretokenized():
            return None
        return GRPOPreprocessTransform(
            tokenizer=self.processing_class,
            max_prompt_length=self.arguments.max_prompt_length,
            skip_apply_chat_template=self.arguments.skip_apply_chat_template,
        )

    def _is_pretokenized(self) -> bool:
        """Check whether the bound training source already exposes tokenised prompts.

        Peeks at the first row of the first shard and reports whether
        the column ``"input_ids"`` is present. This is the signal the
        trainer uses to skip :class:`GRPOPreprocessTransform` and feed
        rows directly to the prompt collator.

        Returns:
            ``True`` when the first sample of the first shard contains
            ``"input_ids"``; ``False`` if the source is unset, the shard
            is empty, or the field is absent.
        """
        if self._train_source is None:
            return False
        try:
            sample = next(iter(self._train_source.open_shard(self._train_source.shard_names[0])))
            return "input_ids" in sample
        except (StopIteration, IndexError):
            return False

    def create_grain_collect_function(
        self,
        max_sequence_length: int,
        truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end",
    ) -> tp.Callable:
        """Construct the Grain collator that left-pads prompt-only batches.

        On-policy distillation only batches *prompts* prior to
        generation; completions are produced inside
        :meth:`_preprocess_batch_input`. The collator therefore left-
        pads tokenised prompts to ``arguments.max_prompt_length`` using
        the resolved ``self.padding_value`` so that generation receives a
        contiguous, right-aligned prefix.

        Args:
            max_sequence_length: Accepted for interface compatibility
                with :class:`Trainer`; the prompt budget is taken from
                the config.
            truncation_mode: Accepted for interface compatibility with
                :class:`Trainer`; unused -- the GRPO collator left-pads
                rather than truncating.

        Returns:
            A freshly built :class:`GRPODataCollatorGrain` bound to the
            configured prompt length and pad token.
        """
        from ..utils import GRPODataCollatorGrain

        return GRPODataCollatorGrain(
            max_prompt_length=self.arguments.max_prompt_length,
            pad_token_id=self.padding_value,
        )

    def create_tfds_collect_function(
        self,
        max_sequence_length: int,
        truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end",
    ) -> tp.Callable:
        """Construct the TFDS collator that left-pads prompt-only batches.

        TFDS analogue of :meth:`create_grain_collect_function`. The
        returned collator pads tokenised prompts to
        ``arguments.max_prompt_length`` with ``self.padding_value`` and
        does not produce any completion tensors -- those are generated
        on-the-fly during :meth:`_preprocess_batch_input`.

        Args:
            max_sequence_length: Accepted for interface compatibility
                with :class:`Trainer`; ignored.
            truncation_mode: Accepted for interface compatibility with
                :class:`Trainer`; ignored.

        Returns:
            A freshly built :class:`GRPODataCollatorTFDS`.
        """
        from ..utils import GRPODataCollatorTFDS

        return GRPODataCollatorTFDS(
            max_prompt_length=self.arguments.max_prompt_length,
            pad_token_id=self.padding_value,
        )

    def _configure_eval_config_override(self):
        """Apply evaluation config overrides to the frozen teacher forward as well."""
        super()._configure_eval_config_override()
        self._eval_teacher_graphdef = None
        overrides = getattr(self.arguments, "eval_config_overrides", None)
        if self._eval_graphdef is not None and overrides and self.teacher_state is not None:
            teacher_graphstate = self.teacher_state.graphstate
            if hasattr(teacher_graphstate, "items"):
                selected_keys = {(collection, path) for collection, path, _ in teacher_graphstate.items()}

                def teacher_selector(v, path):
                    return (v.kind, path) in selected_keys
            else:
                teacher_selector = None
            self._eval_teacher_graphdef = self._build_config_override_graphdef(
                model=self.teacher_state.model,
                overrides=overrides,
                reference_graphstate=teacher_graphstate,
                trainable_selector=teacher_selector,
                label="eval_config_overrides (teacher)",
                eval_mode=True,
            )

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Compile the training/eval distillation steps with teacher-state plumbing.

        The on-policy distillation step takes the *student* state (which
        is differentiated/optimised), the prepared batch, and the
        *teacher* state (frozen, no gradient) as positional inputs. The
        method:

        * Resolves the optional straight-through emulator from the
          configured quantisation knobs so the student forward can be
          traced under simulated quantisation while keeping the gradient
          path differentiable.
        * Caches static argument tuples for both train and eval; the
          eval tuple sets ``is_training=False`` and clears the
          straight-through emulator.
        * JITs :func:`on_policy_distillation_step` twice -- once with
          state donation and full ``(state, metrics)`` outputs for
          training, once without donation and metrics-only output for
          evaluation. The student state is donated, the batch and
          metrics ride on a replicated sharding, and the teacher state
          flows through with its own resident sharding so the teacher
          forward never gets re-sharded.
        * Computes the per-token FLOP overhead added by the teacher
          forward (with both loss and backward semantics enabled by
          ``flops_per_token``) and stashes it under
          ``self._extra_forward_flops_per_token`` /
          ``self._extra_backward_flops_per_token`` for downstream
          throughput accounting.

        Returns:
            A :class:`TrainerConfigureFunctionOutput` carrying the two
            compiled step functions, the active mesh, and the streaming
            checkpoint manager.
        """
        mesh = self.model.mesh
        empty_sharding = replicated_named_sharding(mesh)

        straight_through_emulator = resolve_straight_through_emulator(
            quantization_mode=self.arguments.quantization_mode,
            quantization_group_size=self.arguments.quantization_group_size,
            quantization_bits=self.arguments.quantization_bits,
            tensor_straight_through=self.arguments.tensor_straight_through,
            straight_through_emulator=self.arguments.straight_through_emulator,
        )

        self._train_shared_fn_static_args = (
            self.arguments.loss_config,
            self.scheduler,
            self.arguments.step_partition_spec,
            self.arguments.gradient_accumulation_steps,
            True,  # is_training
            self.arguments.temperature,
            self.arguments.alpha,
            straight_through_emulator,
            self.arguments.logits_chunk_size,
            self.arguments.beta,
            self.arguments.cakld_gamma,
            self.arguments.loss_top_k,
            self.arguments.loss_add_tail,
            self.arguments.distillation_mode,
            self.arguments.trust_region_top_k,
            self.arguments.trust_region_seed,
            self.arguments.trust_region_sampling_temperature,
        )

        static_argnames = tuple(range(3, 20))

        self._runtime_trace("train.compile_wrapper.begin")
        sharded_training_step_function = compile_trainer_step(
            on_policy_distillation_step,
            in_shardings=(self.state_shardings, empty_sharding, self.teacher_state.shardings),
            out_shardings=(self.state_shardings, empty_sharding),
            donate_argnums=(0,),
            static_argnums=static_argnames,
            mesh=self.model.mesh,
            schedule=self.arguments.mpmd_scheduler,
            arguments=self.arguments,
        )
        self._runtime_trace("train.compile_wrapper.end")

        self._eval_shared_fn_static_args = (
            self.arguments.loss_config,
            self.scheduler,
            self.arguments.step_partition_spec,
            1,
            False,  # is_training
            self.arguments.temperature,
            self.arguments.alpha,
            None,  # straight_through_emulator
            self.arguments.logits_chunk_size,
            self.arguments.beta,
            self.arguments.cakld_gamma,
            self.arguments.loss_top_k,
            self.arguments.loss_add_tail,
            self.arguments.distillation_mode,
            self.arguments.trust_region_top_k,
            self.arguments.trust_region_seed,
            self.arguments.trust_region_sampling_temperature,
        )

        self._runtime_trace("eval.compile_wrapper.begin")
        eval_teacher_state = self._eval_shared_fn_extra_args[0]
        sharded_evaluation_step_function = compile_trainer_step(
            on_policy_distillation_step,
            in_shardings=(self.eval_state_shardings, empty_sharding, eval_teacher_state.shardings),
            out_shardings=empty_sharding,
            static_argnums=static_argnames,
            mesh=self.model.mesh,
            schedule=self.arguments.mpmd_scheduler,
            arguments=self.arguments,
        )
        self._runtime_trace("eval.compile_wrapper.end")

        flops_per_tkn = self.teacher_state.model.flops_per_token(include_loss=True, include_backward=False)
        self._extra_forward_flops_per_token = flops_per_tkn
        self._extra_backward_flops_per_token = 0.0

        self.arguments.ensure_checkpoint_path()
        return TrainerConfigureFunctionOutput(
            sharded_training_step_function=sharded_training_step_function,
            sharded_evaluation_step_function=sharded_evaluation_step_function,
            mesh=mesh,
            checkpoint_manager=self.arguments.get_streaming_checkpointer(),
        )

    def _preprocess_batch_input(
        self,
        state: EasyDeLState,
        batch: dict[str, tp.Any],
        is_train: bool,
    ) -> tuple[dict[str, tp.Any], dict[str, float | int | str]]:
        """Generate completions from prompts and prepare the distillation batch.

        This is the core on-policy step: prompts are extracted from the batch,
        completions are generated (outside gradient computation), and the full
        sequences are assembled for the distillation step function.

        Args:
            state (EasyDeLState): Current student state, used as the generator
                state when ``generate_with_teacher`` is False.
            batch (dict[str, tp.Any]): Raw input batch with at minimum
                ``input_ids`` and ``attention_mask`` for prompts.
            is_train (bool): Whether this preprocessing is for training
                (currently unused -- behavior is identical for eval).

        Returns:
            tuple[dict[str, tp.Any], dict[str, float | int | str]]: A pair of
            (prepared_batch, auxiliary_metrics). ``prepared_batch`` contains
            ``input_ids``, ``attention_mask``, and ``completion_mask`` for the
            full prompt+completion sequence; auxiliary metrics include
            generation/preprocessing wallclock and mean completion length.
        """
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

            # Apply the same effective temperature to compiled generation and eSurge.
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
                prompt_ids = results.prompt_ids
                prompt_mask = results.prompt_mask
                completion_ids = results.completion_ids

            generation_time = generation_time_fn()

            # Build completion mask (mask up to first EOS, inclusive) and intersect
            # with the rollout engine's valid-token mask so stop-string / non-EOS
            # completions do not train on right-padded PAD tokens.
            completion_mask = self._make_attn_mask(completion_ids)
            if results.completion_mask is not None:
                completion_mask = completion_mask * results.completion_mask.astype(completion_mask.dtype)

            # Derive generation factor from actual shapes
            generation_factor = completion_ids.shape[0] // max(prompt_mask.shape[0], 1)
            generation_factor = max(generation_factor, 1)

            # Repeat prompt tensors to match the number of generations
            expanded_prompt_ids = prompt_ids.repeat(generation_factor, 0) if generation_factor > 1 else prompt_ids
            expanded_prompt_mask = prompt_mask.repeat(generation_factor, 0) if generation_factor > 1 else prompt_mask

            input_ids_full = jnp.concatenate([expanded_prompt_ids, completion_ids], axis=1)
            attention_mask_full = jnp.concatenate([expanded_prompt_mask, completion_mask], axis=1)

            # Build a loss mask that is zero for prompt tokens and uses completion_mask for generated tokens
            prompt_zero_mask = jnp.zeros_like(expanded_prompt_mask)
            loss_mask = jnp.concatenate([prompt_zero_mask, completion_mask], axis=1)

            # Gather to replicated sharding
            input_ids_full = self._all_gather(input_ids_full)
            attention_mask_full = self._all_gather(attention_mask_full)
            loss_mask = self._all_gather(loss_mask)

        preprocessing_time = preprocessing_time_fn()

        completion_length = jnp.sum(completion_mask, -1)
        metrics_dict: dict[str, float | int | str] = {
            "completion_length": _host_mean_float(completion_length),
            "generation_time": generation_time,
            "preprocessing_time": preprocessing_time,
        }
        if is_train:
            completion_texts = self._coerce_generation_texts(results.text, fallback=results.raw_text) or None
            self._log_training_generations_to_wandb(
                state=state,
                prompts=expanded_prompt_ids,
                prompt_mask=expanded_prompt_mask,
                completions=completion_texts,
                completion_ids=completion_ids,
                completion_mask=completion_mask,
                generation_time=generation_time,
                reasoning=self._coerce_optional_generation_texts(
                    results.reasoning,
                    target_len=int(completion_ids.shape[0]),
                ),
                tool_calls=self._coerce_generation_metadata_list(
                    results.tool_calls,
                    target_len=int(completion_ids.shape[0]),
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

    @property
    def _train_shared_fn_extra_args(self) -> tuple[tp.Any]:
        """Extra positional args appended to the training step call.

        Returns:
            tuple[tp.Any]: Single-element tuple containing the teacher state.
        """
        return (self.teacher_state,)

    @property
    def _eval_shared_fn_extra_args(self) -> tuple[tp.Any]:
        """Extra positional args appended to the evaluation step call.

        Returns:
            tuple[tp.Any]: Single-element tuple containing the teacher state
            (with the eval override graphdef when configured).
        """
        teacher_state = self.teacher_state
        graphdef = getattr(self, "_eval_teacher_graphdef", None)
        if graphdef is not None and teacher_state is not None:
            teacher_state = teacher_state.replace(graphdef=graphdef)
        return (teacher_state,)
