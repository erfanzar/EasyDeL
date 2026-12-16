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
"""Exploratory Preference Optimization (XPO) trainer.

XPO -- Liu et al. (2024) -- adds an explicit *reference-policy*
exploration bonus on top of a DPO/IPO preference loss.  The trainer
samples one completion per prompt from the current policy and one
from a frozen reference, scores both with a single reward function,
and treats the higher-reward sample as ``chosen``.  This module wires
:class:`XPOTrainer` against the GRPO base class and the JIT-compiled
step in ``_fn``.
"""

from __future__ import annotations

import collections.abc
import typing as tp

import jax
import numpy as np
from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.sharding import replicated_named_sharding
from easydel.infra.utils import ProcessingClassType
from easydel.utils import Registry
from easydel.utils.helpers import capture_time

from .._shared import copy_frozen_policy, drop_optimizer_state
from .._shared.preference_forward_helpers import preference_rewards, require_scored_pairs
from .._shared.reward_scores import reward_scores
from .._shared.rollout_consistency import check_reward_rows
from ..group_relative_policy_optimization.grpo_trainer import GRPOTrainer
from ..metrics import _host_mean_float
from ..trainer_protocol import TrainerConfigureFunctionOutput
from ..training_utils import compile_trainer_step, resolve_straight_through_emulator
from ._fn import xpo_step
from .xpo_config import XPOConfig


def _ensure_state(
    model: EasyDeLBaseModule | EasyDeLState,
    *,
    trainable_selector: tp.Any = "parameters",
) -> EasyDeLState:
    """Convert a model to :class:`EasyDeLState` if it isn't already.

    Args:
        model: Either an :class:`EasyDeLBaseModule` or an existing
            :class:`EasyDeLState` instance. Modules are converted via
            :meth:`EasyDeLBaseModule.to_state`; states pass through
            unchanged.
        trainable_selector: Selector forwarded to
            :meth:`EasyDeLBaseModule.to_state` to decide which subtree
            of parameters is trainable (e.g. ``"parameters"`` for full
            fine-tuning, a LoRA selector for adapter training).

    Returns:
        An :class:`EasyDeLState` carrying the model's parameters and
        optimiser scaffolding.
    """
    return model if isinstance(model, EasyDeLState) else model.to_state(trainable_selector=trainable_selector)


@Registry.register("trainer", "xpo")
class XPOTrainer(GRPOTrainer):
    """Online Exploratory Preference Optimization trainer.

    XPO is an online preference-learning algorithm that interleaves
    DPO-style preference distillation with an explicit exploration
    bonus discouraging excess probability mass on
    *reference-policy* completions. Each training step:

    1. Samples one completion per prompt from the *current policy*
       (``state``) and one from a frozen *reference policy*
       (``self.ref_state``).
    2. Scores both completions through the configured single reward
       function (callable or in-process reward model). Optionally
       applies a missing-EOS penalty to discourage truncated outputs.
    3. Forms a per-prompt preference pair: ``chosen`` is whichever
       sample has the higher reward, ``rejected`` is the other.
    4. Inside :func:`xpo_step` differentiates the joint loss

       ``L = L_DPO(beta; chosen, rejected, ref_state) + alpha * L_exp``

       where ``L_DPO`` is the standard ``"sigmoid"`` Bradley-Terry log-
       sigmoid surrogate (or the IPO squared-margin loss when
       ``loss_type="ipo"``), ``L_exp`` is the summed policy
       log-probability of the *reference* completion, and both ``beta``
       and ``alpha`` come from the schedules in :class:`XPOConfig`.

    Compared to :class:`GRPOTrainer`, XPO fixes
    ``num_return_sequences=1`` because the *exploration* sample comes
    from the reference policy rather than from group sampling, and the
    reward model is restricted to a single function.

    Attributes:
        arguments: :class:`XPOConfig` carrying loss type, beta/alpha
            schedules, reference-model sync cadence, and all GRPO-
            inherited generation/sampling knobs.
        ref_state: Frozen reference policy used both as a generation
            source for the exploratory sample and as the KL anchor in
            the DPO loss. Can be supplied via ``reference_model`` or
            initialised from a deep copy of the policy.
        loss_type_id: Integer code derived from
            ``arguments.loss_type`` (``0`` for ``"sigmoid"``, ``1`` for
            ``"ipo"``); broadcast into the batch so the JITted
            :func:`xpo_step` can branch without retracing.
    """

    arguments: XPOConfig

    def __init__(
        self,
        arguments: XPOConfig,
        model: EasyDeLBaseModule | EasyDeLState,
        reward_funcs: collections.abc.Sequence[tp.Callable] | tp.Callable,
        *,
        reference_model: EasyDeLBaseModule | EasyDeLState | None = None,
        train_dataset: Dataset | IterableDataset | None = None,
        eval_dataset: Dataset | dict[str, Dataset] | IterableDataset | None = None,
        processing_class: ProcessingClassType,
        reward_processing_classes: ProcessingClassType | list[ProcessingClassType] | None = None,
    ):
        """Initialize the XPO trainer.

        Materialises the frozen reference state (when supplied), caches
        the ``beta`` / ``alpha`` schedules and the integer ``loss_type``
        id consumed by :func:`xpo_step`, validates that a single reward
        function is provided, and forwards everything else to the GRPO
        base initializer.

        Args:
            arguments: :class:`XPOConfig` carrying hyperparameters and
                training settings. The ``beta`` and ``alpha`` schedules
                are cached on the instance and re-resolved each step.
            model: Policy model to train. Either an
                :class:`EasyDeLBaseModule` or an :class:`EasyDeLState`.
                Modules are converted to a state via
                :meth:`EasyDeLBaseModule.to_state` using
                ``arguments.trainable_selector``.
            reward_funcs: Single reward function or singleton sequence
                used to score completions. May be a plain callable or an
                :class:`EasyDeLState` reward model. XPO is restricted to
                exactly one reward signal.
            reference_model: Optional frozen reference policy. When
                supplied, it is converted to a state and stored on
                ``self.ref_state``; when omitted, the base class
                allocates the reference from a deep copy of the policy.
            train_dataset: Training dataset of prompts. Required for
                training, optional otherwise.
            eval_dataset: Optional evaluation dataset(s); a dictionary
                value enables multi-suite evaluation.
            processing_class: Tokenizer or processor for encoding
                prompts / decoding completions.
            reward_processing_classes: Optional processing class(es)
                for reward-model inputs. Falls back to
                ``processing_class`` per reward function when ``None``.

        Raises:
            ValueError: If ``reward_funcs`` resolves to anything other
                than a single function/model.
        """

        self._provided_reference_state = (
            _ensure_state(reference_model, trainable_selector=arguments.trainable_selector)
            if reference_model is not None
            else None
        )

        self._beta_schedule = arguments.beta
        self._alpha_schedule = arguments.alpha
        if arguments.loss_type not in ("sigmoid", "ipo"):
            raise ValueError(f"Unsupported XPO `loss_type`: {arguments.loss_type!r}. Expected 'sigmoid' or 'ipo'.")
        self.loss_type_id = 0 if arguments.loss_type == "sigmoid" else 1
        self._current_step = 0
        self._eval_ref_graphdef = None

        if reward_funcs is not None:
            reward_funcs_list = (
                list(reward_funcs)
                if isinstance(reward_funcs, collections.abc.Sequence) and not isinstance(reward_funcs, str | bytes)
                else [reward_funcs]
            )
            if len(reward_funcs_list) != 1:
                raise ValueError("XPOTrainer only supports a single reward function/model.")
            reward_funcs = [
                drop_optimizer_state(rf) if isinstance(rf, EasyDeLState) else rf
                for rf in reward_funcs_list
            ]

        super().__init__(
            arguments=arguments,
            model=model,
            reward_funcs=reward_funcs,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            reward_processing_classes=reward_processing_classes,
        )
        # Only ref_state owns the frozen reference after initialization. In
        # particular, do not retain an explicit state's old optimizer slots.
        self._provided_reference_state = None
        self._sync_current_step(getattr(self, "model_state", None))

    def _create_reference_state(self, model: EasyDeLState) -> EasyDeLState:
        """Resolve XPO's reference before GRPO configures auxiliary forwards.

        Unlike GRPO, XPO consumes reference scores even when beta is zero,
        and its exploration schedule is independent of beta.
        """
        if self._provided_reference_state is not None:
            ref_state = drop_optimizer_state(self._provided_reference_state)
            return self._share_esurge_cache_scope_if_compatible(ref_state, primary_state=model)
        return copy_frozen_policy(model)

    def _get_reward_processing_classes(self) -> list[ProcessingClassType | None]:
        """Normalize reward processing classes to a list aligned to reward functions.

        Resolves the user-facing ``reward_processing_classes`` attribute
        (which may be ``None``, a single processor, or a sequence of
        processors) into a list of the same length as
        ``self.reward_funcs``. A single processor is broadcast to every
        reward function; ``None`` produces an all-``None`` list so
        callers can branch on per-function tokenization.

        Returns:
            list[ProcessingClassType | None]: One processor (or
            ``None``) per reward function, aligned by index.
        """
        reward_processing_classes: list | None = self.reward_processing_classes
        if reward_processing_classes is None:
            return [None] * len(self.reward_funcs)
        if isinstance(reward_processing_classes, (list, tuple)):
            if len(reward_processing_classes) == 0:
                return [None] * len(self.reward_funcs)
            if len(reward_processing_classes) == 1 and len(self.reward_funcs) > 1:
                return list(reward_processing_classes) * len(self.reward_funcs)
            return list(reward_processing_classes)
        return [reward_processing_classes] * len(self.reward_funcs)

    def _sync_current_step(self, state: EasyDeLState | None) -> None:
        """Record the host-side step counter from a live (non-donated) state."""
        step = getattr(state, "step", None)
        if step is None:
            return
        try:
            self._current_step = int(jax.device_get(step))
        except Exception:
            pass

    def _schedule_value(self, schedule: tp.Any, default: float, *, step: int | None = None) -> float:
        """Resolve a scheduled value based on current training progress.

        Args:
            schedule: Either a float value or sequence of floats for epoch-wise scheduling.
            default: Default value to use if schedule is empty or None.
            step: Optional explicit step override; defaults to the host-side
                ``_current_step`` counter (avoiding reads on donated
                ``self.model_state.step`` buffers).

        Returns:
            Current scheduled value based on training progress.
        """
        if isinstance(schedule, collections.abc.Sequence):
            if not schedule:
                return default
            if self.max_training_steps is None or self.arguments.num_train_epochs <= 0:
                return float(schedule[0])
            steps_per_epoch = max(self.max_training_steps // self.arguments.num_train_epochs, 1)
            current_step = int(getattr(self, "_current_step", 0)) if step is None else int(step)
            idx = min(max(current_step, 0) // steps_per_epoch, len(schedule) - 1)
            return float(schedule[idx])
        return float(schedule if schedule is not None else default)

    def _configure_eval_config_override(self):
        """Apply evaluation config overrides to the reference forward as well."""
        super()._configure_eval_config_override()
        self._eval_ref_graphdef = None
        overrides = getattr(self.arguments, "eval_config_overrides", None)
        if self._eval_graphdef is not None and overrides and self.ref_state is not None:
            ref_graphstate = self.ref_state.graphstate
            if hasattr(ref_graphstate, "items"):
                selected_keys = {(collection, path) for collection, path, _ in ref_graphstate.items()}

                def ref_selector(v, path):
                    return (v.kind, path) in selected_keys
            else:
                ref_selector = None
            self._eval_ref_graphdef = self._build_config_override_graphdef(
                model=self.ref_state.model,
                overrides=overrides,
                reference_graphstate=ref_graphstate,
                trainable_selector=ref_selector,
                label="eval_config_overrides (reference)",
                eval_mode=True,
            )

    def _current_beta_value(self) -> float:
        """Get the current beta (KL penalty scaling) value based on training progress.

        Returns:
            Current beta value from schedule or default of 0.1.
        """
        return self._schedule_value(self._beta_schedule, 0.1)

    def _current_alpha_value(self) -> float:
        """Get the current alpha (exploratory weight) value based on training progress.

        Returns:
            Current alpha value from schedule or default of 1e-5.
        """
        return self._schedule_value(self._alpha_schedule, 1e-5)

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Compile the XPO training and evaluation step functions.

        XPO needs the *current policy* state, the prepared preference
        batch, *and* the frozen reference state inside the compiled
        step so :func:`xpo_step` can score the chosen / rejected /
        reference completions in one go. This method:

        * Resolves the optional straight-through emulator from the
          configured quantisation knobs so the policy forward can be
          traced under simulated quantisation while the gradient path
          stays differentiable.
        * Caches the static-argument tuples for both phases under
          ``self._train_shared_fn_static_args`` /
          ``self._eval_shared_fn_static_args``; the eval tuple sets
          ``is_training=False`` so the optimiser branch in
          :func:`xpo_step` is short-circuited.
        * JITs :func:`xpo_step` twice -- once with state donation and
          a ``(state, metrics)`` output for training, once without
          donation and metrics-only output for evaluation. Sharding is
          ``(state_shardings, replicated_batch, ref_state_shardings)``
          so the reference state is consumed in place without being
          re-sharded.
        * Records the reference state as the single extra positional
          argument forwarded by the trainer loop into both compiled
          steps (``self._train_shared_fn_extra_args`` /
          ``self._eval_shared_fn_extra_args``).

        Side effects:
            Ensures the checkpoint directory exists.

        Returns:
            A :class:`TrainerConfigureFunctionOutput` carrying both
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
            self.arguments.logprob_vocab_chunk_size,
            self.arguments.loss_config,
            self.scheduler,
            self.arguments.step_partition_spec,
            self.arguments.gradient_accumulation_steps,
            True,
            straight_through_emulator,
        )
        self._eval_shared_fn_static_args = (
            self.arguments.logprob_vocab_chunk_size,
            self.arguments.loss_config,
            self.scheduler,
            self.arguments.step_partition_spec,
            1,
            False,
            straight_through_emulator,
        )

        static_argnums = (3, 4, 5, 6, 7, 8, 9)
        self._runtime_trace("train.compile_wrapper.begin")
        sharded_training_step_function = compile_trainer_step(
            xpo_step,
            in_shardings=(self.state_shardings, empty_sharding, self.ref_state.shardings),
            out_shardings=(self.state_shardings, empty_sharding),
            donate_argnums=(0,),
            static_argnums=static_argnums,
            mesh=self.model.mesh,
            schedule=self.arguments.mpmd_scheduler,
            arguments=self.arguments,
        )
        self._runtime_trace("train.compile_wrapper.end")
        self._runtime_trace("eval.compile_wrapper.begin")
        eval_ref_state = self._eval_shared_fn_extra_args[0]
        sharded_evaluation_step_function = compile_trainer_step(
            xpo_step,
            in_shardings=(self.eval_state_shardings, empty_sharding, eval_ref_state.shardings),
            out_shardings=empty_sharding,
            static_argnums=static_argnums,
            mesh=self.model.mesh,
            schedule=self.arguments.mpmd_scheduler,
            arguments=self.arguments,
        )
        self._runtime_trace("eval.compile_wrapper.end")

        self.arguments.ensure_checkpoint_path()
        checkpoint_manager = self.arguments.get_streaming_checkpointer()

        return TrainerConfigureFunctionOutput(
            sharded_training_step_function=sharded_training_step_function,
            sharded_evaluation_step_function=sharded_evaluation_step_function,
            mesh=mesh,
            checkpoint_manager=checkpoint_manager,
        )

    def _score_rewards(
        self,
        prompt_ids: jax.Array,
        prompt_mask: jax.Array,
        completion_ids: jax.Array,
        completion_mask: jax.Array,
        *,
        prompt_texts: list[str] | None,
        completion_texts: list[str] | None,
        raw_text: list[str] | None = None,
        reasoning: list[str | None] | None = None,
        tool_calls: list[tp.Any | None] | None = None,
        batch: dict[str, tp.Any] | None = None,
    ) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
        """Score completions using configured reward functions.

        Evaluates each completion using all reward functions and aggregates
        the results. Supports both callable reward functions and EasyDeLState
        reward models.

        Args:
            prompt_ids: Token IDs for the prompt portion.
            prompt_mask: Attention mask for the prompt portion.
            completion_ids: Token IDs for the completion portion.
            completion_mask: Attention mask for the completion portion.
            prompt_texts: Optional prompt strings (needed for text-based reward funcs).
            completion_texts: Optional completion strings (needed for text-based reward funcs).

        Returns:
            Tuple of (total_rewards, reward_breakdown) where total_rewards is
            the sum across all reward functions and reward_breakdown is a dict
            mapping reward function names to their individual scores.
        """
        rewards = []
        breakdown: dict[str, jnp.ndarray] = {}
        reward_processing_classes = self._get_reward_processing_classes()
        for reward_func, reward_processing_class in zip(self.reward_funcs, reward_processing_classes, strict=False):
            name = getattr(reward_func, "__name__", None) or reward_func.__class__.__name__
            if isinstance(reward_func, EasyDeLState) and (
                reward_processing_class is None or reward_processing_class is self.processing_class
            ):
                reward_inputs = {
                    "input_ids": jnp.concatenate([prompt_ids, completion_ids], axis=1),
                    "attention_mask": jnp.concatenate([prompt_mask, completion_mask], axis=1),
                }
                logits = reward_func.apply_fn(
                    reward_func.graphdef,
                    reward_func.graphstate,
                    reward_func.graphother,
                    reward_inputs,
                ).logits
                values = jnp.asarray(reward_scores(logits), dtype=jnp.float32)
            else:
                if prompt_texts is None or completion_texts is None:
                    raise ValueError(
                        "Text prompts are required for text-based reward functions or mismatched tokenizers."
                    )
                if isinstance(reward_func, EasyDeLState):
                    if reward_processing_class is None:
                        raise ValueError("Reward processing class must be provided when using EasyDeL reward models.")
                    texts = [p + c for p, c in zip(prompt_texts, completion_texts, strict=False)]
                    tokenized = reward_processing_class(
                        texts,
                        return_tensors="np",
                        padding="max_length",
                        padding_side="right",
                        add_special_tokens=False,
                        truncation=True,
                        return_attention_mask=True,
                        max_length=self.arguments.max_length,
                    )
                    logits = reward_func.apply_fn(
                        reward_func.graphdef,
                        reward_func.graphstate,
                        reward_func.graphother,
                        dict(tokenized),
                    ).logits
                    values = jnp.asarray(reward_scores(logits), dtype=jnp.float32)
                else:
                    reward_call_kwargs = self._build_reward_call_kwargs(
                        reward_func,
                        prompts=prompt_texts,
                        completions=completion_texts,
                        raw_completions=raw_text,
                        prompt_texts=prompt_texts,
                        completion_texts=completion_texts,
                        raw_text=raw_text,
                        reasoning=reasoning,
                        tool_calls=tool_calls,
                        batch=batch,
                        max_length=self.arguments.max_length,
                    )
                    outputs = reward_func(**reward_call_kwargs)
                    values = jnp.asarray(np.asarray(list(outputs), dtype=np.float32))
            rewards.append(values)
            breakdown[name] = values

        check_reward_rows(self, *rewards)
        return preference_rewards(rewards, getattr(self, "reward_weights", None)), breakdown

    def _gather_scalar(self, value: float, batch_size: int) -> jnp.ndarray:
        """Create a scalar array and gather across all devices.

        Args:
            value: Scalar value to broadcast.
            batch_size: Size of the batch dimension.

        Returns:
            Array of shape (batch_size,) filled with the value, gathered across devices.
        """
        arr = jnp.full((batch_size,), value, dtype=jnp.float32)
        return self._all_gather(arr)

    def _preprocess_batch_input(
        self,
        state: EasyDeLState,
        batch: dict[str, jax.Array],
        is_train: bool,
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        """Preprocess a batch by generating completions and computing rewards.

        Generates completions from both the policy and reference models,
        scores them using reward functions, determines preference pairs,
        and prepares the batch for the XPO training step.

        Args:
            state: Current policy model state.
            batch: Input batch containing prompt token IDs and attention masks.
            is_train: Whether this is for training or evaluation.

        Returns:
            Tuple of (processed_batch, metrics_dict) where processed_batch contains
            all necessary tensors for the XPO step and metrics_dict contains
            generation times, rewards, and other preprocessing metrics.
        """
        self._sync_current_step(state)
        batch = self._apply_user_data_collator(batch)
        # Purify batch first to handle list of dicts (uncollated batch)
        reward_sidechannels = self._extract_reward_batch_sidechannels(batch)
        batch = self._purify_batch(batch)
        reward_batch = {**batch, **reward_sidechannels}
        with capture_time() as preprocessing_time_fn:
            prompt_ids = batch["input_ids"]
            prompt_mask = batch["attention_mask"]

            with capture_time() as policy_time_fn:
                policy_results = self.rollout(
                    input_ids=prompt_ids,
                    attention_mask=prompt_mask,
                    state=state,
                    apply_chat_template=False,
                    shard_inputs=False,
                    all_gather=False,
                    config_overrides={"num_return_sequences": 1},
                )
                jax.block_until_ready(policy_results.sequences)
                prompt_ids = policy_results.prompt_ids
                prompt_mask = policy_results.prompt_mask
                policy_completion_ids = policy_results.completion_ids
                policy_completion_mask = policy_results.completion_mask
            policy_generation_time = policy_time_fn()

            beta_value = self._current_beta_value()
            alpha_value = self._current_alpha_value()
            if beta_value == 0.0 and alpha_value == 0.0:
                ref_results = policy_results
                ref_completion_ids = policy_completion_ids
                ref_completion_mask = policy_completion_mask
                ref_generation_time = 0.0
            else:
                active_ref_state = self.ref_state
                eval_ref_graphdef = getattr(self, "_eval_ref_graphdef", None)
                if not is_train and eval_ref_graphdef is not None and active_ref_state is not None:
                    active_ref_state = active_ref_state.replace(graphdef=eval_ref_graphdef)
                with capture_time() as ref_time_fn:
                    ref_results = self.rollout(
                        input_ids=prompt_ids,
                        attention_mask=prompt_mask,
                        state=active_ref_state,
                        apply_chat_template=False,
                        shard_inputs=False,
                        all_gather=False,
                        config_overrides={"num_return_sequences": 1},
                    )
                    jax.block_until_ready(ref_results.sequences)
                    ref_completion_ids = ref_results.completion_ids
                    ref_completion_mask = ref_results.completion_mask
                ref_generation_time = ref_time_fn()

        preprocessing_time = preprocessing_time_fn()

        reward_processing_classes = self._get_reward_processing_classes()
        needs_text_for_rewards = any(
            not isinstance(rf, EasyDeLState) or (rpc is not None and rpc is not self.processing_class)
            for rf, rpc in zip(self.reward_funcs, reward_processing_classes, strict=False)
        )

        prompt_texts: list[str] | None = None
        policy_texts: list[str] | None = None
        ref_texts: list[str] | None = None
        if needs_text_for_rewards:
            prompt_texts = list(
                self.processing_class.batch_decode(
                    np.asarray(jax.device_get(prompt_ids)),
                    skip_special_tokens=True,
                )
            )
            policy_texts = self._coerce_generation_texts(policy_results.text)
            ref_texts = self._coerce_generation_texts(ref_results.text)
            if not policy_texts:
                policy_texts = list(
                    self.processing_class.batch_decode(
                        np.asarray(jax.device_get(policy_completion_ids)),
                        skip_special_tokens=True,
                    )
                )
            if not ref_texts:
                ref_texts = list(
                    self.processing_class.batch_decode(
                        np.asarray(jax.device_get(ref_completion_ids)),
                        skip_special_tokens=True,
                    )
                )

        policy_raw_texts = self._coerce_generation_texts(
            policy_results.raw_text,
            fallback=policy_texts,
        )
        ref_raw_texts = self._coerce_generation_texts(
            ref_results.raw_text,
            fallback=ref_texts,
        )
        policy_target_len = int(policy_completion_ids.shape[0])
        ref_target_len = int(ref_completion_ids.shape[0])
        policy_reasoning = self._coerce_optional_generation_texts(
            policy_results.reasoning,
            target_len=policy_target_len,
        )
        policy_tool_calls = self._coerce_generation_metadata_list(
            policy_results.tool_calls,
            target_len=policy_target_len,
        )
        ref_reasoning = self._coerce_optional_generation_texts(
            ref_results.reasoning,
            target_len=ref_target_len,
        )
        ref_tool_calls = self._coerce_generation_metadata_list(
            ref_results.tool_calls,
            target_len=ref_target_len,
        )

        policy_scores, reward_breakdown = self._score_rewards(
            prompt_ids,
            prompt_mask,
            policy_completion_ids,
            policy_completion_mask,
            prompt_texts=prompt_texts,
            completion_texts=policy_texts,
            raw_text=policy_raw_texts,
            reasoning=policy_reasoning,
            tool_calls=policy_tool_calls,
            batch=reward_batch,
        )
        ref_scores, _ = self._score_rewards(
            prompt_ids,
            prompt_mask,
            ref_completion_ids,
            ref_completion_mask,
            prompt_texts=prompt_texts,
            completion_texts=ref_texts,
            raw_text=ref_raw_texts,
            reasoning=ref_reasoning,
            tool_calls=ref_tool_calls,
            batch=reward_batch,
        )

        if self.arguments.missing_eos_penalty is not None:
            eos_id = getattr(self.processing_class, "eos_token_id", None)
            if eos_id is not None:
                eos_ids = eos_id if isinstance(eos_id, (list, tuple)) else [eos_id]
                eos_tensor = jnp.asarray(eos_ids)
                policy_eos = (jnp.isin(policy_completion_ids, eos_tensor) & policy_completion_mask.astype(bool)).any(
                    axis=1
                )
                ref_eos = (jnp.isin(ref_completion_ids, eos_tensor) & ref_completion_mask.astype(bool)).any(axis=1)
                penalty = self.arguments.missing_eos_penalty
                policy_scores = policy_scores - jnp.where(policy_eos, 0.0, penalty)
                ref_scores = ref_scores - jnp.where(ref_eos, 0.0, penalty)

        require_scored_pairs(policy_scores, ref_scores)
        chosen_mask = policy_scores >= ref_scores
        chosen_scores = jnp.where(chosen_mask, policy_scores, ref_scores)
        rejected_scores = jnp.where(chosen_mask, ref_scores, policy_scores)

        metrics_dict: dict[str, float | int | str] = {
            "rewards/chosen": _host_mean_float(chosen_scores),
            "rewards/rejected": _host_mean_float(rejected_scores),
            "rewards/policy": _host_mean_float(policy_scores),
            "rewards/reference": _host_mean_float(ref_scores),
            "rewards/margins": _host_mean_float(policy_scores - ref_scores),
            "rewards/chosen_margins": _host_mean_float(chosen_scores - rejected_scores),
            "policy_generation_time": policy_generation_time,
            "reference_generation_time": ref_generation_time,
            "preprocessing_time": preprocessing_time,
            "beta": beta_value,
            "alpha": alpha_value,
        }
        for name, value in reward_breakdown.items():
            metrics_dict[f"reward/{name}"] = _host_mean_float(value)
        if is_train:
            self._log_training_generations_to_wandb(
                state=state,
                prompts=prompt_texts if prompt_texts is not None else prompt_ids,
                prompt_mask=None if prompt_texts is not None else prompt_mask,
                completions=policy_texts,
                completion_ids=policy_completion_ids,
                completion_mask=policy_completion_mask,
                generation_time=policy_generation_time,
                reasoning=policy_reasoning,
                tool_calls=policy_tool_calls,
                source="policy",
            )
            self._log_training_generations_to_wandb(
                state=state,
                prompts=prompt_texts if prompt_texts is not None else prompt_ids,
                prompt_mask=None if prompt_texts is not None else prompt_mask,
                completions=ref_texts,
                completion_ids=ref_completion_ids,
                completion_mask=ref_completion_mask,
                generation_time=ref_generation_time,
                reasoning=ref_reasoning,
                tool_calls=ref_tool_calls,
                source="reference",
            )

        processed_batch = {
            "prompt_ids": self._all_gather(prompt_ids),
            "prompt_mask": self._all_gather(prompt_mask),
            "policy_completion_ids": self._all_gather(policy_completion_ids),
            "policy_completion_mask": self._all_gather(policy_completion_mask),
            "ref_completion_ids": self._all_gather(ref_completion_ids),
            "ref_completion_mask": self._all_gather(ref_completion_mask),
            "chosen_mask": self._all_gather(chosen_mask),
            "beta": self._gather_scalar(beta_value, prompt_ids.shape[0]),
            "alpha": self._gather_scalar(alpha_value, prompt_ids.shape[0]),
            "loss_type": self._gather_scalar(float(self.loss_type_id), prompt_ids.shape[0]),
        }
        return processed_batch, metrics_dict

    @property
    def _train_shared_fn_extra_args(self) -> tuple[tp.Any, ...]:
        """Forward the *live* reference state alongside the shared training step.

        Resolved per call rather than captured once at compile time: the
        reference state can be rebound by :meth:`GRPOTrainer.on_step_end`'s
        optional periodic sync, and a cached tuple would keep feeding the
        loss the original frozen state.
        """
        return (self.ref_state,)

    @property
    def _eval_shared_fn_extra_args(self) -> tuple[tp.Any, ...]:
        """Forward the live reference state (with eval graphdef when active)."""
        ref_state = self.ref_state
        graphdef = getattr(self, "_eval_ref_graphdef", None)
        if graphdef is not None and ref_state is not None:
            ref_state = ref_state.replace(graphdef=graphdef)
        return (ref_state,)

    def on_step_end(self, state: EasyDeLState, metrics, step: int):
        """Track host-side step progress and delegate reference syncing to GRPO."""
        self._current_step = int(step)
        return super().on_step_end(state=state, metrics=metrics, step=step)
