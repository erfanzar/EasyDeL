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

"""Proximal Policy Optimization (PPO) trainer for RLHF.

This module implements the PPOTrainer class for training language models with
Proximal Policy Optimization. PPO is a policy gradient method that uses clipped
surrogate objectives to ensure stable policy updates during reinforcement learning
from human feedback (RLHF).

The trainer supports:
- Online generation of completions
- Multiple reward functions with configurable weights
- Value head for advantage estimation (GAE)
- KL penalty against a frozen reference model
- Clipped policy and value function objectives
"""

from __future__ import annotations

import typing as tp
from functools import partial

import jax
import numpy as np
import spectrax as spx
from jax import numpy as jnp
from spectrax import with_sharding_constraint
from transformers import AutoTokenizer

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.errors import EasyDeLBreakRequest, EasyDeLTimerError
from easydel.infra.loss_utils import LossMetrics
from easydel.infra.sharding import replicated_named_sharding
from easydel.infra.utils import ProcessingClassType
from easydel.utils import Registry
from easydel.utils.helpers import capture_time, get_logger  # pyright: ignore[reportPrivateLocalImportUsage]

from .._logprob_utils import (
    compute_per_token_logps_and_entropies_from_hidden_states,
    compute_token_logps_and_entropies_chunked,
    resolve_lmhead_chunksize,
)
from .._shared import copy_frozen_policy, drop_optimizer_state
from .._shared.policy_losses import _MAX_SAFE_LOG_RATIO, _MIN_SAFE_LOG_RATIO
from .._shared.reward_scores import reward_scores
from .._shared.rollout_consistency import check_reward_rows
from ..async_rollout_mixin import AsyncRolloutMixin
from ..metrics import _host_mean_float, _host_scalar_float
from ..model_loading import reject_string_model_id
from ..prompt_transforms import GRPOPreprocessTransform
from ..reward_protocol import RewardProtocol, normalize_reward_state, render_reward_texts, resolve_reward_weights
from ..trainer.trainer import Trainer
from ..trainer_protocol import TrainerConfigureFunctionOutput
from ..training_utils import (
    compile_trainer_step,
    resolve_straight_through_emulator,
)
from ._fn import compute_gae, length_adaptive_gae_lambda, ppo_step
from .modeling_value_head import CausalLMWithValueHead
from .ppo_config import PPOConfig

if tp.TYPE_CHECKING:
    from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]

    from easydel.data.core.protocols import ShardedDataSource

logger = get_logger(__name__)
RewardFunc = EasyDeLBaseModule | EasyDeLState | RewardProtocol | tp.Callable[[list, list], list[float]]


def _materialize_like_rollout(host: np.ndarray, template: jax.Array | np.ndarray) -> jax.Array:
    """Place a host mask array onto ``template``'s global replicated mesh sharding when present."""
    sharding = getattr(template, "sharding", None)
    mesh = getattr(sharding, "mesh", None)
    if mesh is not None and not getattr(mesh, "empty", False):
        target = replicated_named_sharding(mesh)
        return jax.make_array_from_callback(host.shape, target, lambda index: host[index])
    return jnp.asarray(host)


def _ppo_rollout_masks(
    completion_ids: jax.Array,
    rollout_mask: jax.Array | None,
    eos_ids: jax.Array | tp.Sequence[int],
    finish_reasons: list[str | None],
) -> tuple[jax.Array, jax.Array]:
    """Keep generated tokens through the first active stop, excluding EOS-valued padding."""
    comp_np = np.asarray(jax.device_get(completion_ids))
    active_np = (
        np.ones(comp_np.shape, dtype=bool) if rollout_mask is None else np.asarray(jax.device_get(rollout_mask)) > 0
    )
    eos_np = np.asarray(jax.device_get(eos_ids), dtype=comp_np.dtype).reshape(-1)
    stops_np = active_np & np.isin(comp_np, eos_np) if eos_np.size > 0 else np.zeros(comp_np.shape, dtype=bool)
    # A stop string may be consumed by the engine without appearing in token IDs.
    engine_stop_np = np.asarray([reason == "stop" for reason in finish_reasons], dtype=bool)
    length_limit_np = np.asarray([reason == "length" for reason in finish_reasons], dtype=bool)
    ended_np = (np.any(stops_np, axis=1) | engine_stop_np) & ~length_limit_np & np.any(active_np, axis=1)
    previous_stops_np = np.cumsum(stops_np.astype(np.int32), axis=1) - stops_np.astype(np.int32)
    mask_np = (active_np & (previous_stops_np == 0)).astype(np.int32)
    return _materialize_like_rollout(mask_np, completion_ids), _materialize_like_rollout(ended_np, completion_ids)


@Registry.register("trainer", "ppo")
class PPOTrainer(AsyncRolloutMixin, Trainer):
    """Proximal Policy Optimization trainer for RLHF.

    PPO is a policy gradient method that uses clipped surrogate objectives to
    ensure stable policy updates. This trainer implements online PPO where
    completions are generated on-the-fly and scored by reward functions.

    Key features:
    - Online generation with configurable sampling parameters
    - Value head for advantage estimation via GAE
    - KL penalty against a frozen reference model
    - Support for multiple weighted reward functions
    - Clipped policy and value function objectives

    The training loop:
    1. Sample prompts from the dataset
    2. Generate completions using the current policy
    3. Score completions with reward function(s)
    4. Compute advantages using GAE with the value head
    5. Update policy with clipped PPO objective

    Attributes:
        arguments: PPOConfig with training hyperparameters.
        ref_state: Frozen reference model for KL computation, or ``None`` when
            ``kl_coef == 0`` disables the KL penalty (no copy is allocated).
        reward_funcs: List of reward functions/models.
        reward_weights: Weights for combining multiple rewards.
        processing_class: Tokenizer for text encoding.
        num_generations: Number of completions per prompt.

    Example:
        >>> config = PPOConfig(
        ...     per_device_train_batch_size=4,
        ...     num_return_sequences=4,
        ...     kl_coef=0.05,
        ...     cliprange=0.2,
        ...     learning_rate=1e-6
        ... )
        >>> trainer = PPOTrainer(
        ...     arguments=config,
        ...     model=model,
        ...     reward_funcs=reward_model,
        ...     train_dataset=dataset,
        ...     processing_class=tokenizer
        ... )
        >>> trainer.train()
    """

    supports_sequence_packing: tp.ClassVar[bool] = False  # RL/online or paired-preference: warn-and-ignore packing
    requires_value_head: tp.ClassVar[bool] = True
    config_class: tp.ClassVar[type[PPOConfig]] = PPOConfig

    arguments: PPOConfig

    def __init__(
        self,
        arguments: PPOConfig,
        model: EasyDeLBaseModule | EasyDeLState | None,
        reward_funcs: RewardFunc | list[RewardFunc] | None,
        train_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        eval_dataset: Dataset | IterableDataset | ShardedDataSource | dict[str, Dataset] | None = None,
        processing_class: ProcessingClassType | None = None,
        reward_processing_classes: ProcessingClassType | None = None,
        data_tokenize_fn: tp.Callable | None = None,
    ):
        """Initialize a PPO trainer with value-head and reference-model wiring.

        Wraps the policy in :class:`CausalLMWithValueHead` when no value
        head is attached, deep-copies the wrapped state to form the
        frozen reference policy ``self.ref_state``, normalises the
        reward-function list (including JITting reward-model forwards),
        and finally chains into the base :class:`Trainer`.

        Args:
            arguments (PPOConfig): Training hyperparameters.
            model (EasyDeLBaseModule | EasyDeLState | None): Policy model
                to train. Wrapped with a value head when needed and
                converted to an :class:`EasyDeLState`.
            reward_funcs (RewardFunc | list[RewardFunc]): Reward
                source(s) for scoring completions. Each entry is either
                a callable accepting ``(prompts, completions, ...)`` and
                returning a list of floats, or an
                :class:`EasyDeLBaseModule` / :class:`EasyDeLState`
                reward model whose last logit acts as the scalar score.
            train_dataset (Dataset | IterableDataset | ShardedDataSource | None):
                Prompt-only training dataset.
            eval_dataset (Dataset | IterableDataset | ShardedDataSource |
                dict[str, Dataset] | None): Optional evaluation
                dataset(s).
            processing_class (ProcessingClassType | None): Tokenizer
                used both for prompt encoding and rollout decoding.
                Defaults to an :class:`AutoTokenizer` derived from
                ``model.config._name_or_path`` when ``None``.
            reward_processing_classes (ProcessingClassType | None):
                Optional per-reward-function tokenizers. When ``None``,
                each reward model defaults to its own
                :class:`AutoTokenizer`.
            data_tokenize_fn (tp.Callable | None): Optional custom
                tokenisation function used by reward-side data
                pipelines.

        Raises:
            ValueError: If ``arguments`` is ``None``, ``model`` is
                ``None``, or :attr:`PPOConfig.reward_weights` length
                does not match the number of reward functions.
            TypeError: If ``arguments`` is not a :class:`PPOConfig`, or
                if ``reward_processing_classes`` cannot be normalised to
                a list.
        """
        if arguments is None:
            raise ValueError("PPOTrainer requires `arguments`.")
        if not isinstance(arguments, self.config_class):
            raise TypeError(
                f"{type(self).__name__} requires {self.config_class.__name__}, got {type(arguments).__name__}."
            )
        self.arguments = arguments

        model = self._resolve_policy_model(model, arguments)

        # Standard PPO jointly trains a value head. Subclasses with an
        # independently optimized critic can opt out so the actor remains a
        # normal registry-constructible causal LM and stays resume-safe through
        # EasyDeLState.load_state.
        if isinstance(model, EasyDeLState):
            module = model.model
            if self.requires_value_head and not hasattr(module, "value_head"):
                model = CausalLMWithValueHead(module, rngs=spx.Rngs(0)).to_state(
                    trainable_selector=arguments.trainable_selector
                )
        else:
            if self.requires_value_head and not hasattr(model, "value_head"):
                model = CausalLMWithValueHead(model, rngs=spx.Rngs(0))
            model = model.to_state(trainable_selector=arguments.trainable_selector)

        # kl_coef == 0 zeroes the whole non-score reward, so the reference model
        # would only ever contribute dead compute. Skipping the deep copy frees a
        # full parameter set (and one forward per rollout) for KL-free runs --
        # notably actor-critic subclasses whose off-policy correction lives in the
        # policy loss rather than in a KL penalty.
        self.ref_state = copy_frozen_policy(model) if float(arguments.kl_coef) != 0.0 else None

        if processing_class is None:
            processing_class = AutoTokenizer.from_pretrained(
                model.model.config._name_or_path,
                padding_side="left",
            )
        self.processing_class = processing_class
        pad_token_id = getattr(self.processing_class, "pad_token_id", None)
        if pad_token_id is None and hasattr(self.processing_class, "tokenizer"):
            pad_token_id = getattr(self.processing_class.tokenizer, "pad_token_id", None)
        self.padding_value = 0 if pad_token_id is None else int(pad_token_id)

        if reward_funcs is None:
            raise ValueError("`reward_funcs` must be provided for PPO training.")
        if not isinstance(reward_funcs, list):
            reward_funcs = [reward_funcs]
        self.reward_funcs = reward_funcs
        if reward_processing_classes is None:
            reward_processing_classes = [None] * len(reward_funcs)
        elif not isinstance(reward_processing_classes, list):
            reward_processing_classes = [reward_processing_classes]
        if len(reward_processing_classes) != len(reward_funcs):
            raise ValueError("The number of reward processing classes must match the number of reward functions.")

        if not isinstance(reward_processing_classes, list):
            raise TypeError(f"reward_processing_classes must be a list, got {type(reward_processing_classes)}")

        for i, (reward_processing_class, reward_func) in enumerate(
            zip(reward_processing_classes, reward_funcs, strict=True)
        ):
            reward_func = self._resolve_reward_func_model(reward_func)
            if isinstance(reward_func, EasyDeLBaseModule | EasyDeLState):
                if isinstance(reward_func, EasyDeLBaseModule):
                    reward_func = reward_func.to_state(trainable_selector=arguments.trainable_selector)
                reward_func = drop_optimizer_state(normalize_reward_state(reward_func))

                if reward_processing_class is None:
                    reward_processing_class = AutoTokenizer.from_pretrained(reward_func.model.config._name_or_path)
                if reward_processing_class.pad_token_id is None:
                    reward_processing_class.pad_token = reward_processing_class.eos_token

                reward_func.model.config.pad_token_id = reward_processing_class.pad_token_id
                reward_processing_classes[i] = reward_processing_class
                reward_funcs[i] = reward_func

        if arguments.reward_weights is not None and len(arguments.reward_weights) != len(reward_funcs):
            raise ValueError(
                f"Expected {len(reward_funcs)} reward weights, but got {len(arguments.reward_weights)} instead."
            )

        self.reward_weights = jnp.asarray(
            resolve_reward_weights(reward_funcs, arguments.reward_weights),
            dtype="f4",
        )
        self.reward_func_names = [getattr(func, "__name__", None) or func.__class__.__name__ for func in reward_funcs]

        self.num_generations = arguments.num_generations
        self.reward_processing_classes = reward_processing_classes
        self.reward_funcs = reward_funcs
        self._initialize_conversational_flags(train_dataset, eval_dataset)

        self.data_tokenize_fn = data_tokenize_fn

        super().__init__(
            model_state=model,
            arguments=arguments,
            dataset_train=train_dataset,
            dataset_eval=eval_dataset,
            data_collator=None,
            processing_class=processing_class,
        )

    @staticmethod
    def _resolve_policy_model(
        model: EasyDeLBaseModule | EasyDeLState | None,
        arguments: PPOConfig,
    ) -> EasyDeLBaseModule | EasyDeLState:
        """Resolve PPO policy models from initialized EasyDeL objects."""
        if model is None:
            raise ValueError("`model` must be provided for PPO training.")
        if isinstance(model, str):
            reject_string_model_id(model, role="policy model")
        return model

    @staticmethod
    def _resolve_reward_func_model(reward_func: RewardFunc) -> RewardFunc:
        """Reject string reward identifiers and prepare initialized reward modules."""
        if isinstance(reward_func, str):
            reject_string_model_id(reward_func, role="reward model")
        return reward_func

    def _get_preprocess_transform(self) -> GRPOPreprocessTransform | None:
        """Build the lazy prompt-only preprocessing transform for the rollout source.

        PPO drives rollouts from prompt-only data: the dataset is
        expected to provide a chat-templatable conversation (or a raw
        prompt string when ``skip_apply_chat_template`` is true), and
        completions are sampled inside :meth:`_preprocess_batch_input`.
        This hook returns the GRPO-style transform that applies the
        chat template (with any tool schemas in ``arguments.tools``)
        and tokenises the prompt to ``arguments.max_prompt_length``.
        The transform is lazy so it runs inside the data loader rather
        than via an eager ``Dataset.map``.

        Returns:
            A :class:`GRPOPreprocessTransform` configured against the
            current tokenizer, prompt budget, tool schema, and chat-
            template flag, or ``None`` when :meth:`_is_pretokenized`
            indicates the source is already tokenised.
        """
        if self._is_pretokenized():
            return None
        return GRPOPreprocessTransform(
            tokenizer=self.processing_class,
            max_prompt_length=self.arguments.max_prompt_length,
            tools=getattr(self.arguments, "tools", None),
            skip_apply_chat_template=self.arguments.skip_apply_chat_template,
            chat_template_kwargs=self.arguments.chat_template_kwargs,
        )

    def _is_pretokenized(self) -> bool:
        """Detect whether the bound training source already exposes tokenised prompts.

        Peeks at the first row of the first shard of
        ``self._train_source`` and reports whether it carries an
        ``"input_ids"`` field. When present the trainer skips the
        prompt preprocessing transform and feeds rows directly to the
        prompt collator. Defensive against missing sources, empty shard
        lists and shards that yield no rows.

        Returns:
            ``True`` when the first sample of the first shard contains
            ``"input_ids"``; ``False`` if the source is unset, empty,
            or the field is absent.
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
        """Construct the Grain collator that left-pads prompt-only PPO batches.

        PPO operates on prompt-only batches; rollouts (and therefore
        completions) are produced inside :meth:`_preprocess_batch_input`.
        The collator pads tokenised prompts to
        ``arguments.max_prompt_length`` using ``self.padding_value`` so
        generation always sees a contiguous, right-aligned prefix.

        Args:
            max_sequence_length: Accepted for compatibility with
                :class:`Trainer`; ignored -- the prompt budget is taken
                from :class:`PPOConfig`.
            truncation_mode: Accepted for compatibility with
                :class:`Trainer`; the GRPO collator left-pads instead of
                truncating.

        Returns:
            A freshly built :class:`GRPODataCollatorGrain`.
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
        """Construct the TFDS collator that left-pads prompt-only PPO batches.

        TFDS analogue of :meth:`create_grain_collect_function`. Returns
        the :class:`GRPODataCollatorTFDS` configured with PPO's prompt
        budget and pad token; completions are produced on-the-fly inside
        :meth:`_preprocess_batch_input`.

        Args:
            max_sequence_length: Accepted for compatibility with
                :class:`Trainer`; ignored.
            truncation_mode: Accepted for compatibility with
                :class:`Trainer`; ignored.

        Returns:
            A freshly built :class:`GRPODataCollatorTFDS`.
        """
        from ..utils import GRPODataCollatorTFDS

        return GRPODataCollatorTFDS(
            max_prompt_length=self.arguments.max_prompt_length,
            pad_token_id=self.padding_value,
        )

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Build and JIT-compile the PPO step plus rollout-time helpers.

        Wires four compiled artefacts that the training loop consumes:

        * **Sharded training step** -- :func:`ppo_step` partial-applied
          with ``prompt_length``, the clipped-loss coefficients
          (``cliprange``, ``vf_coef``, ``cliprange_value``,
          ``entropy_coef``), the optional ``logprob_vocab_chunk_size``,
          ``loss_config``, scheduler, partition spec, gradient
          accumulation count, the ``is_train=True`` flag, and the
          resolved straight-through emulator. The state is donated.
        * **Sharded eval step** -- :func:`ppo_step` compiled with the
          same statics but ``is_train=False`` and no state donation.
        * **``compute_refmodel_logps``** -- compiled helper used by
          :meth:`_preprocess_batch_input` to score the rollout under the
          frozen reference policy and return per-token completion log
          probabilities. The reference graphdef is curried in as a
          static argument so the same compile cache is reused.
        * **``compute_rollout_logps_values``** -- compiled helper that
          scores a rollout under the *current* policy and returns both
          per-token log probabilities and the value-head predictions
          used as ``V_old`` for GAE.

        Both helpers detect the headless-LM-head path via
        :func:`resolve_lmhead_chunksize` and project through the LM head
        in token/vocab chunks when ``logprob_vocab_chunk_size`` is set,
        avoiding materialising ``[batch, seq, vocab]`` logit tensors on
        very large vocabularies.

        Returns:
            TrainerConfigureFunctionOutput: Container with
            ``sharded_training_step_function``,
            ``sharded_evaluation_step_function``, the active ``mesh``,
            and the streaming ``checkpoint_manager``.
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

        prompt_length = int(self.arguments.max_prompt_length)

        self._train_shared_fn_static_args = (
            prompt_length,
            float(self.arguments.cliprange),
            float(self.arguments.vf_coef),
            float(self.arguments.cliprange_value),
            0.0 if self.arguments.entropy_coef is None else float(self.arguments.entropy_coef),
            self.arguments.logprob_vocab_chunk_size,
            self.arguments.loss_config,
            self.scheduler,
            self.arguments.step_partition_spec,
            self.arguments.gradient_accumulation_steps,
            True,  # is_train
            straight_through_emulator,
            *self._vapo_static_args(),
        )
        static_argnums = tuple(range(2, 2 + len(self._train_shared_fn_static_args)))
        self._runtime_trace("train.compile_wrapper.begin")
        sharded_training_step_function = compile_trainer_step(
            ppo_step,
            in_shardings=(self.state_shardings, empty_sharding),
            out_shardings=(self.state_shardings, empty_sharding),
            donate_argnums=(0,),
            static_argnums=static_argnums,
            mesh=self.model.mesh,
            schedule=self.arguments.mpmd_scheduler,
            arguments=self.arguments,
        )
        self._runtime_trace("train.compile_wrapper.end")

        self._eval_shared_fn_static_args = (
            prompt_length,
            float(self.arguments.cliprange),
            float(self.arguments.vf_coef),
            float(self.arguments.cliprange_value),
            0.0 if self.arguments.entropy_coef is None else float(self.arguments.entropy_coef),
            self.arguments.logprob_vocab_chunk_size,
            self.arguments.loss_config,
            self.scheduler,
            self.arguments.step_partition_spec,
            1,
            False,  # is_train
            straight_through_emulator,
            *self._vapo_static_args(),
        )
        self._runtime_trace("eval.compile_wrapper.begin")
        sharded_evaluation_step_function = compile_trainer_step(
            ppo_step,
            in_shardings=(self.eval_state_shardings, empty_sharding),
            out_shardings=empty_sharding,
            static_argnums=static_argnums,
            mesh=self.model.mesh,
            schedule=self.arguments.mpmd_scheduler,
            arguments=self.arguments,
        )
        self._runtime_trace("eval.compile_wrapper.end")

        def _compute_refmodel_logps(graphtree, graphother, ids, mask, graphdef, prompt_length=prompt_length):
            """Compute frozen reference-model per-token log probabilities.

            Args:
                graphtree: Reference model graph state (parameters).
                graphother: Reference model auxiliary state (non-parameters).
                ids (jax.Array): Full ``[batch, seq]`` token ids
                    (prompt + completion).
                mask (jax.Array): Attention mask of shape ``[batch, seq]``.
                graphdef: Reference model graph definition for binding.

            Returns:
                jax.Array: Per-token log probabilities for the completion
                portion only, shape ``[batch, completion_len]``.

            Raises:
                ValueError: If headless mode is active but the reference
                    model does not return ``last_hidden_state``.
            """
            graphother = jax.tree_util.tree_map(
                lambda x: jax.lax.stop_gradient(x) if hasattr(x, "shape") else x,
                graphother,
            )
            apply = spx.bind(graphdef, graphtree.merge(graphother, copy=False))
            with apply.mesh:
                ids = with_sharding_constraint(
                    ids,
                    self.arguments.step_partition_spec,
                    mesh=apply.mesh,
                    ignore_mpmd=True,
                )
                mask = with_sharding_constraint(
                    mask,
                    self.arguments.step_partition_spec,
                    mesh=apply.mesh,
                    ignore_mpmd=True,
                )
                target_ids = ids[:, prompt_length:]
                call_kwargs: dict[str, tp.Any] = {"input_ids": ids, "attention_mask": mask}
                lmhead_chunksize = resolve_lmhead_chunksize(apply)
                if lmhead_chunksize is not None:
                    call_kwargs["apply_lm_head"] = False
                    call_kwargs["output_hidden_states"] = True
                outputs = apply(**call_kwargs)
                if outputs.logits is None and lmhead_chunksize is not None:
                    hidden_states = getattr(outputs, "last_hidden_state", None)
                    if hidden_states is None:
                        all_hidden_states = getattr(outputs, "hidden_states", None)
                        if all_hidden_states is not None:
                            hidden_states = all_hidden_states[-1]
                    if hidden_states is None:
                        raise ValueError("Reference model outputs do not provide hidden states for PPO scoring.")
                    score_hidden_states = hidden_states[:, prompt_length - 1 : -1, :]
                    token_log_probs, _ = compute_per_token_logps_and_entropies_from_hidden_states(
                        apply,
                        score_hidden_states,
                        target_ids,
                        token_chunk_size=lmhead_chunksize,
                        vocab_chunk_size=self.arguments.logprob_vocab_chunk_size,
                        return_entropy=False,
                    )
                    return token_log_probs
                logits = outputs.logits
                if logits is None:
                    raise ValueError("Reference model outputs do not provide logits for PPO scoring.")
                logits = logits[:, prompt_length - 1 :]
                logits = logits[:, :-1, :]
                token_log_probs, _ = compute_token_logps_and_entropies_chunked(
                    logits,
                    target_ids,
                    return_entropy=False,
                    chunk_size=self.arguments.logprob_vocab_chunk_size,
                )
                return token_log_probs

        if self.ref_state is None:
            # kl_coef == 0: no reference model, so no reference-scoring function.
            self.compute_refmodel_logps = None
        else:
            self.compute_refmodel_logps = compile_trainer_step(
                partial(_compute_refmodel_logps, graphdef=self.ref_state.graphdef),
                mesh=mesh,
                static_argnames=("graphdef", "prompt_length"),
                in_shardings=(
                    self.ref_state.shardings.graphstate,
                    self.ref_state.shardings.graphother,
                    empty_sharding,
                    empty_sharding,
                ),
                out_shardings=empty_sharding,
            )

        def _compute_rollout_logps_values(graphtree, graphother, ids, mask, graphdef, prompt_length=prompt_length):
            """Compute policy log-probabilities and value-head predictions for a rollout.

            Args:
                graphtree: Policy graph state (parameters).
                graphother: Policy auxiliary state (non-parameters).
                ids (jax.Array): Full ``[batch, seq]`` token ids.
                mask (jax.Array): Attention mask of shape ``[batch, seq]``.
                graphdef: Policy graph definition for binding.

            Returns:
                tuple[jax.Array, jax.Array]: ``(token_log_probs, values)`` for
                the completion portion, both shaped ``[batch, completion_len]``.

            Raises:
                ValueError: If hidden states are not available from the
                    forward pass.
            """
            graphother = jax.tree_util.tree_map(
                lambda x: jax.lax.stop_gradient(x) if hasattr(x, "shape") else x,
                graphother,
            )
            apply = spx.bind(graphdef, graphtree.merge(graphother, copy=False))
            with apply.mesh:
                ids = with_sharding_constraint(
                    ids,
                    self.arguments.step_partition_spec,
                    mesh=apply.mesh,
                    ignore_mpmd=True,
                )
                mask = with_sharding_constraint(
                    mask,
                    self.arguments.step_partition_spec,
                    mesh=apply.mesh,
                    ignore_mpmd=True,
                )
                target_ids = ids[:, prompt_length:]
                call_kwargs = {
                    "input_ids": ids,
                    "attention_mask": mask,
                    "output_hidden_states": True,
                }
                lmhead_chunksize = resolve_lmhead_chunksize(apply)
                if lmhead_chunksize is not None:
                    call_kwargs["apply_lm_head"] = False
                outputs = apply(**call_kwargs)

                hidden_states = getattr(outputs, "last_hidden_state", None)
                if hidden_states is None:
                    hidden_states = getattr(outputs, "hidden_states", None)
                    if hidden_states is None:
                        raise ValueError("Model outputs do not provide hidden states; cannot compute value outputs.")
                    hidden_states = hidden_states[-1]

                if outputs.logits is None and lmhead_chunksize is not None:
                    score_hidden_states = hidden_states[:, prompt_length - 1 : -1, :]
                    token_log_probs, _ = compute_per_token_logps_and_entropies_from_hidden_states(
                        apply,
                        score_hidden_states,
                        target_ids,
                        token_chunk_size=lmhead_chunksize,
                        vocab_chunk_size=self.arguments.logprob_vocab_chunk_size,
                        return_entropy=False,
                    )
                else:
                    logits = outputs.logits
                    if logits is None:
                        raise ValueError("Model outputs do not provide logits for PPO scoring.")
                    logits = logits[:, prompt_length - 1 :]
                    logits = logits[:, :-1, :]
                    token_log_probs, _ = compute_token_logps_and_entropies_chunked(
                        logits,
                        target_ids,
                        return_entropy=False,
                        chunk_size=self.arguments.logprob_vocab_chunk_size,
                    )

                values_full = apply.value_head(hidden_states).squeeze(-1)
                values = values_full[:, prompt_length - 1 : -1]
                return token_log_probs, values

        self.compute_rollout_logps_values = compile_trainer_step(
            partial(_compute_rollout_logps_values, graphdef=self.model_state.graphdef),
            mesh=mesh,
            static_argnames=("graphdef", "prompt_length"),
            in_shardings=(
                self.model_state.shardings.graphstate,
                self.model_state.shardings.graphother,
                empty_sharding,
                empty_sharding,
            ),
            out_shardings=(empty_sharding, empty_sharding),
        )

        self.arguments.ensure_checkpoint_path()
        checkpoint_manager = self.arguments.get_streaming_checkpointer()

        return TrainerConfigureFunctionOutput(
            sharded_training_step_function=sharded_training_step_function,
            sharded_evaluation_step_function=sharded_evaluation_step_function,
            mesh=mesh,
            checkpoint_manager=checkpoint_manager,
        )

    def _optimizer_steps_per_rollout(self) -> int:
        """Each rollout is replayed for ``num_ppo_epochs`` optimizer steps."""
        return max(1, int(self.arguments.num_ppo_epochs))

    def _optimizer_steps_per_batch(self) -> int:
        """Each raw rollout batch advances ``_optimizer_steps_per_rollout()`` optimizer steps."""
        return self._optimizer_steps_per_rollout()

    def _should_run_evaluation(self, current_step: int) -> bool:
        """Trigger evaluation even if multi-epoch PPO steps jumped over an exact multiple."""
        eval_steps = self.arguments.evaluation_steps
        if eval_steps is None or eval_steps <= 0 or current_step <= 0:
            return False
        prev_step = getattr(self, "_last_train_step_prev", None)
        if prev_step is not None and current_step > prev_step:
            return (current_step // eval_steps) > (prev_step // eval_steps)
        return (current_step % eval_steps) == 0

    def _save_checkpoint_for_step(
        self,
        state: EasyDeLState,
        *,
        step: int,
        force: bool = False,
        merge_lora_before_save: bool = False,
    ) -> str | None:
        """Ensure ``save_steps`` milestones crossed during multi-epoch PPO updates still save."""
        if not force:
            save_steps = getattr(self.arguments, "save_steps", None)
            prev_step = getattr(self, "_last_train_step_prev", None)
            if (
                save_steps is not None
                and save_steps > 0
                and step > 0
                and prev_step is not None
                and step > prev_step
                and (step % save_steps) != 0
                and (step // save_steps) > (prev_step // save_steps)
            ):
                force = True
        return super()._save_checkpoint_for_step(
            state=state,
            step=step,
            force=force,
            merge_lora_before_save=merge_lora_before_save,
        )

    def _execute_train_step(
        self,
        state: EasyDeLState,
        batch,
    ) -> tuple[EasyDeLState, LossMetrics, BaseException | None]:
        """Execute one PPO update, including multiple PPO epochs when configured."""
        if self.arguments.num_ppo_epochs == 1:
            self._last_train_step_prev = int(jax.device_get(state.step))
            return super()._execute_train_step(state=state, batch=batch)
        return self._run_ppo_epochs(state=state, batch=batch, informations=None)

    def _execute_preprocessed_train_step(
        self,
        state: EasyDeLState,
        batch: dict[str, jax.Array],
        informations: dict[str, float | int | str],
    ) -> tuple[EasyDeLState, LossMetrics, BaseException | None]:
        """Run ``num_ppo_epochs`` updates on a rollout preprocessed by the async rollout worker.

        Async mode hands over a batch that is already scored and carries advantages, so
        preprocessing is skipped; the epoch loop is the one :meth:`_execute_train_step` uses.
        """
        return self._run_ppo_epochs(state=state, batch=batch, informations=informations)

    def _run_ppo_epochs(
        self,
        state: EasyDeLState,
        batch,
        informations: dict[str, tp.Any] | None,
    ) -> tuple[EasyDeLState, LossMetrics, BaseException | None]:
        """Replay one rollout batch for ``num_ppo_epochs`` compiled PPO updates.

        PPO supports a single minibatch per rollout batch (``num_mini_batches=1``), so each
        epoch is one compiled call over the whole batch in its original order.

        Args:
            state: Current training state.
            batch: Raw batch when ``informations`` is ``None`` (it is preprocessed here, as in
                the synchronous path); otherwise an already-preprocessed rollout batch.
            informations: Rollout metrics produced by an earlier preprocessing step, or
                ``None`` to run :meth:`_preprocess_batch_input` first.

        Returns:
            ``(state, metrics, exception)`` with the same contract as :meth:`_execute_train_step`.
        """
        if self.pruning_module is not None:
            state = state.replace(
                graphstate=self.pruning_module.pre_forward_update(
                    state.graphstate,
                    state.opt_state,
                )
            )
        metrics = LossMetrics()
        try:
            if informations is None:
                self._runtime_trace("execute_train_step.preprocess.begin", batch=self._runtime_batch_summary(batch))
                batch, informations = self._preprocess_batch_input(
                    state=state,
                    batch=batch,
                    is_train=True,
                )
                self._runtime_trace(
                    "execute_train_step.preprocess.end",
                    batch=self._runtime_batch_summary(batch),
                    information_keys=tuple(informations.keys()) if isinstance(informations, dict) else None,
                )
            informations = dict(informations)
            if not getattr(self, "_has_buckets", False):
                bucket_fn = getattr(self, "bucket_training_batch", None)
                if callable(bucket_fn):
                    batch = bucket_fn(batch, is_train=True)

            prev_step = int(jax.device_get(state.step))
            self._last_train_step_prev = prev_step
            epochs_to_run = max(int(self.arguments.num_ppo_epochs), 1)
            max_steps = getattr(self, "max_training_steps", None)
            if max_steps is not None and prev_step < int(max_steps):
                epochs_to_run = min(epochs_to_run, int(max_steps) - prev_step)

            for ppo_epoch in range(epochs_to_run):
                self._runtime_trace("execute_train_step.compiled_call.begin", ppo_epoch=ppo_epoch)
                state, metrics = jax.block_until_ready(self._dispatch_train_step(state, batch))
                self._runtime_trace(
                    "execute_train_step.compiled_call.end",
                    step=int(jax.device_get(state.step)),
                    metrics_type=type(metrics).__name__,
                    ppo_epoch=ppo_epoch,
                )

            if len(informations) != 0:
                if metrics.other_metrics is not None:
                    informations.update(metrics.other_metrics)
                metrics = metrics.replace(other_metrics=informations)

            if self.pruning_module is not None:
                state = state.replace(
                    graphstate=self.pruning_module.post_gradient_update(
                        state.graphstate,
                        state.opt_state,
                    )
                )
            return state, metrics, None
        except (
            KeyboardInterrupt,
            EasyDeLTimerError,
            EasyDeLBreakRequest,
            TypeError,
        ) as run_exception:
            self._runtime_trace(
                "execute_train_step.control_exception",
                exc_type=type(run_exception).__name__,
                exc=str(run_exception),
            )
            return state, metrics, run_exception
        except Exception as run_exception:
            self._runtime_trace(
                "execute_train_step.exception",
                exc_type=type(run_exception).__name__,
                exc=str(run_exception),
            )
            if self._is_memory_oom_exception(run_exception):
                annotated_exception = self._augment_memory_oom_exception(run_exception)
                logger.error(str(annotated_exception))
                return state, metrics, annotated_exception
            raise

    def _masked_whiten(self, x: jax.Array, mask: jax.Array, *, shift_mean: bool) -> jax.Array:
        """Whiten ``x`` over the masked elements (variance scaling, optional centering).

        Computes the masked first and second moments under ``mask``,
        then either centres-and-scales (``shift_mean=True``, used for
        advantages where a zero-mean target is desired) or scales only
        (``shift_mean=False``, used for rewards when
        :class:`PPOConfig.whiten_rewards` is enabled and absolute reward
        magnitudes need to be preserved). A small constant ``1e-8`` is
        added before the square root to keep gradients well-defined when
        the masked variance collapses to zero.

        Args:
            x: Tensor of shape ``(batch, completion_len)`` to whiten.
            mask: Same-shape binary mask selecting completion positions
                that participate in the moment estimation.
            shift_mean: If ``True`` subtract the masked mean before
                scaling; if ``False`` only scale by the standard
                deviation.

        Returns:
            ``x`` whitened to unit variance over the masked positions
            (and zero mean when ``shift_mean`` is set). The masking is
            *not* re-applied to the output -- callers multiply by
            ``mask`` again to zero out padded positions.
        """
        mask = mask.astype(x.dtype)
        denom = jnp.maximum(jnp.sum(mask), 1.0)
        mean = jnp.sum(x * mask) / denom
        var = jnp.sum(jnp.square(x - mean) * mask) / denom
        std = jnp.sqrt(var + 1e-8)
        if shift_mean:
            x = x - mean
        return x / std

    def _compute_gae(
        self,
        rewards: jax.Array,
        values: jax.Array,
        mask: jax.Array,
        lam: float | jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Estimate per-token advantages and returns via Generalised Advantage Estimation.

        GAE estimates the advantage at each completion position from a
        backward recursion on the temporal-difference residuals

        ``delta_t = r_t + gamma * V_{t+1} * mask_{t+1} - V_t``

        ``A_t = delta_t + gamma * lambda * A_{t+1} * mask_{t+1}``

        where ``gamma`` is :class:`PPOConfig.gamma` and ``lambda`` is
        :class:`PPOConfig.lam`. The recursion is implemented with
        :func:`jax.lax.scan` over the time axis reversed in place; the
        ``mask`` and shifted ``mask_next`` zero out contributions past
        the end of each completion. Returns are reconstructed as
        ``R_t = A_t + V_t`` so the value-function loss in
        :func:`ppo_step` regresses against a consistent target.

        Args:
            rewards: ``(batch, completion_len)`` per-token rewards
                already containing the score-on-final-token plus the
                token-wise KL penalty.
            values: ``(batch, completion_len)`` rollout-time value
                predictions ``V_t`` aligned with ``rewards``.
            mask: Same-shape binary mask selecting valid completion
                positions; positions past EOS are zero.
            lam: Optional trace decay overriding :class:`PPOConfig.lam`;
                a scalar or one value per trajectory row.

        Returns:
            ``(advantages, returns)`` -- both ``(batch, completion_len)``.
            ``advantages`` carries ``A_t`` (zeroed outside the mask) and
            ``returns`` carries ``A_t + V_t``.
        """
        return compute_gae(
            rewards,
            values,
            mask,
            gamma=float(self.arguments.gamma),
            lam=float(self.arguments.lam) if lam is None else lam,
        )

    def _compute_advantages_and_returns(
        self,
        rewards: jax.Array,
        values: jax.Array,
        mask: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Build policy advantages and critic targets with decoupled lambdas.

        The policy and the critic can use different GAE trace decays (VAPO's
        decoupled GAE):

        * policy advantages use ``lam``, or the per-trajectory length-adaptive
          lambda ``clip(1 - 1 / (alpha * l), 0, 1)`` when
          :attr:`PPOConfig.length_adaptive_gae` is set;
        * critic returns use :attr:`PPOConfig.gae_lambda_critic`, or ``lam``
          when it is ``None``.

        With every VAPO knob at its default, the result is identical to
        :meth:`_compute_gae`.

        Args:
            rewards: ``(batch, completion_len)`` per-token rewards.
            values: ``(batch, completion_len)`` rollout value predictions.
            mask: Same-shape completion mask.

        Returns:
            ``(advantages, returns, policy_lambdas)``. ``policy_lambdas`` is
            ``(batch,)`` and is only used for diagnostics.
        """
        batch_size = rewards.shape[0]
        lam = float(self.arguments.lam)
        use_length_adaptive = bool(getattr(self.arguments, "length_adaptive_gae", False))
        if use_length_adaptive:
            lengths = jnp.sum(mask.astype(jnp.float32), axis=1)
            policy_lam: float | jax.Array = length_adaptive_gae_lambda(
                lengths,
                alpha=float(getattr(self.arguments, "length_adaptive_gae_alpha", 0.05)),
            )
        else:
            policy_lam = lam
        advantages, returns = self._compute_gae(rewards, values, mask, lam=policy_lam)

        critic_lam = getattr(self.arguments, "gae_lambda_critic", None)
        critic_lam = lam if critic_lam is None else float(critic_lam)
        if use_length_adaptive or critic_lam != lam:
            _, returns = self._compute_gae(rewards, values, mask, lam=critic_lam)
        policy_lambdas = jnp.broadcast_to(jnp.asarray(policy_lam, dtype=jnp.float32), (batch_size,))
        return advantages, returns, policy_lambdas

    def _vapo_static_args(self) -> tuple[float | None, bool, float, int]:
        """Return the VAPO trailing static arguments of :func:`ppo_step`.

        Returns:
            ``(cliprange_high, token_level_loss, positive_nll_coef,
            value_pretrain_steps)`` as hashable Python scalars.
        """
        cliprange_high = self.arguments.cliprange_high
        return (
            None if cliprange_high is None else float(cliprange_high),
            bool(self.arguments.token_level_loss),
            float(self.arguments.positive_nll_coef),
            int(self.arguments.value_pretrain_steps),
        )

    def _score_rollout_policy_and_values(
        self,
        state: EasyDeLState,
        input_ids: jax.Array,
        attention_mask: jax.Array,
        *,
        prompt_length: int | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Score a generated batch under PPO's rollout policy and value head.

        Online actor/critic subclasses override this hook to score a plain
        registry-constructible actor and an independent critic while reusing
        PPO's generation, reward routing, and KL construction.

        Args:
            state: Policy snapshot that generated the rollout.
            input_ids: Full prompt-plus-completion token IDs.
            attention_mask: Full attention mask.
            prompt_length: Optional runtime prompt length override.

        Returns:
            Completion-aligned ``(log_probs, values)``.
        """
        if prompt_length is None:
            return self.compute_rollout_logps_values(
                state.graphstate,
                state.graphother,
                input_ids,
                attention_mask,
            )
        try:
            return self.compute_rollout_logps_values(
                state.graphstate,
                state.graphother,
                input_ids,
                attention_mask,
                prompt_length=int(prompt_length),
            )
        except TypeError:
            return self.compute_rollout_logps_values(
                state.graphstate,
                state.graphother,
                input_ids,
                attention_mask,
            )

    def _preprocess_batch_input(
        self,
        state: EasyDeLState,
        batch: dict[str, jax.Array],
        is_train: bool,
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        """Roll out a PPO batch (generate, score, build advantages) outside the gradient.

        Executes the full PPO rollout pipeline that the JITted
        :func:`ppo_step` consumes:

        1. Generate completions from the prompt batch via
           :meth:`rollout` using the *current* policy.
        2. Build the completion mask (optionally zeroing out completions
           that hit ``max_completion_length`` without an EOS when
           ``mask_truncated_completions`` is enabled).
        3. Score every position under both the frozen reference
           (:attr:`compute_refmodel_logps`) and the rollout policy
           (:attr:`compute_rollout_logps_values`) to capture
           ``ref_per_token_logps``, ``old_logps`` and ``old_values``.
           The reference forward is skipped when ``kl_coef == 0``, which
           leaves the KL term (and thus the non-score reward) at zero.
        4. Run each registered reward function (callable or
           :class:`EasyDeLState`) and combine the results with
           :attr:`reward_weights` to a scalar ``score`` per completion,
           subtracting :attr:`PPOConfig.missing_eos_penalty` when no EOS
           is emitted.
        5. Build per-token rewards as
           ``r_t = -kl_coef * KL_t`` (with the chosen ``kl_estimator``)
           and add the scalar score at the last completion position.
           Optionally whiten the rewards.
        6. Compute GAE advantages and returns with :meth:`_compute_gae`
           and optionally whiten the advantages.
        7. All-gather every output tensor so the downstream JIT receives
           a replicated, well-formed batch.

        Args:
            state (EasyDeLState): Current PPO state used both as the
                rollout policy and as the source of value-head
                predictions.
            batch (dict[str, jax.Array]): Tokenised prompt-only batch
                with ``input_ids`` / ``attention_mask`` and (when
                present) reward-function side-channels.
            is_train (bool): When ``True`` use the train-side
                conversational-mode detection, otherwise the eval-side
                flag.

        Returns:
            tuple[dict[str, jax.Array], dict[str, float | int | str]]:
            Pair of ``(prepared_batch, metrics_dict)`` where
            ``prepared_batch`` holds ``input_ids``, ``attention_mask``,
            ``completion_mask``, ``old_logps``, ``old_values``,
            ``advantages`` and ``returns``; ``metrics_dict`` carries
            wall-clock stats and aggregate score / KL diagnostics, plus
            one entry per reward function.
        """
        batch = self._apply_user_data_collator(batch)
        reward_sidechannels = self._extract_reward_batch_sidechannels(batch)
        batch = self._purify_batch(batch)
        if reward_sidechannels:
            reward_batch = {**batch, **reward_sidechannels}
        else:
            reward_batch = batch
        with capture_time() as preprocessing_time_fn:
            prompt_ids, prompt_mask = batch["input_ids"], batch["attention_mask"]

            with capture_time() as generation_time_fn:
                results = self.rollout(
                    input_ids=prompt_ids,
                    attention_mask=prompt_mask,
                    state=state,
                    apply_chat_template=False,
                    shard_inputs=False,
                    all_gather=False,
                )
                sequences = results.sequences
                prompt_ids = results.prompt_ids
                prompt_mask = results.prompt_mask
                completion_ids = results.completion_ids
                completion_prompts = results.completion_prompts

            generation_time = generation_time_fn()

            stop_ids = list(self._eos_token_id)
            stop_token_id = getattr(self.arguments, "stop_token_id", None)
            if stop_token_id is not None:
                stop_ids.append(stop_token_id)
            finish_reasons = self._coerce_generation_metadata_list(
                getattr(results, "finish_reason", None), target_len=int(completion_ids.shape[0])
            )
            rollout_comp_mask = getattr(results, "completion_mask", None)
            if rollout_comp_mask is None:
                rollout_comp_mask = self._make_attn_mask(completion_ids)
                pad_id = getattr(self, "_pad_token_id", None)
                if pad_id is not None and int(pad_id) not in {int(t) for t in stop_ids}:
                    rollout_comp_mask = rollout_comp_mask * (completion_ids != int(pad_id)).astype(
                        rollout_comp_mask.dtype
                    )
            raw_completion_mask, ended = _ppo_rollout_masks(
                completion_ids, rollout_comp_mask, stop_ids, finish_reasons
            )
            completion_mask = raw_completion_mask
            if self.arguments.mask_truncated_completions:
                completion_mask = completion_mask * ended[:, None].astype(completion_mask.dtype)

            generation_factor = completion_ids.shape[0] // max(prompt_mask.shape[0], 1)
            generation_factor = max(generation_factor, 1)
            prompt_mask_rep = prompt_mask.repeat(generation_factor, 0)
            attention_mask = jnp.concatenate([prompt_mask_rep, raw_completion_mask], axis=1)
            input_ids = sequences

            runtime_prompt_length = int(prompt_ids.shape[1])
            if self.ref_state is None:
                # kl_coef == 0: the KL penalty is identically zero, so the
                # reference forward is skipped along with the reference model.
                ref_per_token_logps = None
                ref_logps_time = 0.0
            else:
                with capture_time() as ref_logps_time_fn:
                    try:
                        ref_per_token_logps = self.compute_refmodel_logps(
                            self.ref_state.graphstate,
                            self.ref_state.graphother,
                            input_ids,
                            attention_mask,
                            prompt_length=runtime_prompt_length,
                        )
                    except TypeError:
                        ref_per_token_logps = self.compute_refmodel_logps(
                            self.ref_state.graphstate,
                            self.ref_state.graphother,
                            input_ids,
                            attention_mask,
                        )
                ref_logps_time = ref_logps_time_fn()

            with capture_time() as rollout_stats_time_fn:
                try:
                    old_logps, old_values = self._score_rollout_policy_and_values(
                        state,
                        input_ids,
                        attention_mask,
                        prompt_length=runtime_prompt_length,
                    )
                except TypeError:
                    old_logps, old_values = self._score_rollout_policy_and_values(
                        state,
                        input_ids,
                        attention_mask,
                    )
            rollout_stats_time = rollout_stats_time_fn()

            raw_completions_text = self._coerce_generation_texts(
                results.raw_text,
                fallback=results.text,
            )
            completions_text = self._coerce_generation_texts(
                results.text,
                fallback=raw_completions_text,
            )
            host_raw_completion_mask = np.asarray(jax.device_get(raw_completion_mask), dtype=np.int32)
            host_completion_ids = np.asarray(jax.device_get(completion_ids), dtype=np.int64)
            if not raw_completions_text or not completions_text:
                if not raw_completions_text:
                    raw_completions_text = self._decode_prompt_batch(
                        self.processing_class,
                        host_completion_ids,
                        skip_special_tokens=False,
                        pad_token_id=self._pad_token_id,
                        pop_pad_tokens=True,
                        attention_mask=host_raw_completion_mask,
                    )
                if not completions_text:
                    completions_text = self._decode_prompt_batch(
                        self.processing_class,
                        host_completion_ids,
                        skip_special_tokens=True,
                        pad_token_id=self._pad_token_id,
                        pop_pad_tokens=True,
                        attention_mask=host_raw_completion_mask,
                    )

            is_conv = self.train_is_conversational if is_train else self.eval_is_conversational
            if completion_prompts:
                first_prompt = completion_prompts[0]
                if not isinstance(first_prompt, list):
                    is_conv = False
            else:
                is_conv = False
            if is_conv:
                raw_completions = [[{"role": "assistant", "content": completion}] for completion in raw_completions_text]
                completions = [[{"role": "assistant", "content": completion}] for completion in completions_text]
            else:
                raw_completions = raw_completions_text
                completions = completions_text
            target_len = len(completions_text) or len(raw_completions_text) or int(completion_ids.shape[0])
            reasoning_records = self._coerce_optional_generation_texts(
                results.reasoning,
                target_len=target_len,
            )
            tool_call_records = self._coerce_generation_metadata_list(
                results.tool_calls,
                target_len=target_len,
            )
            truncated_records = [
                (reason == "length") if isinstance(reason, str) else None for reason in finish_reasons
            ]
            completion_length_records = self._coerce_generation_metadata_list(
                [int(length) for length in host_raw_completion_mask.sum(axis=-1).tolist()],
                target_len=target_len,
            )
            completion_ids_records = self._coerce_generation_metadata_list(
                [
                    row[mask.astype(bool)].tolist()
                    for row, mask in zip(host_completion_ids, host_raw_completion_mask, strict=True)
                ],
                target_len=target_len,
            )
            prompt_texts_records = [
                p if isinstance(p, str) else str(p) for p in completion_prompts
            ]
            structured_completions = (
                self._build_structured_assistant_messages(
                    completions_text,
                    tool_calls=tool_call_records,
                )
                if is_conv
                else completions
            )

            reward_batch = self._completion_aligned_reward_batch(
                reward_batch,
                reward_sidechannels,
                prompt_count=prompt_ids.shape[0],
                completion_count=completion_ids.shape[0],
            )
            rewards_per_func = jnp.full((completion_ids.shape[0], len(self.reward_funcs)), jnp.nan, dtype="f4")
            with capture_time() as rewarding_time_fn:
                for i, (reward_func, reward_processing_class) in enumerate(
                    zip(self.reward_funcs, self.reward_processing_classes, strict=True)
                ):
                    if isinstance(reward_func, EasyDeLState):
                        texts = render_reward_texts(
                            completion_prompts,
                            structured_completions if is_conv else completions,
                            reward_processing_class,
                            tools=self._reward_chat_template_tools(),
                        )

                        rew = reward_func.apply_fn(
                            reward_func.graphdef,
                            reward_func.graphstate,
                            reward_func.graphother,
                            dict(
                                reward_processing_class(
                                    texts,
                                    return_tensors="np",
                                    padding="max_length",
                                    padding_side="right",
                                    add_special_tokens=False,
                                    truncation=True,
                                    return_attention_mask=True,
                                    max_length=self.arguments.max_length,
                                )
                            ),
                        ).logits
                        rew = reward_scores(rew)
                    else:
                        reward_call_kwargs = self._build_reward_call_kwargs(
                            reward_func,
                            prompts=completion_prompts,
                            prompt_texts=prompt_texts_records,
                            completions=completions,
                            raw_completions=raw_completions,
                            completion_texts=completions_text,
                            raw_text=raw_completions_text,
                            reasoning=reasoning_records,
                            tool_calls=tool_call_records,
                            finish_reason=finish_reasons,
                            truncated=truncated_records,
                            completion_length=completion_length_records,
                            completion_ids=completion_ids_records,
                            max_length=self.arguments.max_length,
                            batch=reward_batch,
                        )
                        output_reward_func = reward_func(**reward_call_kwargs)
                        rew = jnp.array(
                            [val if val is not None else jnp.nan for val in output_reward_func],
                            dtype="f4",
                        )
                    rewards_per_func = rewards_per_func.at[:, i].set(rew.reshape(-1))
            check_reward_rows(self, rewards_per_func)
            rewarding_time = rewarding_time_fn()
            log_completion_length = jnp.sum(raw_completion_mask, axis=1)

            prompt_ids = self._all_gather(prompt_ids)
            prompt_mask = self._all_gather(prompt_mask)
            completion_ids = self._all_gather(completion_ids)
            completion_mask = self._all_gather(completion_mask)
            raw_completion_mask = self._all_gather(raw_completion_mask)
            ended = self._all_gather(ended)
            input_ids = self._all_gather(input_ids)
            attention_mask = self._all_gather(attention_mask)
            old_logps = self._all_gather(old_logps)
            old_values = self._all_gather(old_values)
            if ref_per_token_logps is not None:
                ref_per_token_logps = self._all_gather(ref_per_token_logps)
            rewards_per_func = self._all_gather(rewards_per_func)

            from .._shared.rollout_consistency import match_array_sharding

            reward_weights = match_array_sharding(rewards_per_func, self.reward_weights, dtype=jnp.float32)
            weighted_rewards = rewards_per_func * reward_weights[None, :]
            has_any_reward = jnp.any(jnp.isfinite(weighted_rewards), axis=1)
            scores = jnp.where(has_any_reward, jnp.nansum(weighted_rewards, axis=1), jnp.nan)
            if self.arguments.missing_eos_penalty is not None:
                scores = scores - (~ended).astype(scores.dtype) * float(self.arguments.missing_eos_penalty)
            # Exclude unscorable rows (all reward functions returned None/NaN) from loss and GAE.
            completion_mask = completion_mask * has_any_reward[:, None].astype(completion_mask.dtype)

            mask_bool = completion_mask.astype(jnp.bool_)
            old_logps = jnp.where(mask_bool, old_logps.astype(jnp.float32), 0.0)
            old_values = jnp.where(mask_bool, old_values.astype(jnp.float32), 0.0)
            if ref_per_token_logps is None:
                kl = jnp.zeros_like(old_logps)
            else:
                ref_per_token_logps = jnp.where(mask_bool, ref_per_token_logps.astype(jnp.float32), 0.0)
                logr = jnp.where(mask_bool, ref_per_token_logps - old_logps, 0.0)
                if self.arguments.kl_estimator == "k1":
                    kl = -logr
                else:
                    safe_logr = jnp.clip(logr, _MIN_SAFE_LOG_RATIO, _MAX_SAFE_LOG_RATIO)
                    kl = jnp.where(mask_bool, jnp.exp(safe_logr) - 1.0 - logr, 0.0)
            non_score_reward = -float(self.arguments.kl_coef) * kl
            rewards = non_score_reward

            positions = match_array_sharding(completion_mask, np.arange(int(completion_mask.shape[1]), dtype=np.int32))
            last_idx = jnp.max(jnp.where(mask_bool, positions, 0), axis=1)
            batch_idx = match_array_sharding(rewards, np.arange(int(rewards.shape[0]), dtype=np.int32))
            safe_scores = jnp.where(jnp.isfinite(scores), scores, 0.0).astype(rewards.dtype)
            rewards = rewards.at[batch_idx, last_idx].add(safe_scores)
            rewards = rewards * completion_mask

            if self.arguments.whiten_rewards:
                rewards = self._masked_whiten(rewards, completion_mask, shift_mean=False)
                rewards = rewards * completion_mask

            advantages, returns, policy_lambdas = self._compute_advantages_and_returns(
                rewards,
                old_values,
                completion_mask,
            )
            if self.arguments.whiten_advantages:
                advantages = self._masked_whiten(advantages, completion_mask, shift_mean=True)
                advantages = advantages * completion_mask

            vapo_batch: dict[str, jax.Array] = {}
            if getattr(self.arguments, "token_level_loss", False):
                vapo_batch["num_items_in_batch"] = jnp.sum(completion_mask.astype(jnp.float32))
            if float(getattr(self.arguments, "positive_nll_coef", 0.0) or 0.0) > 0.0:
                row_active = jnp.any(mask_bool, axis=1)
                positive_mask = (
                    jnp.isfinite(scores)
                    & (scores > float(self.arguments.positive_reward_threshold))
                    & row_active
                ).astype(jnp.float32)
                vapo_batch["positive_mask"] = positive_mask
                vapo_batch["num_positive_tokens"] = jnp.sum(completion_mask.astype(jnp.float32) * positive_mask[:, None])

        preprocessing_time = preprocessing_time_fn()

        token_count = jnp.maximum(jnp.sum(completion_mask), 1.0)
        scores_np = np.asarray(jax.device_get(scores), dtype=np.float32).reshape(-1)
        finite_scores = scores_np[np.isfinite(scores_np)]
        rl_pass_rate = float(np.mean(finite_scores > 0.0)) if finite_scores.size > 0 else 0.0
        truncated_flags = np.asarray(jax.device_get(~ended), dtype=bool).tolist()
        rl_truncation_rate = float(np.mean(truncated_flags)) if truncated_flags else 0.0
        metrics_dict: dict[str, float | int | str] = {
            "score_mean": _host_scalar_float(jnp.nan_to_num(jnp.nanmean(scores))),
            "reward_mean": _host_scalar_float(jnp.sum(rewards) / token_count),
            "mean_kl": _host_scalar_float(jnp.sum(kl * completion_mask) / token_count),
            "completion_length": _host_mean_float(jnp.sum(raw_completion_mask, axis=1)),
            "rewarding_time": rewarding_time,
            "rollout_stats_time": rollout_stats_time,
            "ref_logps_time": ref_logps_time,
            "generation_time": generation_time,
            "preprocessing_time": preprocessing_time,
            "rl/pass_rate": rl_pass_rate,
            "rl/truncation_rate": rl_truncation_rate,
        }
        if getattr(self.arguments, "length_adaptive_gae", False):
            metrics_dict["policy_gae_lambda_mean"] = _host_scalar_float(jnp.mean(policy_lambdas))
        if "positive_mask" in vapo_batch:
            metrics_dict["positive_fraction"] = _host_scalar_float(jnp.mean(vapo_batch["positive_mask"]))
        for i, reward_func_name in enumerate(self.reward_func_names):
            metrics_dict[reward_func_name] = _host_scalar_float(jnp.nanmean(rewards_per_func[:, i]))
        if getattr(self.arguments, "eyvan_tracking_enabled", False):
            cur_step = int(jax.device_get(getattr(state, "step", 0)))
            self._log_eyvan_ppo_rl_metrics(
                cur_step=cur_step,
                prompts=completion_prompts,
                completions=completions_text,
                scores=scores,
                rewards_per_func=rewards_per_func,
                reward_weights=self.reward_weights,
                advantages=advantages,
                kl=kl,
                old_values=old_values,
                completion_mask=completion_mask,
                truncated_flags=truncated_flags,
                generation_factor=generation_factor,
            )
        self._log_training_generations_to_wandb(
            state=state,
            prompts=completion_prompts,
            completions=completions_text,
            completion_lengths=log_completion_length,
            generation_time=generation_time,
            reasoning=reasoning_records,
            tool_calls=tool_call_records,
            source="policy",
        )

        return (
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "completion_mask": completion_mask,
                "old_logps": old_logps,
                "old_values": old_values,
                "advantages": advantages,
                "returns": returns,
                **vapo_batch,
            },
            metrics_dict,
        )

    def _log_eyvan_ppo_rl_metrics(
        self,
        *,
        cur_step: int,
        prompts: tp.Sequence[object],
        completions: tp.Sequence[object],
        scores: jax.Array | np.ndarray,
        rewards_per_func: jax.Array | np.ndarray,
        advantages: jax.Array | np.ndarray,
        kl: jax.Array | np.ndarray,
        old_values: jax.Array | np.ndarray,
        completion_mask: jax.Array | np.ndarray,
        truncated_flags: tp.Sequence[bool],
        reward_weights: jax.Array | np.ndarray | None = None,
        generation_factor: int = 1,
        max_groups: int = 8,
    ) -> None:
        """Emit PPO completion groups and RL distributions via :meth:`BaseTrainer.track_rl_batch`."""
        self.track_rl_batch(
            step=cur_step,
            prompts=prompts,
            completions=completions,
            rewards=scores,
            rewards_per_func=rewards_per_func,
            reward_func_names=getattr(self, "reward_func_names", ()),
            reward_weights=reward_weights if reward_weights is not None else getattr(self, "reward_weights", None),
            advantages=advantages,
            kl=kl,
            values=old_values,
            completion_mask=completion_mask,
            truncated_flags=truncated_flags,
            generation_factor=generation_factor,
            policy_version=getattr(self, "_async_rollout_policy_version", None),
            max_groups=max_groups,
            reward_dist_key="rl/score_dist",
        )
