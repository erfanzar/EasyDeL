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
"""MiniLLM reverse-KL trainer helpers."""

from __future__ import annotations

import typing as tp

import jax
from jax import numpy as jnp
from spectrax import with_sharding_constraint

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.sharding import replicated_named_sharding
from easydel.utils import Registry
from easydel.utils.helpers import capture_time

from .._distillation_base import strip_reward_state_optimizers
from .._logprob_utils import (
    compute_per_token_logps_and_entropies_from_hidden_states,
    compute_token_logps_and_entropies_chunked,
    resolve_lmhead_chunksize,
)
from .._shared import drop_optimizer_state
from ..group_relative_policy_optimization import GRPOTrainer
from ..group_relative_policy_optimization._fn import _maybe_extend_inputs_embeds_for_scoring
from ..metrics import _host_scalar_float
from ..model_loading import disable_state_dropout, reject_string_model_id, zero_reward_func
from ..trainer_protocol import TrainerConfigureFunctionOutput
from ..training_utils import (
    compact_generation_model_kwargs,
    compile_trainer_step,
    extract_generation_model_kwargs,
    normalize_generation_model_kwargs,
    prepare_generation_model_kwargs_for_call,
    repeat_prompt_aligned_model_kwargs,
)
from .minillm_config import MiniLLMConfig


def _compute_logps_with_temperature(
    model: tp.Any,
    input_ids: jax.Array,
    attention_mask: jax.Array,
    prompt_length: int,
    model_kwargs: dict[str, tp.Any] | None = None,
    logprob_vocab_chunk_size: int | None = None,
    temperature: float = 1.0,
) -> jax.Array:
    """Compute per-token log-probabilities with logit-level temperature scaling."""
    model_kwargs = prepare_generation_model_kwargs_for_call(
        compact_generation_model_kwargs(
            normalize_generation_model_kwargs(model_kwargs, model_callable=getattr(model, "forward", model))
        ),
        target_sequence_length=input_ids.shape[-1],
        prompt_length=prompt_length,
    )
    model_kwargs = _maybe_extend_inputs_embeds_for_scoring(model, input_ids, model_kwargs, prompt_length=prompt_length)
    call_kwargs = {"attention_mask": attention_mask, **model_kwargs}
    if model_kwargs.get("inputs_embeds") is None:
        call_kwargs["input_ids"] = input_ids
    lmhead_chunk = resolve_lmhead_chunksize(model)
    if lmhead_chunk is not None:
        call_kwargs["apply_lm_head"] = False
    outputs, targets = model(**call_kwargs), input_ids[:, prompt_length:]

    if outputs.logits is None and lmhead_chunk is not None:
        if outputs.last_hidden_state is None:
            raise TypeError(
                f"{type(model).__name__} called with `apply_lm_head=False` did not return `last_hidden_state`."
            )
        return compute_per_token_logps_and_entropies_from_hidden_states(
            model=model,
            hidden_states=outputs.last_hidden_state[:, prompt_length - 1 : -1, :],
            targets=targets,
            token_chunk_size=lmhead_chunk,
            vocab_chunk_size=logprob_vocab_chunk_size,
            return_entropy=False,
            temperature=temperature,
        )[0]
    if outputs.logits is None:
        raise TypeError(f"{type(model).__name__} did not return logits.")
    return compute_token_logps_and_entropies_chunked(
        outputs.logits[:, prompt_length - 1 : -1, :].astype(jnp.float32)
        * jnp.asarray(1.0 / float(temperature), dtype=jnp.float32),
        targets,
        return_entropy=False,
        chunk_size=logprob_vocab_chunk_size,
    )[0]


@Registry.register("trainer", "minillm")
class MiniLLMTrainer(GRPOTrainer):
    """MiniLLM trainer with native JAX reverse-KL teacher advantages."""

    arguments: MiniLLMConfig

    def __init__(
        self,
        arguments: MiniLLMConfig,
        model: EasyDeLBaseModule | EasyDeLState | None,
        teacher_model: EasyDeLBaseModule | EasyDeLState | None = None,
        reward_funcs: object | list[object] | None = None,
        train_dataset: object | None = None,
        eval_dataset: object | dict[str, object] | None = None,
        processing_class: object | None = None,
        reward_processing_classes: object | None = None,
        data_tokenize_fn: tp.Callable[..., object] | None = None,
    ) -> None:
        if not isinstance(arguments, MiniLLMConfig):
            raise TypeError(f"arguments must be MiniLLMConfig, got {type(arguments)}")
        if isinstance(teacher_model, str):
            reject_string_model_id(teacher_model, role="teacher model")
        using_zero_reward_only = reward_funcs is None or (
            reward_funcs is zero_reward_func
            or (
                isinstance(reward_funcs, (list, tuple))
                and len(reward_funcs) > 0
                and all(rf is zero_reward_func for rf in reward_funcs)
            )
        )
        if getattr(arguments, "dynamic_sampling", False) and using_zero_reward_only:
            raise ValueError(
                "MiniLLMTrainer cannot enable `dynamic_sampling=True` when using only the default constant "
                "`zero_reward_func`; supply non-constant `reward_funcs` or set `dynamic_sampling=False`."
            )
        reward_funcs = strip_reward_state_optimizers(reward_funcs)
        super().__init__(
            arguments=arguments,
            model=model,
            reward_funcs=reward_funcs if reward_funcs is not None else zero_reward_func,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            reward_processing_classes=reward_processing_classes,
            data_tokenize_fn=data_tokenize_fn,
        )
        if teacher_model is None:
            if self.ref_state is None:
                raise ValueError(
                    f"MiniLLM requires a `teacher_model` or a non-zero `beta` (got beta={arguments.beta}) to allocate a reference state."
                )
            self.teacher_state = self.ref_state
        elif isinstance(teacher_model, EasyDeLState):
            self.teacher_state = teacher_model
        else:
            teacher_model.eval()
            self.teacher_state = teacher_model.to_state()
        self.teacher_state = self._share_esurge_cache_scope_if_compatible(
            disable_state_dropout(drop_optimizer_state(self.teacher_state)), primary_state=self.model_state
        )

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Compile GRPO step functions plus temperature-scaled MiniLLM logp scorer."""
        output = super().configure_functions()
        mesh = self.model.mesh

        def _compute_state_logps_temperature(
            model_state: EasyDeLState,
            ids,
            mask,
            model_kwargs=None,
            *,
            prompt_length: int,
            logprob_vocab_chunk_size: int | None,
            temperature: float,
        ):
            module = model_state.model
            with module.mesh:
                ids = with_sharding_constraint(
                    ids, self.arguments.step_partition_spec, mesh=module.mesh, ignore_mpmd=True
                )
                mask = with_sharding_constraint(
                    mask, self.arguments.step_partition_spec, mesh=module.mesh, ignore_mpmd=True
                )
                return _compute_logps_with_temperature(
                    module,
                    ids,
                    mask,
                    prompt_length,
                    model_kwargs=model_kwargs,
                    logprob_vocab_chunk_size=logprob_vocab_chunk_size,
                    temperature=temperature,
                )

        self.compute_state_logps_temperature = compile_trainer_step(
            _compute_state_logps_temperature,
            mesh=mesh,
            static_argnames=("prompt_length", "logprob_vocab_chunk_size", "temperature"),
            out_shardings=replicated_named_sharding(mesh),
        )
        return output

    def _score_state_logps(
        self,
        model_state: EasyDeLState,
        input_ids: jax.Array,
        attention_mask: jax.Array,
        model_kwargs: dict[str, tp.Any] | None,
        *,
        prompt_length: int,
        temperature: float,
    ) -> jax.Array:
        chunk_sz = self.arguments.logprob_vocab_chunk_size
        if temperature == 1.0:
            return self.compute_state_logps(
                model_state,
                input_ids,
                attention_mask,
                model_kwargs,
                prompt_length=prompt_length,
                logprob_vocab_chunk_size=chunk_sz,
            )
        if (compiled_fn := getattr(self, "compute_state_logps_temperature", None)) is not None:
            return compiled_fn(
                model_state,
                input_ids,
                attention_mask,
                model_kwargs,
                prompt_length=prompt_length,
                logprob_vocab_chunk_size=chunk_sz,
                temperature=float(temperature),
            )
        return _compute_logps_with_temperature(
            model_state.model,
            input_ids,
            attention_mask,
            prompt_length,
            model_kwargs=model_kwargs,
            logprob_vocab_chunk_size=chunk_sz,
            temperature=float(temperature),
        )

    @staticmethod
    def _compute_reverse_kl_advantage(
        *,
        student_logps: jax.Array,
        teacher_logps: jax.Array,
        completion_mask: jax.Array,
        gamma: float,
        length_normalization: bool,
        kd_temperature: float = 1.0,
        single_step_decomposition: bool = False,
    ) -> jax.Array:
        """Compute sampled-token reverse-KL advantages from teacher/student log-probs."""
        del kd_temperature
        mask_f32 = completion_mask.astype(jnp.float32)
        rewards = (teacher_logps.astype(jnp.float32) - student_logps.astype(jnp.float32)) * mask_f32
        if single_step_decomposition or gamma <= 0.0:
            return (
                (rewards / jnp.maximum(jnp.sum(mask_f32, axis=-1, keepdims=True), 1e-4)) * mask_f32
                if length_normalization
                else rewards
            )

        def discounted_suffix(values):
            _, suffix = jax.lax.scan(
                lambda carry, val: ((total := val + jnp.asarray(gamma, dtype=values.dtype) * carry), total),
                jnp.zeros((values.shape[0],), dtype=values.dtype),
                values.T,
                reverse=True,
            )
            return suffix.T

        advantages = discounted_suffix(rewards)
        if length_normalization:
            advantages = advantages / jnp.maximum(discounted_suffix(mask_f32), 1e-4)
        return advantages * mask_f32

    def _store_buffered_grpo_batch(self, model_batch: dict[str, jax.Array], metrics: dict[str, float | int | str]):
        return (
            (model_batch, metrics)
            if getattr(self, "_minillm_defer_buffer_store", False)
            else super()._store_buffered_grpo_batch(model_batch, metrics)
        )

    def _preprocess_batch_input(self, state: EasyDeLState, batch: dict[str, jax.Array], is_train: bool):
        if is_train and (cached := self._take_buffered_grpo_batch()) is not None:
            return cached
        self._minillm_defer_buffer_store = True
        try:
            model_batch, metrics = super()._preprocess_batch_input(state=state, batch=batch, is_train=is_train)
        finally:
            self._minillm_defer_buffer_store = False

        if not self.arguments.rkl_advantage:
            return super()._store_buffered_grpo_batch(model_batch, metrics) if is_train else (model_batch, metrics)

        p_ids, p_mask = model_batch["prompt_ids"], model_batch["prompt_mask"]
        c_ids, c_mask = model_batch["completion_ids"], model_batch["completion_mask"]
        gen_factor = max(int(c_ids.shape[0]) // max(int(p_ids.shape[0]), 1), 1)
        input_ids = jnp.concatenate([p_ids.repeat(gen_factor, 0), c_ids], axis=-1)
        attn_mask = jnp.concatenate(
            [p_mask.repeat(gen_factor, 0), model_batch.get("completion_attention_mask", c_mask)], axis=-1
        )
        prompt_len, kd_temp = int(p_ids.shape[-1]), float(self.arguments.kd_temperature)
        scoring_kw = repeat_prompt_aligned_model_kwargs(
            extract_generation_model_kwargs(model_batch), gen_factor, prompt_batch_size=p_ids.shape[0]
        )
        with capture_time() as t_fn:
            teacher_logps = self._score_state_logps(
                self.teacher_state, input_ids, attn_mask, scoring_kw, prompt_length=prompt_len, temperature=kd_temp
            )
        with capture_time() as s_fn:
            cached_old = model_batch.get("old_per_token_logps")
            student_logps = (
                cached_old
                if (kd_temp == 1.0 and cached_old is not None)
                else self._score_state_logps(
                    state, input_ids, attn_mask, scoring_kw, prompt_length=prompt_len, temperature=kd_temp
                )
            )
        rkl_adv = self._compute_reverse_kl_advantage(
            student_logps=student_logps,
            teacher_logps=teacher_logps,
            completion_mask=c_mask,
            gamma=float(self.arguments.gamma),
            length_normalization=bool(self.arguments.length_normalization),
            kd_temperature=kd_temp,
            single_step_decomposition=bool(self.arguments.single_step_decomposition),
        )
        advantages = model_batch["advantages"]
        model_batch = {
            **model_batch,
            "advantages": (advantages[:, None] if advantages.ndim == 1 else advantages) + rkl_adv,
        }
        mask_f32 = c_mask.astype(jnp.float32)
        metrics = {
            **metrics,
            "minillm/rkl_advantage": _host_scalar_float(
                jnp.sum(rkl_adv * mask_f32) / jnp.maximum(jnp.sum(mask_f32), 1.0)
            ),
            "minillm/teacher_logps_time": t_fn(),
            "minillm/student_logps_time": s_fn(),
        }
        return super()._store_buffered_grpo_batch(model_batch, metrics) if is_train else (model_batch, metrics)
