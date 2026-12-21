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
"""Nash Mirror Descent (Nash-MD) trainer."""

from __future__ import annotations

import collections
import collections.abc
import copy
import sys
import typing as tp

import jax
import jax.nn
import numpy as np
import spectrax as spx
from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]
from eformer.loggings import get_logger
from jax import numpy as jnp
from transformers import GenerationConfig

from easydel.inference.logits_process import (
    LogitsProcessor,
    LogitsProcessorList,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.sharding import replicated_named_sharding
from easydel.infra.utils import ProcessingClassType
from easydel.utils import Registry
from easydel.utils.helpers import capture_time

from .._preference_base import (
    OnlinePreferenceMixin,
    compile_preference_step_pair,
    compile_ref_per_token_logps_fn,
    ensure_model_state,
    resolve_ste,
)
from .._shared import copy_frozen_policy, drop_optimizer_state
from .._shared.preference_forward_helpers import require_scored_pairs
from ..base_trainer import GenerationResults
from ..group_relative_policy_optimization.grpo_trainer import GRPOTrainer
from ..metrics import _host_mean_float
from ..trainer_protocol import TrainerConfigureFunctionOutput
from ..training_utils import compile_trainer_step, resolve_straight_through_emulator
from ._fn import nash_md_step
from .nash_md_config import NashMDConfig

logger = get_logger(__name__)


def _ensure_state(
    model: EasyDeLBaseModule | EasyDeLState | None, *, trainable_selector: tp.Any = "parameters"
) -> EasyDeLState | None:
    return ensure_model_state(model, trainable_selector=trainable_selector, state_cls=EasyDeLState)


class GeometricMixtureLogitsProcessor(LogitsProcessor):
    """Replace policy logits with policy/reference geometric-mixture log-probabilities."""

    def __init__(
        self,
        ref_model: EasyDeLBaseModule,
        mixture_coef: float | jax.Array,
        pad_token_id: int | None,
        prompt_mask: jnp.ndarray | None = None,
    ):
        self.ref_model = ref_model
        self.mixture_coef = mixture_coef if isinstance(mixture_coef, jax.Array) else float(mixture_coef)
        self.pad_token_id = pad_token_id
        self.prompt_mask = prompt_mask

    def __call__(self, input_ids: jnp.ndarray, scores: jnp.ndarray, cur_len: int) -> jnp.ndarray:
        seq_len = input_ids.shape[1]
        attention_mask = jnp.arange(seq_len)[None, :] < cur_len
        if self.prompt_mask is not None:
            plen = self.prompt_mask.shape[1]
            full_valid = (
                jnp.concatenate(
                    [
                        self.prompt_mask.astype(jnp.bool_),
                        jnp.ones((input_ids.shape[0], seq_len - plen), dtype=jnp.bool_),
                    ],
                    axis=1,
                )
                if plen < seq_len
                else self.prompt_mask[:, :seq_len].astype(jnp.bool_)
            )
            attention_mask = attention_mask & full_valid
        elif self.pad_token_id is not None:
            attention_mask = attention_mask & (input_ids != jnp.asarray(self.pad_token_id, dtype=input_ids.dtype))

        ref_out = self.ref_model(input_ids=input_ids, attention_mask=attention_mask.astype(jnp.int32))
        ref_logits = jax.lax.dynamic_slice_in_dim(ref_out.logits, cur_len - 1, 1, axis=1)[:, 0, :]
        mix = jnp.asarray(self.mixture_coef, dtype=jnp.float32)
        return jax.nn.log_softmax(
            mix * ref_logits.astype(jnp.float32) + (1.0 - mix) * scores.astype(jnp.float32), axis=-1
        )


@Registry.register("trainer", ["nash-md", "nash_md"])
class NashMDTrainer(OnlinePreferenceMixin, GRPOTrainer):
    """Trainer for Nash Mirror Descent (Nash-MD) preference optimization."""

    arguments: NashMDConfig
    _MIXTURE_GENERATE_CACHE_MAXSIZE: int = 4

    def __init__(
        self,
        arguments: NashMDConfig,
        model: EasyDeLBaseModule | EasyDeLState,
        reward_funcs: collections.abc.Sequence[tp.Callable] | tp.Callable,
        *,
        reference_model: EasyDeLBaseModule | EasyDeLState | None = None,
        train_dataset: Dataset | IterableDataset | None = None,
        eval_dataset: Dataset | dict[str, Dataset] | IterableDataset | None = None,
        processing_class: ProcessingClassType,
        reward_processing_classes: ProcessingClassType | list[ProcessingClassType] | None = None,
    ):
        """Initialize the Nash-MD trainer."""
        reward_funcs_list = self._normalize_single_reward_func(reward_funcs, "NashMDTrainer")
        self._reference_model = reference_model
        self._current_step = 0
        self._eval_ref_graphdef = None
        self._mixture_generate_cache: collections.OrderedDict[
            tuple[tp.Any, ...], tuple[tp.Any, tp.Any, tp.Callable[..., tp.Any]]
        ] = collections.OrderedDict()
        self._mixture_prng_key: jax.Array | None = None
        super().__init__(
            arguments=arguments,
            model=model,
            reward_funcs=reward_funcs_list,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            reward_processing_classes=reward_processing_classes,
        )
        self._beta_schedule = arguments.beta
        self._mixture_schedule = arguments.mixture_coef
        self.missing_eos_penalty = arguments.missing_eos_penalty
        self.num_generations = 1
        self._sync_current_step(getattr(self, "model_state", None))

    def _create_reference_state(self, model: EasyDeLState) -> EasyDeLState:
        ref_state = _ensure_state(self._reference_model, trainable_selector=self.arguments.trainable_selector)
        self._reference_model = None
        if ref_state is None:
            return copy_frozen_policy(model)
        return self._share_esurge_cache_scope_if_compatible(drop_optimizer_state(ref_state), primary_state=model)

    def _current_beta_value(self) -> float:
        return self._schedule_value(self._beta_schedule, 0.1)

    def _current_mixture_coef(self) -> float:
        return self._schedule_value(self._mixture_schedule, 0.5)

    @property
    def _train_shared_fn_extra_args(self) -> tuple[tp.Any, ...]:
        return (float(self._current_beta_value()),)

    @property
    def _eval_shared_fn_extra_args(self) -> tuple[tp.Any, ...]:
        return (float(self._current_beta_value()),)

    def _configure_eval_config_override(self):
        super()._configure_eval_config_override()
        self._configure_online_ref_eval_override()

    def on_step_end(self, state: EasyDeLState, metrics, step: int):
        self._current_step = int(step)
        return super().on_step_end(state=state, metrics=metrics, step=step)

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Compile Nash-MD train/eval steps and frozen reference per-token logp scorers."""
        self._clear_mixture_generate_cache()
        mod = sys.modules[__name__]
        mesh = self.model.mesh
        empty_sharding = replicated_named_sharding(mesh)
        args = self.arguments
        ste = resolve_ste(args, module=mod)
        shared = (args.logprob_vocab_chunk_size, args.loss_config, self.scheduler, args.step_partition_spec)
        self._train_shared_fn_static_args = (*shared, args.gradient_accumulation_steps, True, ste)
        self._eval_shared_fn_static_args = (*shared, 1, False, ste)
        output = compile_preference_step_pair(
            self,
            train_fn=nash_md_step,
            eval_fn=nash_md_step,
            train_in_shardings=(self.state_shardings, empty_sharding, empty_sharding),
            eval_in_shardings=(self.eval_state_shardings, empty_sharding, empty_sharding),
            train_static_argnums=tuple(range(3, 10)),
            eval_static_argnums=tuple(range(3, 10)),
            module=mod,
        )
        self.compute_refmodel_logps = compile_ref_per_token_logps_fn(
            self, self.ref_state.graphdef, mesh=mesh, empty_sharding=empty_sharding, module=mod
        )
        eval_ref_gdef = getattr(self, "_eval_ref_graphdef", None)
        self.eval_compute_refmodel_logps = (
            compile_ref_per_token_logps_fn(self, eval_ref_gdef, mesh=mesh, empty_sharding=empty_sharding, module=mod)
            if eval_ref_gdef is not None
            else self.compute_refmodel_logps
        )
        return output

    def _score_rewards(
        self,
        prompts: list[str],
        completions: list[str],
        *,
        raw_text: list[str] | None = None,
        reasoning: list[str | None] | None = None,
        tool_calls: list[tp.Any | None] | None = None,
        batch: dict[str, tp.Any] | None = None,
    ) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
        return self._score_online_rewards(
            prompt_texts=prompts,
            completion_texts=completions,
            raw_text=raw_text,
            reasoning=reasoning,
            tool_calls=tool_calls,
            batch=batch,
            allow_token_direct_rm=False,
        )

    def _clear_mixture_generate_cache(self) -> None:
        if (cache := getattr(self, "_mixture_generate_cache", None)) is not None:
            cache.clear()

    def _get_cached_mixture_fn(
        self, key: tuple[tp.Any, ...], *, policy_graphdef: tp.Any, ref_graphdef: tp.Any
    ) -> tp.Callable[..., tp.Any] | None:
        cache = getattr(self, "_mixture_generate_cache", None)
        if cache is None or (entry := cache.get(key)) is None:
            return None
        if entry[0] is policy_graphdef and entry[1] is ref_graphdef:
            if isinstance(cache, collections.OrderedDict):
                cache.move_to_end(key)
            else:
                cache.pop(key, None)
                cache[key] = entry
            return entry[2]
        cache.pop(key, None)
        return None

    def _put_cached_mixture_fn(
        self,
        key: tuple[tp.Any, ...],
        *,
        policy_graphdef: tp.Any,
        ref_graphdef: tp.Any,
        compiled: tp.Callable[..., tp.Any],
    ) -> None:
        cache = getattr(self, "_mixture_generate_cache", None)
        if cache is None:
            cache = collections.OrderedDict()
            self._mixture_generate_cache = cache
        entry = (policy_graphdef, ref_graphdef, compiled)
        if isinstance(cache, collections.OrderedDict):
            cache[key] = entry
            cache.move_to_end(key)
        else:
            cache.pop(key, None)
            cache[key] = entry
        max_size = max(1, int(getattr(self, "_MIXTURE_GENERATE_CACHE_MAXSIZE", 4)))
        while len(cache) > max_size:
            cache.popitem(last=False) if isinstance(cache, collections.OrderedDict) else cache.pop(next(iter(cache)))

    def release_generation_runtime(
        self,
        *,
        state: EasyDeLState | None = None,
        extra_states: collections.abc.Iterable[EasyDeLState | None] = (),
        clear_esurge_compiled_cache: bool = False,
    ) -> None:
        if state is None or clear_esurge_compiled_cache:
            self._clear_mixture_generate_cache()
        super().release_generation_runtime(
            state=state, extra_states=extra_states, clear_esurge_compiled_cache=clear_esurge_compiled_cache
        )

    def _can_use_cached_kv_mixture(self, policy_state: tp.Any, ref_state: tp.Any) -> bool:
        if "rollout" in self.__dict__ or not (
            isinstance(policy_state, EasyDeLState) and isinstance(ref_state, EasyDeLState)
        ):
            return False
        pm, rm = getattr(policy_state, "model", None), getattr(ref_state, "model", None)
        if (
            pm is None
            or rm is None
            or getattr(getattr(pm, "config", None), "is_encoder_decoder", False)
            or getattr(getattr(rm, "config", None), "is_encoder_decoder", False)
        ):
            return False
        return all(
            hasattr(pm, a) and hasattr(rm, a)
            for a in ("prepare_inputs_for_generation", "_call_generation_model_step", "update_inputs_for_generation")
        )

    def _can_use_cached_fallback_mixture(self, policy_state: tp.Any, ref_state: tp.Any) -> bool:
        if "rollout" in self.__dict__ or not (
            isinstance(policy_state, EasyDeLState) and isinstance(ref_state, EasyDeLState)
        ):
            return False
        pm, rm = getattr(policy_state, "model", None), getattr(ref_state, "model", None)
        return pm is not None and rm is not None and hasattr(pm, "generate") and callable(rm)

    def _compile_and_cache_mixture_fn(
        self,
        *,
        mode: str,
        policy_state: EasyDeLState,
        ref_state: EasyDeLState,
        max_new_tokens: int,
        pad_token_id: int,
        eos_token_ids: tuple[int, ...],
        do_sample: bool,
        temperature: float,
        top_k: int,
        top_p: float,
        builder_fn: tp.Callable[[spx.GraphDef, spx.GraphDef], tuple[tp.Callable, tp.Any]],
    ) -> tp.Callable[..., tp.Any]:
        key = (
            mode,
            id(policy_state.graphdef),
            id(ref_state.graphdef),
            int(max_new_tokens),
            int(pad_token_id),
            tuple(int(t) for t in eos_token_ids),
            bool(do_sample),
            float(temperature),
            int(top_k),
            float(top_p),
        )
        if (
            cached := self._get_cached_mixture_fn(
                key, policy_graphdef=policy_state.graphdef, ref_graphdef=ref_state.graphdef
            )
        ) is not None:
            return cached
        mesh = policy_state.model.mesh
        empty = replicated_named_sharding(mesh)
        fn, out_mode = builder_fn(policy_state.graphdef, ref_state.graphdef)
        compiled = compile_trainer_step(
            fn,
            mesh=mesh,
            in_shardings=(
                policy_state.shardings.graphstate,
                policy_state.shardings.graphother,
                ref_state.shardings.graphstate,
                ref_state.shardings.graphother,
                empty,
                empty,
                empty,
                empty,
            ),
            out_shardings=(empty, empty) if out_mode == "pair" else empty,
        )
        self._put_cached_mixture_fn(
            key, policy_graphdef=policy_state.graphdef, ref_graphdef=ref_state.graphdef, compiled=compiled
        )
        return compiled

    def _get_compiled_mixture_generate_fn(
        self,
        *,
        policy_state: EasyDeLState,
        ref_state: EasyDeLState,
        max_new_tokens: int,
        pad_token_id: int,
        eos_token_ids: tuple[int, ...],
        do_sample: bool,
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> tp.Callable[..., tuple[jax.Array, jax.Array]]:
        warpers = LogitsProcessorList()
        if do_sample:
            if temperature > 0.0 and temperature != 1.0:
                warpers.append(TemperatureLogitsWarper(float(temperature)))
            if top_k > 0:
                warpers.append(TopKLogitsWarper(int(top_k)))
            if 0.0 < top_p < 1.0:
                warpers.append(TopPLogitsWarper(float(top_p)))

        def _strip_masks(kwargs: dict[str, tp.Any], running_len: int) -> dict[str, tp.Any]:
            return {
                k: v
                for k, v in kwargs.items()
                if not (
                    k in ("attention_mask", "decoder_attention_mask")
                    and v is not None
                    and hasattr(v, "shape")
                    and len(v.shape) > 0
                    and v.shape[-1] != running_len
                )
            }

        def _build(p_gd: spx.GraphDef, r_gd: spx.GraphDef):
            def _mixture_generate(p_gs, p_go, r_gs, r_go, prompt_ids, prompt_mask, mixture_coef, prng_key):
                pm, rm = spx.bind(p_gd, p_gs.merge(p_go, copy=False)), spx.bind(r_gd, r_gs.merge(r_go, copy=False))
                bs, plen = prompt_ids.shape
                max_len = plen + max_new_tokens
                pad_id = jnp.asarray(pad_token_id, dtype=jnp.int32)
                eos_arr = jnp.asarray(eos_token_ids, dtype=jnp.int32) if eos_token_ids else None
                mix = jnp.asarray(mixture_coef, dtype=jnp.float32)
                p_i32, m_i32 = prompt_ids.astype(jnp.int32), prompt_mask.astype(jnp.int32)
                seqs = jax.lax.dynamic_update_slice(jnp.full((bs, max_len), pad_id, dtype=jnp.int32), p_i32, (0, 0))
                comp_mask, finished = jnp.zeros((bs, max_new_tokens), dtype=jnp.int32), jnp.zeros((bs,), dtype=jnp.bool_)

                with pm.mesh:
                    p_kw = pm.prepare_inputs_for_generation(
                        p_i32, max_length=max_len, pad_token_id=pad_id, starts=None, attention_mask=m_i32
                    )
                    r_kw = rm.prepare_inputs_for_generation(
                        p_i32, max_length=max_len, pad_token_id=pad_id, starts=None, attention_mask=m_i32
                    )

                    def body_fn(st):
                        cur_len, s, cm, tok, fin, key_st, pk, rk = st
                        rlen = tok.shape[1]
                        p_out = pm._call_generation_model_step(pm, tok, _strip_masks(pk, rlen))
                        r_out = rm._call_generation_model_step(rm, tok, _strip_masks(rk, rlen))
                        mixed = jax.nn.log_softmax(
                            mix * r_out.logits[:, -1].astype(jnp.float32)
                            + (1.0 - mix) * p_out.logits[:, -1].astype(jnp.float32),
                            axis=-1,
                        )
                        if do_sample:
                            step_key, next_key = jax.random.split(key_st)
                            sampled = jax.random.categorical(step_key, warpers(s, mixed, cur_len), axis=-1).astype(
                                jnp.int32
                            )
                        else:
                            next_key, sampled = key_st, jnp.argmax(mixed, axis=-1).astype(jnp.int32)
                        active = ~fin
                        next_tok = jnp.where(active, sampled, pad_id)
                        next_fin = fin | jnp.isin(next_tok, eos_arr) if eos_arr is not None else fin
                        return (
                            cur_len + 1,
                            jax.lax.dynamic_update_slice(s, next_tok[:, None], (0, cur_len)),
                            jax.lax.dynamic_update_slice(cm, active.astype(jnp.int32)[:, None], (0, cur_len - plen)),
                            next_tok[:, None],
                            next_fin,
                            next_key,
                            pm.update_inputs_for_generation(p_out, pk),
                            rm.update_inputs_for_generation(r_out, rk),
                        )

                    init = (jnp.asarray(plen, dtype=jnp.int32), seqs, comp_mask, p_i32, finished, prng_key, p_kw, r_kw)
                    if plen > 1:
                        init = body_fn(init)
                    final = jax.lax.while_loop(lambda st: ~((st[0] >= max_len) | jnp.all(st[4])), body_fn, init)
                    return final[1], final[2]

            return _mixture_generate, "pair"

        return self._compile_and_cache_mixture_fn(
            mode="kv_cached",
            policy_state=policy_state,
            ref_state=ref_state,
            max_new_tokens=max_new_tokens,
            pad_token_id=pad_token_id,
            eos_token_ids=eos_token_ids,
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            builder_fn=_build,
        )

    def _get_compiled_fallback_mixture_generate_fn(
        self,
        *,
        policy_state: EasyDeLState,
        ref_state: EasyDeLState,
        max_new_tokens: int,
        pad_token_id: int,
        eos_token_ids: tuple[int, ...],
        do_sample: bool,
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> tp.Callable[..., jax.Array]:
        base_gen_cfg = getattr(policy_state.model, "generation_config", None)
        if base_gen_cfg is not None:
            cfg_copy = copy.deepcopy(base_gen_cfg)
        else:
            mcfg = getattr(policy_state.model, "config", None)
            try:
                cfg_copy = GenerationConfig.from_model_config(mcfg) if mcfg is not None else GenerationConfig()
            except Exception:
                cfg_copy = GenerationConfig()
        extra_kw: dict[str, tp.Any] = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample),
            "num_return_sequences": 1,
            "pad_token_id": int(pad_token_id),
        }
        if eos_token_ids:
            extra_kw["eos_token_id"] = eos_token_ids[0] if len(eos_token_ids) == 1 else list(eos_token_ids)
        if do_sample:
            if temperature > 0.0:
                extra_kw["temperature"] = float(temperature)
            extra_kw["top_k"], extra_kw["top_p"] = max(int(top_k), 0), float(top_p)
        if cfg_copy is not None:
            for k in [k for k in extra_kw if hasattr(cfg_copy, k)]:
                setattr(cfg_copy, k, extra_kw.pop(k))

        def _build(p_gd: spx.GraphDef, r_gd: spx.GraphDef):
            def _fallback_generate(p_gs, p_go, r_gs, r_go, prompt_ids, prompt_mask, mixture_coef, prng_key):
                pm, rm = spx.bind(p_gd, p_gs.merge(p_go, copy=False)), spx.bind(r_gd, r_gs.merge(r_go, copy=False))
                proc = LogitsProcessorList(
                    [GeometricMixtureLogitsProcessor(rm, mixture_coef, pad_token_id, prompt_mask=prompt_mask)]
                )
                with pm.mesh:
                    kw = {
                        "input_ids": prompt_ids,
                        "attention_mask": prompt_mask,
                        "prng_key": prng_key,
                        "logits_processor": proc,
                        **extra_kw,
                    }
                    if cfg_copy is not None:
                        kw["generation_config"] = cfg_copy
                    out = pm.generate(**kw)
                    return out.sequences if hasattr(out, "sequences") else out

            return _fallback_generate, "single"

        return self._compile_and_cache_mixture_fn(
            mode="fallback",
            policy_state=policy_state,
            ref_state=ref_state,
            max_new_tokens=max_new_tokens,
            pad_token_id=pad_token_id,
            eos_token_ids=eos_token_ids,
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            builder_fn=_build,
        )

    def _generate_mixture_rollout(
        self,
        *,
        policy_state: EasyDeLState,
        ref_state: EasyDeLState,
        prompt_ids: jax.Array,
        prompt_mask: jax.Array,
        mixture_coef: float,
        use_kv_cache: bool = True,
    ) -> GenerationResults:
        """Generate geometric-mixture completions using cached dual-KV or fallback decoding."""
        sp = self.resolve_rollout_sampling_params(config_overrides={"num_return_sequences": 1})
        max_new = int(getattr(sp, "max_tokens", None) or getattr(self.arguments, "max_completion_length", 64) or 64)
        pad_id = 0 if getattr(self, "_pad_token_id", None) is None else int(self._pad_token_id)
        raw_eos = getattr(self, "_eos_token_id", None)
        if raw_eos is None:
            raw_eos = getattr(self.processing_class, "eos_token_id", None)
        eos_ids = (
            ()
            if raw_eos is None
            else (
                tuple(int(t) for t in raw_eos if t is not None)
                if isinstance(raw_eos, (list, tuple))
                else (int(raw_eos),)
            )
        )
        temp = float(getattr(sp, "temperature", 1.0) or 0.0)
        do_sample_ov = getattr(self.arguments, "generation_do_sample", None)
        do_sample = (temp > 0.0) if do_sample_ov is None else bool(do_sample_ov)
        top_k = int(getattr(sp, "top_k", 0) or 0)
        top_p = 1.0 if (raw_top_p := getattr(sp, "top_p", 1.0)) is None else float(raw_top_p)

        plen = int(prompt_ids.shape[1])
        if max_new <= 0:
            sequences = prompt_ids
            completion_ids = completion_mask = jnp.zeros((prompt_ids.shape[0], 0), dtype=prompt_ids.dtype)
        else:
            prng_key = getattr(self, "_mixture_prng_key", None)
            if prng_key is None:
                prng_key = jax.random.PRNGKey(int(getattr(self.arguments, "seed", 0) or 0))
            self._mixture_prng_key, step_key = jax.random.split(prng_key)
            gen_kw = dict(
                policy_state=policy_state,
                ref_state=ref_state,
                max_new_tokens=max_new,
                pad_token_id=pad_id,
                eos_token_ids=eos_ids,
                do_sample=do_sample,
                temperature=temp,
                top_k=top_k,
                top_p=top_p,
            )
            from .._shared.rollout_consistency import match_array_sharding

            call_args = (
                policy_state.graphstate,
                policy_state.graphother,
                ref_state.graphstate,
                ref_state.graphother,
                prompt_ids,
                prompt_mask,
                match_array_sharding(prompt_ids, np.asarray(mixture_coef, dtype=np.float32)),
                match_array_sharding(prompt_ids, step_key),
            )
            if use_kv_cache:
                sequences, completion_mask = self._get_compiled_mixture_generate_fn(**gen_kw)(*call_args)
                completion_ids = sequences[:, plen : plen + max_new]
            else:
                sequences = self._get_compiled_fallback_mixture_generate_fn(**gen_kw)(*call_args)
                completion_ids = (
                    sequences[:, plen : plen + max_new] if sequences.shape[1] >= plen else sequences[:, :max_new]
                )
                completion_mask = (
                    self._make_attn_mask(completion_ids)
                    if getattr(self, "_eos_token_id", None) is not None
                    else jnp.ones_like(completion_ids, dtype=jnp.int32)
                )

        proc = self._get_processing_class()
        h_pids, h_pmask = (
            np.asarray(jax.device_get(prompt_ids), dtype=np.int64),
            np.asarray(jax.device_get(prompt_mask), dtype=np.int32),
        )
        h_cids, h_cmask = (
            np.asarray(jax.device_get(completion_ids), dtype=np.int64),
            np.asarray(jax.device_get(completion_mask), dtype=np.int32),
        )
        decoded_prompts = self._decode_prompt_batch(proc, h_pids, False, pad_id, True, h_pmask)
        comp_texts = self._decode_prompt_batch(proc, h_cids, True, pad_id, True, h_cmask)
        raw_texts = self._decode_prompt_batch(proc, h_cids, False, pad_id, True, h_cmask)
        return self.bucket_rollout_results(
            GenerationResults(
                generation_results=comp_texts,
                prompt_ids=prompt_ids,
                prompt_mask=prompt_mask,
                sequences=sequences,
                completion_ids=completion_ids,
                completion_mask=completion_mask,
                decoded_prompts=decoded_prompts,
                completion_prompts=decoded_prompts,
                text=comp_texts,
                reasoning=[None] * len(comp_texts),
                tool_calls=[None] * len(comp_texts),
                raw_text=raw_texts,
            ),
            sync_multihost=True,
        )

    def _preprocess_batch_input(
        self, state: EasyDeLState, batch: dict[str, jax.Array], is_train: bool
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        """Generate policy and mixture completions, score head-to-head rewards, and assemble batch."""
        batch, reward_batch = self._prepare_online_batch(state, batch)
        with capture_time() as prep_time_fn:
            prompt_ids, prompt_mask = batch["input_ids"], batch["attention_mask"]
            active_ref = self._resolve_active_ref_state(is_train)

            with capture_time() as gen_time_fn:
                results = self._rollout_single(prompt_ids, prompt_mask, state=state)
                prompt_ids, prompt_mask = results.prompt_ids, results.prompt_mask
                completion_ids, completion_mask = results.completion_ids, results.completion_mask
            generation_time = gen_time_fn()

            mixture_coef = self._current_mixture_coef()
            with capture_time() as mix_time_fn:
                if mixture_coef <= 0.0 or mixture_coef >= 1.0:
                    mixture_results = self._rollout_single(
                        prompt_ids, prompt_mask, state=state if mixture_coef <= 0.0 else active_ref, use_esurge=True
                    )
                elif self._can_use_cached_kv_mixture(state, active_ref):
                    mixture_results = self._generate_mixture_rollout(
                        policy_state=state,
                        ref_state=active_ref,
                        prompt_ids=prompt_ids,
                        prompt_mask=prompt_mask,
                        mixture_coef=mixture_coef,
                        use_kv_cache=True,
                    )
                elif self._can_use_cached_fallback_mixture(state, active_ref):
                    mixture_results = self._generate_mixture_rollout(
                        policy_state=state,
                        ref_state=active_ref,
                        prompt_ids=prompt_ids,
                        prompt_mask=prompt_mask,
                        mixture_coef=mixture_coef,
                        use_kv_cache=False,
                    )
                else:
                    mix_proc = LogitsProcessorList(
                        [
                            GeometricMixtureLogitsProcessor(
                                active_ref.model, mixture_coef, self._pad_token_id, prompt_mask
                            )
                        ]
                    )
                    mixture_results = self._rollout_single(
                        prompt_ids, prompt_mask, state=state, use_esurge=False, logits_processor=mix_proc
                    )
                jax.block_until_ready(mixture_results.sequences)
                mix_comp_ids, mix_comp_mask = mixture_results.completion_ids, mixture_results.completion_mask
            mixture_generation_time = mix_time_fn()

            ref_logps_fn = (
                self.compute_refmodel_logps
                if is_train
                else getattr(self, "eval_compute_refmodel_logps", self.compute_refmodel_logps)
            )
            with capture_time() as ref_time_fn:
                ref_token_logps = ref_logps_fn(
                    active_ref.graphstate,
                    active_ref.graphother,
                    jnp.concatenate([prompt_ids, completion_ids], axis=1),
                    jnp.concatenate([prompt_mask, completion_mask], axis=1),
                    prompt_length=int(prompt_ids.shape[-1]),
                )
            ref_logps_time = ref_time_fn()
        preprocessing_time = prep_time_fn()

        prompts_text = list(
            self.processing_class.batch_decode(np.asarray(jax.device_get(prompt_ids)), skip_special_tokens=True)
        )
        m_texts, m_raw, m_reason, m_tools = self._extract_rollout_text_metadata(results, completion_ids)
        r_texts, r_raw, r_reason, r_tools = self._extract_rollout_text_metadata(mixture_results, mix_comp_ids)
        model_scores, model_breakdown = self._score_rewards(
            prompts_text, m_texts or [], raw_text=m_raw, reasoning=m_reason, tool_calls=m_tools, batch=reward_batch
        )
        mixture_scores, _ = self._score_rewards(
            prompts_text, r_texts or [], raw_text=r_raw, reasoning=r_reason, tool_calls=r_tools, batch=reward_batch
        )

        eos_id = getattr(self, "_eos_token_id", None)
        if eos_id is None or (isinstance(eos_id, (list, tuple)) and len(eos_id) == 0):
            eos_id = getattr(self.processing_class, "eos_token_id", None)
        model_scores = self._apply_missing_eos_penalty(
            model_scores, completion_ids, completion_mask, eos_id, self.missing_eos_penalty
        )
        mixture_scores = self._apply_missing_eos_penalty(
            mixture_scores, mix_comp_ids, mix_comp_mask, eos_id, self.missing_eos_penalty
        )
        require_scored_pairs(model_scores, mixture_scores)
        probabilities = jax.nn.sigmoid(model_scores - mixture_scores)
        beta_value = float(self._current_beta_value())

        metrics_dict: dict[str, float | int | str] = {
            "rewards/chosen": _host_mean_float(model_scores),
            "rewards/rejected": _host_mean_float(mixture_scores),
            "rewards/margins": _host_mean_float(model_scores - mixture_scores),
            "rewards/probabilities": _host_mean_float(probabilities),
            "completion_length": _host_mean_float(completion_mask.sum(axis=1)),
            "generation_time": generation_time,
            "mixture_generation_time": mixture_generation_time,
            "reference_logps_time": ref_logps_time,
            "preprocessing_time": preprocessing_time,
            "mixture_coef": float(mixture_coef),
            "beta": beta_value,
            **{f"reward/{name}": _host_mean_float(vals) for name, vals in model_breakdown.items()},
        }
        if is_train:
            self._log_generation_sources(
                state,
                prompts_text,
                None,
                (
                    ("policy", m_texts, completion_ids, completion_mask, generation_time, m_reason, m_tools),
                    ("mixture", r_texts, mix_comp_ids, mix_comp_mask, mixture_generation_time, r_reason, r_tools),
                ),
            )
        return {
            "prompt_ids": self._all_gather(prompt_ids),
            "prompt_mask": self._all_gather(prompt_mask),
            "completion_ids": self._all_gather(completion_ids),
            "completion_mask": self._all_gather(completion_mask),
            "ref_token_logps": self._all_gather(ref_token_logps),
            "probabilities": self._all_gather(probabilities),
            "beta": self._all_gather(jnp.full((prompt_ids.shape[0],), beta_value, dtype=jnp.float32)),
        }, metrics_dict


_ = resolve_straight_through_emulator
