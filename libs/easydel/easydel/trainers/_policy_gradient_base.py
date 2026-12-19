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
"""Shared policy-gradient trainer base and scoring/rollout/multihost primitives."""

from __future__ import annotations

import dataclasses
import inspect
import pickle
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
from easydel.infra.mixins.looping import capture_loop_aux_states
from easydel.infra.sharding import replicated_named_sharding
from easydel.infra.utils import ProcessingClassType
from easydel.utils.helpers import get_logger

from ._logprob_utils import (
    compute_per_token_logps_and_entropies_from_hidden_states,
    compute_token_logps_and_entropies_chunked,
    resolve_lmhead_chunksize,
)
from ._shared import drop_optimizer_state
from ._shared.policy_losses import _MAX_SAFE_LOG_RATIO, _MIN_SAFE_LOG_RATIO
from ._shared.reward_scores import reward_scores
from ._shared.rollout_consistency import check_reward_rows
from .async_rollout_mixin import AsyncRolloutMixin
from .eyvan_tracker import compute_icepop_active_ratios, extract_step, to_host_numpy
from .model_loading import reject_string_model_id
from .prompt_transforms import GRPOPreprocessTransform
from .reward_protocol import RewardProtocol, normalize_reward_state, render_reward_texts, resolve_reward_weights
from .trainer.trainer import Trainer
from .training_utils import (
    compact_generation_model_kwargs,
    compile_trainer_step,
    filter_kwargs_for_callable,
    normalize_generation_model_kwargs,
    prepare_generation_model_kwargs_for_call,
    resolve_straight_through_emulator,
    sanitize_model_call_kwargs,
    slice_prompt_aligned_model_kwargs,
)

logger = get_logger(__name__)

RewardFunc = EasyDeLBaseModule | EasyDeLState | RewardProtocol | tp.Callable[[list, list], list[float]]


@dataclasses.dataclass(frozen=True, slots=True)
class DecodedCompletions:
    """Decoded completion text, conversational wrappers, and parsed metadata."""

    is_conv: bool
    raw_texts: list[str]
    texts: list[str]
    raw_completions: list[tp.Any]
    completions: list[tp.Any]
    structured_completions: list[tp.Any]
    reasoning: list[tp.Any]
    tool_calls: list[tp.Any]


def broadcast_bytes_from_host0(data: bytes | None) -> bytes:
    """Broadcast raw bytes from JAX process 0 to all controller hosts."""
    if jax.process_count() <= 1:
        return data or b""
    from jax.experimental import multihost_utils

    is_root = jax.process_index() == 0
    raw = (data or b"") if is_root else b""
    length = int(np.asarray(multihost_utils.broadcast_one_to_all(np.array([len(raw)], dtype=np.int64)))[0])
    if length <= 0:
        return b""
    buf = np.frombuffer(raw, dtype=np.uint8).copy() if is_root else np.zeros(length, dtype=np.uint8)
    return np.asarray(multihost_utils.broadcast_one_to_all(buf), dtype=np.uint8).tobytes()


def broadcast_object_from_host0(obj: tp.Any) -> tp.Any:
    """Pickle-broadcast an arbitrary Python object from JAX process 0 to all hosts."""
    if jax.process_count() <= 1:
        return obj
    return pickle.loads(broadcast_bytes_from_host0(pickle.dumps(obj) if jax.process_index() == 0 else None))


def compute_masked_kl_penalty(
    ref_logps: jax.Array, policy_logps: jax.Array, mask_bool: jax.Array, *, kl_estimator: str = "k1"
) -> jax.Array:
    """Compute masked per-token KL penalty using ``k1`` (``-log_r``) or ``k3`` (``exp(log_r) - 1 - log_r``)."""
    logr = jnp.where(mask_bool, ref_logps.astype(jnp.float32) - policy_logps.astype(jnp.float32), 0.0)
    if str(kl_estimator or "k1").lower() == "k1":
        return -logr
    return jnp.where(mask_bool, jnp.exp(jnp.clip(logr, _MIN_SAFE_LOG_RATIO, _MAX_SAFE_LOG_RATIO)) - 1.0 - logr, 0.0)


def emit_icepop_metrics(
    metrics: dict[str, tp.Any],
    is_ratio: tp.Any,
    comp_mask_np: np.ndarray,
    *,
    prefixes: tuple[str, ...] = ("rl",),
) -> np.ndarray:
    """Record IcePop active ratio diagnostics into ``metrics`` under each prefix and return active ratios."""
    active, r_mean, r_max, m_frac = compute_icepop_active_ratios(to_host_numpy(is_ratio), comp_mask_np)
    for pfx in prefixes:
        metrics[f"{pfx}/icepop_ratio_mean"] = r_mean
        metrics[f"{pfx}/icepop_ratio_max"] = r_max
        metrics[f"{pfx}/icepop_masked_frac"] = m_frac
    return active


def resolve_policy_version(trainer: tp.Any, state: tp.Any, fallback: int) -> int:
    """Resolve the behavior policy version associated with the current rollout."""
    raw = getattr(trainer, "_async_rollout_policy_version", None)
    if raw is None and state is not None:
        raw = getattr(state, "policy_step", None)
    return max(0, int(raw)) if raw is not None else fallback


def check_eyvan_reclaim(
    trainer: tp.Any, state: tp.Any, *, step: int | None = None, raise_on_notice: bool = True
) -> bool:
    """Check whether an Eyvan preemption reclaim notice is pending, optionally raising its handler."""
    check_fn = getattr(trainer, "_should_save_eyvan_reclaim_checkpoint", None)
    if not callable(check_fn):
        return False
    cur_step = int(step) if step is not None else extract_step(state, fallback=0)
    notice = check_fn(cur_step)
    if notice is None:
        return False
    if raise_on_notice and callable(handle := getattr(trainer, "_handle_eyvan_reclaim_preemption", None)):
        raise handle(state=state, step=cur_step, notice=notice)
    return True


def extract_last_hidden_state(outputs: tp.Any, *, context: str = "scoring") -> jax.Array:
    """Return final hidden states from a model output, or raise ``ValueError``."""
    hidden_states = getattr(outputs, "last_hidden_state", None)
    if hidden_states is None and (all_hidden := getattr(outputs, "hidden_states", None)) is not None:
        hidden_states = all_hidden[-1]
    if hidden_states is None:
        raise ValueError(f"Model outputs do not provide hidden states for {context}.")
    return hidden_states


def maybe_extend_inputs_embeds_for_scoring(
    model: tp.Any, input_ids: jax.Array, model_kwargs: tp.Mapping[str, tp.Any], *, prompt_length: int
) -> dict[str, tp.Any]:
    """Extend prompt-only ``inputs_embeds`` with completion token embeddings when scoring VLMs."""
    inputs_embeds = model_kwargs.get("inputs_embeds", None)
    if inputs_embeds is None:
        return model_kwargs  # type: ignore[return-value]
    cur_len, tgt_len = int(inputs_embeds.shape[-2]), int(input_ids.shape[-1])
    if cur_len == tgt_len:
        return model_kwargs  # type: ignore[return-value]
    if cur_len != int(prompt_length):
        raise ValueError(
            "GRPO scoring with `inputs_embeds` requires either full-sequence embeddings "
            f"or prompt-length embeddings. Got sequence axis {cur_len} for target length {tgt_len}."
        )
    comp_ids = input_ids[:, prompt_length:tgt_len]
    if comp_ids.shape[-1] == 0:
        return model_kwargs  # type: ignore[return-value]
    comp_embeds = model.compute_embedding(comp_ids)
    if comp_embeds.ndim != inputs_embeds.ndim:
        raise ValueError(
            "Model `compute_embedding` returned embeddings with an unexpected rank for GRPO scoring: "
            f"{comp_embeds.ndim} vs prompt embeddings rank {inputs_embeds.ndim}."
        )
    if comp_embeds.dtype != inputs_embeds.dtype:
        comp_embeds = comp_embeds.astype(inputs_embeds.dtype)
    return {**model_kwargs, "inputs_embeds": jnp.concatenate([inputs_embeds, comp_embeds], axis=-2)}


def run_scoring_forward(
    model: tp.Any,
    input_ids: jax.Array,
    attention_mask: jax.Array,
    prompt_length: int,
    model_kwargs: tp.Mapping[str, tp.Any] | None = None,
    *,
    allow_headless: bool = True,
    need_hidden_states: bool = False,
    capture_loop_aux: bool = False,
) -> tuple[tp.Any, jax.Array, int | None]:
    """Run a unified causal-LM / VLM forward for completion scoring."""
    prepared: dict[str, tp.Any] = {}
    if model_kwargs:
        prepared = compact_generation_model_kwargs(
            normalize_generation_model_kwargs(model_kwargs, model_callable=getattr(model, "forward", model))
        )
        prepared = prepare_generation_model_kwargs_for_call(
            prepared, target_sequence_length=input_ids.shape[-1], prompt_length=prompt_length
        )
        prepared = maybe_extend_inputs_embeds_for_scoring(model, input_ids, prepared, prompt_length=prompt_length)
    call_kwargs: dict[str, tp.Any] = {"attention_mask": attention_mask, **prepared}
    if prepared.get("inputs_embeds", None) is None:
        call_kwargs["input_ids"] = input_ids
    lmhead_chunksize = resolve_lmhead_chunksize(model) if allow_headless else None
    if lmhead_chunksize is not None:
        call_kwargs["apply_lm_head"] = False
    if need_hidden_states:
        call_kwargs["output_hidden_states"] = True
    with capture_loop_aux_states(bool(capture_loop_aux)):
        outputs = model(**call_kwargs)
    return outputs, input_ids[:, prompt_length:], lmhead_chunksize


def score_completion_logps_and_entropies(
    model: tp.Any,
    outputs: tp.Any,
    lmhead_chunksize: int | None,
    target_ids: jax.Array,
    *,
    start_idx: int,
    vocab_chunk_size: int | None = None,
    vocab_shard_stage: int | None = None,
    return_entropy: bool = False,
    context: str = "scoring",
    strict_hidden_error_type: type[Exception] = ValueError,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Extract completion per-token log-probs (and optional entropies/hidden states) from forward outputs."""
    logits = getattr(outputs, "logits", None)
    if logits is None and lmhead_chunksize is not None:
        hidden_states = getattr(outputs, "last_hidden_state", None)
        if hidden_states is None and (all_hidden := getattr(outputs, "hidden_states", None)) is not None:
            hidden_states = all_hidden[-1]
        if hidden_states is None:
            raise strict_hidden_error_type(
                f"{type(model).__name__} was called with `apply_lm_head=False` but did not return `last_hidden_state`."
                if strict_hidden_error_type is TypeError
                else f"Model outputs do not provide hidden states for {context}."
            )
        token_logps, entropies = compute_per_token_logps_and_entropies_from_hidden_states(
            model,
            hidden_states[:, start_idx:-1, :],
            target_ids,
            token_chunk_size=lmhead_chunksize,
            vocab_chunk_size=vocab_chunk_size,
            return_entropy=return_entropy,
            vocab_shard_stage=vocab_shard_stage,
        )
        return token_logps, entropies, hidden_states
    if logits is None:
        raise strict_hidden_error_type(
            f"{type(model).__name__} did not return logits."
            if strict_hidden_error_type is TypeError
            else f"Model outputs do not provide logits for {context}."
        )
    token_logps, entropies = compute_token_logps_and_entropies_chunked(
        logits[:, start_idx:-1, :], target_ids, return_entropy=return_entropy, chunk_size=vocab_chunk_size
    )
    return token_logps, entropies, None


def bind_stopped_module(graphdef: tp.Any, graphtree: tp.Any, graphother: tp.Any) -> tp.Any:
    """Bind ``graphdef`` with ``graphtree`` and stop-gradient ``graphother``."""
    graphother = jax.tree_util.tree_map(lambda x: jax.lax.stop_gradient(x) if hasattr(x, "shape") else x, graphother)
    return spx.bind(graphdef, graphtree.merge(graphother, copy=False))


def constrain_scorer_inputs(
    module: tp.Any, ids: jax.Array, mask: jax.Array, partition_spec: tp.Any
) -> tuple[jax.Array, jax.Array]:
    """Apply ``with_sharding_constraint`` to scorer ``(ids, mask)`` on ``module.mesh``."""
    return (
        with_sharding_constraint(ids, partition_spec, mesh=module.mesh, ignore_mpmd=True),
        with_sharding_constraint(mask, partition_spec, mesh=module.mesh, ignore_mpmd=True),
    )


def compute_masked_whiten(x: jax.Array, mask: jax.Array, *, shift_mean: bool) -> jax.Array:
    """Whiten ``x`` over masked positions (unit variance, optional zero mean)."""
    mask = mask.astype(x.dtype)
    denom = jnp.maximum(jnp.sum(mask), 1.0)
    mean = jnp.sum(x * mask) / denom
    std = jnp.sqrt(jnp.sum(jnp.square(x - mean) * mask) / denom + 1e-8)
    return ((x - mean) if shift_mean else x) / std


def compute_rl_health_metrics(
    *,
    rewards: jax.Array | np.ndarray,
    completion_ids: jax.Array | np.ndarray,
    completion_mask: jax.Array | np.ndarray,
    max_completion_length: int | None = None,
    eos_token_id: tp.Any = None,
    is_std_zero: jax.Array | np.ndarray | None = None,
    completion_attention_mask: jax.Array | np.ndarray | None = None,
    finish_reasons: tp.Sequence[object] | None = None,
    importance_sampling_ratio: jax.Array | np.ndarray | None = None,
) -> tuple[dict[str, float], list[bool], np.ndarray | None]:
    """Compute host-side RL health and optional IcePop masking diagnostics."""
    rewards_np = np.asarray(jax.device_get(rewards), dtype=np.float32).reshape(-1)
    fin = rewards_np[np.isfinite(rewards_np)]
    comp_ids_np = np.asarray(jax.device_get(completion_ids))
    raw_mask_np = (
        np.asarray(
            jax.device_get(completion_attention_mask if completion_attention_mask is not None else completion_mask),
            dtype=np.float32,
        )
        > 0
    )
    max_len = int(max_completion_length or comp_ids_np.shape[-1])
    eos_arr = (
        np.asarray(jax.device_get(eos_token_id), dtype=np.int64).reshape(-1)
        if eos_token_id is not None
        else np.asarray([], dtype=np.int64)
    )
    raw_lengths = raw_mask_np.sum(axis=-1)
    fin_list = list(finish_reasons) if finish_reasons is not None else []
    truncated_flags = [
        bool(
            (idx < len(fin_list) and fin_list[idx] == "length")
            or (
                int(raw_lengths[idx]) >= max_len
                and not (
                    eos_arr.size > 0
                    and (act := comp_ids_np[idx][raw_mask_np[idx]]).size > 0
                    and bool(np.any(np.isin(act, eos_arr)))
                )
            )
        )
        for idx in range(comp_ids_np.shape[0])
    ]
    health: dict[str, float] = {
        "rl/pass_rate": float(np.mean(fin > 0.0)) if fin.size else 0.0,
        "rl/truncation_rate": float(np.mean(truncated_flags)) if truncated_flags else 0.0,
    }
    if is_std_zero is not None:
        z_np = np.asarray(jax.device_get(is_std_zero), dtype=np.float32).reshape(-1)
        health["rl/zero_var_group_frac"] = float(np.mean(z_np)) if z_np.size else 0.0

    active_is_ratios: np.ndarray | None = None
    if importance_sampling_ratio is not None:
        comp_mask_bool = np.asarray(jax.device_get(completion_mask), dtype=np.float32) > 0
        ratio_np = np.asarray(jax.device_get(importance_sampling_ratio), dtype=np.float32)
        if ratio_np.ndim == 1 and comp_mask_bool.ndim == 2 and ratio_np.shape[0] == comp_mask_bool.shape[0]:
            ratio_np = ratio_np[:, None]
        if ratio_np.shape != comp_mask_bool.shape:
            ratio_np = np.broadcast_to(ratio_np, comp_mask_bool.shape)
        active_is_ratios = ratio_np[comp_mask_bool][np.isfinite(ratio_np[comp_mask_bool])]
        health["rl/icepop_ratio_mean"] = float(np.mean(active_is_ratios)) if active_is_ratios.size else 0.0
        health["rl/icepop_ratio_max"] = float(np.max(active_is_ratios)) if active_is_ratios.size else 0.0
        health["rl/icepop_masked_frac"] = float(np.mean(active_is_ratios == 0.0)) if active_is_ratios.size else 0.0
    return health, truncated_flags, active_is_ratios


class PolicyGradientTrainer(AsyncRolloutMixin, Trainer):
    """Shared base class for online policy-gradient trainers (GRPO, PPO, variants)."""

    supports_sequence_packing: tp.ClassVar[bool] = False

    @staticmethod
    def _resolve_reward_func_model(reward_func: RewardFunc) -> RewardFunc:
        if isinstance(reward_func, str):
            reject_string_model_id(reward_func, role="reward model")
        return reward_func

    @staticmethod
    def _bound_reward_forward(graphdef, graphstate, graphother, batch, *, apply_fn):
        return apply_fn(graphstate, graphother, batch)

    @staticmethod
    def _resolve_padding_value(processing_class: tp.Any) -> int:
        pad_id = getattr(processing_class, "pad_token_id", None)
        if pad_id is None and hasattr(processing_class, "tokenizer"):
            pad_id = getattr(processing_class.tokenizer, "pad_token_id", None)
        return 0 if pad_id is None else int(pad_id)

    def _resolve_ste(self) -> tp.Callable[[tp.Any], tp.Any] | None:
        args = self.arguments
        return resolve_straight_through_emulator(
            quantization_mode=args.quantization_mode,
            quantization_group_size=args.quantization_group_size,
            quantization_bits=args.quantization_bits,
            tensor_straight_through=args.tensor_straight_through,
            straight_through_emulator=args.straight_through_emulator,
        )

    def _prepare_reward_functions(
        self,
        reward_funcs: RewardFunc | list[RewardFunc],
        reward_processing_classes: ProcessingClassType | list | None,
        *,
        mesh: tp.Any,
        arguments: tp.Any,
        compile_reward_apply_fn: bool = True,
        disable_dropout: bool = False,
        broadcast_single_processor: bool = True,
        state_cls: type = EasyDeLState,
        replicated_sharding_fn: tp.Callable[[tp.Any], tp.Any] = replicated_named_sharding,
        asarray_fn: tp.Callable[..., tp.Any] = jnp.asarray,
    ) -> tuple[list[RewardFunc], list[tp.Any], jax.Array, list[str]]:
        """Normalize reward functions, compile/wrap reward model states, and resolve weights."""
        rf_list = list(reward_funcs) if isinstance(reward_funcs, list) else [reward_funcs]
        if reward_processing_classes is None:
            proc_list: list[tp.Any] = [None] * len(rf_list)
        elif not isinstance(reward_processing_classes, list):
            proc_list = [reward_processing_classes] * (len(rf_list) if broadcast_single_processor else 1)
        else:
            proc_list = list(reward_processing_classes)
        if len(proc_list) != len(rf_list):
            raise ValueError("The number of reward processing classes must match the number of reward functions.")

        empty_sharding = replicated_sharding_fn(mesh) if compile_reward_apply_fn else None
        for i, (r_proc, r_func) in enumerate(zip(proc_list, rf_list, strict=True)):
            r_func = self._resolve_reward_func_model(r_func)
            if isinstance(r_func, EasyDeLBaseModule | state_cls):
                if isinstance(r_func, EasyDeLBaseModule):
                    r_func = r_func.to_state(trainable_selector=arguments.trainable_selector)
                if compile_reward_apply_fn:
                    r_func = drop_optimizer_state(r_func)
                    if r_func.apply_fn is None:
                        sh = r_func.shardings

                        def _reward_apply(gd, gs, gt, batch):
                            mod = bind_stopped_module(gd, gs, gt)
                            batch = with_sharding_constraint(
                                arr=batch, sharding=self.arguments.step_partition_spec, mesh=mod.mesh, ignore_mpmd=True
                            )
                            rc = mod.forward if type(mod).__call__ is spx.Module.__call__ else mod
                            return mod(**sanitize_model_call_kwargs(filter_kwargs_for_callable(rc, batch)))

                        r_func = r_func.replace(
                            apply_fn=compile_trainer_step(
                                _reward_apply,
                                mesh=mesh,
                                static_argnums=(0,),
                                in_shardings=(sh.graphstate, sh.graphother, empty_sharding),
                                out_shardings=empty_sharding,
                            )
                        )
                    else:
                        apply_fn = r_func.apply_fn
                        try:
                            sig = inspect.signature(apply_fn)
                        except (TypeError, ValueError):
                            sig = None
                        if sig is not None:
                            try:
                                sig.bind(None, None, None, None)
                            except TypeError:
                                sig.bind(None, None, None)
                                r_func = r_func.replace(apply_fn=partial(self._bound_reward_forward, apply_fn=apply_fn))
                else:
                    r_func = drop_optimizer_state(normalize_reward_state(r_func))

                if r_proc is None:
                    r_name = r_func.model.config._name_or_path
                    try:
                        r_proc = AutoTokenizer.from_pretrained(r_name)
                    except ValueError as exc:
                        if "tiktoken" not in str(exc).lower():
                            raise
                        r_proc = AutoTokenizer.from_pretrained(r_name, use_fast=False)
                if r_proc.pad_token_id is None:
                    r_proc.pad_token = r_proc.eos_token
                r_func.model.config.pad_token_id = r_proc.pad_token_id
                if disable_dropout and hasattr(self, "_disable_state_dropout"):
                    (r_func,) = self._disable_state_dropout(r_func)
                proc_list[i], rf_list[i] = r_proc, r_func

        if arguments.reward_weights is not None and len(arguments.reward_weights) != len(rf_list):
            raise ValueError(f"Expected {len(rf_list)} reward weights, but got {len(arguments.reward_weights)} instead.")
        weights = asarray_fn(resolve_reward_weights(rf_list, arguments.reward_weights), dtype="f4")
        names = [getattr(func, "__name__", None) or func.__class__.__name__ for func in rf_list]
        return rf_list, proc_list, weights, names

    def _prompt_chat_template_tools(self) -> tp.Any:
        return getattr(self.arguments, "tools", None)

    def _prompt_collator_kwargs(self) -> dict[str, tp.Any]:
        kw: dict[str, tp.Any] = {
            "max_prompt_length": self.arguments.max_prompt_length,
            "pad_token_id": self.padding_value,
        }
        if (pad_mult := getattr(self.arguments, "pad_to_multiple_of", None)) is not None:
            kw["pad_to_multiple_of"] = pad_mult
        return kw

    def _get_preprocess_transform(self) -> GRPOPreprocessTransform | None:
        if self._is_pretokenized():
            return None
        kw: dict[str, tp.Any] = {
            "tokenizer": self.processing_class,
            "max_prompt_length": self.arguments.max_prompt_length,
            "tools": self._prompt_chat_template_tools(),
            "skip_apply_chat_template": self.arguments.skip_apply_chat_template,
            "chat_template_kwargs": self.arguments.chat_template_kwargs,
        }
        if (pad_mult := getattr(self.arguments, "pad_to_multiple_of", None)) is not None:
            kw["pad_to_multiple_of"] = pad_mult
        return GRPOPreprocessTransform(**kw)

    def _is_pretokenized(self) -> bool:
        if self._train_source is None:
            return False
        try:
            return "input_ids" in next(iter(self._train_source.open_shard(self._train_source.shard_names[0])))
        except (StopIteration, IndexError):
            return False

    def create_grain_collect_function(
        self, max_sequence_length: int, truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end"
    ) -> tp.Callable:
        from .utils import GRPODataCollatorGrain

        return GRPODataCollatorGrain(**self._prompt_collator_kwargs())

    def create_tfds_collect_function(
        self, max_sequence_length: int, truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end"
    ) -> tp.Callable:
        from .utils import GRPODataCollatorTFDS

        return GRPODataCollatorTFDS(**self._prompt_collator_kwargs())

    @staticmethod
    def _run_chunked_batch_call(
        ids: jax.Array,
        mask: jax.Array,
        model_kwargs: dict[str, tp.Any] | None,
        *,
        chunk_size: int | None,
        call_fn: tp.Callable[[int, jax.Array, jax.Array, dict[str, tp.Any] | None], tp.Any],
        slice_model_kwargs_fn: tp.Callable[[dict[str, tp.Any], int, int, int], dict[str, tp.Any]] | None = None,
    ) -> tp.Any:
        """Execute ``call_fn(chunk_idx, ids_chunk, mask_chunk, kwargs_chunk)`` with optional chunking."""
        full = int(ids.shape[0])
        if chunk_size is None or full <= chunk_size:
            return call_fn(0, ids, mask, model_kwargs)
        slicer = slice_model_kwargs_fn or (
            lambda kw, s, e, b: slice_prompt_aligned_model_kwargs(kw, s, e, prompt_batch_size=b)
        )
        chunks = [
            call_fn(
                idx,
                ids[s : (e := min(s + chunk_size, full))],
                mask[s:e],
                slicer(model_kwargs, s, e, full) if model_kwargs is not None else None,
            )
            for idx, s in enumerate(range(0, full, chunk_size))
        ]
        if isinstance(chunks[0], tuple):
            cat = np.concatenate if isinstance(chunks[0][0], np.ndarray) else jnp.concatenate
            return tuple(cat([c[i] for c in chunks], axis=0) for i in range(len(chunks[0])))
        cat = np.concatenate if isinstance(chunks[0], np.ndarray) else jnp.concatenate
        return cat(chunks, axis=0)

    def _compile_sharded_scorer(
        self,
        fn: tp.Callable,
        *,
        graphdef: tp.Any,
        state_shardings: tp.Any,
        mesh: tp.Any,
        num_extra_replicated_inputs: int = 0,
        num_outputs: int = 1,
        extra_static_argnames: tuple[str, ...] = (),
        extra_kwargs: dict[str, tp.Any] | None = None,
    ) -> tp.Callable:
        empty = replicated_named_sharding(mesh)
        return compile_trainer_step(
            partial(fn, graphdef=graphdef, **(extra_kwargs or {})),
            mesh=mesh,
            static_argnames=("graphdef", *extra_static_argnames),
            in_shardings=(
                state_shardings.graphstate,
                state_shardings.graphother,
                empty,
                empty,
                *((empty,) * num_extra_replicated_inputs),
            ),
            out_shardings=empty if num_outputs == 1 else (empty,) * num_outputs,
        )

    def _decode_and_structure_completions(
        self,
        results: tp.Any,
        completion_ids: jax.Array,
        completion_mask: jax.Array,
        *,
        is_train: bool,
        completion_prompts: list[tp.Any],
        verify_prompt_is_list: bool = False,
    ) -> DecodedCompletions:
        """Decode completion texts (if missing), coerce reasoning/tool metadata, and wrap messages."""
        raw_texts = self._coerce_generation_texts(results.raw_text, fallback=results.text)
        texts = self._coerce_generation_texts(results.text, fallback=raw_texts)
        if not raw_texts or not texts:
            h_ids = np.asarray(jax.device_get(completion_ids), dtype=np.int64)
            h_mask = np.asarray(jax.device_get(completion_mask), dtype=np.int32)
            dec = lambda skip: self._decode_prompt_batch(  # noqa: E731
                self.processing_class,
                h_ids,
                skip_special_tokens=skip,
                pad_token_id=self._pad_token_id,
                pop_pad_tokens=True,
                attention_mask=h_mask,
            )
            raw_texts = raw_texts or dec(False)
            texts = texts or dec(True)

        is_conv = self.train_is_conversational if is_train else self.eval_is_conversational
        if verify_prompt_is_list and (not completion_prompts or not isinstance(completion_prompts[0], list)):
            is_conv = False
        raw_comps: list[tp.Any] = [[{"role": "assistant", "content": c}] for c in raw_texts] if is_conv else raw_texts
        comps: list[tp.Any] = [[{"role": "assistant", "content": c}] for c in texts] if is_conv else texts
        n = len(texts) or len(raw_texts) or int(completion_ids.shape[0])
        reasoning = self._coerce_optional_generation_texts(results.reasoning, target_len=n)
        tool_calls = self._coerce_generation_metadata_list(results.tool_calls, target_len=n)
        structured = self._build_structured_assistant_messages(texts, tool_calls=tool_calls) if is_conv else comps
        return DecodedCompletions(is_conv, raw_texts, texts, raw_comps, comps, structured, reasoning, tool_calls)

    def _score_reward_functions(
        self,
        decoded: DecodedCompletions,
        *,
        reward_batch: dict[str, tp.Any],
        completion_prompts: list[tp.Any],
        completion_count: int,
        reward_max_length: int,
        extra_reward_kwargs: dict[str, tp.Any] | None = None,
        render_texts_fn: tp.Callable[[bool, list, list, tp.Any], list[str]] | None = None,
        check_rows: bool = True,
    ) -> jax.Array:
        """Evaluate every registered reward model/callable into a ``[N, F]`` array."""
        rewards_per_func = jnp.full((completion_count, len(self.reward_funcs)), jnp.nan, dtype="f4")
        extra_kw = extra_reward_kwargs or {}
        for i, (r_func, r_proc) in enumerate(zip(self.reward_funcs, self.reward_processing_classes, strict=True)):
            if isinstance(r_func, EasyDeLState):
                chosen = decoded.structured_completions if decoded.is_conv else decoded.completions
                texts = (
                    render_texts_fn(decoded.is_conv, completion_prompts, chosen, r_proc)
                    if render_texts_fn is not None
                    else render_reward_texts(
                        completion_prompts, chosen, r_proc, tools=self._reward_chat_template_tools()
                    )
                )
                tok_in = dict(
                    r_proc(
                        texts,
                        return_tensors="np",
                        padding="max_length",
                        padding_side="right",
                        add_special_tokens=False,
                        truncation=True,
                        return_attention_mask=True,
                        max_length=reward_max_length,
                    )
                )
                rew = reward_scores(
                    r_func.apply_fn(r_func.graphdef, r_func.graphstate, r_func.graphother, tok_in).logits
                )
            else:
                kw = self._build_reward_call_kwargs(
                    r_func,
                    prompts=completion_prompts,
                    completions=decoded.completions,
                    raw_completions=decoded.raw_completions,
                    completion_texts=decoded.texts,
                    raw_text=decoded.raw_texts,
                    reasoning=decoded.reasoning,
                    tool_calls=decoded.tool_calls,
                    max_length=reward_max_length,
                    batch=reward_batch,
                    **extra_kw,
                )
                rew = jnp.array([val if val is not None else jnp.nan for val in r_func(**kw)], dtype="f4")
            rewards_per_func = rewards_per_func.at[:, i].set(rew.reshape(-1))
        if check_rows:
            check_reward_rows(self, rewards_per_func)
        return rewards_per_func

    def _all_gather_dict(self, arrays: dict[str, jax.Array | None]) -> dict[str, jax.Array | None]:
        """All-gather each non-``None`` array value in ``arrays``."""
        return {k: (self._all_gather(v) if v is not None else None) for k, v in arrays.items()}

    def _all_gather_optional(self, *arrays: jax.Array | None) -> list[jax.Array | None]:
        return [self._all_gather(arr) if arr is not None else None for arr in arrays]
