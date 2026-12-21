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
"""Generation, eSurge rollout, continuous batching, dynamic bucketing, preview, and benchmark services."""

from __future__ import annotations

import collections.abc
import contextlib
import copy
import gc
import inspect
import json
import pprint
import typing as tp
from typing import NamedTuple

import jax
import numpy as np
from eformer.loggings import get_logger
from jax import numpy as jnp
from spectrax import common_types
from transformers import GenerationConfig
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from easydel.data.core.protocols import ShardedDataSource
from easydel.infra.base_state import EasyDeLState
from easydel.infra.elarge.benchmarking import (
    flatten_benchmark_metrics,
    normalize_benchmark_configs,
    run_lm_eval_with_esurge,
)
from easydel.infra.sharding import replicated_named_sharding

from .._shared import continuous_rollout, esurge_generation, sequence_bucketing
from ..training_utils import (
    GENERATION_MODEL_INPUT_KEYS,
    compact_generation_model_kwargs,
    compile_trainer_step,
    filter_kwargs_for_callable,
    normalize_generation_model_kwargs,
    prepare_generation_model_kwargs_for_call,
)
from ..utils import is_numeric_dtype
from . import bt_attr

if tp.TYPE_CHECKING:
    from easydel.inference.esurge.esurge_engine import RequestOutput

_logger = get_logger(__name__)


def _log():
    return bt_attr("logger", _logger)


def _debug(msg: str) -> None:
    bt_attr("log_debug_maybe", _log().debug)(msg)


def _call_or_fallback(trainer: tp.Any, method_name: str, fallback: tp.Callable, *args, **kwargs):
    fn = getattr(trainer, method_name, None)
    if callable(fn):
        return fn(*args, **kwargs)
    return fallback(trainer, *args, **kwargs)


class GenerationResults(NamedTuple):
    """Results from unified generation containing both text and token representations."""

    generation_results: str | list[str]
    prompt_ids: jax.Array
    prompt_mask: jax.Array
    sequences: jax.Array
    completion_ids: jax.Array
    completion_mask: jax.Array
    decoded_prompts: str | list[str]
    completion_prompts: list[str | list[dict[str, str]]] | None = None
    text: str | list[str] | None = None
    reasoning: list[str | None] | None = None
    tool_calls: list[list | None] | None = None
    raw_text: str | list[str] | None = None
    finish_reason: list[str | None] | None = None
    sampling_per_token_logps: jax.Array | None = None


# ---------------------------------------------------------------------------
# Prompt / completion / tool / reward sidechannel helpers
# ---------------------------------------------------------------------------


def normalize_esurge_prompts(prompts: tp.Any, apply_chat_template: bool) -> list[str | list[dict[str, str]]]:
    """Normalize user-provided prompts into strings or chat conversations."""

    def _normalize_single(item: tp.Any) -> str | list[dict[str, str]]:
        if isinstance(item, list):
            if not item:
                return ""
            if isinstance(item[0], dict):
                return item
            if len(item) == 1 and isinstance(item[0], list):
                return _normalize_single(item[0])
            return str(item)
        if isinstance(item, dict):
            if "role" in item and "content" in item:
                return [item]
            for key in ("prompt", "text", "content"):
                if key in item:
                    return _normalize_single(item[key])
            return str(item)
        if apply_chat_template:
            return [{"role": "user", "content": str(item)}]
        return str(item)

    if isinstance(prompts, list):
        if not prompts:
            return []
        if isinstance(prompts[0], dict):
            return [_normalize_single(prompts)]
        return [_normalize_single(p) for p in prompts]
    return [_normalize_single(prompts)]


def decode_prompt_batch(
    processor: PreTrainedTokenizerBase | None,
    input_ids: jax.Array | np.ndarray,
    skip_special_tokens: bool = True,
    pad_token_id: int | None = None,
    pop_pad_tokens: bool = False,
    attention_mask: jax.Array | np.ndarray | None = None,
) -> list[str]:
    """Decode a batch of token IDs into prompt strings."""
    if processor is None or not hasattr(processor, "decode"):
        raise ValueError("Cannot decode input_ids to prompts without a valid processor")
    array = np.asarray(input_ids)
    if array.ndim == 1:
        array = array[None, :]
    mask = None
    if attention_mask is not None:
        mask = np.asarray(attention_mask)
        if mask.ndim == 1:
            mask = mask[None, :]
    if pop_pad_tokens and pad_token_id is None:
        pad_token_id = (
            getattr(processor, "pad_token_id", None)
            or getattr(getattr(processor, "tokenizer", None), "pad_token_id", None)
            or 0
        )
    prompts: list[str] = []
    for i, seq in enumerate(array):
        if pop_pad_tokens:
            if mask is not None:
                seq = seq[mask[i].astype(bool)]
            elif pad_token_id is not None:
                seq = seq[seq != pad_token_id]
        prompts.append(processor.decode(seq, skip_special_tokens=skip_special_tokens))
    return prompts


def coerce_generation_texts(
    values: str | collections.abc.Sequence[tp.Any] | None,
    *,
    fallback: str | collections.abc.Sequence[tp.Any] | None = None,
) -> list[str]:
    """Normalize generation text outputs into a list of strings."""
    source = values if values is not None else fallback
    if source is None:
        return []
    if isinstance(source, str):
        return [source]
    if isinstance(source, collections.abc.Sequence):
        return [item if isinstance(item, str) else str(item) for item in source]
    return [str(source)]


def coerce_optional_generation_texts(
    values: str | collections.abc.Sequence[tp.Any] | None,
    *,
    target_len: int,
) -> list[str | None]:
    """Normalize optional generation text metadata to a fixed-length list."""
    if values is None:
        return [None] * target_len
    if isinstance(values, str):
        normalized: list[str | None] = [values]
    elif isinstance(values, collections.abc.Sequence):
        normalized = [item if isinstance(item, str) else (None if item is None else str(item)) for item in values]
    else:
        normalized = [str(values)]
    if len(normalized) < target_len:
        normalized.extend([None] * (target_len - len(normalized)))
    return normalized[:target_len]


def warn_on_ungradeable_completions(
    *,
    clean_texts: collections.abc.Sequence[str | None] | None,
    raw_texts: collections.abc.Sequence[str | None] | None,
    truncated: collections.abc.Sequence[tp.Any] | None,
) -> None:
    """Warn when rollouts cannot produce a reward signal at all."""
    if not clean_texts:
        return
    total = len(clean_texts)
    empty_indices = [i for i, text in enumerate(clean_texts) if not (text or "").strip()]
    if not empty_indices:
        return
    empty_fraction = len(empty_indices) / total
    if empty_fraction < 0.5:
        return

    raw_list = list(raw_texts or [])
    nonempty_raw = sum(1 for i in empty_indices if i < len(raw_list) and (raw_list[i] or "").strip())
    truncated_list = list(truncated or [])
    truncated_count = sum(1 for i in empty_indices if i < len(truncated_list) and truncated_list[i])
    log = _log()
    if nonempty_raw:
        log.warn_once(
            "%.0f%% of completions (%d/%d) parsed to empty text, but %d of those generated non-empty output "
            "before parsing, and %d hit the length cap. Reward functions score the parsed text, so these "
            "rollouts are ungradeable and their reward is structurally 0 regardless of training. This is the "
            "signature of a reasoning template that opens a thinking block the completion budget is too small "
            "to close: raise the completion budget past the typical reasoning length, or disable thinking in "
            "the chat template.",
            empty_fraction * 100.0,
            len(empty_indices),
            total,
            nonempty_raw,
            truncated_count,
        )
        return
    log.warn_once(
        "%.0f%% of completions (%d/%d) are empty, %d of them after hitting the length cap. Reward functions "
        "score completion text, so these rollouts contribute no learning signal.",
        empty_fraction * 100.0,
        len(empty_indices),
        total,
        truncated_count,
    )


def coerce_generation_metadata_list(
    values: collections.abc.Sequence[tp.Any] | tp.Any | None,
    *,
    target_len: int,
) -> list[tp.Any | None]:
    """Normalize non-text generation metadata to a fixed-length list."""
    if values is None:
        return [None] * target_len
    if isinstance(values, collections.abc.Sequence) and not isinstance(values, (str, bytes)):
        normalized = list(values)
    else:
        normalized = [values]
    if len(normalized) < target_len:
        normalized.extend([None] * (target_len - len(normalized)))
    return normalized[:target_len]


def coerce_mapping_like(value: tp.Any) -> tp.Any:
    """Coerce JSON-string payloads into mapping-like objects when possible."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            return value
    return value


def normalize_tool_call_payloads(tool_calls: tp.Any) -> list[dict[str, tp.Any]]:
    """Normalize structured tool-call payloads for chat-template rendering."""
    if not isinstance(tool_calls, collections.abc.Sequence) or isinstance(tool_calls, (str, bytes)):
        return []

    normalized_calls: list[dict[str, tp.Any]] = []
    for raw_call in tool_calls:
        if isinstance(raw_call, dict):
            call = dict(raw_call)
        elif hasattr(raw_call, "model_dump"):
            try:
                call = dict(raw_call.model_dump(exclude_none=True))
            except Exception:
                continue
        else:
            call = {}
            for attr in ("id", "type"):
                val = getattr(raw_call, attr, None)
                if val is not None:
                    call[attr] = val
            function_payload = getattr(raw_call, "function", None)
            if function_payload is not None:
                if hasattr(function_payload, "model_dump"):
                    try:
                        call["function"] = dict(function_payload.model_dump(exclude_none=True))
                    except Exception:
                        pass
                else:
                    fn_dict = {
                        k: v for k in ("name", "arguments") if (v := getattr(function_payload, k, None)) is not None
                    }
                    if fn_dict:
                        call["function"] = fn_dict
            if not call:
                continue

        function_payload = call.get("function")
        if isinstance(function_payload, dict):
            function_dict = dict(function_payload)
            arguments = coerce_mapping_like(function_dict.get("arguments"))
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                arguments = {"value": str(arguments)}
            function_dict["arguments"] = arguments
            call["function"] = function_dict
        elif isinstance(function_payload, str):
            coerced = coerce_mapping_like(function_payload)
            if isinstance(coerced, dict):
                call["function"] = coerced

        normalized_calls.append(call)
    return normalized_calls


def build_structured_assistant_messages(
    trainer: tp.Any,
    contents: list[str],
    *,
    tool_calls: list[tp.Any | None] | None = None,
) -> list[list[dict[str, tp.Any]]]:
    """Build assistant message payloads with normalized tool calls when present."""
    tool_call_records = (
        [None] * len(contents)
        if tool_calls is None
        else trainer._coerce_generation_metadata_list(tool_calls, target_len=len(contents))
    )
    messages: list[list[dict[str, tp.Any]]] = []
    for content, tool_call_payload in zip(contents, tool_call_records, strict=False):
        message: dict[str, tp.Any] = {"role": "assistant", "content": content}
        normalized_tool_calls = trainer._normalize_tool_call_payloads(tool_call_payload)
        if normalized_tool_calls:
            message["tool_calls"] = normalized_tool_calls
        messages.append([message])
    return messages


def build_reward_call_kwargs(
    reward_func: tp.Callable[..., tp.Any],
    *,
    prompts: tp.Any,
    completions: tp.Any,
    max_length: int,
    raw_completions: tp.Any | None = None,
    prompt_texts: list[str] | None = None,
    completion_texts: list[str] | None = None,
    raw_text: list[str] | None = None,
    reasoning: list[str | None] | None = None,
    tool_calls: list[tp.Any | None] | None = None,
    finish_reason: list[str | None] | None = None,
    truncated: list[bool | None] | None = None,
    completion_length: list[int] | None = None,
    completion_ids: list[list[int]] | None = None,
    batch: dict[str, tp.Any] | None = None,
    **extra_kwargs: tp.Any,
) -> dict[str, tp.Any]:
    """Build filtered kwargs for callable reward functions."""
    return filter_kwargs_for_callable(
        reward_func,
        {
            "prompts": prompts,
            "completions": completions,
            "raw_completions": raw_completions,
            "prompt_texts": prompt_texts,
            "completion_texts": completion_texts,
            "raw_text": raw_text,
            "reasoning": reasoning,
            "tool_calls": tool_calls,
            "finish_reason": finish_reason,
            "truncated": truncated,
            "completion_length": completion_length,
            "completion_ids": completion_ids,
            "max_length": max_length,
            "batch": batch,
            **extra_kwargs,
        },
    )


def extract_reward_batch_sidechannels(batch: tp.Any) -> dict[str, tp.Any]:
    """Preserve non-numeric batch columns needed by callable reward functions."""

    def _is_numeric(values) -> bool:
        try:
            arr = np.asarray(values)
        except (ValueError, TypeError):
            arr = None
        if arr is not None and arr.dtype != object:
            return is_numeric_dtype(arr.dtype)
        try:
            return bool(values) and all(v is not None and is_numeric_dtype(np.asarray(v).dtype) for v in values)
        except (ValueError, TypeError):
            return False

    if isinstance(batch, dict):
        out = {}
        for key, value in batch.items():
            if isinstance(value, tuple):
                value = list(value)
            elif isinstance(value, (np.ndarray, jax.Array)):
                if _is_numeric(value) and key != "tools":
                    continue
                value = np.asarray(jax.device_get(value), dtype=object).tolist()
            if isinstance(value, list) and (key == "tools" or not _is_numeric(value)):
                out[key] = value
        return out

    if isinstance(batch, (list, tuple)) and batch and isinstance(batch[0], dict):
        out = {}
        for key in batch[0]:
            values = [example.get(key) for example in batch]
            if all(v is None for v in values):
                continue
            if key == "tools" or not _is_numeric(values):
                out[key] = values
        return out
    return {}


def completion_aligned_reward_batch(
    reward_batch: dict[str, tp.Any],
    sidechannels: dict[str, tp.Any],
    *,
    prompt_count: int,
    completion_count: int,
) -> dict[str, tp.Any]:
    """Repeat prompt-level side-channel columns so they line up with generated completions."""
    if not sidechannels:
        return reward_batch
    from ..reward_protocol import align_reward_sidechannels

    try:
        aligned = align_reward_sidechannels(
            {key: reward_batch[key] for key in sidechannels if key in reward_batch},
            prompt_count=int(prompt_count),
            completion_count=int(completion_count),
        )
    except ValueError as exc:
        _log().warn_once(f"reward side-channel columns left prompt-aligned: {exc}")
        return reward_batch
    return {**reward_batch, **aligned}


# ---------------------------------------------------------------------------
# Compiled generation & eSurge runtime lifecycle
# ---------------------------------------------------------------------------


def configure_generation_function(trainer: tp.Any) -> None:
    """Prepare a default generation function when the model supports generation."""
    if trainer.generate_function is not None:
        return
    state = getattr(trainer, "model_state", None)
    if state is None or not hasattr(state, "model") or not hasattr(state.model, "generate"):
        return
    try:
        trainer.generate_function = trainer.create_generate_function(
            shard_inputs=trainer.arguments.generation_shard_inputs,
            config_overrides=trainer._default_generation_config_overrides(),
            **trainer._default_generation_kwargs(),
        )
    except Exception as exc:  # pragma: no cover - generation is optional
        _debug(f"Skipping default generation function setup due to: {exc}")


def prepare_generation_config(
    trainer: tp.Any,
    generation_config: GenerationConfig | None,
) -> GenerationConfig | None:
    """Return a copy of the generation config to avoid mutating shared references."""
    if bt_attr("GenerationConfig", GenerationConfig) is None:
        return generation_config
    if generation_config is not None:
        return copy.deepcopy(generation_config)
    base_config = getattr(trainer.model_state.model, "generation_config", None)
    return copy.deepcopy(base_config) if base_config is not None else None


def default_generation_kwargs(trainer: tp.Any) -> dict[str, tp.Any]:
    """Assemble default keyword arguments for ``model.generate`` based on training arguments."""
    args = trainer.arguments
    if args is None:
        return {}

    kwargs: dict[str, tp.Any] = {}
    for key, attr in (
        ("top_p", "generation_top_p"),
        ("top_k", "generation_top_k"),
        ("presence_penalty", "generation_presence_penalty"),
        ("frequency_penalty", "generation_frequency_penalty"),
        ("repetition_penalty", "generation_repetition_penalty"),
        ("temperature", "generation_temperature"),
        ("do_sample", "generation_do_sample"),
        ("num_return_sequences", "generation_num_return_sequences"),
        ("max_new_tokens", "generation_max_new_tokens"),
    ):
        val = getattr(args, attr, None)
        if val is not None:
            kwargs[key] = val

    if "max_new_tokens" not in kwargs and args.max_completion_length is not None:
        kwargs["max_new_tokens"] = args.max_completion_length
    if "num_return_sequences" not in kwargs and args.num_return_sequences is not None:
        kwargs["num_return_sequences"] = args.num_return_sequences
    if "do_sample" not in kwargs and any(k in kwargs for k in ("top_p", "top_k", "temperature")):
        kwargs["do_sample"] = True
    if "eos_token_id" not in kwargs:
        proc = trainer._get_processing_class()
        eos_token_id = getattr(proc, "eos_token_id", None)
        kwargs["eos_token_id"] = (
            eos_token_id if eos_token_id is not None else getattr(getattr(proc, "tokenizer", None), "eos_token_id", None)
        )
    if args.generation_extra_kwargs:
        kwargs.update(args.generation_extra_kwargs)
    return kwargs


def create_generate_function(
    trainer: tp.Any,
    generation_config: GenerationConfig | None = None,
    *,
    shard_inputs: bool = True,
    config_overrides: dict[str, tp.Any] | None = None,
    accept_model_kwargs: bool = False,
    **generate_kwargs,
) -> tp.Callable[..., tuple[jax.Array, jax.Array, jax.Array]]:
    """Build and return a compiled generation function mirroring ``model.generate``."""
    state = getattr(trainer, "model_state", None)
    if state is None:
        raise RuntimeError("Model state is not initialized; cannot create generation function.")
    if not hasattr(state.model, "generate"):
        raise TypeError("Attached model does not provide a `generate` method.")

    effective_generate_kwargs = dict(generate_kwargs)
    config_copy = trainer._prepare_generation_config(generation_config)
    if config_copy is not None:
        for key, value in (config_overrides or {}).items():
            setattr(config_copy, key, value)
        for key, value in effective_generate_kwargs.items():
            if hasattr(config_copy, key):
                setattr(config_copy, key, value)

    mesh = trainer.model.mesh
    rep_sharding = bt_attr("replicated_named_sharding", replicated_named_sharding)
    empty_sharding = rep_sharding(mesh)

    def _run_generate(
        state: EasyDeLState,
        input_ids: jax.Array,
        attention_mask: jax.Array,
        model_kwargs: dict[str, tp.Any] | None = None,
    ):
        module = state.model
        with module.mesh:
            shard_input_ids, shard_attention_mask = input_ids, attention_mask
            if shard_inputs:
                resolver = getattr(module.config, "runtime_sharding_resolver", None)
                if resolver is not None:
                    axes = [common_types.BATCH, common_types.SEQUENCE_PARALLEL]
                    shard_input_ids = resolver.shard(shard_input_ids, axes=axes, mode=common_types.MODE_PREFILL)
                    shard_attention_mask = resolver.shard(
                        shard_attention_mask, axes=axes, mode=common_types.MODE_PREFILL
                    )
            call_kwargs: dict[str, tp.Any] = {
                "input_ids": shard_input_ids,
                "attention_mask": shard_attention_mask,
                **effective_generate_kwargs,
            }
            if model_kwargs is not None:
                prepared = prepare_generation_model_kwargs_for_call(
                    compact_generation_model_kwargs(model_kwargs),
                    target_sequence_length=shard_attention_mask.shape[-1],
                    flatten_grouped_multimodal=False,
                )
                call_kwargs.update(prepared)
            if config_copy is not None:
                call_kwargs["generation_config"] = config_copy
            outputs = module.generate(**call_kwargs)
        sequences: jax.Array = outputs.sequences if hasattr(outputs, "sequences") else outputs
        return sequences, shard_input_ids, shard_attention_mask

    if accept_model_kwargs:
        model_kwargs_sharding = {key: None for key in GENERATION_MODEL_INPUT_KEYS}

        def generate_with_kwargs(state, input_ids, attention_mask, model_kwargs):
            return _run_generate(state, input_ids, attention_mask, model_kwargs)

        return compile_trainer_step(
            generate_with_kwargs,
            mesh=mesh,
            in_shardings=(trainer.state_shardings, empty_sharding, empty_sharding, model_kwargs_sharding),
            out_shardings=(empty_sharding, empty_sharding, empty_sharding),
        )

    def generate_plain(state, input_ids, attention_mask):
        return _run_generate(state, input_ids, attention_mask, None)

    return compile_trainer_step(
        generate_plain,
        mesh=mesh,
        in_shardings=(trainer.state_shardings, empty_sharding, empty_sharding),
        out_shardings=(empty_sharding, empty_sharding, empty_sharding),
    )


def generate_aio(
    trainer: tp.Any,
    input_ids: jax.Array | np.ndarray,
    attention_mask: jax.Array | np.ndarray | None = None,
    *,
    model_kwargs: dict[str, tp.Any] | None = None,
    state: EasyDeLState | None = None,
    generation_config: GenerationConfig | None = None,
    shard_inputs: bool | None = None,
    config_overrides: dict[str, tp.Any] | None = None,
    return_metadata: bool = False,
    all_gather: bool = False,
    **generate_kwargs,
):
    """Convenience wrapper around the compiled generation function."""
    state = state or trainer.model_state
    if state is None:
        raise RuntimeError("Model state is not initialized; call after trainer setup.")
    if shard_inputs is None:
        shard_inputs = trainer.arguments.generation_shard_inputs

    input_ids = jnp.asarray(input_ids)
    attention_mask = jnp.ones_like(input_ids, dtype=jnp.int32) if attention_mask is None else jnp.asarray(attention_mask)
    normalized_model_kwargs = None
    has_model_kwargs = False
    if model_kwargs:
        normalized_model_kwargs, unsupported = trainer._normalize_supported_generation_model_kwargs(state, model_kwargs)
        if unsupported:
            raise ValueError(
                "Compiled generation received raw model kwargs that are not supported by "
                f"`prepare_inputs_for_generation`: {', '.join(unsupported)}."
            )
        normalized_model_kwargs = jax.tree_util.tree_map(
            lambda x: jnp.asarray(x) if x is not None else None,
            normalized_model_kwargs,
        )
        has_model_kwargs = bool(compact_generation_model_kwargs(normalized_model_kwargs))

    if int(jax.process_count()) > 1 and callable(getattr(trainer, "_all_gather", None)):
        input_ids = trainer._all_gather(input_ids)
        attention_mask = trainer._all_gather(attention_mask)
        if normalized_model_kwargs is not None:
            normalized_model_kwargs = jax.tree_util.tree_map(
                lambda x: trainer._all_gather(x) if x is not None else None,
                normalized_model_kwargs,
            )

    if generation_config or config_overrides or generate_kwargs:
        merged_kwargs = trainer._default_generation_kwargs()
        merged_kwargs.update(generate_kwargs)
        merged_overrides = trainer._default_generation_config_overrides() or {}
        if config_overrides:
            merged_overrides.update(config_overrides)
        generate_fn = trainer.create_generate_function(
            generation_config=generation_config,
            shard_inputs=shard_inputs,
            config_overrides=merged_overrides or None,
            accept_model_kwargs=has_model_kwargs,
            **merged_kwargs,
        )
    else:
        cache_attr = "generate_function_with_model_kwargs" if has_model_kwargs else "generate_function"
        generate_fn = getattr(trainer, cache_attr, None)
        if generate_fn is None:
            generate_fn = trainer.create_generate_function(
                shard_inputs=shard_inputs,
                config_overrides=trainer._default_generation_config_overrides(),
                accept_model_kwargs=has_model_kwargs,
                **trainer._default_generation_kwargs(),
            )
            setattr(trainer, cache_attr, generate_fn)

    if has_model_kwargs:
        sequences, prompt_ids, prompt_mask = generate_fn(state, input_ids, attention_mask, normalized_model_kwargs)
    else:
        sequences, prompt_ids, prompt_mask = generate_fn(state, input_ids, attention_mask)

    if all_gather:
        sequences = trainer._all_gather(sequences)
        prompt_ids = trainer._all_gather(prompt_ids)
        prompt_mask = trainer._all_gather(prompt_mask)
    return (sequences, prompt_ids, prompt_mask) if return_metadata else sequences


def state_leaf_signature(tree: tp.Any) -> tuple[tp.Any, tuple[tuple[tp.Any, tp.Any], ...]] | None:
    """Return ``(treedef, ((shape, dtype), ...))`` metadata for compatibility checks."""
    if tree is None:
        return None
    try:
        leaves, treedef = jax.tree_util.tree_flatten(tree)
    except Exception:
        return None
    return treedef, tuple((getattr(leaf, "shape", None), getattr(leaf, "dtype", None)) for leaf in leaves)


def share_esurge_cache_scope_if_compatible(
    trainer: tp.Any,
    aux_state: EasyDeLState | None,
    *,
    primary_state: EasyDeLState | None = None,
) -> EasyDeLState | None:
    """Align ``aux_state.esurge_cache_scope_key`` with ``primary_state`` when compatible."""
    if aux_state is None:
        return None
    primary = primary_state if primary_state is not None else getattr(trainer, "model_state", None)
    if primary is None:
        return aux_state
    primary_scope = getattr(primary, "esurge_cache_scope_key", None)
    if (
        not isinstance(primary_scope, str)
        or not primary_scope
        or getattr(aux_state, "esurge_cache_scope_key", None) == primary_scope
        or not callable(getattr(aux_state, "replace", None))
    ):
        return aux_state

    aux_graphdef = getattr(aux_state, "graphdef", None)
    primary_graphdef = getattr(primary, "graphdef", None)
    compatible = False
    if aux_graphdef is not None and primary_graphdef is not None:
        try:
            compatible = aux_graphdef is primary_graphdef or aux_graphdef == primary_graphdef
        except Exception:
            compatible = False

    if not compatible:
        try:
            aux_model, primary_model = aux_state.model, primary.model
            aux_sig_fn = getattr(aux_model, "_source_layout_signature_for_esurge_metadata", None)
            primary_sig_fn = getattr(primary_model, "_source_layout_signature_for_esurge_metadata", None)
            if callable(aux_sig_fn) and callable(primary_sig_fn):
                aux_sig, primary_sig = aux_sig_fn(), primary_sig_fn()
                if (
                    aux_sig is not None
                    and aux_sig == primary_sig
                    and getattr(aux_model, "mesh", None) == getattr(primary_model, "mesh", None)
                ):
                    gs_aux = trainer._state_leaf_signature(getattr(aux_state, "graphstate", None))
                    gs_pri = trainer._state_leaf_signature(getattr(primary, "graphstate", None))
                    go_aux = trainer._state_leaf_signature(getattr(aux_state, "graphother", None))
                    go_pri = trainer._state_leaf_signature(getattr(primary, "graphother", None))
                    compatible = gs_aux is not None and gs_aux == gs_pri and go_aux == go_pri
        except Exception:
            compatible = False

    return aux_state.replace(esurge_cache_scope_key=primary_scope) if compatible else aux_state


def release_esurge_for_state(target_state: EasyDeLState | None, *, clear_esurge_compiled_cache: bool = False) -> None:
    """Pause and release any eSurge runtime attached to ``target_state``."""
    if target_state is None:
        return
    try:
        pause_esurge = getattr(target_state.model, "pause_esurge", None)
        if callable(pause_esurge):
            pause_esurge(release_model_state=True, clear_compiled_cache=clear_esurge_compiled_cache)
    except Exception as exc:  # pragma: no cover - best-effort cleanup
        _debug(f"Failed to release generation runtime: {exc}")


def release_generation_runtime(
    trainer: tp.Any,
    *,
    state: EasyDeLState | None = None,
    extra_states: collections.abc.Iterable[EasyDeLState | None] = (),
    clear_esurge_compiled_cache: bool = False,
) -> None:
    """Pause generation runtime while reclaiming rollout KV memory."""
    trainer.generate_function = None
    trainer.generate_function_with_model_kwargs = None

    targets: list[EasyDeLState] = []
    if state is not None:
        targets.append(state)
    else:
        model_state = getattr(trainer, "model_state", None)
        if model_state is not None:
            targets.append(model_state)
        targets.extend(trainer._auxiliary_generation_states())
    targets.extend(extra for extra in extra_states if extra is not None)

    seen_ids: set[int] = set()
    seen_scopes: set[str] = set()
    for target in targets:
        if id(target) in seen_ids:
            continue
        seen_ids.add(id(target))
        scope_key = getattr(target, "esurge_cache_scope_key", None)
        if isinstance(scope_key, str) and scope_key:
            if scope_key in seen_scopes:
                continue
            seen_scopes.add(scope_key)
        trainer._release_esurge_for_state(target, clear_esurge_compiled_cache=clear_esurge_compiled_cache)
    gc.collect()


def normalize_supported_generation_model_kwargs(
    state: EasyDeLState,
    model_kwargs: dict[str, tp.Any] | None,
) -> tuple[dict[str, tp.Any] | None, tuple[str, ...]]:
    """Normalize raw generation kwargs against the model's generation entrypoint."""
    if not model_kwargs:
        return None, ()
    requested = compact_generation_model_kwargs(normalize_generation_model_kwargs(model_kwargs))
    if not requested:
        return None, ()
    normalized = normalize_generation_model_kwargs(
        model_kwargs,
        model_callable=state.model.prepare_inputs_for_generation,
    )
    unsupported = tuple(sorted(set(requested.keys()) - set(compact_generation_model_kwargs(normalized).keys())))
    return normalized, unsupported


def maybe_release_generation_runtime(
    trainer: tp.Any,
    results: GenerationResults,
    *,
    state: EasyDeLState | None = None,
    release_runtime_after_generation: bool = True,
    clear_esurge_compiled_cache_after_generation: bool = True,
) -> GenerationResults:
    """Optionally release generation runtime after materializing outputs."""
    if not release_runtime_after_generation:
        return results
    _log().info_once("Releasing generation runtime after generation step.")
    jax.block_until_ready(results.sequences)
    jax.block_until_ready(results.completion_ids)
    trainer.release_generation_runtime(
        state=state,
        clear_esurge_compiled_cache=clear_esurge_compiled_cache_after_generation,
    )
    return results


# ---------------------------------------------------------------------------
# Dynamic sequence bucketing
# ---------------------------------------------------------------------------


def supports_dynamic_sequence_buckets(trainer: tp.Any) -> bool:
    """Return whether dynamic sequence-length bucketing is active and safe."""
    args = getattr(trainer, "arguments", None)
    return (
        bool(getattr(args, "dynamic_sequence_buckets", False))
        and not bool(getattr(trainer, "_has_buckets", False))
        and str(getattr(args, "loss_type", "") or "").strip().lower() != "dr_grpo"
    )


def dynamic_sequence_alignment(trainer: tp.Any) -> int:
    """Return the required sequence-length multiple (e.g. sequence-parallel mesh axis size)."""
    mesh = getattr(trainer, "mesh", None)
    if mesh is None:
        model = getattr(trainer, "_model", None) or getattr(getattr(trainer, "model_state", None), "model", None)
        mesh = getattr(model, "mesh", None)
    shape = getattr(mesh, "shape", None)
    if isinstance(shape, dict):
        sp_size = int(shape.get("sp", 1) or 1)
        if sp_size > 1:
            return sp_size
    return 1


def resolve_dynamic_sequence_widths(
    trainer: tp.Any,
    *,
    prompt_width: int,
    max_comp_width: int,
    max_observed_comp_len: int,
    sequence_length_buckets: tp.Sequence[int] | None = None,
    loss_type: str | None = None,
    sync_multihost: bool = True,
) -> tuple[int, int]:
    """Resolve ``(prompt_width, bucket_comp_width)`` for a rollout batch or wave."""
    p_w, max_c_w = max(1, int(prompt_width)), max(1, int(max_comp_width))
    if not trainer.supports_dynamic_sequence_buckets():
        return p_w, max_c_w
    args = getattr(trainer, "arguments", None)
    observed = int(max_observed_comp_len)
    if sync_multihost:
        observed = sequence_bucketing.sync_max_int_across_hosts(observed)
    return sequence_bucketing.resolve_dynamic_sequence_widths(
        prompt_width=p_w,
        max_comp_width=max_c_w,
        max_observed_comp_len=observed,
        sequence_length_buckets=(
            sequence_length_buckets
            if sequence_length_buckets is not None
            else getattr(args, "sequence_length_buckets", None)
        ),
        loss_type=loss_type if loss_type is not None else getattr(args, "loss_type", None),
        alignment=trainer.dynamic_sequence_alignment(),
    )


def resolve_dynamic_sequence_length(
    trainer: tp.Any,
    *,
    max_length: int,
    max_observed_len: int,
    min_length: int = 1,
    sequence_length_buckets: tp.Sequence[int] | None = None,
    sync_multihost: bool = True,
) -> int:
    """Resolve a single-axis dynamic bucket length for right-padded sequence batches."""
    max_l = max(1, int(max_length))
    if not trainer.supports_dynamic_sequence_buckets():
        return max_l
    args = getattr(trainer, "arguments", None)
    observed = int(max_observed_len)
    if sync_multihost:
        observed = sequence_bucketing.sync_max_int_across_hosts(observed)
    return sequence_bucketing.resolve_dynamic_sequence_length(
        max_length=max_l,
        max_observed_len=observed,
        min_length=min_length,
        sequence_length_buckets=(
            sequence_length_buckets
            if sequence_length_buckets is not None
            else getattr(args, "sequence_length_buckets", None)
        ),
        alignment=trainer.dynamic_sequence_alignment(),
    )


def bucket_rollout_results(
    trainer: tp.Any,
    results: GenerationResults,
    *,
    max_comp_width: int | None = None,
    sync_multihost: bool = True,
) -> GenerationResults:
    """Trim trailing completion padding on ``results`` to the tightest dynamic bucket."""
    if not _call_or_fallback(trainer, "supports_dynamic_sequence_buckets", supports_dynamic_sequence_buckets):
        return results
    comp_ids = getattr(results, "completion_ids", None)
    prompt_ids = getattr(results, "prompt_ids", None)
    if comp_ids is None or prompt_ids is None or getattr(comp_ids, "ndim", 0) != 2:
        return results
    prompt_w, cur_comp_w = int(prompt_ids.shape[-1]), int(comp_ids.shape[-1])
    max_c_w = int(max_comp_width) if max_comp_width is not None else cur_comp_w
    comp_mask = getattr(results, "completion_mask", None)
    if comp_mask is not None and getattr(comp_mask, "ndim", 0) == 2 and int(comp_mask.shape[-1]) == cur_comp_w:
        max_obs = sequence_bucketing._rightmost_active_length(comp_mask)
    else:
        pad_id = getattr(trainer, "_pad_token_id", None)
        if pad_id is not None:
            nz = np.flatnonzero(np.any(np.asarray(jax.device_get(comp_ids)) != int(pad_id), axis=0))
            max_obs = int(nz[-1]) + 1 if nz.size > 0 else 1
        else:
            max_obs = cur_comp_w
    _, target_comp_w = _call_or_fallback(
        trainer,
        "resolve_dynamic_sequence_widths",
        resolve_dynamic_sequence_widths,
        prompt_width=prompt_w,
        max_comp_width=min(cur_comp_w, max_c_w),
        max_observed_comp_len=max_obs,
        sync_multihost=sync_multihost,
    )
    if target_comp_w >= cur_comp_w:
        return results
    updates: dict[str, tp.Any] = {"completion_ids": comp_ids[:, :target_comp_w]}
    if comp_mask is not None and getattr(comp_mask, "ndim", 0) == 2 and int(comp_mask.shape[-1]) == cur_comp_w:
        updates["completion_mask"] = comp_mask[:, :target_comp_w]
    sequences = getattr(results, "sequences", None)
    if (
        sequences is not None
        and getattr(sequences, "ndim", 0) == 2
        and int(sequences.shape[-1]) >= prompt_w + target_comp_w
    ):
        updates["sequences"] = sequences[:, : prompt_w + target_comp_w]
    sampling_logps = getattr(results, "sampling_per_token_logps", None)
    if (
        sampling_logps is not None
        and getattr(sampling_logps, "ndim", 0) == 2
        and int(sampling_logps.shape[-1]) == cur_comp_w
    ):
        updates["sampling_per_token_logps"] = sampling_logps[:, :target_comp_w]
    return results._replace(**updates)


def bucket_training_batch(trainer: tp.Any, batch: dict[str, tp.Any], *, is_train: bool = True) -> dict[str, tp.Any]:
    """Trim trailing right-padding in ``batch`` to the tightest dynamic sequence bucket."""
    if not trainer.supports_dynamic_sequence_buckets():
        return batch
    args = getattr(trainer, "arguments", None)
    bucketed, effective_seq_len = sequence_bucketing.bucket_right_padded_batch(
        batch,
        sequence_length_buckets=getattr(args, "sequence_length_buckets", None),
        alignment=trainer.dynamic_sequence_alignment(),
        loss_type=getattr(args, "loss_type", None),
        pad_token_id=getattr(trainer, "_pad_token_id", None),
        sync_multihost=True,
    )
    if is_train and effective_seq_len is not None:
        trainer._last_dynamic_bucket_seq_length = int(effective_seq_len)
    return bucketed


# ---------------------------------------------------------------------------
# eSurge rollout & continuous batching
# ---------------------------------------------------------------------------


def should_detokenize_rollout(trainer: tp.Any, sampling_params: tp.Any) -> bool:
    """Return whether eSurge should detokenize rollout completions."""
    del trainer
    if getattr(sampling_params, "stop", None):
        return True
    return bool(getattr(sampling_params, "detokenize", True))


def resolve_rollout_sampling_params(
    trainer: tp.Any,
    *,
    config_overrides: dict[str, tp.Any] | None = None,
    generate_kwargs: dict[str, tp.Any] | None = None,
    require_logprobs: bool = False,
    detokenize: bool | None = None,
) -> tp.Any:
    """Resolve validated rollout :class:`SamplingParams` from ``trainer.arguments`` and overrides."""
    args = trainer.arguments
    try:
        sampling_params = esurge_generation.resolve_sampling(
            args, config_overrides, generate_kwargs=generate_kwargs or None
        )
    except TypeError:
        merged_overrides = dict(config_overrides or {})
        if generate_kwargs:
            merged_overrides.update({k: v for k, v in generate_kwargs.items() if v is not None})
        sampling_params = esurge_generation.resolve_sampling(args, merged_overrides or None)
    if require_logprobs and getattr(sampling_params, "logprobs", None) is None:
        sampling_params = copy.copy(sampling_params)
        sampling_params.logprobs = 0
    if detokenize is not None:
        if not detokenize and not getattr(sampling_params, "stop", None):
            sampling_params = copy.copy(sampling_params)
            sampling_params.detokenize = False
    else:
        detokenize_ok = _call_or_fallback(
            trainer, "should_detokenize_rollout", should_detokenize_rollout, sampling_params
        )
        if not detokenize_ok and not getattr(sampling_params, "stop", None):
            sampling_params = copy.copy(sampling_params)
            sampling_params.detokenize = False
    return sampling_params


def build_rollout_esurge_kwargs(
    trainer: tp.Any,
    *,
    processor: tp.Any = None,
    prompt_len: int | None = None,
    max_new_tokens: int | None = None,
    extra_kwargs: dict[str, tp.Any] | None = None,
) -> dict[str, tp.Any]:
    """Build keyword arguments for :meth:`EasyGenerationMixin.get_esurge`."""
    resolved_processor = processor if processor is not None else trainer._get_processing_class()
    esurge_kwargs = esurge_generation.engine_kwargs(
        trainer.arguments,
        processor=resolved_processor,
        prompt_len=prompt_len,
        max_new_tokens=max_new_tokens,
    )
    if extra_kwargs:
        esurge_kwargs.update(extra_kwargs)
    return esurge_kwargs


def get_rollout_esurge(
    trainer: tp.Any,
    *,
    state: EasyDeLState | None = None,
    processor: tp.Any = None,
    prompt_len: int | None = None,
    max_new_tokens: int | None = None,
    extra_kwargs: dict[str, tp.Any] | None = None,
) -> tp.Any:
    """Acquire or refresh the trainer's eSurge engine."""
    target_state = state or trainer.model_state
    esurge_kwargs = _call_or_fallback(
        trainer,
        "build_rollout_esurge_kwargs",
        build_rollout_esurge_kwargs,
        processor=processor,
        prompt_len=prompt_len,
        max_new_tokens=max_new_tokens,
        extra_kwargs=extra_kwargs,
    )
    _log().info_once(f"Creating eSurge {pprint.pformat({k: v for k, v in esurge_kwargs.items() if k != 'tokenizer'})}")
    return target_state.model.get_esurge(**esurge_kwargs)


def can_use_continuous_rollout(
    trainer: tp.Any,
    state: EasyDeLState | None = None,
    *,
    extra_args: tp.Any | None = None,
) -> bool:
    """Return ``True`` when non-blocking concurrent eSurge continuous batching is available."""
    args = getattr(trainer, "arguments", None)
    if args is not None and not bool(getattr(args, "continuous_batching", True)):
        return False
    if extra_args is not None and not bool(getattr(extra_args, "continuous_batching", True)):
        return False

    target_state = state if state is not None else getattr(trainer, "model_state", None)
    model = getattr(target_state, "model", None) if target_state is not None else None
    base_trainer_cls = bt_attr("BaseTrainer")
    has_esurge = callable(getattr(model, "get_esurge", None)) or (
        base_trainer_cls is not None
        and getattr(type(trainer), "get_rollout_esurge", None) is not base_trainer_cls.get_rollout_esurge
    )
    if not has_esurge:
        return False
    if jax.process_count() <= 1:
        return True

    raw_coord = getattr(args, "esurge_distributed_coordination", None) if args is not None else None
    if (not raw_coord or str(raw_coord).strip().lower() == "replicated") and extra_args is not None:
        outer_coord = getattr(extra_args, "esurge_distributed_coordination", None)
        if outer_coord and str(outer_coord).strip().lower() != "replicated":
            raw_coord = outer_coord
    return str(raw_coord or "replicated").strip().lower() == "zmq"


def run_continuous_rollout_session(
    trainer: tp.Any,
    *,
    state: EasyDeLState | None = None,
    processor: tp.Any = None,
    prompt_len: int | None = None,
    max_new_tokens: int | None = None,
    sampling_params: tp.Any | None = None,
    total_length_bound: int | None = None,
    decode_raw_fn: collections.abc.Callable[[list[int]], str] | None = None,
    decode_fn: collections.abc.Callable[[list[int]], str] | None = None,
    resolve_turn_max_tokens_fn: collections.abc.Callable[[int], int | None] | None = None,
    turn_timeout_seconds: float | None = None,
    straggler_cutoff_ratio: float | None = None,
    straggler_grace_seconds: float | None = None,
    leader_fn: collections.abc.Callable[[continuous_rollout.ContinuousRolloutSession], tp.Any],
    serialize_fn: collections.abc.Callable[[tp.Any], bytes],
    deserialize_fn: collections.abc.Callable[[bytes], tp.Any],
    request_prefix: str = "ed-cb",
    extra_esurge_kwargs: dict[str, tp.Any] | None = None,
) -> tp.Any:
    """Acquire eSurge and run a continuous-batching session with multi-host ZMQ sync."""
    target_state = state or trainer.model_state
    args = getattr(trainer, "arguments", None)
    resolved_processor = processor if processor is not None else trainer._get_processing_class()
    esurge_engine = _call_or_fallback(
        trainer,
        "get_rollout_esurge",
        get_rollout_esurge,
        state=target_state,
        processor=resolved_processor,
        prompt_len=prompt_len,
        max_new_tokens=max_new_tokens,
        extra_kwargs=extra_esurge_kwargs,
    )
    base_sp = (
        sampling_params
        if sampling_params is not None
        else _call_or_fallback(
            trainer,
            "resolve_rollout_sampling_params",
            resolve_rollout_sampling_params,
            config_overrides={"num_return_sequences": 1},
            require_logprobs=True,
            detokenize=False,
        )
    )

    def _make_decoder(skip_special: bool):
        def _decode(ids: list[int]) -> str:
            try:
                return str(resolved_processor.decode(ids, skip_special_tokens=skip_special))
            except TypeError:
                return str(resolved_processor.decode(ids))

        return _decode

    if decode_raw_fn is None and resolved_processor is not None:
        decode_raw_fn = _make_decoder(False)
    if decode_fn is None and resolved_processor is not None:
        decode_fn = _make_decoder(True)

    resolved_timeout = (
        turn_timeout_seconds if turn_timeout_seconds is not None else getattr(args, "turn_timeout_seconds", None)
    )
    resolved_cutoff = (
        straggler_cutoff_ratio if straggler_cutoff_ratio is not None else getattr(args, "straggler_cutoff_ratio", None)
    )
    resolved_grace = (
        straggler_grace_seconds
        if straggler_grace_seconds is not None
        else getattr(args, "straggler_grace_seconds", 15.0)
    )
    resolved_bound = (
        total_length_bound
        if total_length_bound is not None
        else (esurge_generation.generation_length_bound(args) if args is not None else None)
    )

    def _run_leader() -> tp.Any:
        session = continuous_rollout.ContinuousRolloutSession(
            esurge=esurge_engine,
            base_sampling_params=base_sp,
            pad_token_id=int(getattr(trainer, "_pad_token_id", 0) or 0),
            total_length_bound=resolved_bound,
            turn_timeout_seconds=resolved_timeout,
            straggler_cutoff_ratio=resolved_cutoff,
            straggler_grace_seconds=float(resolved_grace or 0.0),
            decode_raw_fn=decode_raw_fn,
            decode_fn=decode_fn,
            resolve_turn_max_tokens_fn=resolve_turn_max_tokens_fn,
            request_prefix=request_prefix,
        )
        try:
            out = leader_fn(session)
        finally:
            session.drain_and_close()
        trainer._last_continuous_rollout_metrics = session.metrics("rollout")
        return out

    return continuous_rollout.run_coordinated_esurge_session(
        esurge_engine,
        leader_fn=_run_leader,
        serialize_fn=serialize_fn,
        deserialize_fn=deserialize_fn,
    )


def rollout_heterogeneous(
    trainer: tp.Any,
    items: collections.abc.Sequence[tp.Any],
    *,
    state: EasyDeLState | None = None,
    is_gateway_flags: collections.abc.Sequence[bool],
    continuous_runner: collections.abc.Callable[[continuous_rollout.ContinuousRolloutSession], list[tp.Any]]
    | None = None,
    lockstep_gateway_runner: collections.abc.Callable[[list[int], list[tp.Any]], list[tp.Any]] | None = None,
    lockstep_step_runner: collections.abc.Callable[[list[int], list[tp.Any]], list[tp.Any]] | None = None,
    serialize_fn: collections.abc.Callable[[tp.Any], bytes] | None = None,
    deserialize_fn: collections.abc.Callable[[bytes], tp.Any] | None = None,
    use_continuous: bool | None = None,
    **session_kwargs: tp.Any,
) -> list[tp.Any]:
    """Run a homogeneous or heterogeneous rollout wave via continuous batching or lockstep fallback."""
    if not items:
        return []
    can_cb = bool(use_continuous) if use_continuous is not None else trainer.can_use_continuous_rollout(state=state)
    if can_cb and callable(continuous_runner):
        return trainer.run_continuous_rollout_session(
            state=state,
            leader_fn=continuous_runner,
            serialize_fn=serialize_fn or (lambda x: json.dumps(x).encode("utf-8")),
            deserialize_fn=deserialize_fn or (lambda b: json.loads(b.decode("utf-8"))),
            **session_kwargs,
        )
    if not callable(lockstep_gateway_runner) or not callable(lockstep_step_runner):
        raise ValueError(
            "Lockstep heterogeneous rollout requires both `lockstep_gateway_runner` and `lockstep_step_runner`."
        )
    return continuous_rollout.run_heterogeneous_lockstep_partition(
        items,
        is_gateway_flags,
        gateway_runner=lockstep_gateway_runner,
        step_runner=lockstep_step_runner,
    )


def rollout(
    trainer: tp.Any,
    input_ids: jax.Array | np.ndarray | None = None,
    attention_mask: jax.Array | np.ndarray | None = None,
    prompts: str | list[str] | None = None,
    *,
    model_kwargs: dict[str, tp.Any] | None = None,
    state: EasyDeLState | None = None,
    use_esurge: bool | None = None,
    apply_chat_template: bool = False,
    generation_config: GenerationConfig | None = None,
    shard_inputs: bool | None = None,
    config_overrides: dict[str, tp.Any] | None = None,
    release_runtime_after_generation: bool = True,
    clear_esurge_compiled_cache_after_generation: bool = False,
    all_gather: bool = False,
    **generate_kwargs,
) -> GenerationResults:
    """Unified generation interface supporting both compiled and eSurge generation."""
    if input_ids is None and prompts is None:
        raise ValueError("Must provide either input_ids or prompts")

    state = state or trainer.model_state
    args = trainer.arguments
    if shard_inputs is None:
        shard_inputs = args.generation_shard_inputs
    processor = trainer._get_processing_class()
    normalized_model_kwargs, unsupported = trainer._normalize_supported_generation_model_kwargs(state, model_kwargs)
    if unsupported:
        raise ValueError(
            "Raw generation model kwargs are not supported by this model's "
            f"`prepare_inputs_for_generation`: {', '.join(unsupported)}."
        )
    has_model_kwargs = bool(compact_generation_model_kwargs(normalized_model_kwargs))

    if use_esurge is None:
        use_esurge = True
    if has_model_kwargs and prompts is not None and input_ids is None:
        raise ValueError(
            "Raw model kwargs require pretokenized `input_ids`/`attention_mask`. "
            "Use eSurge with multimodal messages or pass tokenized prompts."
        )
    if use_esurge and has_model_kwargs:
        _log().warning_once(
            "Disabling eSurge generation because raw model kwargs were provided; falling back to compiled generation."
        )
        use_esurge = False

    pad_token_id = trainer._pad_token_id
    sampling_params = _call_or_fallback(
        trainer,
        "resolve_rollout_sampling_params",
        resolve_rollout_sampling_params,
        config_overrides=config_overrides,
        generate_kwargs=generate_kwargs or None,
        require_logprobs=False,
    )
    if use_esurge:
        return trainer._generate_via_esurge(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompts=prompts,
            processor=processor,
            pad_token_id=pad_token_id,
            sampling_params=sampling_params,
            state=state,
            apply_chat_template=apply_chat_template,
            all_gather=all_gather,
            release_runtime_after_generation=release_runtime_after_generation,
            clear_esurge_compiled_cache_after_generation=clear_esurge_compiled_cache_after_generation,
            generate_kwargs=generate_kwargs,
        )
    return trainer._generate_via_compiled(
        input_ids=input_ids,
        attention_mask=attention_mask,
        prompts=prompts,
        processor=processor,
        pad_token_id=pad_token_id,
        sampling_params=sampling_params,
        state=state,
        apply_chat_template=apply_chat_template,
        generation_config=generation_config,
        shard_inputs=shard_inputs,
        config_overrides=config_overrides,
        normalized_model_kwargs=normalized_model_kwargs,
        has_model_kwargs=has_model_kwargs,
        all_gather=all_gather,
        release_runtime_after_generation=release_runtime_after_generation,
        clear_esurge_compiled_cache_after_generation=clear_esurge_compiled_cache_after_generation,
        generate_kwargs=generate_kwargs,
    )


def generate_via_esurge(
    trainer: tp.Any,
    *,
    input_ids,
    attention_mask,
    prompts,
    processor,
    pad_token_id,
    sampling_params,
    state,
    apply_chat_template,
    all_gather,
    release_runtime_after_generation,
    clear_esurge_compiled_cache_after_generation,
    generate_kwargs: dict[str, tp.Any] | None = None,
) -> GenerationResults:
    """Run one rollout through eSurge and return unified results."""
    args = trainer.arguments
    prompt_token_ids = None
    if input_ids is not None:
        if apply_chat_template:
            raise ValueError(
                "apply_chat_template applies to text prompts; pretokenized input_ids are sent to eSurge as is."
            )
        prompt_seq_len = int(np.shape(input_ids)[-1])
        prompt_token_ids = esurge_generation.prompt_token_id_rows(input_ids, attention_mask, pad_token_id)
        if prompts is not None:
            prompts = trainer._normalize_esurge_prompts(prompts, False)
            if len(prompts) != len(prompt_token_ids):
                raise ValueError(
                    f"Got {len(prompts)} prompts for {len(prompt_token_ids)} rows of input_ids; pass one prompt per row."
                )
        if prompts is None or not all(isinstance(prompt, str) for prompt in prompts):
            decoded = trainer._decode_prompt_batch(processor, input_ids, False, pad_token_id, True, attention_mask)
            prompts = (
                decoded
                if prompts is None
                else [p if isinstance(p, str) else t for p, t in zip(prompts, decoded, strict=True)]
            )
    else:
        prompt_seq_len = args.max_length or 2048
        prompts = trainer._normalize_esurge_prompts(prompts, apply_chat_template)
    return_prompts = prompts
    if not prompts:
        raise ValueError("No prompts available for eSurge generation")

    sampling_params = copy.copy(sampling_params)
    raw_per_prompt_sp = None
    if generate_kwargs:
        raw_per_prompt_sp = generate_kwargs.get("per_prompt_sampling_params")
        direct_overrides = {
            k: v
            for k, v in generate_kwargs.items()
            if v is not None and k not in {"use_tqdm", "stream", "per_prompt_sampling_params"}
        }
        if direct_overrides and hasattr(esurge_generation, "apply_sampling_overrides"):
            sampling_params = esurge_generation.apply_sampling_overrides(sampling_params, direct_overrides)
    if sampling_params.logprobs is None:
        sampling_params.logprobs = 0
    detokenize_rollout = _call_or_fallback(
        trainer, "should_detokenize_rollout", should_detokenize_rollout, sampling_params
    )
    if not detokenize_rollout and not getattr(sampling_params, "stop", None):
        sampling_params.detokenize = False

    resolved_per_prompt_sp: list[tp.Any] | None = None
    if raw_per_prompt_sp is not None:
        raw_list = list(raw_per_prompt_sp)
        if len(raw_list) != len(prompts):
            raise ValueError(f"Got {len(raw_list)} per_prompt_sampling_params entries for {len(prompts)} prompts.")
        resolved_per_prompt_sp = []
        for entry in raw_list:
            if entry is None:
                sp_i = copy.copy(sampling_params)
            elif isinstance(entry, collections.abc.Mapping):
                entry_overrides = dict(entry)
                if entry_overrides.get("stop") and "detokenize" not in entry_overrides:
                    entry_overrides["detokenize"] = True
                sp_i = esurge_generation.apply_sampling_overrides(copy.copy(sampling_params), entry_overrides)
            else:
                sp_i = copy.copy(entry)
            if getattr(sp_i, "logprobs", None) is None:
                sp_i.logprobs = 0
            explicit_detok = (
                entry.get("detokenize") if isinstance(entry, collections.abc.Mapping) else None
            )
            if getattr(sp_i, "stop", None):
                if explicit_detok is None:
                    sp_i.detokenize = True
            elif not detokenize_rollout and explicit_detok is None:
                sp_i.detokenize = False
            resolved_per_prompt_sp.append(sp_i)

    use_tqdm = (
        bool(generate_kwargs["use_tqdm"])
        if generate_kwargs and generate_kwargs.get("use_tqdm") is not None
        else args.esurge_use_tqdm
    )
    max_new_tokens = sampling_params.max_tokens
    if max_new_tokens is None:
        max_new_tokens = esurge_generation.DEFAULT_MAX_NEW_TOKENS
    if resolved_per_prompt_sp is not None:
        max_new_tokens = max(int(getattr(sp_i, "max_tokens", None) or max_new_tokens) for sp_i in resolved_per_prompt_sp)

    _log().info_once(
        f"SamplingParams(max_tokens={sampling_params.max_tokens},"
        f" temperature={sampling_params.temperature},"
        f" top_p={sampling_params.top_p},"
        f" top_k={sampling_params.top_k},"
        f" presence_penalty={sampling_params.presence_penalty},"
        f" frequency_penalty={sampling_params.frequency_penalty},"
        f" repetition_penalty={sampling_params.repetition_penalty},"
        f" n={sampling_params.n})"
    )
    esurge_engine = None

    def _cleanup_failed_esurge_generation() -> None:
        if esurge_engine is None:
            try:
                trainer.release_generation_runtime(
                    state=state,
                    clear_esurge_compiled_cache=clear_esurge_compiled_cache_after_generation,
                )
            except Exception as cleanup_exc:  # pragma: no cover
                _debug(f"Failed to pause eSurge engine(s) after setup failure: {cleanup_exc}")
            return
        try:
            esurge_engine.pause()
            if hasattr(esurge_engine, "release_model_state"):
                esurge_engine.release_model_state(clear_compiled_cache=clear_esurge_compiled_cache_after_generation)
        except Exception as cleanup_exc:  # pragma: no cover
            _debug(f"Failed to pause/release eSurge engine after generation failure: {cleanup_exc}")

    outputs: list[RequestOutput]
    try:
        esurge_engine = _call_or_fallback(
            trainer,
            "get_rollout_esurge",
            get_rollout_esurge,
            state=state,
            processor=processor,
            prompt_len=prompt_seq_len,
            max_new_tokens=max_new_tokens,
        )
        can_cb = bool(_call_or_fallback(trainer, "can_use_continuous_rollout", can_use_continuous_rollout, state))
        is_multihost_zmq = (
            jax.process_count() > 1
            and str(getattr(args, "esurge_distributed_coordination", "replicated") or "replicated").strip().lower()
            == "zmq"
        )
        use_continuous_session = can_cb and (
            resolved_per_prompt_sp is not None
            or getattr(args, "turn_timeout_seconds", None) is not None
            or getattr(args, "straggler_cutoff_ratio", None) is not None
            or is_multihost_zmq
        )

        if use_continuous_session:

            def _leader_prompt_rollout() -> list[RequestOutput]:
                session = continuous_rollout.ContinuousRolloutSession(
                    esurge=esurge_engine,
                    base_sampling_params=sampling_params,
                    pad_token_id=int(pad_token_id or 0),
                    total_length_bound=esurge_generation.generation_length_bound(args),
                    turn_timeout_seconds=getattr(args, "turn_timeout_seconds", None),
                    straggler_cutoff_ratio=getattr(args, "straggler_cutoff_ratio", None),
                    straggler_grace_seconds=float(getattr(args, "straggler_grace_seconds", 15.0) or 0.0),
                    request_prefix="ed-rollout",
                )
                try:
                    out_rows = continuous_rollout.run_continuous_prompt_rollout(
                        session,
                        prompts=prompts,
                        prompt_token_ids=prompt_token_ids,
                        sampling_params=sampling_params,
                        per_prompt_sampling_params=resolved_per_prompt_sp,
                        use_tqdm=use_tqdm,
                    )
                finally:
                    session.drain_and_close()
                trainer._last_continuous_rollout_metrics = session.metrics("rollout")
                return out_rows

            outputs = continuous_rollout.run_coordinated_esurge_session(
                esurge_engine,
                leader_fn=_leader_prompt_rollout,
                serialize_fn=continuous_rollout.serialize_request_outputs,
                deserialize_fn=continuous_rollout.deserialize_request_outputs,
            )
        elif resolved_per_prompt_sp is not None:
            outputs = []
            for idx, (prompt_item, sp_i) in enumerate(zip(prompts, resolved_per_prompt_sp, strict=True)):
                if prompt_token_ids is None:
                    part = state.model._call_esurge_engine(
                        esurge_engine, prompts=[prompt_item], sampling_params=sp_i, stream=False, use_tqdm=False
                    )
                else:
                    part = esurge_engine.generate(
                        prompts=[prompt_item],
                        sampling_params=sp_i,
                        use_tqdm=False,
                        prompt_token_ids=[prompt_token_ids[idx]],
                    )
                outputs.extend(part)
        elif prompt_token_ids is None:
            outputs = state.model._call_esurge_engine(
                esurge_engine, prompts=prompts, sampling_params=sampling_params, stream=False, use_tqdm=use_tqdm
            )
        else:
            outputs = esurge_engine.generate(
                prompts=prompts, sampling_params=sampling_params, use_tqdm=use_tqdm, prompt_token_ids=prompt_token_ids
            )
    except BaseException:
        _cleanup_failed_esurge_generation()
        raise

    try:
        target_comp_width = max_new_tokens
        if _call_or_fallback(trainer, "supports_dynamic_sequence_buckets", supports_dynamic_sequence_buckets):
            max_observed_comp_len = max(
                (
                    len(getattr(completion, "token_ids", ()) or ())
                    for output in outputs
                    for completion in (getattr(output, "outputs", None) or ())
                ),
                default=0,
            )
            _, target_comp_width = _call_or_fallback(
                trainer,
                "resolve_dynamic_sequence_widths",
                resolve_dynamic_sequence_widths,
                prompt_width=prompt_seq_len,
                max_comp_width=max_new_tokens,
                max_observed_comp_len=max_observed_comp_len,
                sync_multihost=True,
            )
        outputs_kwargs: dict[str, tp.Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "return_prompts": return_prompts,
            "pad_token_id": pad_token_id,
            "max_seq_len": prompt_seq_len,
            "max_new_tokens": target_comp_width,
        }
        if "mesh" in inspect.signature(esurge_generation.outputs_to_arrays).parameters:
            resolved_mesh = getattr(getattr(state, "model", None), "mesh", None)
            if resolved_mesh is None:
                model_ref = getattr(trainer, "_model", None)
                if model_ref is None:
                    try:
                        model_ref = trainer.model
                    except AttributeError:
                        model_ref = None
                resolved_mesh = getattr(model_ref, "mesh", None)
            outputs_kwargs["mesh"] = resolved_mesh
        arrays = esurge_generation.outputs_to_arrays(outputs, **outputs_kwargs)
        prompt_ids, prompt_mask = arrays.prompt_ids, arrays.prompt_mask
        sequences, completion_ids, completion_mask = arrays.sequences, arrays.completion_ids, arrays.completion_mask
        sampling_per_token_logps = arrays.sampling_per_token_logps
        if all_gather:
            sequences = trainer._all_gather(sequences)
            prompt_ids = trainer._all_gather(prompt_ids)
            prompt_mask = trainer._all_gather(prompt_mask)
            completion_ids = trainer._all_gather(completion_ids)
            completion_mask = trainer._all_gather(completion_mask)
            if sampling_per_token_logps is not None:
                sampling_per_token_logps = trainer._all_gather(sampling_per_token_logps)
        return trainer.maybe_release_generation_runtime(
            GenerationResults(
                generation_results=arrays.output_records,
                prompt_ids=prompt_ids,
                prompt_mask=prompt_mask,
                sequences=sequences,
                completion_ids=completion_ids,
                completion_mask=completion_mask,
                decoded_prompts=return_prompts,
                completion_prompts=arrays.completion_prompts,
                text=arrays.output_records,
                reasoning=arrays.reasoning_records,
                tool_calls=arrays.tool_call_records,
                raw_text=arrays.raw_output_records,
                finish_reason=arrays.finish_reason_records,
                sampling_per_token_logps=sampling_per_token_logps,
            ),
            state=state,
            release_runtime_after_generation=release_runtime_after_generation,
            clear_esurge_compiled_cache_after_generation=clear_esurge_compiled_cache_after_generation,
        )
    except BaseException:
        _cleanup_failed_esurge_generation()
        raise


def generate_via_compiled(
    trainer: tp.Any,
    *,
    input_ids,
    attention_mask,
    prompts,
    processor,
    pad_token_id,
    sampling_params,
    state,
    apply_chat_template,
    generation_config,
    shard_inputs,
    config_overrides,
    normalized_model_kwargs,
    has_model_kwargs,
    all_gather,
    release_runtime_after_generation,
    clear_esurge_compiled_cache_after_generation,
    generate_kwargs,
) -> GenerationResults:
    """Run the compiled generation path and return unified results."""
    args = trainer.arguments
    if input_ids is None:
        if prompts is None:
            raise ValueError("Must provide prompts when input_ids is None")
        if processor is None or not hasattr(processor, "encode"):
            raise ValueError("Cannot tokenize prompts without a valid processor")
        normalized_prompts = trainer._normalize_esurge_prompts(prompts, apply_chat_template)
        if not normalized_prompts:
            raise ValueError("No prompts provided for generation")

        max_seq_len = args.max_length or 2048
        encoded_ids: list[np.ndarray] = []
        encoded_masks: list[np.ndarray] = []
        with _left_padding(processor):
            for normalized in normalized_prompts:
                if isinstance(normalized, list):
                    if not apply_chat_template or not hasattr(processor, "apply_chat_template"):
                        raise ValueError("Chat prompts require apply_chat_template=True when using compiled generation")
                    encoding = processor.apply_chat_template(
                        normalized,
                        return_tensors="np",
                        padding="max_length",
                        max_length=max_seq_len,
                        truncation=True,
                        add_generation_prompt=True,
                        return_dict=True,
                    )
                else:
                    encoding = processor(
                        normalized,
                        return_tensors="np",
                        padding="max_length",
                        max_length=max_seq_len,
                        truncation=True,
                        add_special_tokens=True,
                    )
                ids = np.asarray(encoding["input_ids"], dtype=np.int32)
                mask = encoding.get("attention_mask")
                encoded_ids.append(ids)
                encoded_masks.append(
                    np.ones_like(ids, dtype=np.int32) if mask is None else np.asarray(mask, dtype=np.int32)
                )
        input_ids = jnp.asarray(np.concatenate(encoded_ids, axis=0), dtype=jnp.int32)
        attention_mask = jnp.asarray(np.concatenate(encoded_masks, axis=0), dtype=jnp.int32)

    sequences, prompt_ids, prompt_mask = trainer.generate_aio(
        input_ids=input_ids,
        attention_mask=attention_mask,
        model_kwargs=normalized_model_kwargs if has_model_kwargs else None,
        state=state,
        generation_config=generation_config,
        shard_inputs=shard_inputs,
        config_overrides=config_overrides,
        return_metadata=True,
        all_gather=all_gather,
        **generate_kwargs,
    )
    max_new_tokens = sampling_params.max_tokens
    prompt_len = prompt_ids.shape[1]
    completion_ids = sequences[:, prompt_len : prompt_len + max_new_tokens]
    completion_mask = trainer._make_attn_mask(completion_ids)
    decoded_prompt_texts = trainer._decode_prompt_batch(processor, prompt_ids, False, pad_token_id, True)

    repeat_factor = max(completion_ids.shape[0] // max(len(decoded_prompt_texts), 1), 1)
    completion_prompts: list[str | list[dict[str, str]]] = [
        p for p in decoded_prompt_texts for _ in range(repeat_factor)
    ]
    if len(completion_prompts) < completion_ids.shape[0] and decoded_prompt_texts:
        completion_prompts.extend([decoded_prompt_texts[-1]] * (completion_ids.shape[0] - len(completion_prompts)))
    completion_prompts = completion_prompts[: completion_ids.shape[0]]

    generated_texts = trainer._decode_prompt_batch(
        processor, sequences, skip_special_tokens=True, pad_token_id=pad_token_id, pop_pad_tokens=True
    )
    completion_texts = trainer._decode_prompt_batch(
        processor, completion_ids, skip_special_tokens=True, pad_token_id=pad_token_id, pop_pad_tokens=True
    )
    raw_completion_texts = trainer._decode_prompt_batch(
        processor, completion_ids, skip_special_tokens=False, pad_token_id=pad_token_id, pop_pad_tokens=True
    )

    raw_results = GenerationResults(
        generation_results=generated_texts,
        prompt_ids=prompt_ids,
        prompt_mask=prompt_mask,
        sequences=sequences,
        completion_ids=completion_ids,
        completion_mask=completion_mask,
        decoded_prompts=decoded_prompt_texts,
        completion_prompts=completion_prompts or None,
        text=completion_texts,
        reasoning=[None] * len(completion_texts),
        tool_calls=[None] * len(completion_texts),
        raw_text=raw_completion_texts,
    )
    results = _call_or_fallback(
        trainer, "bucket_rollout_results", bucket_rollout_results, raw_results, sync_multihost=True
    )
    return trainer.maybe_release_generation_runtime(
        results,
        state=state,
        release_runtime_after_generation=release_runtime_after_generation,
        clear_esurge_compiled_cache_after_generation=clear_esurge_compiled_cache_after_generation,
    )


# ---------------------------------------------------------------------------
# Preview generation, prompt sampling, and benchmarking
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _left_padding(processor: tp.Any):
    """Temporarily set ``padding_side='left'`` on processor and nested tokenizer."""
    has_side = hasattr(processor, "padding_side")
    prev_side = getattr(processor, "padding_side", None)
    inner_tok = getattr(processor, "tokenizer", None)
    prev_tok_side = getattr(inner_tok, "padding_side", None) if inner_tok is not None else None
    try:
        if has_side:
            processor.padding_side = "left"
        if inner_tok is not None and hasattr(inner_tok, "padding_side"):
            inner_tok.padding_side = "left"
        yield
    finally:
        if has_side and prev_side is not None:
            processor.padding_side = prev_side
        if inner_tok is not None and prev_tok_side is not None:
            inner_tok.padding_side = prev_tok_side


def get_processing_class(trainer: tp.Any):
    """Resolve the tokenizer or processor associated with the trainer."""
    for attr in ("processing_class", "tokenizer"):
        proc = getattr(trainer, attr, None)
        if proc is not None:
            return proc
    state = getattr(trainer, "model_state", None)
    if state is not None:
        model = state.model
        for attr in ("processing_class", "tokenizer"):
            candidate = getattr(model, attr, None)
            if candidate is not None:
                return candidate
    return None


def batch_decode_tokens(trainer: tp.Any, token_ids: tp.Any) -> list[str] | None:
    """Decode a batch of token ID arrays into human-readable strings."""
    processor = trainer._get_processing_class()
    if processor is None or not hasattr(processor, "batch_decode"):
        return None
    array = np.asarray(token_ids)
    if array.ndim == 1:
        array = array[None, :]
    try:
        return processor.batch_decode(array, skip_special_tokens=True)
    except Exception as exc:  # pragma: no cover
        _debug(f"Failed to decode generation tokens: {exc}")
        return None


def collect_generation_prompts(trainer: tp.Any) -> list[tp.Any]:
    """Collect prompts for preview generation during training."""
    args = trainer.arguments
    if args is None:
        return []
    configured_prompts = list(args.generation_prompts)
    target = args.generation_num_prompts
    prompts = configured_prompts[: target or len(configured_prompts)]
    remaining = max((target or 0) - len(prompts), 0)
    if remaining > 0 and args.generation_use_train_prompts:
        prompts.extend(trainer._sample_prompts_from_dataset(remaining))
    return prompts


def sample_prompts_from_dataset(trainer: tp.Any, expected: int) -> list[tp.Any]:
    """Randomly sample prompt entries from the training dataset."""
    dataset = getattr(trainer, "dataset_train", None)
    if dataset is None or expected <= 0:
        return []
    if isinstance(dataset, ShardedDataSource):
        return trainer._sample_prompts_from_sharded_source(dataset, expected)
    try:
        dataset_len = len(dataset)
    except Exception as exc:  # pragma: no cover
        _debug(f"Cannot sample prompts from training dataset: {exc}")
        return []
    if dataset_len == 0:
        return []
    indices = trainer._generation_rng.choice(dataset_len, size=min(expected, dataset_len), replace=False)
    prompts: list[tp.Any] = []
    for idx in np.atleast_1d(indices):
        try:
            prompts.append(dataset[int(idx)])
        except Exception as exc:  # pragma: no cover
            _debug(f"Failed to sample dataset prompt at index {idx}: {exc}")
    return prompts


def sample_random_example_from_shard(
    trainer: tp.Any,
    source: ShardedDataSource[tp.Any],
    shard_name: str,
    *,
    row_index: int | None = None,
    shard_rows: int | None = None,
) -> tp.Any | None:
    """Sample a single example from one shard."""
    try:
        if row_index is not None:
            return next(source.open_shard_at_row(shard_name, int(row_index)), None)
        if shard_rows is not None and shard_rows > 0:
            return next(source.open_shard_at_row(shard_name, int(trainer._generation_rng.integers(shard_rows))), None)
        sampled = None
        for seen, example in enumerate(source.open_shard(shard_name), start=1):
            if int(trainer._generation_rng.integers(seen)) == 0:
                sampled = example
            if seen >= 1024:
                break
        return sampled
    except Exception as exc:  # pragma: no cover
        _debug(f"Failed to sample preview prompt from shard '{shard_name}': {exc}")
        return None


def sample_prompts_from_sharded_source(
    trainer: tp.Any,
    source: ShardedDataSource[tp.Any],
    expected: int,
) -> list[tp.Any]:
    """Randomly sample raw examples from a :class:`ShardedDataSource`."""
    shard_names = list(source.shard_names)
    if not shard_names or expected <= 0:
        return []

    shard_rows: list[int | None] = []
    all_known = True
    for shard_name in shard_names:
        try:
            info = source.get_shard_info(shard_name)
        except Exception as exc:  # pragma: no cover
            _debug(f"Failed to fetch shard info for '{shard_name}': {exc}")
            info = None
        if info is not None and info.num_rows is not None:
            shard_rows.append(max(int(info.num_rows), 0))
        else:
            all_known = False
            shard_rows.append(None)

    prompts: list[tp.Any] = []
    if all_known:
        total_rows = int(sum(r for r in shard_rows if r is not None))
        if total_rows <= 0:
            return []
        global_indices = np.asarray(
            trainer._generation_rng.choice(total_rows, size=min(expected, total_rows), replace=False)
        )
        cumulative = np.cumsum(np.asarray([int(r or 0) for r in shard_rows], dtype=np.int64))
        prev_cum = np.concatenate((np.asarray([0], dtype=np.int64), cumulative[:-1]))
        for global_idx in np.atleast_1d(global_indices):
            shard_idx = int(np.searchsorted(cumulative, int(global_idx), side="right"))
            sampled = trainer._sample_random_example_from_shard(
                source,
                shard_names[shard_idx],
                row_index=int(int(global_idx) - int(prev_cum[shard_idx])),
                shard_rows=shard_rows[shard_idx],
            )
            if sampled is not None:
                prompts.append(sampled)
        return prompts

    weights = np.asarray([float(r) if r is not None and r > 0 else 0.0 for r in shard_rows], dtype=np.float64)
    probs = weights / weights.sum() if weights.sum() > 0 else None
    for _ in range(max(expected * 4, len(shard_names))):
        if len(prompts) >= expected:
            break
        shard_idx = (
            int(trainer._generation_rng.integers(len(shard_names)))
            if probs is None
            else int(trainer._generation_rng.choice(len(shard_names), p=probs))
        )
        sampled = trainer._sample_random_example_from_shard(
            source, shard_names[shard_idx], shard_rows=shard_rows[shard_idx]
        )
        if sampled is not None:
            prompts.append(sampled)
    return prompts


def prepare_generation_input(
    trainer: tp.Any, prompt: tp.Any, *, tools: tp.Any | None = None
) -> dict[str, tp.Any] | None:
    """Tokenize and pad a single prompt into model-ready input arrays."""
    processor = trainer._get_processing_class()
    prompt_text: str | None = None
    prompt_max_length = getattr(trainer.arguments, "max_prompt_length", None)
    if prompt_max_length is None:
        prompt_max_length = trainer.arguments.max_length

    encode_kwargs = dict(
        truncation=True,
        truncation_side="left",
        tokenize=True,
        padding="max_length",
        max_length=prompt_max_length,
        return_attention_mask=True,
        return_tensors="np",
        return_dict=True,
        padding_side="left",
        add_generation_prompt=True,
    )

    def _apply_chat_template(messages: list[dict[str, tp.Any]], **kwargs) -> tp.Any:
        if tools is not None:
            try:
                return processor.apply_chat_template(messages, tools=tools, **kwargs)
            except TypeError as exc:
                if "tools" not in str(exc):
                    raise
        return processor.apply_chat_template(messages, **kwargs)

    if isinstance(prompt, dict):
        sample_tools = tools if tools is not None else prompt.get("tools")
        if "input_ids" in prompt:
            input_ids, attention = prompt["input_ids"], prompt.get("attention_mask")
            prompt_text = prompt.get("prompt") or prompt.get("text")
        else:
            field = getattr(trainer.arguments, "generation_dataset_prompt_field", None)
            for key in ((field,) if field else ()) + ("prompt", "text"):
                if key in prompt:
                    return trainer._prepare_generation_input(prompt[key], tools=sample_tools)
            _debug("Dataset sample missing `input_ids`/`prompt` keys for preview generation; skipping")
            return None
    elif isinstance(prompt, (list, str)):
        is_chat = isinstance(prompt, list)
        if processor is None or (is_chat and not hasattr(processor, "apply_chat_template")):
            _log().warning(
                "No tokenizer/processor available; cannot tokenize chat prompt."
                if is_chat
                else "No tokenizer/processor available; cannot tokenize prompt text."
            )
            return None
        if is_chat and prompt and not isinstance(prompt[0], dict):
            _debug(f"Unsupported prompt list format for preview generation: {type(prompt[0])}")
            return None
        messages = prompt if is_chat else [{"role": "user", "content": prompt}]
        if not is_chat:
            prompt_text = prompt
        try:
            with _left_padding(processor):
                encoded = _apply_chat_template(messages, **encode_kwargs)
                if is_chat or tools is not None:
                    try:
                        prompt_text = _apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    except Exception:  # pragma: no cover
                        prompt_text = str(prompt) if is_chat else prompt
        except Exception as exc:  # pragma: no cover
            _debug(f"Failed to tokenize generation {'chat ' if is_chat else ''}prompt: {exc}")
            return None
        input_ids, attention = encoded["input_ids"], encoded.get("attention_mask")
    else:
        _debug(f"Unsupported prompt type for preview generation: {type(prompt)}")
        return None

    input_array = np.asarray(input_ids).astype(np.int32, copy=False)
    if input_array.ndim == 1:
        input_array = input_array[None, :]
    input_ids = jnp.asarray(input_array, dtype=jnp.int32)

    if attention is None:
        attention_array = np.ones_like(input_array, dtype=np.int32)
    else:
        attention_array = np.asarray(attention)
        if attention_array.ndim == 1:
            attention_array = attention_array[None, :]
        attention_array = attention_array.astype(np.int32, copy=False)
    attention_mask = jnp.asarray(attention_array, dtype=jnp.int32)

    if prompt_text is None:
        decoded = trainer._batch_decode_tokens(input_ids)
        if decoded:
            prompt_text = decoded[0]

    return {"input_ids": input_ids, "attention_mask": attention_mask, "prompt_text": prompt_text}


_PREVIEW_SAMPLING_KEYS = (
    "max_new_tokens",
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "stop",
)


def maybe_generate(trainer: tp.Any, state: EasyDeLState, step: int, metrics: tp.Any = None) -> None:
    """Optionally run preview generation to monitor training progress."""
    del metrics
    args = trainer.arguments
    if args is None:
        return
    interval = args.generation_interval
    if interval is None or interval <= 0 or step % interval != 0:
        return
    if getattr(getattr(getattr(state, "model", None), "config", None), "is_encoder_decoder", False):
        _log().warning_once("Skipping preview generation: eSurge does not serve encoder-decoder models.")
        return

    prompts = trainer._collect_generation_prompts()
    if not prompts:
        return

    no_reasoning_message = "No reasoning content ..."
    no_tools_message = "No tools were called ..."

    def _preview_reasoning(values, *, target_len: int) -> list[str]:
        return [
            v if v not in (None, "") else no_reasoning_message
            for v in trainer._coerce_optional_generation_texts(values, target_len=target_len)
        ]

    def _preview_tools(values, *, target_len: int) -> list[str]:
        return [
            no_tools_message if v in (None, "", []) else pprint.pformat(v, compact=True)
            for v in trainer._coerce_generation_metadata_list(values, target_len=target_len)
        ]

    def _finalize(records: list[dict[str, tp.Any]]) -> None:
        if not records:
            return
        trainer.latest_generation_samples = records
        log_preview = getattr(trainer, "_log_preview_results", None)
        if callable(log_preview):
            log_preview(
                step=step,
                records=records,
                no_reasoning_message=no_reasoning_message,
                no_tools_message=no_tools_message,
            )
        if args.generation_preview_print:
            log = _log()
            for record in records:
                prompt_repr = record["prompt"] if record["prompt"] is not None else "<prompt tokens>"
                log.info(f"[preview step {step}] prompt: {prompt_repr}")
                reasoning, tool_calls = record.get("reasoning", []), record.get("tool_calls", [])
                for idx, completion in enumerate(record["completions"]):
                    log.info(f"  completion[{idx}]: {completion}")
                    log.info(f"  reasoning[{idx}]: {reasoning[idx] if idx < len(reasoning) else no_reasoning_message}")
                    log.info(f"  tool_calls[{idx}]: {tool_calls[idx] if idx < len(tool_calls) else no_tools_message}")

    prepared_prompts: list[dict[str, tp.Any]] = []
    for prompt in prompts:
        try:
            prepared = trainer._prepare_generation_input(prompt)
        except Exception as exc:  # pragma: no cover
            _debug(f"Preview generation failed while preparing prompt: {exc}")
            continue
        if prepared is not None:
            if isinstance(prompt, collections.abc.Mapping):
                if prompt.get("sampling_params") is not None:
                    prepared["sampling_override"] = prompt["sampling_params"]
                else:
                    override_map: dict[str, tp.Any] = {}
                    if isinstance(prompt.get("generation_kwargs"), collections.abc.Mapping):
                        override_map.update(prompt["generation_kwargs"])
                    for key in _PREVIEW_SAMPLING_KEYS:
                        if prompt.get(key) is not None:
                            override_map[key] = prompt[key]
                    if override_map:
                        prepared["sampling_override"] = override_map
            prepared_prompts.append(prepared)

    if not prepared_prompts:
        return

    pad_token_id = trainer._pad_token_id
    prompt_row_counts: list[int] = []
    prompt_row_offsets: list[int] = []
    input_rows: list[np.ndarray] = []
    mask_rows: list[np.ndarray] = []
    valid_prepared: list[dict[str, tp.Any]] = []
    max_prompt_len, running_offset = 0, 0

    for prepared in prepared_prompts:
        try:
            input_np = np.asarray(prepared["input_ids"], dtype=np.int32)
            mask_np = np.asarray(prepared["attention_mask"], dtype=np.int32)
            if input_np.ndim == 1:
                input_np = input_np[None, :]
            if mask_np.ndim == 1:
                mask_np = mask_np[None, :]
            if input_np.shape != mask_np.shape:
                raise ValueError(f"Prompt input_ids/attention_mask shape mismatch: {input_np.shape} vs {mask_np.shape}")
        except Exception as exc:  # pragma: no cover
            _debug(f"Skipping malformed preview prompt while batching: {exc}")
            continue
        rows = int(input_np.shape[0])
        prompt_row_counts.append(rows)
        prompt_row_offsets.append(running_offset)
        running_offset += rows
        max_prompt_len = max(max_prompt_len, int(input_np.shape[1]))
        input_rows.append(input_np)
        mask_rows.append(mask_np)
        valid_prepared.append(prepared)

    if not valid_prepared:
        return
    prepared_prompts = valid_prepared

    try:
        batched_in, batched_mask = [], []
        for inp, msk in zip(input_rows, mask_rows, strict=False):
            pad_len = max_prompt_len - int(inp.shape[1])
            if pad_len > 0:
                inp = np.pad(inp, ((0, 0), (pad_len, 0)), mode="constant", constant_values=pad_token_id)
                msk = np.pad(msk, ((0, 0), (pad_len, 0)), mode="constant", constant_values=0)
            batched_in.append(inp)
            batched_mask.append(msk)
        batched_input_ids = jnp.asarray(np.concatenate(batched_in, axis=0), dtype=jnp.int32)
        batched_attention_mask = jnp.asarray(np.concatenate(batched_mask, axis=0), dtype=jnp.int32)
    except Exception as exc:  # pragma: no cover
        _debug(f"Preview generation failed while batching prompts: {exc}")
        return

    rollout_extra: dict[str, tp.Any] = {}
    if any("sampling_override" in p for p in prepared_prompts):
        rollout_extra["per_prompt_sampling_params"] = [
            p.get("sampling_override")
            for p, r in zip(prepared_prompts, prompt_row_counts, strict=True)
            for _ in range(r)
        ]

    results: list[dict[str, tp.Any]] = []
    try:
        gen_results = trainer.rollout(
            input_ids=batched_input_ids,
            attention_mask=batched_attention_mask,
            state=state,
            apply_chat_template=False,
            shard_inputs=args.generation_shard_inputs,
            all_gather=False,
            **rollout_extra,
        )
    except Exception as exc:  # pragma: no cover
        _debug(f"Preview generation failed: {exc}")
        if int(jax.process_count()) > 1:
            _finalize(results)
            return
        for prepared in prepared_prompts:
            try:
                single_extra: dict[str, tp.Any] = {}
                if "sampling_override" in prepared:
                    single_extra["per_prompt_sampling_params"] = [prepared["sampling_override"]] * int(
                        np.asarray(prepared["input_ids"]).shape[0]
                    )
                single = trainer.rollout(
                    input_ids=prepared["input_ids"],
                    attention_mask=prepared["attention_mask"],
                    state=state,
                    apply_chat_template=False,
                    shard_inputs=args.generation_shard_inputs,
                    all_gather=False,
                    **single_extra,
                )
            except Exception as single_exc:  # pragma: no cover
                _debug(f"Preview generation failed for one prompt: {single_exc}")
                continue
            comps = trainer._coerce_generation_texts(single.text, fallback=single.generation_results)
            prompt_text = prepared.get("prompt_text")
            if prompt_text is None:
                decoded = trainer._batch_decode_tokens(jax.device_get(single.prompt_ids))
                prompt_text = decoded[0] if decoded else None
            results.append(
                {
                    "prompt": prompt_text,
                    "completions": comps,
                    "reasoning": _preview_reasoning(single.reasoning, target_len=len(comps)),
                    "tool_calls": _preview_tools(single.tool_calls, target_len=len(comps)),
                    "step": step,
                }
            )
        _finalize(results)
        return

    all_completions = trainer._coerce_generation_texts(gen_results.text, fallback=gen_results.generation_results)
    all_reasoning = _preview_reasoning(gen_results.reasoning, target_len=len(all_completions))
    all_tool_calls = _preview_tools(gen_results.tool_calls, target_len=len(all_completions))
    num_return = max(int(args.generation_num_return_sequences or 1), 1)
    expected_total = sum(c * num_return for c in prompt_row_counts)
    if len(all_completions) != expected_total:
        _debug(f"Preview generation completion count mismatch: expected {expected_total}, got {len(all_completions)}")

    decoded_prompts = (
        trainer._batch_decode_tokens(jax.device_get(gen_results.prompt_ids))
        if any(p.get("prompt_text") is None for p in prepared_prompts)
        else None
    )
    cursor = 0
    for prepared, rows, row_offset in zip(prepared_prompts, prompt_row_counts, prompt_row_offsets, strict=False):
        prompt_text = prepared.get("prompt_text")
        if prompt_text is None and decoded_prompts is not None and row_offset < len(decoded_prompts):
            prompt_text = decoded_prompts[row_offset]
        count = rows * num_return
        results.append(
            {
                "prompt": prompt_text,
                "completions": all_completions[cursor : cursor + count],
                "reasoning": all_reasoning[cursor : cursor + count],
                "tool_calls": all_tool_calls[cursor : cursor + count],
                "step": step,
            }
        )
        cursor += count
    _finalize(results)


def maybe_benchmark(trainer: tp.Any, state: EasyDeLState, step: int) -> None:
    """Optionally run configured lm-eval benchmark suites during training."""
    args = trainer.arguments
    if args is None:
        return
    interval = args.benchmark_interval
    if interval is None or interval <= 0 or step % interval != 0:
        return
    benchmark_cfgs = normalize_benchmark_configs(args.benchmarks)
    if not benchmark_cfgs:
        return
    processor = trainer._get_processing_class()
    log = _log()
    if processor is None:
        log.warning("Skipping benchmark hook: no tokenizer/processing_class is attached to the trainer.")
        return

    model_config = getattr(state.model, "config", None)
    max_length = (
        getattr(model_config, "granted_freq_max_position_embedding", None)
        or getattr(model_config, "max_position_embeddings", None)
        or args.max_length
        or 8192
    )
    eval_runner = bt_attr("run_lm_eval_with_esurge", run_lm_eval_with_esurge)
    benchmark_results: dict[str, dict[str, tp.Any]] = {}
    flat_metrics: dict[str, float] = {}
    try:
        esurge_engine = trainer.get_rollout_esurge(state=state, processor=processor)
        fallback_batch_size = args.esurge_max_num_seqs or args.eval_batch_size or args.total_batch_size
        for benchmark in benchmark_cfgs:
            log.info(f"[benchmark step {step}] running {benchmark.name}: {benchmark.tasks}")
            result = eval_runner(
                surge=esurge_engine,
                processor=processor,
                tasks=benchmark.tasks,
                max_length=int(max_length),
                fallback_batch_size=fallback_batch_size,
                eval_config=benchmark.eval_kwargs,
                stop_engine=False,
                summary_logger=log,
            )
            benchmark_results[benchmark.name] = result
            flat_metrics.update(flatten_benchmark_metrics(benchmark.name, result))
    finally:
        try:
            state.model.pause_esurge(release_model_state=True, clear_compiled_cache=False)
        except Exception as exc:  # pragma: no cover
            _debug(f"Failed to release benchmark runtime: {exc}")

    if not benchmark_results:
        return
    trainer.latest_benchmark_results = benchmark_results
    trainer._log_benchmark_results_to_wandb(step=step, benchmark_results=benchmark_results)
    if flat_metrics:
        trainer.arguments.log_metrics(metrics=flat_metrics, step=step)
