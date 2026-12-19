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

"""Model, tokenizer, parser, drafter, and EOS asset resolution for eSurge."""

from __future__ import annotations

import json
import os
import typing
from dataclasses import dataclass, field
from typing import Any

import jax
from transformers import PreTrainedTokenizerBase

from easydel.inference.speculative import DrafterProtocol
from easydel.infra.mixins._gen_cache import (
    _detect_mla_attention_mix as detect_mla_attention_mix,
)
from easydel.infra.mixins._gen_cache import (
    _normalize_attn_mechanism_value as normalize_attn_mechanism_value,
)
from easydel.infra.mixins._gen_cache import (
    _text_config_uses_mla,
)
from easydel.utils import set_inference_mode

from ..logger import logger

if typing.TYPE_CHECKING:
    from easydel.infra import EasyDeLBaseModule
    from easydel.modules.auto.auto_modeling import PreTrainedLoading

    from ..config import eSurgeDrafterConfig, eSurgeParsingConfig, eSurgeRuntimeConfig

MLA_RAGGED_ATTN_MECHANISM = "multi_latent_ragged_page_attention_v2"
_MLA_RAGGED_ATTN_MECHANISMS = {"multi_latent_ragged_page_attention_v1", "multi_latent_ragged_page_attention_v2"}
RELATIVE_BIAS_RAGGED_ATTN_MECHANISM = "relative_bias_ragged_page_attention"
_RELATIVE_BIAS_MODEL_TYPES = frozenset({"inkling2", "inkling2_text", "inkling2_loop", "inkling2_loop_text"})

__all__ = (
    "MLA_RAGGED_ATTN_MECHANISM",
    "RELATIVE_BIAS_RAGGED_ATTN_MECHANISM",
    "EngineAssets",
    "_text_config_uses_mla",
    "auto_detect_reasoning_parser_name",
    "auto_detect_tool_parser",
    "build_engine_assets",
    "calculate_model_size",
    "detect_mla_attention_mix",
    "get_model_name",
    "normalize_attn_mechanism_value",
    "normalize_decoding_engine",
    "select_decoding_engine",
)


def _local_config_uses_relative_bias(model_path: str) -> bool:
    """Cheaply peek a local ``config.json`` to detect relative-bias models before loading."""
    cfg_path = os.path.join(model_path, "config.json")
    if not os.path.isfile(cfg_path):
        return False
    try:
        with open(cfg_path, encoding="utf-8") as fh:
            raw = json.load(fh)
    except Exception:
        return False
    if not isinstance(raw, dict):
        return False
    candidates = [raw, raw["text_config"]] if isinstance(raw.get("text_config"), dict) else [raw]
    return any(
        str(cfg.get("model_type", "")).strip().lower() in _RELATIVE_BIAS_MODEL_TYPES
        or str(cfg.get("attn_mechanism", "")).strip().lower()
        in ("relative_bias_attention", RELATIVE_BIAS_RAGGED_ATTN_MECHANISM)
        for cfg in candidates
    )


def normalize_decoding_engine(decoding_engine: str | None) -> str | None:
    """Normalize an explicit serving backend; ``None``/``auto`` retain auto-selection."""
    if decoding_engine is None or decoding_engine == "auto":
        return None
    if decoding_engine not in ("ring", "triton"):
        raise ValueError("decoding_engine must be 'auto', 'ring', 'triton', or None")
    return decoding_engine


def select_decoding_engine(model: EasyDeLBaseModule, decoding_engine: str | None) -> EasyDeLBaseModule:
    """Select a registered paged backend without mutating parameters or silently substituting."""
    decoding_engine = normalize_decoding_engine(decoding_engine)
    if decoding_engine is None:
        return model.esurge_compatible_model
    mechanism = "ring_paged" if decoding_engine == "ring" else "unified_attention"
    compatible = model.get_esurge_compatible_model(decoding_engine=decoding_engine).esurge_compatible_model
    cfg = compatible.config.get_text_config()
    if normalize_attn_mechanism_value(getattr(cfg, "attn_mechanism", None)) != mechanism or any(
        normalize_attn_mechanism_value(getattr(cfg, f, None)) not in {None, mechanism}
        for f in ("decode_attn_mechanism", "mla_attn_mechanism")
    ):
        raise ValueError(
            f"Model eSurge compatibility cannot retain decoding_engine={decoding_engine!r} ({mechanism!r}); "
            "refusing to silently substitute a different attention backend"
        )
    return compatible


def auto_detect_tool_parser(*, tokenizer: PreTrainedTokenizerBase | None, model_type: str | None):
    """Infer the tool parser name from tokenizer/template hints and model type."""
    from easydel.inference.tools.auto_detect import detect_tool_parser

    return detect_tool_parser(model_type=model_type, tokenizer=tokenizer) or None


def auto_detect_reasoning_parser_name(*, tokenizer: PreTrainedTokenizerBase | None, model_type: str | None):
    """Infer the reasoning parser name from tokenizer/template hints and model type."""
    from easydel.inference.reasoning.auto_detect import detect_reasoning_parser

    return detect_reasoning_parser(model_type=model_type, tokenizer=tokenizer) or None


def calculate_model_size(graphstate) -> str:
    """Return the model parameter count formatted in billions (or ``'unknown'``)."""
    try:
        return f"{sum(n.size for n in jax.tree_util.tree_flatten(graphstate)[0]) / 1e9:.2f}"
    except Exception:
        return "unknown"


def get_model_name(model) -> str:
    """Return a human-readable ``'{model_type}-{size}b'`` display name for ``model``."""
    return f"{getattr(model.config, 'model_type', 'unknown').lower()}-{calculate_model_size(model.graphstate)}b"


def _coerce_token_ids(raw: Any) -> list[int]:
    """Coerce a scalar/iterable of EOS-token candidates into ``list[int]``."""
    if raw is None:
        return []
    token_ids: list[int] = []
    for candidate in raw if isinstance(raw, (list, tuple, set)) else [raw]:
        if candidate is None:
            continue
        try:
            token_ids.append(int(candidate))
        except (TypeError, ValueError):
            logger.debug("Ignoring non-integer EOS token candidate: %r", candidate)
    return token_ids


def _retarget_attn(loaded: EasyDeLBaseModule, **attn_kwargs: Any) -> EasyDeLBaseModule:
    """Rebuild ``loaded`` with updated attention-mechanism fields in its graphdef."""
    return loaded.merge_module(
        loaded.new_graphdef(recursive_update=True, **attn_kwargs), loaded.graphstate, loaded.graphother
    )


@dataclass
class EngineAssets:
    """Model, processor/tokenizer, parsers, drafter, and EOS ids produced by :func:`build_engine_assets`."""

    model: EasyDeLBaseModule
    processor: Any
    tokenizer: PreTrainedTokenizerBase
    tokenizer_source: str
    drafter: DrafterProtocol | None
    tool_parser_name: Any | None
    tool_parser_class: type | None
    reasoning_parser_name: Any | None
    reasoning_parser_class: type | None
    generation_config_dict: dict[str, Any] = field(default_factory=dict)
    generation_config_eos_ids: list[int] = field(default_factory=list)
    eos_token_ids: list[int] = field(default_factory=list)
    model_name: str = "unknown"


def _resolve_processor_and_tokenizer(
    model: str | EasyDeLBaseModule, processor: Any | None
) -> tuple[Any, PreTrainedTokenizerBase, str]:
    """Resolve ``(processor, tokenizer, tokenizer_source)`` from ``model`` and ``processor``."""
    from easydel.utils.tokenizer_utils import load_tokenizer

    model_src = model if isinstance(model, str) else None
    if processor is None:
        if model_src is None:
            raise ValueError("Processor must be provided when using a preloaded model.")
        processor_source, processor_obj = model_src, load_tokenizer(model_src)
    elif isinstance(processor, str):
        processor_source, processor_obj = processor, load_tokenizer(processor)
    else:
        processor_source, processor_obj = getattr(processor, "name_or_path", None), processor

    maybe_tok = (
        processor_obj
        if isinstance(processor_obj, PreTrainedTokenizerBase)
        else getattr(processor_obj, "tokenizer", None)
    )
    tokenizer_obj = maybe_tok if isinstance(maybe_tok, PreTrainedTokenizerBase) else None
    if tokenizer_obj is None:
        if (source := processor_source or model_src) is None:
            raise ValueError("Tokenizer must be provided (or inferable from processor) when using a preloaded model.")
        tokenizer_obj = load_tokenizer(source)

    tokenizer_source = getattr(tokenizer_obj, "name_or_path", None) or processor_source or model_src
    if tokenizer_source is None:
        raise ValueError("Could not infer a tokenizer source for tokenizer/detokenizer workers.")
    return processor_obj, tokenizer_obj, str(tokenizer_source)


def _load_model(
    model: str,
    *,
    loading_kwargs: PreTrainedLoading,
    runtime_config: eSurgeRuntimeConfig,
    data_parallelism_axis: str,
    dtype,
    decoding_engine: str | None = None,
) -> EasyDeLBaseModule:
    """Load a model with backend attention preferences and MLA/relative-bias compatibility swaps."""
    from easydel.infra import EasyDeLBaseConfigDict
    from easydel.layers.attention import AttentionMechanisms
    from easydel.modules.auto import AutoEasyDeLModelForCausalLM

    backend = jax.default_backend()
    preferred: Any = (
        AttentionMechanisms.UNIFIED_ATTENTION if backend == "gpu" else AttentionMechanisms.RAGGED_PAGE_ATTENTION_V3
    )
    user_cfg = dict(loading_kwargs.config_kwargs or {})
    user_provided_attn = "attn_mechanism" in user_cfg
    requested_attn = user_cfg.get("attn_mechanism") if user_provided_attn else None
    decoding_engine = normalize_decoding_engine(decoding_engine)
    if decoding_engine is None and not user_provided_attn and _local_config_uses_relative_bias(model):
        preferred = RELATIVE_BIAS_RAGGED_ATTN_MECHANISM
    if decoding_engine is not None:
        if decoding_engine == "triton" and backend != "gpu":
            raise ValueError("decoding_engine='triton' requires a GPU backend")
        requested_attn = "ring_paged" if decoding_engine == "ring" else "unified_attention"
        user_provided_attn = True
        user_cfg.update(
            decode_attn_mechanism=requested_attn,
            mla_attn_mechanism=requested_attn,
            esurge_decoding_engine=decoding_engine,
        )
    if requested_attn is None:
        user_provided_attn = False

    if user_provided_attn:
        attn_val = normalize_attn_mechanism_value(requested_attn)
        if backend == "gpu" and attn_val in (
            AttentionMechanisms.RAGGED_PAGE_ATTENTION_V2.value,
            AttentionMechanisms.RAGGED_PAGE_ATTENTION_V3.value,
        ):
            logger.warning(
                f"GPU backend detected: `unified_attention` is preferred for eSurge inference; got attn_mechanism={attn_val!r}."
            )
        elif backend != "gpu" and attn_val == AttentionMechanisms.PAGED_FLASH_ATTENTION.value:
            logger.warning(
                f"Paged flash attention is CUDA-only; non-GPU backends are not supported. got attn_mechanism={attn_val!r}."
            )
        elif backend == "tpu" and attn_val in (
            AttentionMechanisms.UNIFIED_ATTENTION.value,
            AttentionMechanisms.RAGGED_PAGE_ATTENTION_V2.value,
        ):
            logger.warning(
                f"TPU backend detected: `ragged_page_attention_v3` is preferred for eSurge inference; got attn_mechanism={attn_val!r}."
            )

    axis_names = tuple(loading_kwargs.sharding_axis_names)
    if data_parallelism_axis not in axis_names:
        logger.warning(
            "`data_parallelism_axis=%r` not found in `sharding_axis_names=%r`; "
            "KV page sharding will behave as unsharded for that axis.",
            data_parallelism_axis,
            axis_names,
        )

    user_cfg.pop("attn_mechanism", None)
    config_defaults = {
        "attn_mechanism": requested_attn if user_provided_attn else preferred,
        "attn_dtype": dtype,
        "kvdtype": dtype,
        "freq_max_position_embeddings": runtime_config.max_model_len,
        "mask_max_position_embeddings": runtime_config.max_model_len,
        **user_cfg,
    }
    loading = {
        **dict(loading_kwargs),
        "dtype": dtype,
        "param_dtype": dtype,
        "precision": jax.lax.Precision.DEFAULT,
        "sharding_axis_dims": tuple(loading_kwargs.sharding_axis_dims),
        "sharding_axis_names": axis_names,
        "config_kwargs": EasyDeLBaseConfigDict(**config_defaults),
    }
    with set_inference_mode():
        loaded = AutoEasyDeLModelForCausalLM.from_pretrained(**loading)
    if decoding_engine is not None:
        return loaded

    text_config = loaded.config.get_text_config()
    from easydel.infra.mixins.generation import _detect_relative_bias_attention

    if _detect_relative_bias_attention(loaded, text_config):
        if (
            normalize_attn_mechanism_value(getattr(text_config, "attn_mechanism", None))
            != RELATIVE_BIAS_RAGGED_ATTN_MECHANISM
        ):
            logger.info(
                f"Relative-bias attention architecture detected; forcing inference attention mechanism to {RELATIVE_BIAS_RAGGED_ATTN_MECHANISM!r}."
            )
            loaded = _retarget_attn(
                loaded,
                attn_mechanism=RELATIVE_BIAS_RAGGED_ATTN_MECHANISM,
                decode_attn_mechanism=RELATIVE_BIAS_RAGGED_ATTN_MECHANISM,
            )
        return loaded

    has_mla, has_non_mla = detect_mla_attention_mix(loaded, text_config)
    if has_mla and int(getattr(text_config, "num_attention_heads", 0) or 0) > 0:
        attn_val = normalize_attn_mechanism_value(getattr(text_config, "attn_mechanism", None))
        mla_ok = attn_val in _MLA_RAGGED_ATTN_MECHANISMS or (
            jax.default_backend() == "gpu"
            and attn_val
            in {AttentionMechanisms.UNIFIED_ATTENTION.value, AttentionMechanisms.PAGED_FLASH_ATTENTION.value}
        )
        if not mla_ok:
            if has_non_mla:
                logger.warning(
                    f"Mixed MLA and non-MLA full-attention layers detected, but forcing all inference layers to {MLA_RAGGED_ATTN_MECHANISM!r}."
                )
            logger.info(
                f"MLA architecture detected; forcing inference attention mechanism to {MLA_RAGGED_ATTN_MECHANISM!r}."
            )
            loaded = _retarget_attn(
                loaded,
                attn_mechanism=MLA_RAGGED_ATTN_MECHANISM,
                decode_attn_mechanism=MLA_RAGGED_ATTN_MECHANISM,
                mla_attn_mechanism=MLA_RAGGED_ATTN_MECHANISM,
            )
    elif has_mla:
        fallback = (
            AttentionMechanisms.UNIFIED_ATTENTION
            if jax.default_backend() == "gpu"
            else AttentionMechanisms.RAGGED_PAGE_ATTENTION_V3
        )
        logger.info(f"MLA architecture detected but num_attention_heads <= 0; falling back to {fallback.value!r}.")
        loaded = _retarget_attn(loaded, attn_mechanism=fallback, decode_attn_mechanism=fallback)
    return loaded


def _resolve_parsers(
    *, model: EasyDeLBaseModule, tokenizer: PreTrainedTokenizerBase, parsing_config: eSurgeParsingConfig
) -> tuple[Any | None, type | None, Any | None, type | None]:
    """Resolve and probe tool and reasoning parser classes for ``model`` + ``tokenizer``."""
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    tool_parser = parsing_config.tool_parser
    if tool_parser is None:
        tool_parser = auto_detect_tool_parser(tokenizer=tokenizer, model_type=model_type)
    reasoning_parser = parsing_config.reasoning_parser
    if reasoning_parser is None:
        reasoning_parser = auto_detect_reasoning_parser_name(tokenizer=tokenizer, model_type=model_type)
    tool_parser_class = reasoning_parser_class = None

    if tool_parser:
        try:
            from easydel.inference.tools import ToolParserManager
            from easydel.inference.tools.tool_calling_mixin import build_tool_parser_or_none

            parser_class = ToolParserManager.get_tool_parser(tool_parser)
            if build_tool_parser_or_none(parser_class, tokenizer, context=f"tool parser '{tool_parser}'") is None:
                tool_parser = None
            else:
                tool_parser_class = parser_class
                if not parsing_config.silent_mode:
                    logger.info("Initialized tool parser: %s", tool_parser)
        except KeyError:
            logger.warning("Tool parser '%s' not found, function calling disabled", tool_parser)
            tool_parser = None

    if reasoning_parser:
        try:
            from easydel.inference.reasoning import ReasoningParserManager

            reasoning_parser_class = ReasoningParserManager.get_reasoning_parser(reasoning_parser)
            if not parsing_config.silent_mode:
                logger.info("Initialized reasoning parser: %s", reasoning_parser)
        except KeyError:
            logger.warning("Reasoning parser '%s' not found, reasoning disabled", reasoning_parser)

    return tool_parser, tool_parser_class, reasoning_parser, reasoning_parser_class


def _build_drafter(
    *,
    model: EasyDeLBaseModule,
    drafter: DrafterProtocol | bool | None,
    drafter_config: eSurgeDrafterConfig,
    loading_kwargs: PreTrainedLoading,
    dtype,
) -> DrafterProtocol | None:
    """Construct the speculative-decoding drafter from explicit args or ``drafter_config``."""
    from easydel.modules.auto import AutoEasyDeLModelForCausalLM

    from ..config import default_auto_draft_schedule

    auto_drafter_requested = drafter is True
    if isinstance(drafter, bool):
        drafter = None
    num_draft_tokens = int(drafter_config.num_draft_tokens)

    if drafter_config.enabled:
        if drafter is not None:
            raise ValueError("Pass either an explicit `drafter` object or `drafter_config`, not both.")
        drafter_kwargs = dict(drafter_config.kwargs or {})
        if drafter_config.target_embed_module is not None:
            drafter_kwargs.setdefault("target_embed_module", drafter_config.target_embed_module)
        if drafter_config.layer_mapping is not None:
            drafter_kwargs.setdefault("layer_mapping", list(drafter_config.layer_mapping))
        assistant_model = drafter_config.assistant_model
        if isinstance(assistant_model, str):
            assistant_loading = {
                k: v
                for k, v in dict(loading_kwargs).items()
                if k not in ("processor", "tokenizer", "config_kwargs", "converted_save_directory")
            }
            assistant_loading.update(pretrained_model_name_or_path=assistant_model, dtype=dtype, param_dtype=dtype)
            assistant_model = AutoEasyDeLModelForCausalLM.from_pretrained(**assistant_loading)
        drafter = model.drafter(
            method=drafter_config.method or "auto",
            num_draft_tokens=num_draft_tokens,
            assistant_model=assistant_model,
            **drafter_kwargs,
        )
        drafter.num_draft_tokens_per_batch_size = drafter_config.num_draft_tokens_per_batch_size

    if auto_drafter_requested and drafter is None:
        drafter = model.drafter(method="auto", num_draft_tokens=num_draft_tokens)
        schedule = drafter_config.num_draft_tokens_per_batch_size
        drafter.num_draft_tokens_per_batch_size = (
            default_auto_draft_schedule(num_draft_tokens) if schedule is None else schedule
        )
    return drafter


def _combine_eos_token_ids(
    *, model: EasyDeLBaseModule, tokenizer: PreTrainedTokenizerBase, extra_eos_token_ids: list[int] | None
) -> tuple[dict[str, Any], list[int], list[int]]:
    """Combine tokenizer, generation-config, and extra EOS ids in deduplicated priority order."""
    gen_cfg = getattr(model, "generation_config", None)
    if isinstance(gen_cfg, dict):
        gen_cfg_dict = dict(gen_cfg)
    elif gen_cfg is not None and hasattr(gen_cfg, "to_dict"):
        try:
            gen_cfg_dict = gen_cfg.to_dict()
        except Exception:
            gen_cfg_dict = {}
            logger.debug("Failed to serialize model generation_config; continuing without it", exc_info=True)
    else:
        gen_cfg_dict = {}
    tok_eos = _coerce_token_ids(getattr(tokenizer, "eos_token_id", None))
    gen_eos = _coerce_token_ids(gen_cfg_dict.get("eos_token_id"))
    return gen_cfg_dict, gen_eos, list(dict.fromkeys([*tok_eos, *gen_eos, *_coerce_token_ids(extra_eos_token_ids)]))


def build_engine_assets(
    *,
    model: str | EasyDeLBaseModule,
    processor: Any | None,
    loading_kwargs: PreTrainedLoading,
    runtime_config: eSurgeRuntimeConfig,
    parsing_config: eSurgeParsingConfig,
    drafter_config: eSurgeDrafterConfig,
    drafter: DrafterProtocol | bool | None,
    data_parallelism_axis: str,
    dtype,
    decoding_engine: str | None = None,
) -> EngineAssets:
    """Resolve every model-facing asset the eSurge engine composes over."""
    processor_obj, tokenizer_obj, tokenizer_source = _resolve_processor_and_tokenizer(model, processor)
    if isinstance(model, str):
        model = _load_model(
            model,
            loading_kwargs=loading_kwargs,
            runtime_config=runtime_config,
            data_parallelism_axis=data_parallelism_axis,
            dtype=dtype,
            decoding_engine=decoding_engine,
        )
    tool_name, tool_cls, reason_name, reason_cls = _resolve_parsers(
        model=model, tokenizer=tokenizer_obj, parsing_config=parsing_config
    )
    drafter_obj = _build_drafter(
        model=model, drafter=drafter, drafter_config=drafter_config, loading_kwargs=loading_kwargs, dtype=dtype
    )
    gen_cfg_dict, gen_cfg_eos_ids, combined_eos_ids = _combine_eos_token_ids(
        model=model, tokenizer=tokenizer_obj, extra_eos_token_ids=parsing_config.extra_eos_token_ids
    )
    return EngineAssets(
        model=model,
        processor=processor_obj,
        tokenizer=tokenizer_obj,
        tokenizer_source=tokenizer_source,
        drafter=drafter_obj,
        tool_parser_name=tool_name,
        tool_parser_class=tool_cls,
        reasoning_parser_name=reason_name,
        reasoning_parser_class=reason_cls,
        generation_config_dict=gen_cfg_dict,
        generation_config_eos_ids=gen_cfg_eos_ids,
        eos_token_ids=combined_eos_ids,
        model_name=get_model_name(model),
    )
