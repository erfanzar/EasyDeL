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

"""Builder functions for constructing models, eSurge engines, and data pipelines from ELM configs."""

from __future__ import annotations

import os
import pathlib
import re
import typing as tp
import zlib
from collections.abc import Mapping
from typing import Any

from eformer.loggings import get_logger
from eformer.paths import ePath
from spectrax.common_types import EMPTY_VAL, NOT_GIVEN

if tp.TYPE_CHECKING:
    from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]
    from transformers import PreTrainedTokenizerBase

    from easydel.data.core.protocols import ShardedDataSource

from easydel.inference.esurge.config import (
    eSurgeCacheRuntimeConfig,
    eSurgeContextConfig,
    eSurgeDistributedConfig,
    eSurgeDrafterConfig,
    eSurgeParsingConfig,
    eSurgeRuntimeConfig,
    eSurgeVisionConfig,
    eSurgeWorkerConfig,
)
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType
from easydel.layers.quantization._quants import QuantizationConfig  # pyright: ignore[reportPrivateLocalImportUsage]
from easydel.modules.auto import (
    AutoEasyDeLAnyToAnyModel,
    AutoEasyDeLModel,
    AutoEasyDeLModelForCausalLM,
    AutoEasyDeLModelForDiffusionLM,
    AutoEasyDeLModelForEmbedding,
    AutoEasyDeLModelForImageTextToText,
    AutoEasyDeLModelForSeq2SeqLM,
    AutoEasyDeLModelForSequenceClassification,
    AutoEasyDeLModelForSpeechSeq2Seq,
    AutoEasyDeLModelForZeroShotImageClassification,
)

from .processing import (
    coerce_dtype,
    coerce_partition_axis,
    coerce_precision,
    materialize_base_config,
    normalize,
    resolve_task,
)
from .types import eLMConfig

logger = get_logger(__name__)

_ESURGE_SECTION_SCHEMAS: dict[str, type] = {
    "runtime": eSurgeRuntimeConfig,
    "cache": eSurgeCacheRuntimeConfig,
    "context": eSurgeContextConfig,
    "workers": eSurgeWorkerConfig,
    "parsing": eSurgeParsingConfig,
    "vision": eSurgeVisionConfig,
    "distributed": eSurgeDistributedConfig,
    "drafter": eSurgeDrafterConfig,
}

_ESURGE_SECTION_FIELDS: dict[str, frozenset[str]] = {
    **{section: frozenset(schema.__annotations__) for section, schema in _ESURGE_SECTION_SCHEMAS.items()},
    "model": frozenset({"kv_cache_dtype", "decoding_engine", "auto_shard_model", "sharding_axis_dims"}),
}
_ESURGE_FIELD_TO_SECTION: dict[str, str] = {
    field: section for section, fields in _ESURGE_SECTION_FIELDS.items() for field in fields
}


def _classify_esurge_scalar_fields() -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Derive int/float/bool coercion field sets directly from eSurge config annotations."""
    ints, floats, bools = set(), set(), set()
    for schema in _ESURGE_SECTION_SCHEMAS.values():
        for fname, ann in schema.__annotations__.items():
            text = getattr(ann, "__forward_arg__", str(ann))
            for prefix in ("NotRequired[", "tp.NotRequired["):
                if text.startswith(prefix) and text.endswith("]"):
                    text = text[len(prefix) : -1]
            parts = [p.strip() for p in text.split("|") if p.strip() not in ("None", "EMPTY_VAL", "_Empty", "Any")]
            if parts == ["bool"]:
                bools.add(fname)
            elif parts == ["int"]:
                ints.add(fname)
            elif parts == ["float"] or set(parts) == {"int", "float"}:
                floats.add(fname)
    return frozenset(ints), frozenset(floats), frozenset(bools)


_ESURGE_INT_FIELDS, _ESURGE_FLOAT_FIELDS, _ESURGE_BOOL_FIELDS = _classify_esurge_scalar_fields()

_TASK_TO_AUTO_MODEL: dict[TaskType, type] = {
    TaskType.CAUSAL_LM: AutoEasyDeLModelForCausalLM,
    TaskType.SEQUENCE_TO_SEQUENCE: AutoEasyDeLModelForSeq2SeqLM,
    TaskType.SPEECH_SEQUENCE_TO_SEQUENCE: AutoEasyDeLModelForSpeechSeq2Seq,
    TaskType.IMAGE_TEXT_TO_TEXT: AutoEasyDeLModelForImageTextToText,
    TaskType.ZERO_SHOT_IMAGE_CLASSIFICATION: AutoEasyDeLModelForZeroShotImageClassification,
    TaskType.DIFFUSION_LM: AutoEasyDeLModelForDiffusionLM,
    TaskType.SEQUENCE_CLASSIFICATION: AutoEasyDeLModelForSequenceClassification,
    TaskType.EMBEDDING: AutoEasyDeLModelForEmbedding,
    TaskType.ANY_TO_ANY: AutoEasyDeLAnyToAnyModel,
}

_DATA_SOURCE_TYPES: frozenset[str] = frozenset(
    {"json", "jsonl", "parquet", "csv", "arrow", "tsv", "txt", "text", "huggingface", "hf"}
)
_OPTIONAL_MIXTURE_KEYS: tuple[str, ...] = (
    "pack_tokens",
    "tokens_field_name",
    "pack_seq_length",
    "pack_eos_token_id",
    "pack_shuffle",
    "pack_shuffle_buffer_factor",
    "pack_tokenize_batch_size",
    "dask_storage_options",
    "pack_on_the_fly",
    "tokenize_callback",
    "block_mixture",
    "mixture_block_size",
    "stop_strategy",
)
_GENERIC_DATASET_NAMES: frozenset[str] = frozenset(
    {"data", "dataset", "datasets", "split", "splits", "train", "test", "val", "valid", "validation"}
)
PARQUET_ACCESS_MODES: tuple[str, ...] = ("stream", "random_access", "rowgroup_shuffle")


def _coerce_esurge_value(key: str, value: Any) -> Any:
    """Coerce a raw eSurge config value to the canonical Python type for *key*."""
    if isinstance(value, EMPTY_VAL):
        return NOT_GIVEN
    if value is None:
        return None
    if key in {"max_num_seq_buckets", "extra_eos_token_ids", "layer_mapping"}:
        return [int(v) for v in value]
    if key in {"pp_microbatch_count", "pp_microbatch_size"}:
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered == "auto":
                return "auto"
            if lowered in {"none", "off", "disable", "disabled"}:
                return None
            return int(lowered)
        return int(value)
    if key == "kwargs":
        return dict(value)
    if key == "extra_stops" and not isinstance(value, str):
        return list(value) if isinstance(value, (list, tuple, set)) else [str(value)]
    if key == "spec_debug_max_traces" and not isinstance(value, str):
        return value
    if key in _ESURGE_INT_FIELDS:
        return int(value)
    if key in _ESURGE_FLOAT_FIELDS:
        return float(value)
    if key in _ESURGE_BOOL_FIELDS:
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"1", "true", "yes", "on"}:
                return True
            if lowered in {"0", "false", "no", "off"}:
                return False
        return bool(value)
    return value


def normalize_esurge_sections(esurge: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Normalize sectioned and legacy flat eSurge configs into validated per-section dicts.

    Raises:
        TypeError: If a section value is not a mapping.
        ValueError: If an unknown section or flat option is encountered.
    """
    source = dict(esurge or {})
    sections: dict[str, dict[str, Any]] = {}
    explicit_null_fields = {"tool_parser", "reasoning_parser"}

    for section, valid_fields in _ESURGE_SECTION_FIELDS.items():
        value = source.get(section)
        if value is not None and not isinstance(value, Mapping):
            raise TypeError(f"esurge.{section} must be a mapping")
        if isinstance(value, Mapping):
            unknown = set(value) - valid_fields
            if unknown:
                raise ValueError(f"Unknown esurge.{section} option(s): {sorted(unknown)}")
            sections[section] = {
                key: _coerce_esurge_value(key, item)
                for key, item in value.items()
                if item is not None or key in explicit_null_fields
            }
        else:
            sections[section] = {}

    for key, value in source.items():
        if key in _ESURGE_SECTION_FIELDS:
            continue
        if key != "verbose" and key not in _ESURGE_FIELD_TO_SECTION:
            raise ValueError(f"Unknown eSurge option: {key}")
        if value is None and key not in explicit_null_fields:
            continue
        if key == "verbose":
            sections["runtime"].setdefault("runner_verbose", _coerce_esurge_value("runner_verbose", value))
            continue
        sections[_ESURGE_FIELD_TO_SECTION[key]][key] = _coerce_esurge_value(key, value)

    return sections


def _common_loading_kwargs(cfg: eLMConfig) -> dict[str, Any]:
    """Build the shared model/state loader kwargs from a normalized ELM config."""
    model = cfg["model"]
    loader = cfg.get("loader", {})
    sharding = cfg.get("sharding", {})
    platform = cfg.get("platform", {})
    quant = cfg.get("quantization", {})

    config_kwargs = materialize_base_config(cfg, prefer="base")
    if "scan_layers" not in (cfg.get("base_config", {}).get("values", {}) or {}):
        config_kwargs["scan_layers"] = False
    for top_key in ("partition_axis", "backend", "platform"):
        config_kwargs.pop(top_key, None)

    extra_kwargs = dict(model.get("extra_kwargs") or {})
    if "num_labels" in extra_kwargs:
        config_kwargs["num_labels"] = extra_kwargs.pop("num_labels")

    quant_model = quant.get("model")
    if quant_model is not None and not isinstance(quant_model, QuantizationConfig):
        quant_model = QuantizationConfig(**quant_model)
    dcn_axis_dims = sharding.get("dcn_axis_dims")

    return dict(
        device=loader.get("device"),
        dtype=coerce_dtype(loader.get("dtype")),
        param_dtype=coerce_dtype(loader.get("param_dtype")),
        precision=coerce_precision(loader.get("precision")),
        sharding_axis_dims=tuple(sharding.get("axis_dims", (1, 1, 1, 1, -1, 1))),
        sharding_dcn_axis_dims=tuple(dcn_axis_dims) if dcn_axis_dims else None,
        sharding_axis_names=tuple(sharding.get("axis_names", ("pp", "dp", "fsdp", "ep", "tp", "sp"))),
        partition_axis=coerce_partition_axis(sharding.get("partition_axis")),
        shard_fns=sharding.get("shard_fns"),
        backend=platform.get("backend"),
        platform=platform.get("platform"),
        config_kwargs=config_kwargs,
        auto_shard_model=bool(sharding.get("auto_shard_model", True)),
        quantization_config=quant_model,
        apply_quantization=bool(quant.get("apply_quantization", False)),
        verbose=bool(loader.get("verbose", True)),
        checkpoint_load_chunk_size=loader.get("checkpoint_load_chunk_size"),
        checkpoint_load_concurrent_gb=int(loader.get("checkpoint_load_concurrent_gb", 128)),
        checkpoint_load_tensorstore_io_concurrency=loader.get("checkpoint_load_tensorstore_io_concurrency", 1024),
        checkpoint_load_tensorstore_copy_concurrency=loader.get("checkpoint_load_tensorstore_copy_concurrency", 1024),
        checkpoint_load_tensorstore_cache_gb=loader.get("checkpoint_load_tensorstore_cache_gb", 128),
        checkpoint_load_tensorstore_assume_metadata=bool(
            loader.get("checkpoint_load_tensorstore_assume_metadata", True)
        ),
        checkpoint_load_tensorstore_metadata_workers=int(
            loader.get("checkpoint_load_tensorstore_metadata_workers", 256)
        ),
        checkpoint_load_progress=loader.get("checkpoint_load_progress"),
        **extra_kwargs,
    )


def to_from_pretrained_kwargs(cfg_like: eLMConfig | Mapping[str, Any]) -> dict[str, Any]:
    """Convert an ELM configuration into kwargs for ``AutoEasyDeLModel*.from_pretrained``."""
    cfg = normalize(cfg_like)
    kwargs = _common_loading_kwargs(cfg)
    kwargs["pretrained_model_name_or_path"] = cfg["model"]["name_or_path"]
    kwargs["from_torch"] = cfg.get("loader", {}).get("from_torch")
    kwargs["trust_remote_code"] = cfg.get("loader", {}).get("trust_remote_code", False)
    return kwargs


def to_load_state_kwargs(cfg_like: eLMConfig | Mapping[str, Any]) -> dict[str, Any]:
    """Convert an ELM configuration into kwargs for :meth:`EasyDeLState.load_state`."""
    cfg = normalize(cfg_like)
    kwargs = _common_loading_kwargs(cfg)
    kwargs["load_directory"] = cfg["model"]["name_or_path"]
    kwargs["device"] = cfg.get("loader", {}).get("device", "cpu")
    kwargs["model_task"] = resolve_task(cfg)
    return kwargs


def apply_configured_quantization_rules(
    model: EasyDeLBaseModule,
    normalized_cfg: Mapping[str, Any],
) -> EasyDeLBaseModule:
    """Stamp SpectraX QT/QAT quantization rules from ``quantization.training`` onto *model*."""
    quantization = normalized_cfg.get("quantization") or {}
    requested = quantization.get("training")
    if not requested:
        return model

    from easydel.layers.quantization import apply_quantization_rules

    kwargs: dict[str, Any] = {}
    for cfg_key, fn_key in (
        ("training_config_path", "quant_cfg_path"),
        ("training_module_path", "module_path"),
        ("training_tile_size", "tile_size"),
    ):
        if quantization.get(cfg_key):
            kwargs[fn_key] = quantization[cfg_key]
    return apply_quantization_rules(model, requested, **kwargs)


def build_model(cfg_like: eLMConfig | Mapping[str, Any]) -> EasyDeLBaseModule:
    """Load an EasyDeL model for the resolved task and stamp any configured QT/QAT rules."""
    normalized = normalize(cfg_like)
    kw = to_from_pretrained_kwargs(normalized)
    auto_cls = _TASK_TO_AUTO_MODEL.get(resolve_task(normalized), AutoEasyDeLModel)
    model = auto_cls.from_pretrained(**kw)
    return apply_configured_quantization_rules(model, normalized)


def to_esurge_kwargs(cfg_like: eLMConfig | Mapping[str, Any]) -> dict[str, Any]:
    """Convert an ELM configuration into typed per-section kwargs for :class:`eSurge`."""
    cfg = normalize(cfg_like)
    es = normalize_esurge_sections(cfg.get("esurge", {}))
    runtime = dict(es["runtime"])

    if "max_model_len" not in runtime:
        base_vals = dict(cfg.get("base_config", {}).get("values", {}) or {})
        for key in ("mask_max_position_embeddings", "freq_max_position_embeddings"):
            if base_vals.get(key):
                runtime["max_model_len"] = base_vals[key]
                break

    kwargs: dict[str, Any] = {
        ("drafter_config" if section == "drafter" else section): schema.coerce_config(
            runtime if section == "runtime" else es[section]
        )
        for section, schema in _ESURGE_SECTION_SCHEMAS.items()
    }
    if es["model"].get("decoding_engine") is not None:
        kwargs["decoding_engine"] = es["model"]["decoding_engine"]
    return kwargs


def build_esurge(cfg_like: eLMConfig | Mapping[str, Any], model: EasyDeLBaseModule | None = None):
    """Build an :class:`~easydel.inference.eSurge` engine from an ELM configuration.

    Raises:
        NotImplementedError: If the resolved task is unsupported by eSurge.
    """
    from transformers import AutoProcessor

    from easydel.inference import eSurge

    cfg = normalize(cfg_like)
    task = resolve_task(cfg)
    vision_task = getattr(TaskType, "VISION_LM", None)
    if task not in (TaskType.CAUSAL_LM, TaskType.IMAGE_TEXT_TO_TEXT, TaskType.ANY_TO_ANY, vision_task):
        raise NotImplementedError(f"eSurge supports [CAUSAL_LM, IMAGE_TEXT_TO_TEXT, ANY_TO_ANY, VISION_LM]; got {task}")

    if model is None:
        from easydel.inference.esurge.serving.host_replicas import launch_dp_replicas

        replicas = launch_dp_replicas(cfg)
        if replicas is not None:
            return replicas
        model = build_model(cfg)

    loader_cfg = cfg.get("loader", {})
    trust_remote_code = bool(loader_cfg.get("trust_remote_code", False))
    proc_path = cfg["model"].get("processor") or cfg["model"].get("tokenizer") or cfg["model"]["name_or_path"]
    model_options = normalize_esurge_sections(cfg.get("esurge", {}))["model"]
    kv_cache_dtype = model_options.get("kv_cache_dtype")
    if kv_cache_dtype is not None:
        model.config.kvdtype = coerce_dtype(kv_cache_dtype)
        get_text_config = getattr(model.config, "get_text_config", None)
        if callable(get_text_config):
            get_text_config().kvdtype = model.config.kvdtype

    processor = None
    if task in (TaskType.IMAGE_TEXT_TO_TEXT, TaskType.ANY_TO_ANY, vision_task):
        try:
            processor = AutoProcessor.from_pretrained(proc_path, trust_remote_code=trust_remote_code)
        except Exception:
            processor = None
    if processor is None:
        from easydel.utils.tokenizer_utils import load_tokenizer

        processor = load_tokenizer(proc_path, trust_remote_code=trust_remote_code)

    sharding_cfg = cfg.get("sharding", {}) or {}
    loading_kwargs: dict[str, Any] = {"dtype": coerce_dtype(loader_cfg.get("dtype"))}
    if "auto_shard_model" in sharding_cfg:
        loading_kwargs["auto_shard_model"] = sharding_cfg["auto_shard_model"]
    elif "auto_shard_model" in model_options:
        loading_kwargs["auto_shard_model"] = model_options["auto_shard_model"]
    if "axis_dims" in sharding_cfg:
        loading_kwargs["sharding_axis_dims"] = tuple(sharding_cfg["axis_dims"])
    elif "sharding_axis_dims" in model_options:
        loading_kwargs["sharding_axis_dims"] = tuple(model_options["sharding_axis_dims"])

    return eSurge(model=model, processor=processor, loading_kwargs=loading_kwargs, **to_esurge_kwargs(cfg))


def _resolve_inform_location(inform_cfg: Mapping[str, Any]) -> tuple[Any, str | None]:
    """Resolve explicit ``data_files`` or the legacy HF-id-in-``type`` shorthand."""
    data_files = inform_cfg.get("data_files")
    source_type = inform_cfg.get("type")
    if data_files is None:
        candidate = source_type.strip() if isinstance(source_type, str) else ""
        if not candidate or candidate.lower() in _DATA_SOURCE_TYPES:
            raise ValueError("mixture.informs[].data_files is required")
        return candidate, "hf"
    if isinstance(source_type, str):
        source_type = source_type.strip().lower() or None
    return data_files, source_type


def _mixture_weights(mixture_cfg: Mapping[str, Any], names: list[str]) -> dict[str, float] | None:
    """Resolve mixture weights: explicit ``mixture_weights``, then per-inform ``weight``, else ``None``."""
    explicit = mixture_cfg.get("mixture_weights")
    if explicit is not None:
        if isinstance(explicit, Mapping):
            return {str(k): float(v) for k, v in explicit.items()}
        if len(explicit) != len(names):
            raise ValueError("mixture_weights must contain one weight per dataset")
        return dict(zip(names, explicit, strict=True))
    informs = mixture_cfg.get("informs", [])
    if any(inform.get("weight") is not None for inform in informs):
        return {
            name: float(inform["weight"] if inform.get("weight") is not None else 1.0)
            for name, inform in zip(names, informs, strict=True)
        }
    return None


def to_data_mixture_kwargs(cfg_like: eLMConfig | Mapping[str, Any]) -> dict[str, Any]:
    """Convert an ELM ``mixture`` section into kwargs for :class:`~easydel.data.DatasetMixture`."""
    from easydel.data import TextDatasetInform, VisualDatasetInform

    cfg = normalize(cfg_like)
    mixture_cfg = cfg.get("mixture", {})
    if not mixture_cfg:
        return {}

    informs = []
    for raw_inform in mixture_cfg.get("informs", []):
        inform_cfg = dict(raw_inform)
        max_samples = inform_cfg.get("max_samples", mixture_cfg.get("max_samples"))
        if max_samples is not None:
            max_samples = int(max_samples)
            if max_samples < 0:
                raise ValueError("max_samples must be >= 0")
            inform_cfg["max_samples"] = max_samples
        if inform_cfg.get("map_fn") is not None:
            map_fn = inform_cfg["map_fn"]
            callback = inform_cfg.get("format_callback")

            def _compose(row, _map=map_fn, _cb=callback):
                mapped = _map(row)
                return _cb(mapped) if _cb is not None else mapped

            inform_cfg["format_callback"] = _compose

        data_files, source_type = _resolve_inform_location(inform_cfg)
        common = dict(
            name=inform_cfg.get("name"),
            type=source_type,
            data_files=data_files,
            dataset_split_name=inform_cfg.get("dataset_split_name"),
            split=inform_cfg.get("split", "train"),
            num_rows=inform_cfg.get("num_rows"),
            filter_fn=inform_cfg.get("filter_fn"),
            max_samples=inform_cfg.get("max_samples"),
            format_callback=inform_cfg.get("format_callback"),
            format_fields=inform_cfg.get("format_fields"),
            preprocessing_fn=inform_cfg.get("preprocessing_fn"),
        )
        if "pixel_field" in inform_cfg:
            image_size = inform_cfg.get("image_size")
            informs.append(
                VisualDatasetInform(
                    **common,
                    pixel_field=inform_cfg.get("pixel_field", "images"),
                    content_field=inform_cfg.get("content_field"),
                    image_size=tuple(image_size) if image_size else None,
                )
            )
        else:
            informs.append(
                TextDatasetInform(
                    **common,
                    content_field=inform_cfg.get("content_field", "content"),
                    additional_fields=inform_cfg.get("additional_fields"),
                )
            )

    kwargs: dict[str, Any] = dict(
        informs=informs,
        cache_dir=mixture_cfg.get("cache_dir", f"{pathlib.Path.home()}/.cache/easydel"),
        streaming=mixture_cfg.get("streaming", True),
        use_fast_loader=mixture_cfg.get("use_fast_loader", True),
        text_target_field=mixture_cfg.get("text_target_field", "text"),
        image_target_field=mixture_cfg.get("image_target_field", "image"),
        batch_size=mixture_cfg.get("batch_size", 1),
        shuffle_buffer_size=mixture_cfg.get("shuffle_buffer_size") if mixture_cfg.get("shuffle", True) else None,
        seed=mixture_cfg.get("seed", 42),
        prefetch_workers=mixture_cfg.get("prefetch_workers", 2),
        prefetch_buffer_size=mixture_cfg.get("prefetch_buffer_size", 4),
        cloud_max_retries=mixture_cfg.get("cloud_max_retries", 3),
        cloud_retry_delay=mixture_cfg.get("cloud_retry_delay", 0.1),
        cache_remote_files=mixture_cfg.get("cache_remote_files", True),
        cache_expiry_seconds=mixture_cfg.get("cache_expiry_seconds", 86400),
    )
    for key in _OPTIONAL_MIXTURE_KEYS:
        if key in mixture_cfg:
            kwargs[key] = mixture_cfg[key]

    names = [str(inform.name or inform.data_files or f"dataset_{i}") for i, inform in enumerate(informs)]
    weights = _mixture_weights(mixture_cfg, names)
    if weights is not None:
        kwargs["mixture_weights"] = weights
    return kwargs


def build_dataset(cfg_like: eLMConfig | Mapping[str, Any]) -> Dataset | IterableDataset | None:
    """Build a HuggingFace ``Dataset`` or ``IterableDataset`` from an ELM ``mixture`` section."""
    cfg = normalize(cfg_like)
    mixture_cfg = cfg.get("mixture", {})
    if not mixture_cfg or not mixture_cfg.get("informs"):
        return None

    from easydel.data import DatasetMixture

    return DatasetMixture(**to_data_mixture_kwargs(cfg)).build()


def tokenize_dataset(
    dataset: Dataset | IterableDataset,
    tokenizer: PreTrainedTokenizerBase,
    text_field: str = "text",
    output_field: str = "tokens",
    max_length: int = 2048,
    truncation: bool = True,
    padding: bool | str = False,
    add_special_tokens: bool = True,
    return_attention_mask: bool = True,
    num_proc: int | None = None,
    batched: bool = True,
    batch_size: int = 1000,
    remove_columns: list[str] | None = None,
    keep_in_memory: bool = False,
) -> Dataset | IterableDataset:
    """Tokenize a HuggingFace ``Dataset`` or ``IterableDataset`` with *tokenizer*."""
    from easydel.data.utils import is_streaming

    def tokenize_fn(examples):
        texts = examples[text_field]
        if batched and isinstance(texts, str):
            texts = [texts]
        outputs = tokenizer(
            texts,
            max_length=max_length,
            truncation=truncation,
            padding=padding,
            add_special_tokens=add_special_tokens,
            return_attention_mask=return_attention_mask,
        )
        result = {output_field: outputs["input_ids"]}
        if return_attention_mask:
            result["attention_mask"] = outputs["attention_mask"]
        return result

    if remove_columns is None:
        remove_columns = list(getattr(dataset, "column_names", None) or [])

    if is_streaming(dataset):
        return dataset.map(tokenize_fn, batched=batched, remove_columns=remove_columns)
    return dataset.map(
        tokenize_fn,
        batched=batched,
        batch_size=batch_size,
        num_proc=num_proc,
        remove_columns=remove_columns,
        keep_in_memory=keep_in_memory,
    )


def save_dataset(
    dataset: Dataset | IterableDataset,
    output_path: str,
    format: str = "parquet",  # noqa: A002
    num_shards: int | None = None,
    compression: str | None = "snappy",
    max_shard_size: str | int = "500MB",
    overwrite: bool = False,
    push_to_hub: bool = False,
    hub_repo_id: str | None = None,
    hub_private: bool = False,
    hub_token: str | None = None,
) -> str:
    """Persist a HuggingFace ``Dataset`` / ``IterableDataset`` to disk/cloud and optionally Hub.

    Raises:
        FileExistsError: If *output_path* exists and ``overwrite=False``.
        ValueError: If *format* is unsupported or ``hub_repo_id`` is missing with ``push_to_hub=True``.
    """
    import fsspec

    from easydel.data.utils import is_streaming

    destination = ePath(output_path)
    if not overwrite and (destination.exists() or destination.is_dir()):
        raise FileExistsError(f"Output path '{output_path}' already exists. Set overwrite=True to replace.")

    if is_streaming(dataset):
        from datasets import Dataset  # pyright: ignore[reportMissingTypeStubs]

        dataset = Dataset.from_generator(lambda: (ex for ex in dataset))

    destination.mkdir(parents=True, exist_ok=True)
    if format == "parquet":
        import pyarrow.parquet as pq

        with fsspec.open(str(destination / "data.parquet"), "wb") as stream:
            with pq.ParquetWriter(stream, schema=dataset.features.arrow_schema, compression=compression) as writer:
                for batch in dataset.with_format("arrow").iter(batch_size=10000):
                    writer.write_table(batch)
    elif format == "arrow":
        shard_kwargs = {"num_shards": num_shards} if num_shards is not None else {"max_shard_size": max_shard_size}
        dataset.save_to_disk(output_path, **shard_kwargs)
    elif format in ("json", "jsonl"):
        with fsspec.open(str(destination / "data.jsonl"), "wb") as stream:
            dataset.to_json(stream, lines=(format == "jsonl"))
    else:
        raise ValueError(f"Unsupported format: {format}. Use 'parquet', 'arrow', 'json', or 'jsonl'.")

    if push_to_hub:
        if not hub_repo_id:
            raise ValueError("hub_repo_id is required when push_to_hub=True")
        dataset.push_to_hub(repo_id=hub_repo_id, private=hub_private, token=hub_token)
        return f"https://huggingface.co/datasets/{hub_repo_id}"
    return output_path


def build_tokenized_dataset(
    cfg_like: eLMConfig | Mapping[str, Any],
    save: bool = True,
) -> Dataset | IterableDataset | tuple[Dataset | IterableDataset, str]:
    """Build, tokenize, and optionally save a dataset from an ELM configuration."""
    from easydel.utils.tokenizer_utils import load_tokenizer

    cfg = normalize(cfg_like)
    mixture_cfg = cfg.get("mixture", {})
    if not mixture_cfg or not mixture_cfg.get("informs"):
        raise ValueError("mixture.informs is required for tokenization")

    tok_cfg = mixture_cfg.get("tokenization") or {}
    save_cfg = mixture_cfg.get("save") or {}
    model_cfg = cfg.get("model", {})
    tokenizer_path = tok_cfg.get("tokenizer") or model_cfg.get("tokenizer") or model_cfg.get("name_or_path")
    if not tokenizer_path:
        raise ValueError("Tokenizer not specified. Set mixture.tokenization.tokenizer or model.name_or_path")

    tokenizer = load_tokenizer(tokenizer_path)
    build_cfg = (
        {**cfg, "mixture": {**mixture_cfg, "streaming": False}} if save and mixture_cfg.get("streaming", True) else cfg
    )
    dataset = build_dataset(build_cfg)
    if dataset is None:
        raise ValueError("Failed to build dataset from configuration")

    tokenized = tokenize_dataset(
        dataset,
        tokenizer,
        text_field=tok_cfg.get("text_field", mixture_cfg.get("text_target_field", "text")),
        output_field=tok_cfg.get("output_field", "tokens"),
        max_length=tok_cfg.get("max_length", 2048),
        truncation=tok_cfg.get("truncation", True),
        padding=tok_cfg.get("padding", False),
        add_special_tokens=tok_cfg.get("add_special_tokens", True),
        return_attention_mask=tok_cfg.get("return_attention_mask", True),
        num_proc=tok_cfg.get("num_proc"),
        batched=tok_cfg.get("batched", True),
        batch_size=tok_cfg.get("batch_size", 1000),
        remove_columns=tok_cfg.get("remove_columns"),
        keep_in_memory=tok_cfg.get("keep_in_memory", False),
    )

    if save and save_cfg:
        output_path = save_cfg.get("output_path")
        if not output_path:
            raise ValueError("mixture.save.output_path is required when save=True")
        saved_path = save_dataset(
            tokenized,
            output_path=output_path,
            format=save_cfg.get("format", "parquet"),
            num_shards=save_cfg.get("num_shards"),
            compression=save_cfg.get("compression", "snappy"),
            max_shard_size=save_cfg.get("max_shard_size", "500MB"),
            overwrite=save_cfg.get("overwrite", False),
            push_to_hub=save_cfg.get("push_to_hub", False),
            hub_repo_id=save_cfg.get("hub_repo_id"),
            hub_private=save_cfg.get("hub_private", False),
            hub_token=save_cfg.get("hub_token"),
        )
        return tokenized, saved_path
    return tokenized


def _extract_dataset_name(inform_cfg: Mapping[str, Any], fallback_index: int = 0) -> str:
    """Derive a concise dataset identifier from an inform config (explicit name, HF repo, or path)."""
    if inform_cfg.get("name"):
        return inform_cfg["name"]

    def _clean(raw: str) -> str:
        return re.sub(r"[\*\?\[\]\{\}]", "", raw).strip().strip("._- ")

    data_files = inform_cfg.get("data_files", "")
    if not isinstance(data_files, str):
        if isinstance(data_files, list) and data_files:
            data_files = data_files[0]
        else:
            return f"dataset_{fallback_index}"
    data_files = data_files.strip()

    cloud_match = re.match(r"^(gs|s3|az|gcs|https?|hf)://(.+)$", data_files, re.IGNORECASE)
    if cloud_match:
        parts = [p for p in cloud_match.group(2).split("/") if p and not p.startswith("*")]
        candidate: str | None = None
        for part in reversed(parts):
            if part.startswith("*."):
                continue
            name = _clean(os.path.splitext(part.rstrip("*").rstrip("/"))[0])
            if name and name.lower() not in _GENERIC_DATASET_NAMES:
                return name
            if name:
                candidate = name
        if candidate:
            return candidate
        if parts:
            name = _clean(os.path.splitext(parts[-1].rstrip("*"))[0])
            if name:
                return name

    if "/" in data_files and not data_files.startswith(("/", ".", "~")):
        parts = data_files.split("/")
        if len(parts) == 2 and not any(
            p.endswith((".json", ".parquet", ".arrow", ".csv", ".txt", ".jsonl")) for p in parts
        ):
            return parts[-1]

    base_name = os.path.basename(data_files.rstrip("*").rstrip("/"))
    if base_name:
        name = _clean(os.path.splitext(base_name)[0])
        if name:
            return name
    return f"dataset_{fallback_index}"


def _inform_or_mixture(inform_cfg: Mapping[str, Any], mixture_cfg: Mapping[str, Any], key: str, default: Any) -> Any:
    """Return ``inform_cfg[key]`` when set, else ``mixture_cfg[key]``, else *default*."""
    value = inform_cfg.get(key)
    if value is None:
        value = mixture_cfg.get(key)
    return default if value is None else value


def _create_parquet_source(
    files: list[str],
    columns: list[str] | None,
    inform_cfg: Mapping[str, Any],
    mixture_cfg: Mapping[str, Any],
) -> "ShardedDataSource":
    """Instantiate the parquet reader selected by ``parquet_access`` (stream/random_access/rowgroup_shuffle)."""
    from easydel.data.sources import ParquetRandomAccessSource, ParquetShardedSource, RowGroupShuffledParquetSource

    access = str(_inform_or_mixture(inform_cfg, mixture_cfg, "parquet_access", "stream"))
    if access not in PARQUET_ACCESS_MODES:
        raise ValueError(f"parquet_access must be one of {PARQUET_ACCESS_MODES}, got {access!r}")

    cache_dir = _inform_or_mixture(inform_cfg, mixture_cfg, "metadata_cache_dir", None)
    process_index = None
    if cache_dir:
        import jax

        process_index = int(jax.process_index())
    common = {"columns": columns, "metadata_cache_dir": cache_dir, "process_index": process_index}
    if access == "stream":
        return ParquetShardedSource(files, **common)
    if access == "random_access":
        return ParquetRandomAccessSource(files, **common)

    base_seed = int(mixture_cfg.get("seed", 42) or 0)
    name_key = str(inform_cfg.get("name") or inform_cfg.get("data_files") or "")
    return RowGroupShuffledParquetSource(
        files,
        seed=base_seed + zlib.crc32(name_key.encode("utf-8")) % 100_000,
        group_pool_size=int(_inform_or_mixture(inform_cfg, mixture_cfg, "group_pool_size", 1)),
        **common,
    )


def resolve_dataset_id_names(mixture_cfg: Mapping[str, Any], *, warn: bool = False) -> list[str]:
    """Return uniquified inform names positionally aligned with ``_dataset_id``."""
    names: list[str] = []
    taken: set[str] = set()
    for i, inform_cfg in enumerate(mixture_cfg.get("informs", []) or []):
        name = _extract_dataset_name(inform_cfg, fallback_index=i)
        if name in taken:
            unique = f"{name}-{i}"
            if warn:
                logger.warning(
                    "Duplicate dataset name '%s' detected in mixture config; using '%s' for the later source. "
                    "Set `mixture.informs[].name` explicitly to avoid ambiguity.",
                    name,
                    unique,
                )
            name = unique
        taken.add(name)
        names.append(name)
    return names


def _projection_columns(inform_cfg: Mapping[str, Any]) -> list[str] | None:
    """Return deduplicated column projection list for Parquet, or ``None`` when callbacks exist."""
    if any(inform_cfg.get(key) is not None for key in ("filter_fn", "map_fn", "format_callback")):
        return None
    columns: list[str] = []
    candidates = [
        inform_cfg.get("content_field"),
        inform_cfg.get("pixel_field"),
        *(inform_cfg.get("additional_fields") or ()),
        *(inform_cfg.get("format_fields") or ()),
    ]
    for value in candidates:
        if isinstance(value, str) and value and value not in columns:
            columns.append(value)
    return columns or None


def _create_source_from_inform(
    inform_cfg: Mapping[str, Any],
    mixture_cfg: Mapping[str, Any],
) -> "ShardedDataSource":
    """Create a :class:`~easydel.data.ShardedDataSource` for a single inform config."""
    from easydel.data.core.config import DatasetConfig
    from easydel.data.sources import HuggingFaceShardedSource, create_source, expand_data_files
    from easydel.data.transforms import LimitedShardedSource

    if not mixture_cfg.get("use_fast_loader", True):
        from easydel.data import DatasetMixture, HFDatasetShardedSource
        from easydel.data.sources import load_for_inform

        # max_samples caps the transformed stream in build_sharded_source, not the raw reader.
        reader_inform = {k: v for k, v in inform_cfg.items() if k != "max_samples"}
        reader_mixture = {k: v for k, v in mixture_cfg.items() if k not in {"max_samples", "mixture_weights"}}
        single_cfg = {"model": {"name_or_path": ""}, "mixture": {**reader_mixture, "informs": [reader_inform]}}
        mixture = DatasetMixture(**to_data_mixture_kwargs(single_cfg))
        return HFDatasetShardedSource(load_for_inform(mixture.informs[0], mixture))

    data_files, source_type_raw = _resolve_inform_location(inform_cfg)
    source_type = (source_type_raw or "").lower()
    num_rows = inform_cfg.get("num_rows")
    if num_rows is not None:
        num_rows = int(num_rows)
        if num_rows < 0:
            raise ValueError("num_rows must be >= 0")

    def _cap(src: "ShardedDataSource") -> "ShardedDataSource":
        return LimitedShardedSource(src, num_rows) if num_rows is not None else src

    def _hf_source(dataset_name: str) -> "ShardedDataSource":
        streaming = inform_cfg.get("streaming")
        if streaming is None:
            streaming = mixture_cfg.get("streaming", True)
        return _cap(
            HuggingFaceShardedSource(
                dataset_name=dataset_name,
                split=inform_cfg.get("split", "train"),
                subset=inform_cfg.get("dataset_split_name"),
                streaming=streaming,
                cache_dir=mixture_cfg.get("cache_dir"),
            )
        )

    if source_type in ("huggingface", "hf"):
        if not isinstance(data_files, str):
            raise TypeError("mixture.informs[].data_files must be a string for HuggingFace datasets")
        return _hf_source(data_files)

    if source_type and source_type not in _DATA_SOURCE_TYPES:
        raise ValueError(f"Unsupported dataset type: {source_type}")

    try:
        files = expand_data_files(data_files)
    except FileNotFoundError:
        if isinstance(data_files, str) and not source_type:
            return _hf_source(data_files)
        raise

    if not files:
        raise ValueError(f"No files found for pattern: {data_files}")

    if not source_type and files[0].lower().endswith(".parquet"):
        source_type = "parquet"

    if source_type == "parquet":
        source = _create_parquet_source(files, _projection_columns(inform_cfg), inform_cfg, mixture_cfg)
    else:
        cfg_type = "txt" if source_type == "text" else (source_type or None)
        source = create_source(DatasetConfig(data_files=files, type=cfg_type))
    return _cap(source)


def build_sharded_source(cfg_like: eLMConfig | Mapping[str, Any]) -> "ShardedDataSource | None":
    """Build a streaming :class:`~easydel.data.ShardedDataSource` pipeline from an ELM mixture."""
    from easydel.data.transforms import LimitedShardedSource, MapTransform, MixedShardedSource, RenameFields
    from easydel.data.transforms.field_ops import AddField
    from easydel.data.transforms.mixture import ASSISTANT_ONLY_FIELD, DATASET_ID_FIELD
    from easydel.data.transforms.pack import PackedShardedSource

    cfg = normalize(cfg_like)
    mixture_cfg = cfg.get("mixture", {})
    informs = list(mixture_cfg.get("informs", []) or [])
    if not informs:
        return None

    sources: dict[str, "ShardedDataSource"] = {}
    content_target = mixture_cfg.get("text_target_field", "text")
    inform_names = resolve_dataset_id_names(mixture_cfg, warn=True)
    stamp_assistant_only = mixture_cfg.get("assistant_only") is not None or any(
        inform.get("assistant_only") is not None for inform in informs
    )
    attach_dataset_ids = bool(mixture_cfg.get("attach_dataset_ids", False))

    for i, inform_cfg in enumerate(informs):
        source = _create_source_from_inform(inform_cfg, mixture_cfg)
        if inform_cfg.get("filter_fn") is not None:
            source = source.filter(inform_cfg["filter_fn"])
        if inform_cfg.get("map_fn") is not None:
            source = source.transform(MapTransform(inform_cfg["map_fn"]))
        max_samples = inform_cfg.get("max_samples", mixture_cfg.get("max_samples"))
        if max_samples is not None:
            max_samples = int(max_samples)
            if max_samples < 0:
                raise ValueError("max_samples must be >= 0")
            source = LimitedShardedSource(source, max_samples)
        if inform_cfg.get("format_callback") is not None:
            source = source.transform(MapTransform(inform_cfg["format_callback"]))
        if inform_cfg.get("format_fields"):
            source = source.transform(RenameFields(inform_cfg["format_fields"]))

        content_field = inform_cfg.get("content_field", "content")
        if content_field != content_target:
            source = source.transform(RenameFields({content_field: content_target}))
        if stamp_assistant_only:
            choice = _inform_or_mixture(inform_cfg, mixture_cfg, "assistant_only", None)
            source = source.transform(AddField(ASSISTANT_ONLY_FIELD, -1 if choice is None else int(bool(choice))))
        if attach_dataset_ids:
            source = source.transform(AddField(DATASET_ID_FIELD, int(i)))

        sources[inform_names[i]] = source

    reshuffle_on_restart = bool(mixture_cfg.get("reshuffle_on_restart", False))
    if len(sources) > 1 or reshuffle_on_restart:
        source = MixedShardedSource(
            sources=sources,
            weights=_mixture_weights(mixture_cfg, list(sources)),
            block_size=mixture_cfg.get("mixture_block_size", 2048),
            seed=mixture_cfg.get("seed", 42),
            stop_strategy=mixture_cfg.get("stop_strategy", "restart"),
            reshuffle_on_restart=reshuffle_on_restart,
        )
    else:
        source = next(iter(sources.values()))

    shuffle_buffer_size = mixture_cfg.get("shuffle_buffer_size")
    if shuffle_buffer_size and mixture_cfg.get("shuffle", True):
        source = source.shuffle(buffer_size=int(shuffle_buffer_size), seed=mixture_cfg.get("seed", 42))

    if mixture_cfg.get("pack_tokens") or mixture_cfg.get("sequence_packing"):
        source = PackedShardedSource(
            source=source,
            seq_length=mixture_cfg.get("pack_seq_length", 2048),
            eos_token_id=mixture_cfg.get("pack_eos_token_id", 0),
            pad_token_id=mixture_cfg.get("pack_eos_token_id", 0),
            strategy="greedy",
            input_field=mixture_cfg.get("tokens_field_name", "input_ids"),
            shuffle=mixture_cfg.get("pack_shuffle", True),
            shuffle_buffer_factor=mixture_cfg.get("pack_shuffle_buffer_factor", 16),
            seed=mixture_cfg.get("seed", 42),
        )

    return source
