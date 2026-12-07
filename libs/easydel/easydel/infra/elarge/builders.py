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

"""Builder functions for creating models and inference engines from ELM configurations.

This module provides high-level functions to build EasyDeL models and eSurge inference
engines from ELM (EasyDeL Large Model) configuration dictionaries. It serves as the
primary interface for instantiating models, inference engines, and data pipelines
from declarative configuration files.

The module supports:
    - Building EasyDeL models for various tasks (CausalLM, Seq2Seq, Vision-Language, etc.)
    - Creating eSurge inference engines with optimized serving configurations
    - Constructing data pipelines with dataset mixing, tokenization, and packing
    - Converting ELM configurations to kwargs for downstream APIs

Key Functions:
    - build_model: Creates an EasyDeL model from configuration
    - to_load_state_kwargs: Converts config to EasyDeLState.load_state kwargs
    - build_esurge: Creates an eSurge inference engine
    - build_dataset: Creates a dataset from mixture configuration
    - build_tokenized_dataset: End-to-end dataset tokenization pipeline
    - build_sharded_source: Creates efficient ShardedDataSource for streaming

Example:
    >>> from easydel.infra.elarge import builders
    >>> cfg = {
    ...     "model": {"name_or_path": "meta-llama/Llama-2-7b", "task": "causal_lm"},
    ...     "loader": {"dtype": "bf16"},
    ...     "esurge": {"runtime": {"max_model_len": 4096}}
    ... }
    >>> model = builders.build_model(cfg)
    >>> engine = builders.build_esurge(cfg, model=model)
"""

from __future__ import annotations

import pathlib
import typing as tp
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


# The engine's public typed schemas are authoritative. Keep strict unknown-key
# validation without rejecting newly supported engine options.
_ESURGE_SECTION_FIELDS: dict[str, frozenset[str]] = {
    section: frozenset(schema.__annotations__)
    for section, schema in {
        "runtime": eSurgeRuntimeConfig,
        "cache": eSurgeCacheRuntimeConfig,
        "context": eSurgeContextConfig,
        "workers": eSurgeWorkerConfig,
        "parsing": eSurgeParsingConfig,
        "vision": eSurgeVisionConfig,
        "distributed": eSurgeDistributedConfig,
        "drafter": eSurgeDrafterConfig,
    }.items()
}
_ESURGE_SECTION_FIELDS["model"] = frozenset(
    {"kv_cache_dtype", "decoding_engine", "auto_shard_model", "sharding_axis_dims"}
)
_ESURGE_FIELD_TO_SECTION = {field: section for section, fields in _ESURGE_SECTION_FIELDS.items() for field in fields}
_ESURGE_INT_FIELDS = frozenset(
    {
        "max_model_len",
        "min_input_pad",
        "min_token_pad",
        "max_num_seqs",
        "max_num_batched_tokens",
        "long_prefill_token_threshold",
        "token_safety_margin",
        "dp_admission_hold",
        "page_size",
        "max_cache_tokens",
        "reserve_tokens",
        "detokenizer_max_states",
        "max_request_outputs",
        "vision_cache_capacity_mb",
        "distributed_control_port",
        "distributed_verify_digest_interval",
        "distributed_max_inflight_steps",
        "num_draft_tokens",
        "spec_debug_max_traces",
        "recurrent_prefix_snapshots",
    }
)
_ESURGE_FLOAT_FIELDS = frozenset(
    {
        "hbm_utilization",
        "cache_capacity_margin",
        "worker_startup_timeout",
        "idle_reset_seconds",
        "idle_reset_min_interval",
        "distributed_step_timeout_s",
        "distributed_admit_timeout_s",
        "distributed_connect_timeout_s",
        "distributed_ready_timeout_s",
        "distributed_heartbeat_interval_s",
        "distributed_heartbeat_timeout_s",
        "spec_adaptive_conf_threshold",
    }
)
_ESURGE_BOOL_FIELDS = frozenset(
    {
        "async_scheduling",
        "use_aot_forward",
        "compile_runner",
        "runner_verbose",
        "overlap_execution",
        "sampler_metrics",
        "enable_window_aware_runtime_cap",
        "chunked_prefill_enabled",
        "include_finished_set",
        "freeze_startup_heap",
        "enable_prefix_caching",
        "destroy_pages_on_pause",
        "decode_prefix_snapshots",
        "snapshot_aware_routing",
        "auto_truncate_prompt",
        "auto_cap_new_tokens",
        "strict_context",
        "prefer_preserve_prompt",
        "decode_truncated_prompt",
        "ignore_stop_strings_in_reasoning",
        "silent_mode",
        "enabled",
    }
)


def _coerce_esurge_value(key: str, value: Any) -> Any:
    """Coerce an eSurge config value to the canonical type for *key*.

    Args:
        key: eSurge config field name.
        value: Raw value from a JSON/YAML/dict source.

    Returns:
        Any: The value cast to the field's expected type (``int``, ``float``,
        ``bool``, list of ints, list of strings, etc.). Returns ``None`` for
        ``None`` inputs.
    """
    if isinstance(value, EMPTY_VAL):
        # Materialized runtime mappings contain this auto-sizing sentinel.
        # Preserve its canonical identity rather than applying int()/bool().
        return NOT_GIVEN
    if value is None:
        return None
    if key == "max_num_seq_buckets":
        return [int(v) for v in value] if value is not None else None
    if key in {"pp_microbatch_count", "pp_microbatch_size"}:
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered == "auto":
                return "auto"
            if lowered in {"none", "off", "disable", "disabled"}:
                return None
            return int(lowered)
        return int(value)
    if key == "extra_eos_token_ids":
        return [int(v) for v in value] if value is not None else None
    if key == "layer_mapping":
        return [int(v) for v in value] if value is not None else None
    if key == "kwargs":
        return dict(value) if value is not None else None
    if key == "extra_stops" and not isinstance(value, str):
        if isinstance(value, (list, tuple, set)):
            return list(value)
        return [str(value)]
    if key == "spec_debug_max_traces" and not isinstance(value, str):
        # Preserve invalid floats/bools for the runtime schema's strict integer
        # validation instead of truncating them into a different trace budget.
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
    """Normalize nested and legacy flat eSurge config into section dictionaries.

    Accepts both the modern sectioned layout (``{"runtime": {...}, "cache": {...}}``)
    and the legacy flat layout (``{"max_model_len": 4096, "hbm_utilization": 0.9}``),
    routing every recognized field to its canonical section via
    :data:`_ESURGE_FIELD_TO_SECTION` and coercing each value to its declared
    Python type with :func:`_coerce_esurge_value`. ``None`` values are dropped
    except for keys that explicitly accept ``None`` (e.g. ``tool_parser``).
    The legacy ``verbose`` flag is rewritten as ``runtime.runner_verbose``.

    Args:
        esurge: Raw mapping pulled from ``cfg["esurge"]``; ``None`` is treated
            as an empty dict.

    Returns:
        Mapping of ``section_name -> {field: coerced_value}`` with one entry
        for every section in :data:`_ESURGE_SECTION_FIELDS`. Sections without
        any configured fields appear as empty dicts.
    """
    source = dict(esurge or {})
    sections: dict[str, dict[str, Any]] = {}
    explicit_null_fields = {"tool_parser", "reasoning_parser"}
    for section in _ESURGE_SECTION_FIELDS:
        value = source.get(section)
        if value is not None and not isinstance(value, Mapping):
            raise TypeError(f"esurge.{section} must be a mapping")
        if isinstance(value, Mapping):
            unknown = set(value) - _ESURGE_SECTION_FIELDS[section]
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
        section = _ESURGE_FIELD_TO_SECTION.get(key)
        if section is None:
            raise ValueError(f"Unknown eSurge option: {key}")
        sections[section][key] = _coerce_esurge_value(key, value)

    return sections


def to_from_pretrained_kwargs(cfg_like: eLMConfig | Mapping[str, Any]) -> dict[str, Any]:
    """Convert ELM configuration to kwargs for model.from_pretrained() calls.

    Extracts and transforms configuration values from various sections of an ELM
    configuration dictionary into the format expected by EasyDeL's from_pretrained
    methods. This function handles the conversion of loader settings, sharding
    configurations, platform options, and quantization parameters.

    The function processes the following configuration sections:
        - model: Model identifier and extra kwargs
        - loader: Device, dtype, precision settings
        - sharding: Axis dimensions, partition rules, auto-sharding
        - platform: Backend and platform specifications
        - quantization: Model quantization configuration

    Args:
        cfg_like: ELM configuration dictionary or any mapping-like object containing
            the model, loader, sharding, platform, and quantization sections.
            Will be normalized before processing.

    Returns:
        Dictionary of keyword arguments suitable for passing to
        AutoEasyDeLModel*.from_pretrained() methods. Contains keys such as:
            - pretrained_model_name_or_path: Model identifier
            - device: Target device
            - dtype: Model data type
            - sharding_axis_dims: Tuple of axis dimensions
            - quantization_config: Optional QuantizationConfig instance
            - And other model loading parameters

    Example:
        >>> cfg = {
        ...     "model": {"name_or_path": "meta-llama/Llama-2-7b"},
        ...     "loader": {"dtype": "bf16", "from_torch": True},
        ...     "sharding": {"axis_dims": (1, 1, 1, 1, -1, 1)}
        ... }
        >>> kwargs = to_from_pretrained_kwargs(cfg)
        >>> model = AutoEasyDeLModelForCausalLM.from_pretrained(**kwargs)

    Note:
        The function automatically removes certain keys from config_kwargs
        (partition_axis, backend, platform) as they are handled separately.
    """
    cfg = normalize(cfg_like)
    kwargs = _common_loading_kwargs(cfg)
    kwargs["pretrained_model_name_or_path"] = cfg["model"]["name_or_path"]
    kwargs["from_torch"] = cfg.get("loader", {}).get("from_torch")
    kwargs["trust_remote_code"] = cfg.get("loader", {}).get("trust_remote_code", False)
    return kwargs


def _common_loading_kwargs(cfg: eLMConfig) -> dict[str, Any]:
    """Build the shared model/state loader contract from normalized config."""
    model = cfg["model"]
    loader = cfg.get("loader", {})
    sharding = cfg.get("sharding", {})
    platform = cfg.get("platform", {})
    quant = cfg.get("quantization", {})

    config_kwargs = materialize_base_config(cfg, prefer="base")
    if "scan_layers" not in (cfg.get("base_config", {}).get("values", {}) or {}):
        config_kwargs["scan_layers"] = False

    config_kwargs.pop("partition_axis", None)
    config_kwargs.pop("backend", None)
    config_kwargs.pop("platform", None)

    # `extra_kwargs` entries that are model-config fields (not loader fields)
    # must ride inside config_kwargs: the pretrained loaders validate their
    # kwargs against PreTrainedLoading, which rejects unknown top-level
    # fields like the reward-model `num_labels`.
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


def to_load_state_kwargs(cfg_like: eLMConfig | Mapping[str, Any]) -> dict[str, Any]:
    """Convert ELM configuration to kwargs for :meth:`EasyDeLState.load_state`.

    This helper mirrors :func:`to_from_pretrained_kwargs`, but targets
    checkpoint/state restoration instead of raw model loading. It translates the
    normalized ELM config into the argument names expected by
    :meth:`easydel.infra.base_state.EasyDeLState.load_state`, forwarding the
    same loader, sharding, platform, base-config, and quantization knobs that
    eLarge already uses for model construction.

    The mapping is intentionally conservative:

    - ``model.name_or_path`` becomes ``load_directory``.
    - loader dtype/precision settings are coerced into JAX-native values.
    - sharding configuration is forwarded in the 5D EasyDeL layout
      ``(dp, fsdp, ep, tp, sp)``.
    - quantization settings are converted into a ``QuantizationConfig`` when
      present.
    - extra model kwargs are forwarded so custom checkpoint loaders can still
      receive project-specific options.

    Args:
        cfg_like: ELM configuration dictionary or mapping containing the usual
            model, loader, sharding, platform, base_config, and quantization
            sections. The input is normalized before extraction, so omitted
            sections still receive EasyDeL defaults.

    Returns:
        Dictionary of keyword arguments for ``EasyDeLState.load_state(...)``.
        The configured ``model.name_or_path`` is forwarded as
        ``load_directory``. Typical keys include:

        - ``load_directory``: checkpoint directory to restore from
        - ``device``: initial restore device
        - ``dtype`` / ``param_dtype`` / ``precision``: runtime and parameter dtypes
        - ``sharding_axis_dims`` / ``sharding_axis_names``: mesh layout
        - ``config_kwargs``: materialized base-config overrides
        - ``model_task``: resolved task binding
        - ``quantization_config`` / ``apply_quantization``: optional quantized
          restore settings

    Note:
        State loading defaults to ``device="cpu"`` when the loader section does
        not specify a device, preserving ``EasyDeLState.load_state``'s safe
        default behavior.

    Example:
        >>> cfg = {
        ...     "model": {"name_or_path": "/checkpoints/step_1000"},
        ...     "loader": {"dtype": "bf16"},
        ...     "sharding": {"axis_dims": [1, 1, -1, 1, 1, 1]},
        ... }
        >>> kwargs = to_load_state_kwargs(cfg)
        >>> kwargs["load_directory"]
        '/checkpoints/step_1000'
        >>> kwargs["device"]
        'cpu'

    See Also:
        - :func:`to_from_pretrained_kwargs`: Equivalent helper for model loading.
        - :meth:`easydel.infra.base_state.EasyDeLState.load_state`: Final restore API.
    """
    cfg = normalize(cfg_like)
    kwargs = _common_loading_kwargs(cfg)
    kwargs["load_directory"] = cfg["model"]["name_or_path"]
    kwargs["device"] = cfg.get("loader", {}).get("device", "cpu")
    kwargs["model_task"] = resolve_task(cfg)
    return kwargs


def build_model(cfg_like: eLMConfig | Mapping[str, Any]) -> EasyDeLBaseModule:
    """Build an EasyDeL model from ELM configuration.

    Automatically selects the appropriate model class based on the task type
    specified in the configuration and loads the model with all specified
    settings (sharding, quantization, dtype, etc.).

    Supported task types:
        - CAUSAL_LM: Decoder-only language models (e.g., LLaMA, GPT)
        - SEQUENCE_TO_SEQUENCE: Encoder-decoder models (e.g., T5, BART)
        - SPEECH_SEQUENCE_TO_SEQUENCE: Speech-to-text models (e.g., Whisper)
        - IMAGE_TEXT_TO_TEXT: Vision-language models (e.g., LLaVA)
        - ZERO_SHOT_IMAGE_CLASSIFICATION: Image classification models (e.g., CLIP)
        - DIFFUSION_LM: Diffusion-based models
        - SEQUENCE_CLASSIFICATION: Text classification models
        - ANY_TO_ANY: Multimodal models with flexible I/O
        - BASE: Base model without task-specific head

    Args:
        cfg_like: ELM configuration dictionary or mapping containing at minimum
            a 'model' section with 'name_or_path'. The 'task' field determines
            which Auto class is used for loading.

    Returns:
        The loaded EasyDeL model instance, typed as EasyDeLBaseModule but
        actually an instance of the task-specific model class.

    Example:
        >>> cfg = {
        ...     "model": {
        ...         "name_or_path": "meta-llama/Llama-2-7b-hf",
        ...         "task": "causal_lm"
        ...     },
        ...     "loader": {"dtype": "bf16"},
        ...     "sharding": {"axis_dims": (1, 1, 1, 1, -1, 1)}
        ... }
        >>> model = build_model(cfg)
        >>> print(type(model).__name__)
        'LlamaForCausalLM'

    See Also:
        to_from_pretrained_kwargs: For details on configuration processing.
        resolve_task: For task type resolution logic.
    """
    kw = to_from_pretrained_kwargs(cfg_like)
    normalized = normalize(cfg_like)
    task = resolve_task(normalized)
    if task == TaskType.CAUSAL_LM:
        model = AutoEasyDeLModelForCausalLM.from_pretrained(**kw)
    elif task == TaskType.SEQUENCE_TO_SEQUENCE:
        model = AutoEasyDeLModelForSeq2SeqLM.from_pretrained(**kw)
    elif task == TaskType.SPEECH_SEQUENCE_TO_SEQUENCE:
        model = AutoEasyDeLModelForSpeechSeq2Seq.from_pretrained(**kw)
    elif task == TaskType.IMAGE_TEXT_TO_TEXT:
        model = AutoEasyDeLModelForImageTextToText.from_pretrained(**kw)
    elif task == TaskType.ZERO_SHOT_IMAGE_CLASSIFICATION:
        model = AutoEasyDeLModelForZeroShotImageClassification.from_pretrained(**kw)
    elif task == TaskType.DIFFUSION_LM:
        model = AutoEasyDeLModelForDiffusionLM.from_pretrained(**kw)
    elif task == TaskType.SEQUENCE_CLASSIFICATION:
        model = AutoEasyDeLModelForSequenceClassification.from_pretrained(**kw)
    elif task == TaskType.EMBEDDING:
        model = AutoEasyDeLModelForEmbedding.from_pretrained(**kw)
    elif task == TaskType.ANY_TO_ANY:
        model = AutoEasyDeLAnyToAnyModel.from_pretrained(**kw)
    else:
        model = AutoEasyDeLModel.from_pretrained(**kw)
    return apply_configured_quantization_rules(model, normalized)


def apply_configured_quantization_rules(
    model: EasyDeLBaseModule,
    normalized_cfg: Mapping[str, Any],
) -> EasyDeLBaseModule:
    """Stamp quantized-training rules from ``quantization.training``.

    Applied here, immediately after the model is built, because the rules
    live on the modules and travel with the ``GraphDef``. Once a state is
    made from this model every trainer picks them up with no further
    wiring — but the reverse does not work, since
    :attr:`EasyDeLState.model` rebuilds the module from the stored
    ``GraphDef`` on each access, so stamping a state's model mutates a
    throwaway copy.

    Configuration, alongside the existing post-training ``method`` key::

        quantization:
          method: nf4                          # post-training: how the checkpoint is compressed
          training: int8                       # during training: what the matmuls run in
          training_config_path: mixed.json     # required when training is "intmp"
          training_module_path: "layers.*"     # optional narrowing
          training_tile_size: 128              # optional subchannel tiling

    Args:
        model: The freshly built model. Modified in place.
        normalized_cfg: The eLarge configuration, already through
            :func:`normalize`. Taken normalized rather than normalizing
            again because the caller has done it, and because
            ``normalize`` demands a complete config — which would make
            this helper untestable in isolation.

    Returns:
        ``model``, quantized when ``quantization.training`` is set and
        unchanged otherwise.
    """
    quantization = normalized_cfg.get("quantization") or {}
    requested = quantization.get("training")
    if not requested:
        return model

    from easydel.layers.quantization import apply_quantization_rules

    kwargs: dict[str, Any] = {}
    if quantization.get("training_config_path"):
        kwargs["quant_cfg_path"] = quantization["training_config_path"]
    if quantization.get("training_module_path"):
        kwargs["module_path"] = quantization["training_module_path"]
    if quantization.get("training_tile_size"):
        kwargs["tile_size"] = quantization["training_tile_size"]
    return apply_quantization_rules(model, requested, **kwargs)


def to_esurge_kwargs(cfg_like: eLMConfig | Mapping[str, Any]) -> dict[str, Any]:
    """Convert eLM configuration into per-section eSurge kwargs.

    Reads the sectioned sub-configs from :class:`eSurgeCfg`
    (``cfg["esurge"]``) and returns them as typed-config instances ready to
    spread into :class:`~easydel.inference.esurge.eSurge`::

        eSurge(model=..., **to_esurge_kwargs(cfg))

    ``runtime.max_model_len`` falls back to
    ``cfg["base_config"]["values"]["mask_max_position_embeddings"]`` (or
    ``freq_max_position_embeddings``) when not set in ``cfg["esurge"]["runtime"]``.

    Returns:
        Mapping with keys ``runtime``, ``cache``, ``context``, ``workers``,
        ``parsing``, ``vision``, ``distributed``, and ``drafter_config`` —
        each a typed-config instance. Also includes ``decoding_engine`` when
        configured in the eSurge model section or its legacy flat equivalent.

    Example:
        >>> cfg = {
        ...     "model": {"name_or_path": "meta-llama/Llama-2-7b"},
        ...     "esurge": {
        ...         "runtime": {"max_model_len": 4096, "max_num_seqs": 32},
        ...         "cache": {"hbm_utilization": 0.9},
        ...     },
        ... }
        >>> sections = to_esurge_kwargs(cfg)
        >>> sections["runtime"].max_model_len
        4096
    """
    cfg = normalize(cfg_like)
    es = normalize_esurge_sections(cfg.get("esurge", {}))
    runtime = dict(es["runtime"])

    if "max_model_len" not in runtime:
        base_vals = dict(cfg.get("base_config", {}).get("values", {}) or {})
        for key in ("mask_max_position_embeddings", "freq_max_position_embeddings"):
            inferred = base_vals.get(key)
            if inferred:
                runtime["max_model_len"] = inferred
                break

    kwargs = {
        "runtime": eSurgeRuntimeConfig.coerce_config(runtime),
        "cache": eSurgeCacheRuntimeConfig.coerce_config(es["cache"]),
        "context": eSurgeContextConfig.coerce_config(es["context"]),
        "workers": eSurgeWorkerConfig.coerce_config(es["workers"]),
        "parsing": eSurgeParsingConfig.coerce_config(es["parsing"]),
        "vision": eSurgeVisionConfig.coerce_config(es["vision"]),
        "distributed": eSurgeDistributedConfig.coerce_config(es["distributed"]),
        "drafter_config": eSurgeDrafterConfig.coerce_config(es["drafter"]),
    }
    if es["model"].get("decoding_engine") is not None:
        kwargs["decoding_engine"] = es["model"]["decoding_engine"]
    return kwargs


def build_esurge(cfg_like: eLMConfig | Mapping[str, Any], model: EasyDeLBaseModule | None = None):
    """Build an eSurge inference engine from ELM configuration.

    Creates an eSurge instance with the model, tokenizer/processor, and inference
    configuration specified in the ELM config. This is the primary entry point
    for setting up high-performance inference serving.

    The function handles:
        - Model loading (if not provided)
        - Processor/tokenizer loading with fallback logic for VLMs
        - eSurge engine initialization with all configuration parameters

    For vision-language models (VLMs), the function attempts to load a full
    processor first, falling back to a tokenizer-only configuration if the
    processor is unavailable.

    Args:
        cfg_like: ELM configuration dictionary or mapping containing model,
            loader, and esurge sections.
        model: Optional pre-loaded EasyDeL model. If None, the model will be
            built using build_model(). Useful for reusing an already-loaded
            model or for custom model initialization.

    Returns:
        eSurge: Configured eSurge inference engine ready for generation.

    Raises:
        NotImplementedError: If the task type is not supported by eSurge.
            Supported tasks are: CAUSAL_LM, IMAGE_TEXT_TO_TEXT, ANY_TO_ANY,
            and VISION_LM.

    Example:
        >>> cfg = {
        ...     "model": {"name_or_path": "meta-llama/Llama-2-7b"},
        ...     "loader": {"dtype": "bf16"},
        ...     "esurge": {
        ...         "runtime": {"max_model_len": 4096, "max_num_seqs": 32},
        ...         "cache": {"enable_prefix_caching": True},
        ...     }
        ... }
        >>> engine = build_esurge(cfg)
        >>> # Use with pre-loaded model
        >>> model = build_model(cfg)
        >>> engine = build_esurge(cfg, model=model)

    See Also:
        build_model: For model loading details.
        to_esurge_kwargs: For eSurge parameter processing.
    """
    from transformers import AutoProcessor

    from easydel.inference import eSurge

    cfg = normalize(cfg_like)
    task = resolve_task(cfg)
    if task not in [
        TaskType.CAUSAL_LM,
        TaskType.IMAGE_TEXT_TO_TEXT,
        TaskType.ANY_TO_ANY,
        getattr(TaskType, "VISION_LM", None),
    ]:
        raise NotImplementedError(f"eSurge supports [CAUSAL_LM, IMAGE_TEXT_TO_TEXT, ANY_TO_ANY, VISION_LM]; got {task}")
    if model is None:
        # dp > 1 from a Ray driver, or the same script on every host: one independent engine per dp slice.
        from easydel.inference.esurge.serving.host_replicas import launch_dp_replicas

        replicas = launch_dp_replicas(cfg)
        if replicas is not None:
            return replicas
    loader_cfg = cfg.get("loader", {})
    trust_remote_code = bool(loader_cfg.get("trust_remote_code", False))
    proc_path = (
        cfg["model"].get("processor")
        or cfg["model"].get("tokenizer")
        or cfg["model"].get("name_or_path")
        or cfg["model"]["name_or_path"]
    )
    if model is None:
        model = build_model(cfg)
    esurge_sections = normalize_esurge_sections(cfg.get("esurge", {}))
    model_options = esurge_sections["model"]
    kv_cache_dtype = model_options.get("kv_cache_dtype")
    if kv_cache_dtype is not None:
        # The engine can reuse an already-loaded model, bypassing model loading
        # and materialize_base_config. Apply the requested cache dtype there too.
        model.config.kvdtype = coerce_dtype(kv_cache_dtype)
        get_text_config = getattr(model.config, "get_text_config", None)
        if callable(get_text_config):
            get_text_config().kvdtype = model.config.kvdtype
    processor = None

    is_vlm_task = task in [TaskType.IMAGE_TEXT_TO_TEXT, TaskType.ANY_TO_ANY, getattr(TaskType, "VISION_LM", None)]

    # For VLM tasks, try to load a ProcessorMixin; if it doesn't exist in the
    # installed Transformers version, fall back to the tokenizer as the
    # "processor" (eSurge has a tokenizer-only multimodal fallback for patchified VLMs).
    if is_vlm_task:
        try:
            processor = AutoProcessor.from_pretrained(proc_path, trust_remote_code=trust_remote_code)
        except Exception:
            processor = None

    if processor is None:
        from easydel.utils.tokenizer_utils import load_tokenizer

        processor = load_tokenizer(proc_path, trust_remote_code=trust_remote_code)

    sharding_cfg = cfg.get("sharding", {}) or {}
    model_section: dict[str, Any] = {
        "dtype": coerce_dtype(loader_cfg.get("dtype")),
    }
    if "auto_shard_model" in sharding_cfg:
        model_section["auto_shard_model"] = sharding_cfg["auto_shard_model"]
    elif "auto_shard_model" in model_options:
        model_section["auto_shard_model"] = model_options["auto_shard_model"]
    if "axis_dims" in sharding_cfg:
        model_section["sharding_axis_dims"] = tuple(sharding_cfg["axis_dims"])
    elif "sharding_axis_dims" in model_options:
        model_section["sharding_axis_dims"] = tuple(model_options["sharding_axis_dims"])

    return eSurge(
        model=model,
        processor=processor,
        loading_kwargs=model_section,
        **to_esurge_kwargs(cfg),
    )


_DATA_SOURCE_TYPES = frozenset({"json", "jsonl", "parquet", "csv", "arrow", "tsv", "txt", "text", "huggingface", "hf"})


def _resolve_inform_location(inform_cfg: Mapping[str, Any]) -> tuple[Any, str | None]:
    """Resolve explicit locations and the legacy HF-id-in-type shorthand."""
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
    """Prefer explicit mixture weights, then per-inform weights, then uniform."""
    explicit = mixture_cfg.get("mixture_weights")
    if explicit is not None:
        if isinstance(explicit, Mapping):
            return dict(explicit)
        if len(explicit) != len(names):
            raise ValueError("mixture_weights must contain one weight per dataset")
        return dict(zip(names, explicit, strict=True))
    informs = mixture_cfg.get("informs", [])
    if any(inform.get("weight") is not None for inform in informs):
        return {
            name: float(inform.get("weight") if inform.get("weight") is not None else 1.0)
            for name, inform in zip(names, informs, strict=True)
        }
    return None


def to_data_mixture_kwargs(cfg_like: eLMConfig | Mapping[str, Any]) -> dict[str, Any]:
    """Convert ELM configuration to kwargs for DatasetMixture creation.

    Transforms the 'mixture' configuration section into the format expected
    by the DatasetMixture and DataManager classes. This function supports all
    modern data loading features including token packing, block-deterministic
    mixing, streaming, and cloud storage.

    The function processes:
        - Dataset informs (TextDatasetInform, VisualDatasetInform)
        - Streaming and caching settings
        - Token packing configuration
        - Block mixture settings for deterministic mixing
        - Shuffle and prefetch settings

    Args:
        cfg_like: ELM configuration dictionary or mapping containing a 'mixture'
            section with dataset configurations.

    Returns:
        Dictionary of keyword arguments for DatasetMixture initialization.
        Returns an empty dict if no mixture configuration is present.
        Contains keys such as:
            - informs: List of TextDatasetInform/VisualDatasetInform
            - cache_dir: Cache directory path
            - streaming: Whether to use streaming mode
            - batch_size: Batch size for iteration
            - pack_tokens: Whether to enable token packing
            - block_mixture: Whether to use block-deterministic mixing

    Example:
        >>> cfg = {
        ...     "mixture": {
        ...         "informs": [
        ...             {
        ...                 "type": "json",
        ...                 "data_files": "train.json",
        ...                 "content_field": "text"
        ...             }
        ...         ],
        ...         "batch_size": 32,
        ...         "block_mixture": True,
        ...         "pack_tokens": True,
        ...         "pack_seq_length": 2048
        ...     }
        ... }
        >>> kwargs = to_data_mixture_kwargs(cfg)
        >>> mixture = DatasetMixture(**kwargs)

    Note:
        Visual datasets are detected by the presence of a 'pixel_field' key
        in the inform configuration.
    """
    from easydel.data import TextDatasetInform, VisualDatasetInform

    cfg = normalize(cfg_like)
    mixture_cfg = cfg.get("mixture", {})

    if not mixture_cfg:
        return {}

    informs = []
    for inform_cfg in mixture_cfg.get("informs", []):
        inform_cfg = dict(inform_cfg)
        max_samples = inform_cfg.get("max_samples", mixture_cfg.get("max_samples"))
        if max_samples is not None:
            max_samples = int(max_samples)
            if max_samples < 0:
                raise ValueError("max_samples must be >= 0")
            inform_cfg["max_samples"] = max_samples
        if inform_cfg.get("map_fn") is not None:
            map_fn = inform_cfg["map_fn"]
            callback = inform_cfg.get("format_callback")

            def format_row(row, _map=map_fn, _callback=callback):
                mapped = _map(row)
                return _callback(mapped) if _callback is not None else mapped

            inform_cfg["format_callback"] = format_row
        data_files, source_type = _resolve_inform_location(inform_cfg)

        if "pixel_field" in inform_cfg:
            image_size = inform_cfg.get("image_size")
            inform = VisualDatasetInform(
                name=inform_cfg.get("name"),
                type=source_type,
                data_files=data_files,
                dataset_split_name=inform_cfg.get("dataset_split_name", None),
                split=inform_cfg.get("split", "train"),
                pixel_field=inform_cfg.get("pixel_field", "images"),
                content_field=inform_cfg.get("content_field"),
                image_size=tuple(image_size) if image_size else None,
                num_rows=inform_cfg.get("num_rows"),
                filter_fn=inform_cfg.get("filter_fn"),
                max_samples=inform_cfg.get("max_samples"),
                format_callback=inform_cfg.get("format_callback"),
                format_fields=inform_cfg.get("format_fields"),
                preprocessing_fn=inform_cfg.get("preprocessing_fn"),
            )
        else:
            inform = TextDatasetInform(
                name=inform_cfg.get("name"),
                type=source_type,
                data_files=data_files,
                dataset_split_name=inform_cfg.get("dataset_split_name", None),
                split=inform_cfg.get("split", "train"),
                content_field=inform_cfg.get("content_field", "content"),
                additional_fields=inform_cfg.get("additional_fields"),
                num_rows=inform_cfg.get("num_rows"),
                filter_fn=inform_cfg.get("filter_fn"),
                max_samples=inform_cfg.get("max_samples"),
                format_callback=inform_cfg.get("format_callback"),
                format_fields=inform_cfg.get("format_fields"),
                preprocessing_fn=inform_cfg.get("preprocessing_fn"),
            )
        informs.append(inform)

    kwargs = dict(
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

    if "pack_tokens" in mixture_cfg:
        kwargs["pack_tokens"] = mixture_cfg["pack_tokens"]
    if "tokens_field_name" in mixture_cfg:
        kwargs["tokens_field_name"] = mixture_cfg["tokens_field_name"]
    if "pack_seq_length" in mixture_cfg:
        kwargs["pack_seq_length"] = mixture_cfg["pack_seq_length"]
    if "pack_eos_token_id" in mixture_cfg:
        kwargs["pack_eos_token_id"] = mixture_cfg["pack_eos_token_id"]
    if "pack_shuffle" in mixture_cfg:
        kwargs["pack_shuffle"] = mixture_cfg["pack_shuffle"]
    if "pack_shuffle_buffer_factor" in mixture_cfg:
        kwargs["pack_shuffle_buffer_factor"] = mixture_cfg["pack_shuffle_buffer_factor"]
    if "pack_tokenize_batch_size" in mixture_cfg:
        kwargs["pack_tokenize_batch_size"] = mixture_cfg["pack_tokenize_batch_size"]
    if "dask_storage_options" in mixture_cfg:
        kwargs["dask_storage_options"] = mixture_cfg["dask_storage_options"]

    if "pack_on_the_fly" in mixture_cfg:
        kwargs["pack_on_the_fly"] = mixture_cfg["pack_on_the_fly"]
    if "tokenize_callback" in mixture_cfg:
        kwargs["tokenize_callback"] = mixture_cfg["tokenize_callback"]

    if "block_mixture" in mixture_cfg:
        kwargs["block_mixture"] = mixture_cfg["block_mixture"]
    if "mixture_block_size" in mixture_cfg:
        kwargs["mixture_block_size"] = mixture_cfg["mixture_block_size"]
    if "stop_strategy" in mixture_cfg:
        kwargs["stop_strategy"] = mixture_cfg["stop_strategy"]
    names = [str(inform.name or inform.data_files or f"dataset_{i}") for i, inform in enumerate(informs)]
    weights = _mixture_weights(mixture_cfg, names)
    if weights is not None:
        kwargs["mixture_weights"] = weights

    return kwargs


def build_dataset(cfg_like: eLMConfig | Mapping[str, Any]) -> Dataset | IterableDataset | None:
    """Build a dataset from ELM configuration with data mixture.

    Creates a unified dataset from the mixture configuration using the
    DatasetMixture.build() method. This function supports all modern data
    loading features including token packing, block-deterministic mixing,
    streaming, and multiple data sources.

    The function uses DatasetMixture internally, which handles:
        - Loading from multiple data sources (JSON, Parquet, HuggingFace, etc.)
        - Mixing datasets with optional weights
        - Token packing for efficient training
        - Streaming for large datasets

    Args:
        cfg_like: ELM configuration dictionary or mapping containing a 'mixture'
            section with at least one inform configuration.

    Returns:
        The built dataset as either:
            - Dataset: If streaming=False
            - IterableDataset: If streaming=True
            - None: If no mixture configuration is present

    Example:
        >>> cfg = {
        ...     "mixture": {
        ...         "informs": [
        ...             {
        ...                 "type": "json",
        ...                 "data_files": "data.json",
        ...                 "content_field": "text"
        ...             }
        ...         ],
        ...         "streaming": True,
        ...         "block_mixture": True,
        ...         "pack_tokens": True,
        ...         "pack_seq_length": 2048
        ...     }
        ... }
        >>> dataset = build_dataset(cfg)
        >>> for batch in dataset:
        ...     process(batch)

    See Also:
        to_data_mixture_kwargs: For configuration processing details.
        build_sharded_source: For ShardedDataSource-based loading.
    """
    cfg = normalize(cfg_like)
    mixture_cfg = cfg.get("mixture", {})

    if not mixture_cfg or not mixture_cfg.get("informs"):
        return None

    from easydel.data import DatasetMixture

    mixture_kwargs = to_data_mixture_kwargs(cfg)
    mixture = DatasetMixture(**mixture_kwargs)
    return mixture.build()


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
    """Tokenize a dataset using the provided tokenizer.

    Applies tokenization to a HuggingFace Dataset or IterableDataset, converting
    text fields to token IDs. Supports both batched and single-example processing
    with configurable padding, truncation, and special token handling.

    The function handles both streaming and non-streaming datasets appropriately,
    using different map() parameters for each case.

    Args:
        dataset: HuggingFace Dataset or IterableDataset to tokenize.
        tokenizer: HuggingFace tokenizer instance (PreTrainedTokenizerBase).
        text_field: Name of the field containing text to tokenize.
            Defaults to "text".
        output_field: Name of the field for tokenized output (input_ids).
            Defaults to "tokens".
        max_length: Maximum sequence length after tokenization.
            Defaults to 2048.
        truncation: Whether to truncate sequences exceeding max_length.
            Defaults to True.
        padding: Padding strategy. Can be False (no padding), True (pad to
            max_length), or "max_length"/"longest". Defaults to False.
        add_special_tokens: Whether to add special tokens (BOS, EOS, etc.).
            Defaults to True.
        return_attention_mask: Whether to return attention masks.
            Defaults to True.
        num_proc: Number of processes for parallel tokenization.
            Only applies to non-streaming datasets. Defaults to None (single process).
        batched: Whether to process examples in batches. Defaults to True.
        batch_size: Batch size for batched processing. Defaults to 1000.
        remove_columns: List of column names to remove after tokenization.
            If None, removes all original columns. Defaults to None.
        keep_in_memory: Whether to keep the processed dataset in memory.
            Only applies to non-streaming datasets. Defaults to False.

    Returns:
        Tokenized dataset with token IDs in the output_field and optionally
        attention_mask field. Same type as input (Dataset or IterableDataset).

    Example:
        >>> from transformers import AutoTokenizer
        >>> from datasets import load_dataset
        >>> tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")
        >>> dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        >>> tokenized = tokenize_dataset(
        ...     dataset,
        ...     tokenizer,
        ...     text_field="text",
        ...     max_length=2048,
        ...     num_proc=4
        ... )
        >>> print(tokenized[0].keys())
        dict_keys(['tokens', 'attention_mask'])
    """
    from easydel.data.utils import is_streaming

    def tokenize_fn(examples):
        """Tokenize a batch (or single example) of raw text.

        Args:
            examples: A dict with at least ``text_field`` containing either a
                single string or a list of strings.

        Returns:
            dict: A dict containing the tokenized output under ``output_field``
            (and optionally ``"attention_mask"`` when ``return_attention_mask``
            is true).
        """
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
        if hasattr(dataset, "column_names"):
            remove_columns = dataset.column_names
        else:
            remove_columns = []

    if is_streaming(dataset):
        return dataset.map(
            tokenize_fn,
            batched=batched,
            remove_columns=remove_columns,
        )
    else:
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
    """Save a dataset to disk or HuggingFace Hub.

    Persists a HuggingFace Dataset to disk in various formats or pushes it to
    the HuggingFace Hub. Handles streaming datasets by materializing them first.
    Supports multiple output formats with configurable compression.

    Supported formats:
        - parquet: Columnar format, good for analytics (default)
        - arrow: Apache Arrow format, fast for HuggingFace operations
        - json/jsonl: JSON or JSON Lines format, human-readable

    Args:
        dataset: HuggingFace Dataset or IterableDataset to save. Streaming
            datasets will be materialized before saving.
        output_path: Path to save the dataset. A directory will be created.
        format: Output format - "parquet", "arrow", "json", or "jsonl".
            Defaults to "parquet".
        num_shards: Number of shards for arrow format. Defaults to None
            (auto-detect based on dataset size).
        compression: Compression algorithm for parquet format. Options include
            "snappy", "gzip", "lz4", "zstd", or None. Defaults to "snappy".
        max_shard_size: Maximum shard size for arrow format. Can be string
            like "500MB" or integer bytes. Defaults to "500MB".
        overwrite: Whether to overwrite existing files at output_path.
            Defaults to False.
        push_to_hub: Whether to push the dataset to HuggingFace Hub.
            Defaults to False.
        hub_repo_id: HuggingFace Hub repository ID (e.g., "username/dataset-name").
            Required if push_to_hub=True.
        hub_private: Whether to make the Hub repository private.
            Defaults to False.
        hub_token: HuggingFace API token for authentication. Uses cached
            token if None. Defaults to None.

    Returns:
        Path to the saved dataset directory, or Hub URL if pushed to Hub
        (e.g., "https://huggingface.co/datasets/username/dataset-name").

    Raises:
        FileExistsError: If output_path exists and overwrite=False.
        ValueError: If format is not supported or hub_repo_id is missing
            when push_to_hub=True.

    Example:
        >>> # Save locally
        >>> save_dataset(tokenized_dataset, "output/tokenized", format="parquet")
        'output/tokenized'
        >>> # Push to Hub
        >>> url = save_dataset(
        ...     tokenized_dataset,
        ...     "output/tokenized",
        ...     push_to_hub=True,
        ...     hub_repo_id="myuser/my-tokenized-dataset"
        ... )
        >>> print(url)
        'https://huggingface.co/datasets/myuser/my-tokenized-dataset'
    """
    from easydel.data.utils import is_streaming

    destination = ePath(output_path)
    if not overwrite and (destination.exists() or destination.is_dir()):
        raise FileExistsError(f"Output path '{output_path}' already exists. Set overwrite=True to replace.")

    if is_streaming(dataset):
        from datasets import Dataset  # pyright: ignore[reportMissingTypeStubs]

        dataset = Dataset.from_generator(lambda: (ex for ex in dataset))

    destination.mkdir(parents=True, exist_ok=True)

    import fsspec

    if format == "parquet":
        import pyarrow.parquet as pq

        # Write batches directly: some datasets versions hard-code compression
        # in to_parquet, conflicting with the documented compression override.
        with fsspec.open(str(destination / "data.parquet"), "wb") as stream:
            with pq.ParquetWriter(stream, schema=dataset.features.arrow_schema, compression=compression) as writer:
                for batch in dataset.with_format("arrow").iter(batch_size=10000):
                    writer.write_table(batch)
    elif format == "arrow":
        # HuggingFace requires these controls to be mutually exclusive. An
        # explicit shard count takes precedence over the default size policy.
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
        dataset.push_to_hub(
            repo_id=hub_repo_id,
            private=hub_private,
            token=hub_token,
        )
        return f"https://huggingface.co/datasets/{hub_repo_id}"

    return output_path


def build_tokenized_dataset(
    cfg_like: eLMConfig | Mapping[str, Any],
    save: bool = True,
) -> Dataset | IterableDataset | tuple[Dataset | IterableDataset, str]:
    """Build, tokenize, and optionally save a dataset from ELM configuration.

    This is the main entry point for the complete tokenization pipeline. It
    orchestrates the full workflow of loading datasets from the mixture
    configuration, applying tokenization with the specified tokenizer, and
    optionally persisting the results to disk or HuggingFace Hub.

    Pipeline steps:
        1. Load the dataset from mixture configuration
        2. Load the tokenizer (from config or model)
        3. Apply tokenization with configured parameters
        4. Optionally save to disk or push to Hub

    Args:
        cfg_like: ELM configuration dictionary or mapping containing:
            - model: Model configuration with name_or_path or tokenizer
            - mixture: Dataset mixture configuration with:
                - informs: List of dataset configurations
                - tokenization: Tokenization parameters (optional)
                - save: Save parameters (optional)
        save: Whether to save the tokenized dataset. If True and save config
            is present, the dataset will be saved. Defaults to True.

    Returns:
        If save=True and save config is present:
            Tuple of (tokenized_dataset, save_path)
        Otherwise:
            Just the tokenized_dataset

    Raises:
        ValueError: If mixture.informs is missing, tokenizer is not specified,
            or save.output_path is missing when save=True.

    Example:
        >>> cfg = {
        ...     "model": {"name_or_path": "meta-llama/Llama-2-7b-hf"},
        ...     "mixture": {
        ...         "informs": [
        ...             {"type": "json", "data_files": "data.json", "content_field": "text"}
        ...         ],
        ...         "streaming": False,  # Required for saving
        ...         "tokenization": {
        ...             "max_length": 2048,
        ...             "text_field": "text",
        ...             "output_field": "tokens",
        ...             "num_proc": 4
        ...         },
        ...         "save": {
        ...             "output_path": "tokenized_data",
        ...             "format": "parquet",
        ...             "push_to_hub": True,
        ...             "hub_repo_id": "myuser/tokenized-data"
        ...         }
        ...     }
        ... }
        >>> dataset, path = build_tokenized_dataset(cfg)

    Note:
        When save=True, streaming is automatically disabled to allow
        dataset persistence. The function will override the streaming
        setting in the configuration.

    See Also:
        build_dataset: For dataset loading without tokenization.
        tokenize_dataset: For tokenization details.
        save_dataset: For save format options.
    """

    cfg = normalize(cfg_like)
    mixture_cfg = cfg.get("mixture", {})

    if not mixture_cfg or not mixture_cfg.get("informs"):
        raise ValueError("mixture.informs is required for tokenization")

    tok_cfg = mixture_cfg.get("tokenization", {})
    save_cfg = mixture_cfg.get("save", {})

    tokenizer_path = tok_cfg.get("tokenizer")
    if tokenizer_path is None:
        model_cfg = cfg.get("model", {})
        tokenizer_path = model_cfg.get("tokenizer", model_cfg.get("name_or_path"))

    if not tokenizer_path:
        raise ValueError("Tokenizer not specified. Set mixture.tokenization.tokenizer or model.name_or_path")

    from easydel.utils.tokenizer_utils import load_tokenizer

    tokenizer = load_tokenizer(tokenizer_path)

    # Build dataset (ensure non-streaming for save)
    if save and mixture_cfg.get("streaming", True):
        # Override streaming for save operation
        cfg_copy = dict(cfg)
        cfg_copy["mixture"] = dict(mixture_cfg)
        cfg_copy["mixture"]["streaming"] = False
        dataset = build_dataset(cfg_copy)
    else:
        dataset = build_dataset(cfg)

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
    """Extract a meaningful dataset name from inform configuration.

    Analyzes the inform configuration to derive a human-readable dataset name
    for use in mixed dataset sources. Uses a priority-based approach to find
    the most meaningful identifier.

    Name extraction priority:
        1. Explicit 'name' field if provided
        2. HuggingFace repo name from 'data_files' (e.g., "LDJnr/Puffin" -> "Puffin")
        3. Cloud path meaningful segment (gs://, s3://, az://, hf://)
        4. File/directory name from local path
        5. Fallback to "dataset_{index}"

    Args:
        inform_cfg: Dataset inform configuration dictionary containing at least
            'data_files' or 'type' field.
        fallback_index: Index to use in fallback name when no meaningful name
            can be extracted. Defaults to 0.

    Returns:
        Extracted dataset name string suitable for use as a dictionary key
        or display name.

    Examples:
        >>> _extract_dataset_name({"data_files": "LDJnr/Puffin"})
        'Puffin'
        >>> _extract_dataset_name({"data_files": "gs://my-bucket/datasets/alpaca/*.parquet"})
        'alpaca'
        >>> _extract_dataset_name({"data_files": "s3://bucket/data/train.json"})
        'train'
        >>> _extract_dataset_name({"data_files": "/local/path/to/data.parquet"})
        'data'
        >>> _extract_dataset_name({"name": "my_dataset"})
        'my_dataset'
        >>> _extract_dataset_name({}, fallback_index=3)
        'dataset_3'
    """
    import os
    import re

    generic_names = {
        "data",
        "dataset",
        "datasets",
        "split",
        "splits",
        "train",
        "test",
        "val",
        "valid",
        "validation",
    }

    def _normalize_name(raw: str) -> str:
        """Strip glob characters and outer punctuation from a candidate name.

        Args:
            raw: Raw name fragment (possibly containing wildcard characters).

        Returns:
            str: Cleaned identifier with ``*``, ``?``, ``[]``, ``{}`` and
            outer ``._- `` chars removed.
        """
        cleaned = re.sub(r"[\*\?\[\]\{\}]", "", raw)
        cleaned = cleaned.strip().strip("._- ")
        return cleaned

    if inform_cfg.get("name"):
        return inform_cfg["name"]

    data_files = inform_cfg.get("data_files", "")
    candidate: str | None = None

    if not isinstance(data_files, str):
        if isinstance(data_files, list) and data_files:
            data_files = data_files[0]
        else:
            return f"dataset_{fallback_index}"

    data_files = data_files.strip()

    # Handle cloud storage paths (gs://, s3://, az://, hf://)
    cloud_match = re.match(r"^(gs|s3|az|gcs|https?|hf)://(.+)$", data_files, re.IGNORECASE)
    if cloud_match:
        path_part = cloud_match.group(2)
        # Remove bucket name for gs/s3/az, keep meaningful path
        # e.g., "my-bucket/datasets/alpaca/*.parquet" -> extract "alpaca"
        # e.g., "datasets/tatsu-lab/alpaca" -> extract "alpaca"
        parts = [p for p in path_part.split("/") if p and not p.startswith("*")]

        # Walk backwards to find a meaningful name (skip bucket, globs, extensions)
        for part in reversed(parts):
            if part.startswith("*."):
                continue
            clean = part.rstrip("*").rstrip("/")
            name, _ = os.path.splitext(clean)
            name = _normalize_name(name)
            # Skip if empty or looks like a bucket name (too generic)
            if name and name.lower() not in generic_names:
                return name
            if name:
                # Use it even if generic, but keep looking
                candidate = name

        # Use the last candidate found
        if candidate:
            return candidate

        # Fallback to last non-empty part
        if parts:
            name, _ = os.path.splitext(parts[-1].rstrip("*"))
            name = _normalize_name(name)
            if name:
                return name

    if "/" in data_files and not data_files.startswith(("/", ".", "~")):
        parts = data_files.split("/")
        if len(parts) == 2 and not any(
            p.endswith(
                (
                    ".json",
                    ".parquet",
                    ".arrow",
                    ".csv",
                    ".txt",
                    ".jsonl",
                )
            )
            for p in parts
        ):
            return parts[-1]

    clean_path = data_files.rstrip("*").rstrip("/")
    base_name = os.path.basename(clean_path)
    if base_name:
        name, _ = os.path.splitext(base_name)
        name = _normalize_name(name)
        if name:
            return name

    # Fallback
    return f"dataset_{fallback_index}"


PARQUET_ACCESS_MODES: tuple[str, ...] = ("stream", "random_access", "rowgroup_shuffle")


def _inform_or_mixture(inform_cfg: Mapping[str, Any], mixture_cfg: Mapping[str, Any], key: str, default: Any) -> Any:
    """Return ``inform_cfg[key]`` when set, else ``mixture_cfg[key]``, else ``default``."""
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
    """Build the parquet reader selected by ``parquet_access`` (per inform, else mixture-wide).

    * ``"stream"`` (default): :class:`ParquetShardedSource`, file order.
    * ``"rowgroup_shuffle"``: :class:`RowGroupShuffledParquetSource`, a seeded permutation over every
      ``(file, row_group)`` pair with within-group row shuffling; the seed is ``mixture.seed`` plus a stable
      hash of the inform name so informs do not share a permutation.
    * ``"random_access"``: :class:`ParquetRandomAccessSource` (row-level random access, exact O(log) seek).

    ``mixture.metadata_cache_dir`` enables durable footer / row-group sidecars; the sidecar writer is elected
    with ``jax.process_index()`` read once here, at build time.

    Raises:
        ValueError: On an unknown ``parquet_access`` value.
    """
    import zlib

    from easydel.data.sources import ParquetShardedSource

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
        from easydel.data.sources import ParquetRandomAccessSource

        return ParquetRandomAccessSource(files, **common)
    from easydel.data.sources import RowGroupShuffledParquetSource

    base_seed = int(mixture_cfg.get("seed", 42) or 0)
    name_key = str(inform_cfg.get("name") or inform_cfg.get("data_files") or "")
    return RowGroupShuffledParquetSource(
        files,
        seed=base_seed + zlib.crc32(name_key.encode("utf-8")) % 100_000,
        group_pool_size=int(_inform_or_mixture(inform_cfg, mixture_cfg, "group_pool_size", 1)),
        **common,
    )


def resolve_dataset_id_names(mixture_cfg: Mapping[str, Any], *, warn: bool = False) -> list[str]:
    """Ordered inform names, positionally aligned with the ``_dataset_id`` the builder stamps.

    Duplicate names are uniquified by position (``name-<i>``), exactly as :func:`build_sharded_source` names
    its sources, so index ``i`` of the result labels ``_dataset_id == i``.

    Args:
        mixture_cfg: The ``mixture`` block of an eLarge config.
        warn: Log the duplicate-name warning (the builder passes ``True`` once per build).

    Returns:
        list[str]: Names in inform order.
    """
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


def _create_source_from_inform(
    inform_cfg: Mapping[str, Any],
    mixture_cfg: Mapping[str, Any],
) -> "ShardedDataSource":
    """Create a ShardedDataSource from an inform configuration.

    Maps the inform configuration to the appropriate ShardedDataSource subclass
    based on the dataset type. Handles file expansion for glob patterns and
    automatic type inference from file extensions.

    Supported data source types:
        - json/jsonl: JSON or JSON Lines files
        - parquet: Apache Parquet files
        - arrow: Apache Arrow files
        - csv/tsv: CSV or TSV files
        - txt/text: Plain text files (one document per line)
        - huggingface/hf: HuggingFace datasets

    Args:
        inform_cfg: Dataset inform configuration dictionary containing:
            - data_files: Path, glob pattern, or HuggingFace dataset ID
            - type: Optional source type (inferred from extension if not provided)
            - split: Dataset split to use (default: "train")
            - dataset_split_name: HuggingFace subset/configuration name
            - streaming: Whether to use streaming (for HuggingFace)
        mixture_cfg: Parent mixture configuration dictionary for inheriting
            global settings like cache_dir and streaming defaults.

    Returns:
        ShardedDataSource: The created data source appropriate for the file type.
            One of: JsonShardedSource, ParquetShardedSource, ArrowShardedSource,
            CsvShardedSource, TextShardedSource, or HuggingFaceShardedSource.

    Raises:
        ValueError: If data_files is missing, no files match the pattern,
            or the dataset type is not supported.
        TypeError: If data_files is not a string for HuggingFace datasets.
        FileNotFoundError: If local files cannot be found (may fallback to
            HuggingFace if type not specified).

    Example:
        >>> inform = {"type": "parquet", "data_files": "data/*.parquet"}
        >>> mixture = {"cache_dir": "/tmp/cache"}
        >>> source = _create_source_from_inform(inform, mixture)
        >>> print(type(source).__name__)
        'ParquetShardedSource'
    """
    from easydel.data.core.config import DatasetConfig
    from easydel.data.sources import (
        ArrowShardedSource,
        HuggingFaceShardedSource,
        TextShardedSource,
        create_source,
        expand_data_files,
    )
    from easydel.data.transforms import LimitedShardedSource

    if not mixture_cfg.get("use_fast_loader", True):
        from easydel.data import DatasetMixture, HFDatasetShardedSource
        from easydel.data.sources import load_for_inform

        # max_samples caps the transformed stream below, not the raw reader.
        reader_inform = {key: value for key, value in inform_cfg.items() if key != "max_samples"}
        reader_mixture = {
            key: value for key, value in mixture_cfg.items() if key not in {"max_samples", "mixture_weights"}
        }
        single_cfg = {"model": {"name_or_path": ""}, "mixture": dict(reader_mixture, informs=[reader_inform])}
        mixture = DatasetMixture(**to_data_mixture_kwargs(single_cfg))
        return HFDatasetShardedSource(load_for_inform(mixture.informs[0], mixture))

    data_files, source_type_raw = _resolve_inform_location(inform_cfg)
    source_type_raw = source_type_raw or ""
    num_rows = inform_cfg.get("num_rows")
    if num_rows is not None:
        num_rows = int(num_rows)
        if num_rows < 0:
            raise ValueError("num_rows must be >= 0")

    source_type = source_type_raw.lower() if isinstance(source_type_raw, str) else str(source_type_raw).lower()
    split = inform_cfg.get("split", "train")
    dataset_split_name = inform_cfg.get("dataset_split_name")

    if source_type in ("huggingface", "hf"):
        if not isinstance(data_files, str):
            raise TypeError("mixture.informs[].data_files must be a string for HuggingFace datasets")
        streaming = inform_cfg.get("streaming")
        if streaming is None:
            streaming = mixture_cfg.get("streaming", True)
        source = HuggingFaceShardedSource(
            dataset_name=data_files,
            split=split,
            subset=dataset_split_name,
            streaming=streaming,
            cache_dir=mixture_cfg.get("cache_dir"),
        )
        return LimitedShardedSource(source, num_rows) if num_rows is not None else source

    try:
        files = expand_data_files(data_files)
    except FileNotFoundError:
        # Might be a HuggingFace dataset if type wasn't specified
        if isinstance(data_files, str) and not source_type:
            streaming = inform_cfg.get("streaming")
            if streaming is None:
                streaming = mixture_cfg.get("streaming", True)
            source = HuggingFaceShardedSource(
                dataset_name=data_files,
                split=split,
                subset=dataset_split_name,
                streaming=streaming,
                cache_dir=mixture_cfg.get("cache_dir"),
            )
            return LimitedShardedSource(source, num_rows) if num_rows is not None else source
        raise

    if not files:
        raise ValueError(f"No files found for pattern: {data_files}")

    # Preserve eLarge's projected Parquet reader for inferred columnar input;
    # delimiter/dialect inference for text formats belongs to create_source.
    if not source_type and files[0].lower().endswith(".parquet"):
        source_type = "parquet"

    def _projection_columns() -> list[str] | None:
        """Build the column projection list for columnar source readers.

        Collects ``content_field``, ``pixel_field``, ``additional_fields``,
        and ``format_fields`` keys from ``inform_cfg`` into a deduplicated
        ordered list suitable for pushing down to engines like Parquet.

        Returns:
            list[str] | None: Projected column names, or ``None`` when no
            columns were specified (caller should read all columns).
        """
        # Arbitrary callbacks can inspect any raw column (and maps can create
        # the configured content field), so projection is unsafe in that case.
        if any(inform_cfg.get(key) is not None for key in ("filter_fn", "map_fn", "format_callback")):
            return None
        columns: list[str] = []

        def add_column(value: Any) -> None:
            """Append *value* to ``columns`` if it is a fresh non-empty string.

            Args:
                value: Candidate column name; ignored unless it is a
                    non-empty ``str`` not already present in ``columns``.
            """
            if isinstance(value, str) and value and value not in columns:
                columns.append(value)

        add_column(inform_cfg.get("content_field"))
        add_column(inform_cfg.get("pixel_field"))
        for field in inform_cfg.get("additional_fields") or []:
            add_column(field)
        for field in (inform_cfg.get("format_fields") or {}).keys():
            add_column(field)
        return columns or None

    if not source_type or source_type in ("json", "jsonl", "csv", "tsv"):
        # The shared factory resolves JSON arrays versus JSON Lines and TSV
        # delimiters, including compressed filename suffixes and type inference.
        source = create_source(DatasetConfig(data_files=files, type=source_type or None))
    elif source_type == "parquet":
        source = _create_parquet_source(files, _projection_columns(), inform_cfg, mixture_cfg)
    elif source_type == "arrow":
        source = ArrowShardedSource(files)
    elif source_type in ("txt", "text"):
        source = TextShardedSource(files)
    else:
        raise ValueError(f"Unsupported dataset type: {source_type}")
    return LimitedShardedSource(source, num_rows) if num_rows is not None else source


def build_sharded_source(cfg_like: eLMConfig | Mapping[str, Any]) -> "ShardedDataSource | None":
    """Build a ShardedDataSource from ELM configuration.

    Creates a unified ShardedDataSource using the new streaming-first architecture
    for efficient data loading. This approach provides lazy transforms, efficient
    memory usage, and deterministic mixing for distributed training.

    The function supports:
        - Multiple data sources with automatic mixing
        - Field renaming via transforms
        - Format callbacks for custom preprocessing
        - Token packing for efficient sequence utilization
        - Block-deterministic mixing for reproducibility

    This is the recommended approach for large-scale training as it provides:
        - Memory-efficient streaming without loading full datasets
        - Shard-based parallelism for distributed data loading
        - Lazy transforms applied on-the-fly
        - Deterministic shuffling within and across shards

    Args:
        cfg_like: ELM configuration dictionary or mapping containing a 'mixture'
            section with dataset configurations. Key options include:
            - informs: List of dataset configurations
            - text_target_field: Target field name for text content
            - mixture_weights: Optional weights for mixing sources
            - mixture_block_size: Block size for deterministic mixing
            - pack_tokens: Whether to enable token packing
            - pack_seq_length: Target sequence length for packing

    Returns:
        ShardedDataSource if mixture is configured with at least one inform,
        None otherwise. The returned source may be:
            - A single source if only one inform
            - MixedShardedSource if multiple informs
            - PackedShardedSource wrapper if pack_tokens is enabled

    Example:
        >>> cfg = {
        ...     "mixture": {
        ...         "informs": [
        ...             {
        ...                 "type": "json",
        ...                 "data_files": "data.json",
        ...                 "content_field": "text"
        ...             },
        ...             {
        ...                 "type": "hf",
        ...                 "data_files": "tatsu-lab/alpaca",
        ...                 "content_field": "text"
        ...             }
        ...         ],
        ...         "use_sharded_source": True,
        ...         "mixture_weights": [0.7, 0.3],
        ...         "pack_tokens": True,
        ...         "pack_seq_length": 2048
        ...     }
        ... }
        >>> source = build_sharded_source(cfg)
        >>> for shard_name in source.shard_names[:2]:
        ...     for batch in source.open_shard(shard_name):
        ...         process(batch)

    See Also:
        build_dataset: For HuggingFace Dataset-based loading.
        _create_source_from_inform: For individual source creation.
    """
    from easydel.data.transforms import (
        LimitedShardedSource,
        MapTransform,
        MixedShardedSource,
        RenameFields,
    )
    from easydel.data.transforms.pack import PackedShardedSource

    cfg = normalize(cfg_like)
    mixture_cfg = cfg.get("mixture", {})

    if not mixture_cfg or not mixture_cfg.get("informs"):
        return None

    from easydel.data.transforms.field_ops import AddField
    from easydel.data.transforms.mixture import ASSISTANT_ONLY_FIELD, DATASET_ID_FIELD

    sources: dict[str, "ShardedDataSource"] = {}
    content_target = mixture_cfg.get("text_target_field", "text")
    informs = list(mixture_cfg.get("informs", []) or [])
    inform_names = resolve_dataset_id_names(mixture_cfg, warn=True)
    # Per-dataset assistant-only choice: when any inform (or the mixture) sets it, EVERY inform is stamped with
    # the tri-state (1 / 0 / -1 = inherit) so batch schemas stay uniform across sources.
    stamp_assistant_only = mixture_cfg.get("assistant_only") is not None or any(
        inform.get("assistant_only") is not None for inform in informs
    )
    attach_dataset_ids = bool(mixture_cfg.get("attach_dataset_ids", False))

    for i, inform_cfg in enumerate(informs):
        name = inform_names[i]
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

        # Apply format_callback if specified (custom transformation function)
        format_callback = inform_cfg.get("format_callback")
        if format_callback is not None:
            source = source.transform(MapTransform(format_callback))

        format_fields = inform_cfg.get("format_fields")
        if format_fields:
            source = source.transform(RenameFields(format_fields))

        content_field = inform_cfg.get("content_field", "content")
        if content_field != content_target:
            source = source.transform(RenameFields({content_field: content_target}))

        if stamp_assistant_only:
            choice = _inform_or_mixture(inform_cfg, mixture_cfg, "assistant_only", None)
            source = source.transform(AddField(ASSISTANT_ONLY_FIELD, -1 if choice is None else int(bool(choice))))
        if attach_dataset_ids:
            # Stamped per inform (not by the mixer) so a single-inform config is attributed too; the id is the
            # inform's position, matching `resolve_dataset_id_names`.
            source = source.transform(AddField(DATASET_ID_FIELD, int(i)))

        sources[name] = source

    reshuffle_on_restart = bool(mixture_cfg.get("reshuffle_on_restart", False))
    # reshuffle_on_restart is implemented by the mixer's per-epoch shard permutation, so a single-inform config
    # with the flag set still routes through a one-constituent MixedShardedSource.
    if len(sources) > 1 or reshuffle_on_restart:
        weights = _mixture_weights(mixture_cfg, list(sources))

        source = MixedShardedSource(
            sources=sources,
            weights=weights,
            block_size=mixture_cfg.get("mixture_block_size", 2048),
            seed=mixture_cfg.get("seed", 42),
            stop_strategy=mixture_cfg.get("stop_strategy", "restart"),
            reshuffle_on_restart=reshuffle_on_restart,
        )
    else:
        source = next(iter(sources.values()))

    # Globally shuffle the (still raw) row stream when a shuffle buffer is configured.
    # Runs after mixing — so rows from every source are both interleaved *and*
    # decorrelated from on-disk order — and before tokenization (applied later by the
    # trainer's preprocess transform), so the reservoir buffers small raw rows rather
    # than padded token arrays. `mixture.shuffle_buffer_size` (default 1000) controls
    # it; set it to 0/None to disable, or raise it (e.g. several x `mixture_block_size`)
    # for a stronger shuffle at higher host-memory cost.
    shuffle_buffer_size = mixture_cfg.get("shuffle_buffer_size")
    if shuffle_buffer_size and mixture_cfg.get("shuffle", True):
        source = source.shuffle(
            buffer_size=int(shuffle_buffer_size),
            seed=mixture_cfg.get("seed", 42),
        )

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
