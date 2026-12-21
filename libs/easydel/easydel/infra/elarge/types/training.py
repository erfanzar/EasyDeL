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

"""Dynamic trainer configuration schemas, defaults, and normalization for ELM.

Trainer TypedDict schemas (``BaseTrainerCfg``, ``*TrainerCfg``, ``TrainerConfig``)
and default tables (``BASE_TRAINER_DEFAULTS``, ``TRAINER_SPECIFIC_DEFAULTS``,
``_TRAINERS_WITH_COMPLETION_LENGTH``) are derived lazily from EasyDeL's registered
``TrainingArguments`` dataclasses so they never drift out of sync with trainer
configs.
"""

from __future__ import annotations

import dataclasses
import sys
import typing as tp
import warnings
from copy import deepcopy
from enum import Enum
from typing import TYPE_CHECKING, Any, TypedDict, cast

if TYPE_CHECKING:
    from easydel.infra.loss_utils import LossConfig as _RuntimeLossConfig  # noqa: F401

_TRAINER_TYPE_ALIASES: dict[str, str] = {
    "nash_md": "nash-md",
    "agent-flow": "agent_flow",
    "agentic_moshpit": "agentic-moshpit",
    "async-grpo": "async_grpo",
    "compaction-rl": "compaction_rl",
    "compaction_reinforcement_learning": "compaction_rl",
    "dppo-trainer": "dppo",
    "gspo-token": "gspo_token",
    "grpo-replay-buffer": "grpo_with_replay_buffer",
    "grpo-with-replay-buffer": "grpo_with_replay_buffer",
    "grpo_replay_buffer": "grpo_with_replay_buffer",
    "grpo_replay_buffer_trainer": "grpo_with_replay_buffer",
    "nemo-gym": "nemo_gym",
    "online-dpo": "online_dpo",
    "reinforce++": "reinforce_plus_plus",
    "rlvr_trainer": "rlvr",
    "self_distillation": "sdft",
    "single-rollout-asynchronous-optimization": "sao",
    "single_rollout_asynchronous_optimization": "sao",
    "spec": "speculative_decoding",
    "spec-decoding": "speculative_decoding",
    "spec_decoding": "speculative_decoding",
    "speculative-decoding": "speculative_decoding",
}

# Raw eLarge trainer keys consumed by eLargeModel.build_trainer and stripped before
# constructing TrainingArguments (except environment keys declared by the args class).
ELARGE_ONLY_TRAINER_KEYS: tuple[str, ...] = (
    "bucket_configs",
    "bucket_rule",
    "bucket_datasets",
    "environment",
    "prime_hub_envs",
    "environment_backend",
    "environment_endpoints",
)

ELARGE_ENVIRONMENT_TRAINER_KEYS: frozenset[str] = frozenset(
    {"environment", "prime_hub_envs", "environment_backend", "environment_endpoints"}
)

_BASE_ELARGE_OVERRIDES: dict[str, Any] = {
    "max_length": 4096,
    "environment": None,
    "prime_hub_envs": None,
    "environment_backend": "kiri",
    "environment_endpoints": None,
    "bucket_configs": None,
    "bucket_rule": None,
    "bucket_datasets": None,
}

_RL_SAMPLING_DEFAULTS: dict[str, Any] = {"top_p": 0.95, "top_k": 50, "temperature": 0.7}
_SCORED_SAMPLING_DEFAULTS: dict[str, Any] = {"top_p": 1.0, "top_k": 0, "temperature": 1.0}

# Intentional eLarge-specific default overrides over raw TrainingArguments dataclass defaults.
_ELARGE_TRAINER_OVERRIDES: dict[str, dict[str, Any]] = {
    **{
        name: dict(_RL_SAMPLING_DEFAULTS)
        for name in (
            "grpo",
            "async_grpo",
            "gdpo",
            "gfpo",
            "gmpo",
            "grpo_with_replay_buffer",
            "gspo",
            "gspo_token",
            "minillm",
            "nemo_gym",
            "papo",
            "rloo",
            "ssd",
        )
    },
    **{name: dict(_SCORED_SAMPLING_DEFAULTS) for name in ("sdpo", "sdft")},
    "agentic-moshpit": {**_RL_SAMPLING_DEFAULTS, "max_completion_length": 1024},
    "bco": {"learning_rate": 1e-6},
    "compaction_rl": {"top_k": 50, "num_generations": 1},
    "cpo": {"learning_rate": 1e-6},
    "dppo": {**_RL_SAMPLING_DEFAULTS, "loss_type": "dppo"},
    "embedding": {"learning_rate": 2e-5, "remove_unused_columns": False},
    "kto": {"learning_rate": 1e-6},
    "nash-md": {**_SCORED_SAMPLING_DEFAULTS, "mixture_coef": 0.5},
    "on_policy_distillation": {"alpha": 0.9},
    "ppo": {"top_k": 50},
    "reinforce_plus_plus": {**_RL_SAMPLING_DEFAULTS, "trainer_prefix": "ReinforcePlusPlus"},
    "rlvr": {
        **_RL_SAMPLING_DEFAULTS,
        "max_prompt_length": 1024,
        "max_completion_length": 2048,
        "num_return_sequences": 8,
    },
    "sao": {"top_k": 50, "num_generations": 1},
    "sparse_distillation": {"alpha": 0.9},
    "speculative_decoding": {
        "target_output_hidden_states": True,
        "pass_target_outputs": True,
        "disable_dropout": True,
        "metrics_to_show_in_rich_pbar": [
            "loss",
            "draft_accept_rate",
            "tau_probabilistic",
            "deepspec_block_ce_loss",
            "deepspec_block_l1_loss",
        ],
    },
    "tpo": {"reference_free": True},
    "vapo": {"top_k": 50},
    "xpo": {**_RL_SAMPLING_DEFAULTS, "alpha": 1e-5},
}

# Exported *TrainerCfg TypedDict names mapped to canonical trainer-arguments registry keys.
_TRAINER_CFG_SPECS: dict[str, str] = {
    "AgenticMoshPitTrainerCfg": "agentic-moshpit",
    "AsyncGRPOTrainerCfg": "async_grpo",
    "BCOTrainerCfg": "bco",
    "CompactionRLTrainerCfg": "compaction_rl",
    "CPOTrainerCfg": "cpo",
    "DistillationTrainerCfg": "distillation",
    "DPOTrainerCfg": "dpo",
    "DPPOTrainerCfg": "dppo",
    "EmbeddingTrainerCfg": "embedding",
    "GFPOTrainerCfg": "gfpo",
    "GKDTrainerCfg": "gkd",
    "GOLDTrainerCfg": "gold",
    "GRPOTrainerCfg": "grpo",
    "GRPOWithReplayBufferTrainerCfg": "grpo_with_replay_buffer",
    "GSPOTokenTrainerCfg": "gspo_token",
    "GSPOTrainerCfg": "gspo",
    "KTOTrainerCfg": "kto",
    "MiniLLMTrainerCfg": "minillm",
    "NashMDTrainerCfg": "nash-md",
    "NeMoGymTrainerCfg": "nemo_gym",
    "OnlineDPOTrainerCfg": "online_dpo",
    "OnPolicyDistillationTrainerCfg": "on_policy_distillation",
    "ORPOTrainerCfg": "orpo",
    "PAPOTrainerCfg": "papo",
    "PPOTrainerCfg": "ppo",
    "PRMTrainerCfg": "prm",
    "RewardTrainerCfg": "reward",
    "RLOOTrainerCfg": "rloo",
    "RLVRTrainerCfg": "rlvr",
    "SAOTrainerCfg": "sao",
    "SDFTTrainerCfg": "sdft",
    "SDPOTrainerCfg": "sdpo",
    "SeqKDTrainerCfg": "seq_kd",
    "SFTTrainerCfg": "sft",
    "SparseDistillationTrainerCfg": "sparse_distillation",
    "SpeculativeDecodingTrainerCfg": "speculative_decoding",
    "SSDTrainerCfg": "ssd",
    "TPOTrainerCfg": "tpo",
    "XPOTrainerCfg": "xpo",
}

_LAZY_EXPORTS: frozenset[str] = frozenset(
    {
        "BASE_TRAINER_DEFAULTS",
        "BaseTrainerCfg",
        "LossConfig",
        "OnlineActorCriticTrainerCfg",
        "TRAINER_SPECIFIC_DEFAULTS",
        "TrainerConfig",
        "_TRAINERS_WITH_COMPLETION_LENGTH",
        *_TRAINER_CFG_SPECS,
    }
)

_INITIALIZED = False
_INITIALIZING = False


def _normalize_trainer_type(trainer_type: str) -> str:
    """Normalize trainer type string to canonical lowercase form with aliases resolved.

    Args:
        trainer_type: Raw trainer type identifier (case-insensitive).

    Returns:
        Canonical lowercase trainer type key.
    """
    normalized = trainer_type.lower()
    return _TRAINER_TYPE_ALIASES.get(normalized, normalized)


def _normalize_default_value(value: Any) -> Any:
    """Convert dataclass default objects into JSON/YAML-safe primitives accepted by ``TrainingArguments``."""
    if isinstance(value, Enum):
        return _normalize_default_value(value.value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {k: _normalize_default_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalize_default_value(v) for v in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        to_dict = getattr(value, "to_dict", None)
        raw = to_dict() if callable(to_dict) else dataclasses.asdict(value)
        return _normalize_default_value(raw)
    if type(value).__name__ in {"PartitionSpec", "P"} and type(value).__module__.startswith("jax"):
        return [_normalize_default_value(item) for item in value]
    if isinstance(value, tuple):
        return [_normalize_default_value(v) for v in value]
    return value


def _extract_dataclass_defaults(dc_cls: type) -> dict[str, Any]:
    """Extract public ``init=True`` dataclass field defaults from *dc_cls* as JSON/YAML-safe values."""
    defaults: dict[str, Any] = {}
    for field_obj in dataclasses.fields(dc_cls):
        if field_obj.name.startswith("_") or not field_obj.init:
            continue
        if field_obj.default is not dataclasses.MISSING:
            defaults[field_obj.name] = _normalize_default_value(field_obj.default)
        elif field_obj.default_factory is not dataclasses.MISSING:
            defaults[field_obj.name] = _normalize_default_value(field_obj.default_factory())
    return defaults


def _resolve_base_annotations(base: type, cache: dict[type, dict[str, Any]]) -> dict[str, Any]:
    """Resolve annotations declared directly on *base* in its own module namespace."""
    cached = cache.get(base)
    if cached is not None:
        return cached
    own = base.__dict__.get("__annotations__")
    if not own:
        cache[base] = {}
        return {}
    mod = sys.modules.get(base.__module__)
    globalns = vars(mod) if mod is not None else {}
    resolved: dict[str, Any] = {}
    for key, value in own.items():
        if key.startswith("_"):
            continue
        if isinstance(value, str):
            try:
                resolved[key] = eval(value, globalns, {})
            except Exception:
                resolved[key] = Any
        else:
            resolved[key] = value
    cache[base] = resolved
    return resolved


def _collect_dataclass_annotations(
    dc_cls: type,
    *,
    cache: dict[type, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Collect resolved public dataclass field annotations across ``dc_cls.__mro__``."""
    ann_cache = cache if cache is not None else {}
    raw_ann: dict[str, Any] = {}
    for base in reversed(dc_cls.__mro__):
        raw_ann.update(_resolve_base_annotations(base, ann_cache))
    return {
        field_obj.name: raw_ann.get(field_obj.name, Any)
        for field_obj in dataclasses.fields(dc_cls)
        if not field_obj.name.startswith("_")
    }


def _make_typed_dict(
    name: str,
    dc_cls: type,
    *,
    extra: dict[str, Any] | None = None,
    doc: str | None = None,
    ann_cache: dict[type, dict[str, Any]] | None = None,
) -> type:
    """Construct a ``total=False`` ``TypedDict`` dynamically from a dataclass."""
    fields_map = _collect_dataclass_annotations(dc_cls, cache=ann_cache)
    if extra:
        fields_map.update(extra)
    td = TypedDict(name, fields_map, total=False)  # type: ignore[misc]
    td.__module__ = __name__
    if doc:
        td.__doc__ = doc
    return td


def _ensure_initialized() -> None:
    """Lazily introspect registered trainer dataclasses to populate schemas and defaults."""
    global _INITIALIZED, _INITIALIZING
    if _INITIALIZED or _INITIALIZING:
        return
    _INITIALIZING = True
    try:
        import easydel.trainers  # noqa: F401
        from easydel.infra.loss_utils import LossConfig as RuntimeLossConfig
        from easydel.trainers.training_configurations import TrainingArguments
        from easydel.utils import Registry

        ns = globals()
        ann_cache: dict[type, dict[str, Any]] = {}
        base_extra: dict[str, Any] = {
            "trainer_type": str,
            "max_sequence_length": int | None,
            **dict.fromkeys(ELARGE_ONLY_TRAINER_KEYS, Any),
        }

        ns["LossConfig"] = _make_typed_dict(
            "LossConfig",
            RuntimeLossConfig,
            doc="TypedDict view of ``easydel.infra.loss_utils.LossConfig``.",
            ann_cache=ann_cache,
        )
        ns["BaseTrainerCfg"] = _make_typed_dict(
            "BaseTrainerCfg",
            TrainingArguments,
            extra=base_extra,
            doc="Base configuration TypedDict covering all ``TrainingArguments`` fields plus eLarge keys.",
            ann_cache=ann_cache,
        )

        raw_base_defaults = _extract_dataclass_defaults(TrainingArguments)
        base_defaults: dict[str, Any] = {
            **{k: v for k, v in raw_base_defaults.items() if not (k == "metrics_to_show_in_rich_pbar" and v is None)},
            **_BASE_ELARGE_OVERRIDES,
        }
        ns["BASE_TRAINER_DEFAULTS"] = base_defaults

        args_registry: dict[str, type] = Registry._registry.get("trainer-arguments", {})
        canonical_classes: dict[str, type] = {}
        for raw_name, cls in sorted(args_registry.items()):
            canonical = _normalize_trainer_type(raw_name)
            canonical_classes.setdefault(canonical, cls)

        specific_defaults: dict[str, Any] = {}
        completion_trainers: set[str] = set()
        unified_fields: dict[str, Any] = dict(ns["BaseTrainerCfg"].__annotations__)

        for canonical, args_cls in canonical_classes.items():
            if canonical == "base" or not dataclasses.is_dataclass(args_cls):
                continue
            cls_defaults = _extract_dataclass_defaults(args_cls)
            diff = {
                key: value
                for key, value in cls_defaults.items()
                if key not in raw_base_defaults or raw_base_defaults[key] != value
            }
            overrides = _ELARGE_TRAINER_OVERRIDES.get(canonical)
            if overrides:
                diff.update({key: value for key, value in overrides.items() if key in cls_defaults})
            if (
                cls_defaults.get("max_length") is None
                and cls_defaults.get("max_prompt_length") is not None
                and (cls_defaults.get("max_completion_length") is not None or "response_length" in cls_defaults)
                and "max_length" not in diff
            ):
                # Prompt+completion RL/rollout trainers derive ``max_length = max_prompt_length + max_completion_length``
                # in ``__post_init__`` when ``max_length`` is omitted. Keeping ``None`` prevents base ``max_length=4096``
                # from silently inflating/shrinking ``max_completion_length`` or crashing on longer budgets.
                diff["max_length"] = None
            specific_defaults[canonical] = diff

            if "max_completion_length" in cls_defaults and cls_defaults.get("max_prompt_length") is not None:
                completion_trainers.add(canonical)

            unified_fields.update(_collect_dataclass_annotations(args_cls, cache=ann_cache))

        ns["TRAINER_SPECIFIC_DEFAULTS"] = specific_defaults
        ns["_TRAINERS_WITH_COMPLETION_LENGTH"] = frozenset(completion_trainers)

        for cfg_name, trainer_key in _TRAINER_CFG_SPECS.items():
            args_cls = canonical_classes.get(trainer_key, TrainingArguments)
            ns[cfg_name] = _make_typed_dict(
                cfg_name,
                args_cls,
                extra=base_extra,
                doc=f"eLarge config TypedDict for ``{trainer_key}`` ({args_cls.__name__}).",
                ann_cache=ann_cache,
            )

        sao_cls = canonical_classes.get("sao", TrainingArguments)
        oac_cls = sao_cls.__bases__[0] if sao_cls is not TrainingArguments else TrainingArguments
        ns["OnlineActorCriticTrainerCfg"] = _make_typed_dict(
            "OnlineActorCriticTrainerCfg",
            oac_cls,
            extra=base_extra,
            doc="eLarge config TypedDict for online actor-critic trainers (SAO/CompactionRL).",
            ann_cache=ann_cache,
        )

        trainer_cfg = TypedDict("TrainerConfig", unified_fields, total=False)  # type: ignore[misc]
        trainer_cfg.__module__ = __name__
        trainer_cfg.__doc__ = "Unified TypedDict combining fields from all registered EasyDeL trainers."
        ns["TrainerConfig"] = trainer_cfg

        root_mod = sys.modules.get("easydel.infra.elarge.types.root")
        if root_mod is not None:
            root_mod.TrainerConfig = trainer_cfg

        _INITIALIZED = True
    finally:
        _INITIALIZING = False


def register_trainer_defaults(trainer_type: str, defaults: dict[str, Any]) -> None:
    """Register or replace trainer-specific default overrides for *trainer_type*.

    Args:
        trainer_type: Trainer type identifier (normalized and alias-resolved).
        defaults: Mapping of trainer-specific defaults overriding ``BASE_TRAINER_DEFAULTS``.
    """
    _ensure_initialized()
    globals()["TRAINER_SPECIFIC_DEFAULTS"][_normalize_trainer_type(trainer_type)] = defaults


def get_trainer_defaults(trainer_type: str) -> dict[str, Any]:
    """Return an independent merged defaults dict (``BASE_TRAINER_DEFAULTS`` + trainer-specific).

    Args:
        trainer_type: Trainer type identifier (case-insensitive, alias-aware).

    Returns:
        Cloned dictionary of merged defaults for *trainer_type*.
    """
    from ..processing import clone_config

    _ensure_initialized()
    canonical = _normalize_trainer_type(trainer_type)
    defaults = dict(globals()["BASE_TRAINER_DEFAULTS"])
    specific = globals()["TRAINER_SPECIFIC_DEFAULTS"].get(canonical)
    if specific:
        defaults.update(specific)
    return clone_config(defaults)


def normalize_trainer_config(config: dict[str, Any]) -> dict[str, Any]:
    """Normalize a raw trainer config dict, applying defaults and derived fields.

    Deep-copies *config*, resolves ``trainer_type`` aliases, migrates deprecated
    ``max_sequence_length`` to ``max_length``, applies base + trainer-specific defaults,
    auto-computes ``max_completion_length`` and ``eval_batch_size`` when omitted, and
    coerces dict ``loss_config`` entries to :class:`~easydel.infra.loss_utils.LossConfig`.

    Args:
        config: Raw trainer configuration mapping.

    Returns:
        Normalized trainer configuration dictionary.
    """
    _ensure_initialized()
    config = deepcopy(config)
    user_keys = set(config)
    trainer_type = _normalize_trainer_type(config.get("trainer_type", "sft"))

    if "max_sequence_length" in config and "max_length" not in config:
        warnings.warn(
            "`max_sequence_length` is deprecated; use `max_length` instead.",
            FutureWarning,
            stacklevel=2,
        )
        config["max_length"] = config.pop("max_sequence_length")
        user_keys.add("max_length")
    elif (
        "max_sequence_length" in config
        and "max_length" in config
        and config["max_sequence_length"] != config["max_length"]
    ):
        warnings.warn(
            "Both `max_length` and `max_sequence_length` are set; ignoring `max_sequence_length`.",
            FutureWarning,
            stacklevel=2,
        )
        config.pop("max_sequence_length", None)

    if trainer_type == "ssd":
        unsupported = {"distillation_type", "max_feedback_length"} & config.keys()
        if unsupported:
            raise ValueError(f"SSD uses completion cross-entropy and does not support {sorted(unsupported)}.")
    if trainer_type == "gdpo" and "multi_objective_aggregation" in config:
        agg = str(config["multi_objective_aggregation"]).strip().lower()
        if agg not in {"normalize_then_sum", "sum_then_normalize"}:
            raise ValueError(
                "multi_objective_aggregation must be 'normalize_then_sum' or 'sum_then_normalize', "
                f"got {config['multi_objective_aggregation']!r}."
            )
        config["multi_objective_aggregation"] = agg
        decouple = agg == "normalize_then_sum"
        if config.setdefault("decouple_reward_normalization", decouple) != decouple:
            raise ValueError("Conflicting multi_objective_aggregation and decouple_reward_normalization.")
    if trainer_type in {"ssd", "sao", "compaction_rl"}:
        for count in ("num_generations", "num_return_sequences"):
            if config.get(count) not in (None, 1):
                raise ValueError(f"{trainer_type} requires {count}=1.")

    for key, value in get_trainer_defaults(trainer_type).items():
        config.setdefault(key, value)

    config["trainer_type"] = trainer_type

    if (
        "max_completion_length" not in user_keys
        and config.get("max_completion_length") is None
        and trainer_type in globals()["_TRAINERS_WITH_COMPLETION_LENGTH"]
        and config.get("max_length") is not None
        and config.get("max_prompt_length") is not None
        and config["max_length"] > config["max_prompt_length"]
    ):
        config["max_completion_length"] = config["max_length"] - config["max_prompt_length"]

    if "eval_batch_size" not in user_keys and config.get("eval_batch_size") is None:
        config["eval_batch_size"] = config.get("total_batch_size", 32)

    if isinstance(config.get("loss_config"), dict):
        from easydel.infra.loss_utils import LossConfig as RuntimeLossConfig

        config["loss_config"] = RuntimeLossConfig(**config["loss_config"])

    return cast(dict[str, Any], config)


def get_trainer_class(trainer_type: str):
    """Look up the registered trainer class for *trainer_type*.

    Args:
        trainer_type: Trainer type identifier (case-insensitive, alias-aware).

    Returns:
        Registered trainer class.

    Raises:
        KeyError: If *trainer_type* is not registered.
    """
    import easydel.trainers  # noqa: F401
    from easydel.utils import Registry

    return Registry.get_or_raise("trainer", _normalize_trainer_type(trainer_type))


def get_training_arguments_class(trainer_type: str):
    """Look up the registered ``TrainingArguments`` subclass for *trainer_type*.

    Args:
        trainer_type: Trainer type identifier (case-insensitive, alias-aware).

    Returns:
        Registered ``TrainingArguments`` subclass.

    Raises:
        KeyError: If *trainer_type* is not registered.
    """
    import easydel.trainers  # noqa: F401
    from easydel.utils import Registry

    return Registry.get_or_raise("trainer-arguments", _normalize_trainer_type(trainer_type))


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        _ensure_initialized()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LAZY_EXPORTS)


if tp.TYPE_CHECKING:
    BASE_TRAINER_DEFAULTS: dict[str, Any]
    TRAINER_SPECIFIC_DEFAULTS: dict[str, dict[str, Any]]
    _TRAINERS_WITH_COMPLETION_LENGTH: frozenset[str]
    LossConfig = dict[str, Any]
    BaseTrainerCfg = dict[str, Any]
    OnlineActorCriticTrainerCfg = dict[str, Any]
    TrainerConfig = dict[str, Any]
    AgenticMoshPitTrainerCfg = dict[str, Any]
    AsyncGRPOTrainerCfg = dict[str, Any]
    BCOTrainerCfg = dict[str, Any]
    CompactionRLTrainerCfg = dict[str, Any]
    CPOTrainerCfg = dict[str, Any]
    DistillationTrainerCfg = dict[str, Any]
    DPOTrainerCfg = dict[str, Any]
    DPPOTrainerCfg = dict[str, Any]
    EmbeddingTrainerCfg = dict[str, Any]
    GFPOTrainerCfg = dict[str, Any]
    GKDTrainerCfg = dict[str, Any]
    GOLDTrainerCfg = dict[str, Any]
    GRPOTrainerCfg = dict[str, Any]
    GRPOWithReplayBufferTrainerCfg = dict[str, Any]
    GSPOTokenTrainerCfg = dict[str, Any]
    GSPOTrainerCfg = dict[str, Any]
    KTOTrainerCfg = dict[str, Any]
    MiniLLMTrainerCfg = dict[str, Any]
    NashMDTrainerCfg = dict[str, Any]
    NeMoGymTrainerCfg = dict[str, Any]
    OnlineDPOTrainerCfg = dict[str, Any]
    OnPolicyDistillationTrainerCfg = dict[str, Any]
    ORPOTrainerCfg = dict[str, Any]
    PAPOTrainerCfg = dict[str, Any]
    PPOTrainerCfg = dict[str, Any]
    PRMTrainerCfg = dict[str, Any]
    RewardTrainerCfg = dict[str, Any]
    RLOOTrainerCfg = dict[str, Any]
    RLVRTrainerCfg = dict[str, Any]
    SAOTrainerCfg = dict[str, Any]
    SDFTTrainerCfg = dict[str, Any]
    SDPOTrainerCfg = dict[str, Any]
    SeqKDTrainerCfg = dict[str, Any]
    SFTTrainerCfg = dict[str, Any]
    SparseDistillationTrainerCfg = dict[str, Any]
    SpeculativeDecodingTrainerCfg = dict[str, Any]
    SSDTrainerCfg = dict[str, Any]
    TPOTrainerCfg = dict[str, Any]
    XPOTrainerCfg = dict[str, Any]
