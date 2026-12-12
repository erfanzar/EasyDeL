# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""EasyDeL trainer knowledge for the fleet assistant.

The data is static: ``easydel_trainers.json`` is generated from the EasyDeL
trainer config sources by ``scripts/generate_easydel_catalog.py`` (pure ``ast``,
no EasyDeL/JAX import), and ``easydel_essentials.json`` is hand-curated. Both
ship as package data and are read with :mod:`importlib.resources`, so the
control plane never needs EasyDeL installed.

The four public functions map 1:1 onto assistant tools:

* :func:`list_trainers` -> ``list_easydel_trainers``
* :func:`describe_trainer` -> ``describe_easydel_trainer``
* :func:`validate_trainer_arguments` -> ``validate_easydel_arguments``
* :func:`render_launch` -> the ``easydel_trainer`` / ``trainer_arguments`` part of ``draft_workload``

Launches target the eLarge YAML runner shipped inside EasyDeL,
``python -m easydel.scripts.elarge --config FILE`` (``easydel/scripts/elarge.py``),
which builds an ``eLargeModel`` from the YAML and runs its ``actions``.
"""

from __future__ import annotations

import copy
import difflib
import hashlib
import json
import math
import re
import shlex
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from importlib import resources
from typing import Any, Generic, NamedTuple, TypeVar

import yaml

from eyvan.assistant_knowledge.runtime import (
    ELARGE_MODULE,
    SUPPORTED_EXTRA_ELARGE_ARGS,
    TORCH_CPU_VERSION,
    EasyDeLSetup,
    build_easydel_setup,
    render_elarge_workflow,
    render_launcher_python,
    requirement_name,
    resolve_git_ref,
    torch_cpu_requirements,
)
from eyvan.assistant_knowledge.security import (
    DEFAULT_ALLOWED_GIT_HOSTS,
    scan_workflow_secrets,
    validate_git_ref,
    validate_git_repository_url,
    validate_hook_entrypoint,
    validate_python_import,
)
from eyvan.domain.accelerators import parse_tpu_accelerator_type
from eyvan.domain.sizing import (
    DEFAULT_HEADROOM,
    TPU_HBM_GIB,
    TPU_SUFFIX_UNITS_PER_CHIP,
    SizingRequest,
    shape_from_parameter_count,
    size_job,
)

__all__ = [
    "DEFAULT_ALLOWED_GIT_HOSTS",
    "DEFAULT_MAX_CHARS",
    "DEFAULT_SHARDING",
    "ELARGE_MODULE",
    "SUPPORTED_EXTRA_ELARGE_ARGS",
    "TORCH_CPU_VERSION",
    "EasyDeLSetup",
    "UnknownTrainerError",
    "build_easydel_setup",
    "catalog_info",
    "catalog_sha256",
    "clear_catalog_cache",
    "describe_trainer",
    "get_full_catalog",
    "get_trainer_schema",
    "is_catalog_loaded",
    "list_trainers",
    "render_elarge_workflow",
    "render_launch",
    "render_launcher_python",
    "requirement_name",
    "resolve_git_ref",
    "resolve_trainer_id",
    "scan_workflow_secrets",
    "torch_cpu_requirements",
    "validate_elarge_document",
    "validate_git_ref",
    "validate_git_repository_url",
    "validate_hook_entrypoint",
    "validate_python_import",
    "validate_trainer_arguments",
]

CATALOG_RESOURCE = "easydel_trainers.json"
SCHEMA_RESOURCE = "easydel_elarge_schema.json"
ESSENTIALS_RESOURCE = "easydel_essentials.json"
#: Upper bound on the serialized size of :func:`describe_trainer` output (an LLM tool result).
DEFAULT_MAX_CHARS = 12_000
_MIN_MAX_CHARS = 2_000
_MAX_MAX_CHARS = 60_000
_HELP_CHARS = 300
_TYPE_CHARS = 120
_MAX_CHOICES = 24
_MAX_CONSTRAINTS = 10
DEFAULT_CONFIG_PATH = "easydel-launch.yaml"
#: Mesh used by EasyDeL's eLarge defaults (6-axis): FSDP over every chip.
DEFAULT_SHARDING: dict[str, Any] = {
    "axis_dims": [1, 1, -1, 1, 1, 1],
    "axis_names": ["pp", "dp", "fsdp", "ep", "tp", "sp"],
    "auto_shard_model": True,
}
_HEREDOC = "EASYDEL_ELARGE_CONFIG_EOF"
_AUX_ROLES = ("reference_model", "reward_model", "teacher_model", "target_model")


# eLarge ``build_trainer`` (easydel/infra/elarge/model.py) raises without these inputs.
# Keyed by eLarge trainer_type. Reward: GRPO family, online_dpo, sdpo, compaction_rl/sao,
# ppo, xpo/nash-md raise "requires `reward_model` (config key) or `reward_funcs`".
_REQUIRES_REWARD = frozenset(
    {
        "async_grpo",
        "compaction_rl",
        "dppo",
        "gfpo",
        "grpo",
        "grpo_with_replay_buffer",
        "gspo",
        "gspo_token",
        "nash-md",
        "online_dpo",
        "papo",
        "ppo",
        "rloo",
        "sao",
        "sdpo",
        "xpo",
    }
)
_REQUIRES_TARGET = frozenset({"speculative_decoding"})
#: Trainers whose required inputs cannot be expressed in YAML at all.
_YAML_UNSUPPORTED = {
    "agentic-moshpit": "eLarge requires a Python `env_factory` callable for agentic-moshpit; YAML cannot provide it.",
}
#: TRL / Hugging Face spellings users reach for, mapped to the EasyDeL field name.
_COMMON_RENAMES = {
    "batch_size": "total_batch_size",
    "per_device_train_batch_size": "total_batch_size",
    "train_batch_size": "total_batch_size",
    "lr": "learning_rate",
    "epochs": "num_train_epochs",
    "num_epochs": "num_train_epochs",
    "max_steps": "max_training_steps",
    "output_dir": "save_directory",
    "lr_scheduler_type": "scheduler",
    "lr_scheduler": "scheduler",
    "max_seq_length": "max_length",
    "max_seq_len": "max_length",
    "warmup_ratio": "warmup_steps",
    "logging_steps": "log_steps",
    "eval_steps": "evaluation_steps",
    "max_grad_norm": "clip_grad",
    "report_to": "use_wandb",
    "optim": "optimizer",
}


class UnknownTrainerError(ValueError):
    """The trainer id is not in the EasyDeL catalog."""

    def __init__(self, trainer_id: object, suggestions: Sequence[str]) -> None:
        self.trainer_id = trainer_id
        self.suggestions = list(suggestions)
        hint = f"; did you mean {', '.join(self.suggestions)}?" if self.suggestions else ""
        super().__init__(f"unknown EasyDeL trainer {trainer_id!r}{hint}")


# --------------------------------------------------------------------------- data


_CacheT = TypeVar("_CacheT")
_DEFAULT_CATALOG_CACHE_TTL_S = 600.0


class _LazyCacheInfo(NamedTuple):
    hits: int
    misses: int
    maxsize: int
    currsize: int


class _LazyValue(Generic[_CacheT]):
    """Thread-safe lazy loader with bounded idle TTL so 648 KB catalogs never load at import time."""

    def __init__(self, loader: Callable[[], _CacheT], *, ttl_s: float = _DEFAULT_CATALOG_CACHE_TTL_S) -> None:
        self._loader = loader
        self._ttl_s = float(ttl_s)
        self._lock = threading.RLock()
        self._loaded = False
        self._value: Any = None
        self._expires_at = 0.0
        self._hits = 0
        self._misses = 0

    @property
    def loaded(self) -> bool:
        with self._lock:
            if self._loaded and self._ttl_s > 0 and time.monotonic() >= self._expires_at:
                self._loaded = False
                self._value = None
                self._expires_at = 0.0
            return self._loaded

    def __call__(self) -> _CacheT:
        now = time.monotonic()
        with self._lock:
            if self._loaded and (self._ttl_s <= 0 or now < self._expires_at):
                self._hits += 1
                return self._value
            value = self._loader()
            self._value = value
            self._loaded = True
            self._expires_at = (now + self._ttl_s) if self._ttl_s > 0 else 0.0
            self._misses += 1
            return value

    def cache_clear(self) -> None:
        with self._lock:
            self._loaded = False
            self._value = None
            self._expires_at = 0.0

    def cache_info(self) -> _LazyCacheInfo:
        with self._lock:
            currsize = 1 if self.loaded else 0
            return _LazyCacheInfo(hits=self._hits, misses=self._misses, maxsize=1, currsize=currsize)


def _load(name: str) -> dict[str, Any]:
    data = json.loads(resources.files(__name__).joinpath(name).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise RuntimeError(f"{name} must hold a JSON object")
    return data


_catalog: _LazyValue[dict[str, Any]] = _LazyValue(lambda: _load(CATALOG_RESOURCE))
_essentials: _LazyValue[dict[str, Any]] = _LazyValue(lambda: _load(ESSENTIALS_RESOURCE))


def _build_alias_map() -> dict[str, str]:
    trainers: dict[str, Any] = _catalog()["trainers"]
    mapping: dict[str, str] = {}
    for alias, canonical in _catalog().get("elarge", {}).get("trainer_type_aliases", {}).items():
        if canonical in trainers:
            mapping[alias.lower()] = canonical
    for trainer_id, info in trainers.items():
        for alias in info.get("aliases", []):
            mapping[alias.lower()] = trainer_id
    return mapping


_alias_map: _LazyValue[dict[str, str]] = _LazyValue(_build_alias_map)


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False))


def resolve_trainer_id(trainer_id: str) -> str:
    """Return the canonical catalog id for ``trainer_id`` (case, ``-``/``_`` and alias tolerant).

    Raises:
        UnknownTrainerError: No trainer matches; ``suggestions`` holds close ids.
    """

    trainers: dict[str, Any] = _catalog()["trainers"]
    if not isinstance(trainer_id, str) or not trainer_id.strip():
        raise UnknownTrainerError(trainer_id, [])
    raw = trainer_id.strip()
    key = raw.lower()
    aliases = _alias_map()
    for candidate in (raw, key, key.replace("-", "_"), key.replace("_", "-")):
        if candidate in trainers:
            return candidate
        if candidate in aliases:
            return aliases[candidate]
    pool = sorted(set(trainers) | set(aliases))
    suggestions: list[str] = []
    for match in difflib.get_close_matches(key, pool, n=4, cutoff=0.5):
        resolved = match if match in trainers else aliases[match]
        if resolved not in suggestions:
            suggestions.append(resolved)
    raise UnknownTrainerError(trainer_id, suggestions[:3])


def _resolved_fields(trainer_id: str) -> dict[str, tuple[dict[str, Any], str]]:
    """``name -> (field entry, declaring class)``; derived declarations override base ones."""

    catalog = _catalog()
    resolved: dict[str, tuple[dict[str, Any], str]] = {}
    for cls in reversed(catalog["trainers"][trainer_id]["mro"]):
        for name, entry in catalog["classes"][cls]["fields"].items():
            resolved[name] = (entry, cls)
    return resolved


def _elarge_defaults(trainer_id: str) -> dict[str, Any]:
    elarge = _catalog().get("elarge", {})
    etype = _catalog()["trainers"][trainer_id]["elarge_trainer_type"]
    defaults = dict(elarge.get("base_defaults", {}))
    defaults.update(elarge.get("trainer_defaults", {}).get(etype, {}))
    return defaults


def _essential_spec(trainer_id: str) -> dict[str, Any]:
    """Merge the curated common and trainer-specific essentials (fields, one_of, launch inputs)."""

    essentials = _essentials()
    common = essentials.get("common", {})
    specific = essentials.get("trainers", {}).get(trainer_id, {})
    fields = dict(common.get("fields", {}))
    fields.update(specific.get("fields", {}))
    names = _resolved_fields(trainer_id)
    fields = {name: why for name, why in fields.items() if name in names}
    one_of = [copy.deepcopy(group) for group in [*common.get("one_of", []), *specific.get("one_of", [])]]
    return {"fields": fields, "one_of": one_of, "launch": dict(common.get("launch", {}))}


def _launch_inputs(trainer_id: str) -> dict[str, dict[str, Any]]:
    """Auxiliary models (``<role>_model`` blocks) the trainer uses, with whether eLarge needs them."""

    etype = _catalog()["trainers"][trainer_id]["elarge_trainer_type"]
    curated = _essentials().get("trainers", {}).get(trainer_id, {}).get("launch_inputs", {})
    inputs = {role: {"required": bool(spec["required"]), "why": spec["why"]} for role, spec in curated.items()}
    if etype in _REQUIRES_REWARD:
        inputs.setdefault("reward_model", {"why": "eLarge build_trainer raises without a reward model."})
        inputs["reward_model"]["required"] = True
    if etype in _REQUIRES_TARGET:
        inputs.setdefault("target_model", {"why": "eLarge build_trainer raises without a target model."})
        inputs["target_model"]["required"] = True
    return inputs


def catalog_info() -> dict[str, Any]:
    """Catalog provenance plus the essentials every trainer shares (training length, model, data, mesh)."""

    catalog = _catalog()
    common = _essentials().get("common", {})
    return {
        "easydel_revision": catalog.get("easydel_revision"),
        "generated_by": catalog.get("generated_by"),
        "trainer_count": len(catalog["trainers"]),
        "launcher": f"python -m {ELARGE_MODULE} --config <file.yaml>",
        "common_essential": {
            "fields": dict(common.get("fields", {})),
            "one_of": copy.deepcopy(common.get("one_of", [])),
            "launch": dict(common.get("launch", {})),
        },
    }


# --------------------------------------------------------------------------- list / describe


def list_trainers() -> list[dict[str, Any]]:
    """Every EasyDeL trainer: id, config class, one-line summary and its trainer-specific essentials.

    Essentials shared by all trainers (learning rate, batch size, length, checkpointing,
    model, dataset, sharding) are in :func:`catalog_info` and in every
    :func:`describe_trainer` result, so they are not repeated per entry here.
    """

    catalog = _catalog()
    curated = _essentials().get("trainers", {})
    out: list[dict[str, Any]] = []
    for trainer_id in sorted(catalog["trainers"]):
        info = catalog["trainers"][trainer_id]
        entry: dict[str, Any] = {
            "id": trainer_id,
            "class": info["class"],
            "summary": info.get("summary") or "",
            "essential": sorted(curated.get(trainer_id, {}).get("fields", {})),
        }
        if info.get("aliases"):
            entry["aliases"] = list(info["aliases"])
        if info["elarge_trainer_type"] != trainer_id:
            entry["elarge_trainer_type"] = info["elarge_trainer_type"]
        required = sorted(role for role, spec in _launch_inputs(trainer_id).items() if spec["required"])
        if required:
            entry["requires"] = required
        if info["elarge_trainer_type"] in _YAML_UNSUPPORTED:
            entry["yaml_launch"] = False
        out.append(entry)
    return out


def _compact_field(
    name: str,
    entry: dict[str, Any],
    owner: str,
    own_class: str,
    why: str | None,
    elarge_defaults: Mapping[str, Any],
) -> dict[str, Any]:
    out: dict[str, Any] = {"name": name, "type": _clip(entry["type"], _TYPE_CHARS)}
    if "default" in entry:
        default = entry["default"]
        if _size(default) > 200:
            out["default_expr"] = _clip(json.dumps(default, ensure_ascii=False), 120)
        else:
            out["default"] = copy.deepcopy(default)
    elif "default_expr" in entry:
        out["default_expr"] = _clip(entry["default_expr"], 120)
    elif "default_factory" in entry:
        out["default_factory"] = _clip(entry["default_factory"], 120)
    if name in elarge_defaults and ("default" not in entry or elarge_defaults[name] != entry["default"]):
        value = elarge_defaults[name]
        if _size(value) <= 200:
            out["elarge_default"] = copy.deepcopy(value)
    if entry.get("required"):
        out["required"] = True
    if entry.get("init_only"):
        out["init_only"] = True
    help_text = entry.get("help") or entry.get("doc")
    if help_text:
        out["help"] = _clip(help_text, _HELP_CHARS)
    choices = entry.get("choices")
    if choices:
        out["choices"] = copy.deepcopy(choices[:_MAX_CHOICES])
        if len(choices) > _MAX_CHOICES:
            out["choices_omitted"] = len(choices) - _MAX_CHOICES
        if entry.get("choices_allow_list"):
            out["choices_allow_list"] = True
    if owner != own_class:
        out["inherited_from"] = owner
    if why:
        out["essential"] = why
    return out


def _matches(terms: Sequence[str], name: str, entry: Mapping[str, Any]) -> bool:
    haystack = " ".join(
        [name, name.replace("_", " "), str(entry.get("help") or ""), str(entry.get("doc") or "")]
    ).lower()
    # Any term: an LLM asks for several fields at once ("beta loss_type"), and
    # requiring every term in one field returned nothing for that.
    return any(term in haystack for term in terms)


def describe_trainer(
    trainer_id: str,
    *,
    include_inherited: bool = True,
    query: str | None = None,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> dict[str, Any]:
    """Describe a trainer's arguments compactly enough for an LLM tool result.

    Args:
        trainer_id: Catalog id or alias (``"dpo"``, ``"DPO"``, ``"nash_md"``, ``"spec"``).
        include_inherited: Include fields declared by base classes (``TrainingArguments`` etc.).
        query: Whitespace-separated terms; a field is kept when any term occurs in its
            name (``_`` read as a space) or help/doc text. Case-insensitive.
        max_chars: Bound on the JSON size of the result (clamped to 2,000..60,000).

    Returns:
        Header (trainer, class, module, summary, mro, revision, essentials, launch inputs)
        plus ``fields``: essentials first, then the trainer's own fields, then inherited ones.
        Fields that do not fit in detail are listed by name in ``more_fields``; ``truncated``
        and ``note`` say so and how to narrow with ``query``.

    Raises:
        UnknownTrainerError: ``trainer_id`` is not in the catalog.
    """

    budget = max(_MIN_MAX_CHARS, min(int(max_chars), _MAX_MAX_CHARS))
    tid = resolve_trainer_id(trainer_id)
    catalog = _catalog()
    info = catalog["trainers"][tid]
    own_class = info["class"]
    spec = _essential_spec(tid)
    essential_fields: dict[str, str] = spec["fields"]
    elarge_defaults = _elarge_defaults(tid)
    terms = query.lower().split() if query else []

    fields = _resolved_fields(tid)
    selected = [
        (name, entry, owner)
        for name, (entry, owner) in fields.items()
        if (include_inherited or owner == own_class) and (not terms or _matches(terms, name, entry))
    ]
    selected.sort(key=lambda item: (item[0] not in essential_fields, item[2] != own_class, item[0]))

    result: dict[str, Any] = {
        "trainer": tid,
        "class": own_class,
        "module": info["module"],
        "summary": info.get("summary") or "",
        "mro": list(info["mro"]),
        "elarge_trainer_type": info["elarge_trainer_type"],
        "easydel_revision": catalog.get("easydel_revision"),
        "essential": [{"field": name, "why": why} for name, why in essential_fields.items()],
        "essential_one_of": spec["one_of"],
        "launch_inputs": {**{key: {"required": True, "why": why} for key, why in spec["launch"].items()}},
        "total_fields": len(fields),
        "matched_fields": len(selected),
        "fields": [],
    }
    for role, role_spec in _launch_inputs(tid).items():
        result["launch_inputs"][role] = dict(role_spec)
    if query:
        result["query"] = query
    if info["elarge_trainer_type"] in _YAML_UNSUPPORTED:
        result["yaml_launch"] = _YAML_UNSUPPORTED[info["elarge_trainer_type"]]
    if any("elarge_default" in _compact_field(n, e, o, own_class, None, elarge_defaults) for n, e, o in selected):
        result["defaults_note"] = (
            "`elarge_default` is the value the eLarge YAML runner applies when the key is omitted; "
            "it overrides the dataclass `default`."
        )

    reserve = 600  # note + truncation flags
    size = _size(result) + reserve
    remaining = list(selected)
    detailed_budget = budget - min(3_000, 24 * len(selected)) if len(selected) > 12 else budget
    while remaining:
        name, entry, owner = remaining[0]
        compact = _compact_field(name, entry, owner, own_class, essential_fields.get(name), elarge_defaults)
        cost = _size(compact) + 2
        if size + cost > detailed_budget and result["fields"]:
            break
        result["fields"].append(compact)
        size += cost
        remaining.pop(0)
    more: list[str] = []
    omitted = 0
    for name, _entry, _owner in remaining:
        cost = len(name) + 4
        if size + cost <= budget:
            more.append(name)
            size += cost
        else:
            omitted += 1
    if more:
        result["more_fields"] = more
    result["shown_fields"] = len(result["fields"])
    result["truncated"] = bool(remaining)
    if remaining:
        result["note"] = (
            f"{len(result['fields'])} of {len(selected)} matching fields shown in detail; "
            f"{len(more)} more listed by name in more_fields"
            + (f" and {omitted} omitted" if omitted else "")
            + ". Call again with query=<field name or topic> for their docs and defaults."
        )
    while _size(result) > budget and result.get("more_fields"):
        result["more_fields"].pop()
    return result


# --------------------------------------------------------------------------- validate


def _kind(value: Any) -> str:
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list | tuple):
        return "list"
    if isinstance(value, Mapping):
        return "dict"
    return type(value).__name__


def _has_nonfinite(value: Any) -> bool:
    """Whether a value is, or contains, a NaN or infinite float."""

    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, list | tuple):
        return any(_has_nonfinite(item) for item in value)
    if isinstance(value, Mapping):
        return any(_has_nonfinite(item) for item in value.values())
    return False


def _choices_for(trainer_id: str, name: str, entry: Mapping[str, Any]) -> tuple[list[Any], bool] | None:
    if entry.get("choices"):
        return list(entry["choices"]), bool(entry.get("choices_allow_list"))
    classes = _catalog()["classes"]
    for cls in _catalog()["trainers"][trainer_id]["mro"]:
        validated = classes[cls].get("validated_choices", {})
        if name in validated:
            return list(validated[name]), "list" in entry.get("accepts", [])
    return None


def _suggest(name: str, names: Sequence[str]) -> str | None:
    renamed = _COMMON_RENAMES.get(name.lower())
    if renamed in names:
        return renamed
    lowered = {candidate.lower(): candidate for candidate in names}
    if name.lower() in lowered:
        return lowered[name.lower()]
    match = difflib.get_close_matches(name, list(names), n=1, cutoff=0.6)
    if match:
        return match[0]
    containing = [candidate for candidate in names if name.lower() in candidate.lower()]
    return min(containing, key=len) if len(name) >= 4 and containing else None


def validate_trainer_arguments(trainer_id: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Check proposed trainer arguments against the catalog before drafting a job.

    Returns:
        ``ok`` (True only when there are no unknown names, invalid choices, type warnings
        or missing essentials), ``unknown`` names with ``suggestions`` (closest real field),
        ``missing_essential`` (``{"field", "why"}`` or ``{"any_of", "why"}`` the assistant
        must ask about), ``type_warnings``, ``invalid_choices``, plus ``constraints``
        (``__post_init__`` checks touching the given fields), ``launch_inputs_to_confirm``
        and ``notes``.

    Raises:
        UnknownTrainerError: ``trainer_id`` is not in the catalog.
        TypeError: ``arguments`` is not a mapping.
    """

    tid = resolve_trainer_id(trainer_id)
    if not isinstance(arguments, Mapping):
        raise TypeError("arguments must be a mapping of EasyDeL field name to value")
    fields = _resolved_fields(tid)
    names = sorted(fields)
    unknown: list[str] = []
    suggestions: dict[str, str] = {}
    type_warnings: list[dict[str, Any]] = []
    invalid_choices: list[dict[str, Any]] = []
    notes: list[str] = []
    info = _catalog()["trainers"][tid]

    for key in sorted(str(k) for k in arguments):
        value = arguments[key]
        if key == "trainer_type":
            notes.append("trainer_type is set from the trainer id; drop it from the arguments.")
            continue
        if key not in fields:
            unknown.append(key)
            suggestion = _suggest(key, names)
            if suggestion:
                suggestions[key] = suggestion
            continue
        entry = fields[key][0]
        kind = _kind(value)
        if _has_nonfinite(value):
            # YAML writes these as .nan/.inf and EasyDeL accepts them, so a NaN
            # learning rate would otherwise become a "runnable" job that trains garbage.
            type_warnings.append(
                {"field": key, "value_type": "non-finite number", "expected": entry.get("type"), "accepts": ["finite"]}
            )
            continue
        accepts = entry.get("accepts")
        if accepts is not None and kind not in accepts:
            type_warnings.append({"field": key, "value_type": kind, "expected": entry["type"], "accepts": accepts})
            continue
        choice_spec = _choices_for(tid, key, entry)
        if choice_spec is None:
            continue
        choices, allow_list = choice_spec
        choice_kinds = {_kind(choice) for choice in choices}
        values: list[Any]
        if kind == "list" and allow_list:
            values = list(value)
        elif kind in choice_kinds:
            values = [value]
        else:
            values = []
        bad = [item for item in values if _kind(item) in choice_kinds and item not in choices]
        if bad:
            record: dict[str, Any] = {"field": key, "value": copy.deepcopy(value), "allowed": list(choices)}
            close = [
                match
                for item in bad
                if isinstance(item, str)
                for match in difflib.get_close_matches(item, [str(c) for c in choices], n=1, cutoff=0.5)
            ]
            if close:
                record["did_you_mean"] = close
            invalid_choices.append(record)

    spec = _essential_spec(tid)
    missing: list[dict[str, Any]] = [
        {"field": name, "why": why} for name, why in spec["fields"].items() if name not in arguments
    ]
    for group in spec["one_of"]:
        group_fields = [name for name in group.get("fields", []) if name in fields]
        if group_fields and not any(name in arguments for name in group_fields):
            missing.append({"any_of": group_fields, "why": group.get("why", "")})

    constraints: list[dict[str, Any]] = []
    classes = _catalog()["classes"]
    given = set(arguments)
    for cls in info["mro"]:
        for check in classes[cls].get("checks", []):
            if given.intersection(check["fields"]) and len(constraints) < _MAX_CONSTRAINTS:
                constraints.append({"if": check["if"], "message": check.get("message"), "declared_in": cls})

    launch = [{"input": key, "required": True, "why": why} for key, why in spec["launch"].items()]
    launch += [{"input": role, **role_spec} for role, role_spec in _launch_inputs(tid).items()]
    if unknown:
        notes.append(
            "The eLarge runner silently drops trainer keys that are not config fields, so unknown names "
            "would never raise at launch: fix or remove them."
        )
    if info["elarge_trainer_type"] in _YAML_UNSUPPORTED:
        notes.append(_YAML_UNSUPPORTED[info["elarge_trainer_type"]])

    return {
        "ok": not (unknown or type_warnings or invalid_choices or missing),
        "trainer": tid,
        "unknown": unknown,
        "suggestions": suggestions,
        "missing_essential": missing,
        "type_warnings": type_warnings,
        "invalid_choices": invalid_choices,
        "constraints": constraints,
        "launch_inputs_to_confirm": launch,
        "notes": notes,
    }


# --------------------------------------------------------------------------- render


_FILE_TYPES = (
    (".jsonl", "json"),
    (".json", "json"),
    (".parquet", "parquet"),
    (".csv", "csv"),
    (".tsv", "tsv"),
    (".arrow", "arrow"),
    (".txt", "text"),
)


def _dataset_inform(
    dataset: str | Mapping[str, Any],
    *,
    split: str,
    dataset_type: str | None,
    subset: str | None,
    content_field: str | None,
    assumptions: list[str],
) -> dict[str, Any]:
    if isinstance(dataset, Mapping):
        return dict(dataset)
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("dataset must be a dataset id, a file path/glob, or an eLarge mixture inform mapping")
    location = dataset.strip()
    source_type = dataset_type
    if source_type is None:
        lowered = location.lower().rstrip("*/")
        source_type = next((kind for suffix, kind in _FILE_TYPES if lowered.endswith(suffix)), None)
        if source_type is None and ("*" in location or "://" in location or location.startswith(("/", ".", "~"))):
            assumptions.append(f"dataset {location!r} has no recognised file suffix; set dataset_type explicitly.")
        elif source_type is None:
            source_type = "huggingface"
            assumptions.append(f"dataset {location!r} treated as a Hugging Face Hub dataset id.")
    inform: dict[str, Any] = {}
    if source_type is not None:
        inform["type"] = source_type
    inform["data_files"] = location
    if source_type in ("huggingface", "hf"):
        inform["split"] = split
        if subset:
            inform["dataset_split_name"] = subset
    if content_field:
        inform["content_field"] = content_field
    return inform


def _model_block(value: str | Mapping[str, Any], *, role: str) -> dict[str, Any]:
    if isinstance(value, Mapping):
        block = dict(value)
        if not block.get("name_or_path"):
            raise ValueError(f"{role} needs name_or_path")
        return block
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{role} must be a model id/path or a model mapping")
    return {"name_or_path": value.strip()}


def _sharding_problems(sharding: Mapping[str, Any], num_devices: int | None) -> list[str]:
    dims = sharding.get("axis_dims")
    axis_names = sharding.get("axis_names")
    if not isinstance(dims, list | tuple) or not all(isinstance(d, int) and not isinstance(d, bool) for d in dims):
        return ["sharding.axis_dims must be a list of integers"]
    problems: list[str] = []
    if isinstance(axis_names, list | tuple) and len(axis_names) != len(dims):
        problems.append("sharding.axis_dims and axis_names must have the same length")
    if sum(1 for d in dims if d == -1) > 1:
        problems.append("sharding.axis_dims may contain at most one -1")
    if any(d == 0 or d < -1 for d in dims):
        problems.append("sharding.axis_dims entries must be positive or -1")
    if num_devices is not None and not problems:
        fixed = 1
        for d in dims:
            if d != -1:
                fixed *= d
        if -1 in dims and num_devices % fixed:
            problems.append(f"{num_devices} devices are not divisible by the fixed mesh product {fixed}")
        elif -1 not in dims and fixed != num_devices:
            problems.append(f"mesh product {fixed} does not equal the {num_devices} devices")
    return problems


def render_launch(
    trainer_id: str,
    arguments: Mapping[str, Any],
    *,
    model: str | Mapping[str, Any],
    dataset: str | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    dataset_split: str = "train",
    dataset_type: str | None = None,
    dataset_subset: str | None = None,
    content_field: str | None = None,
    tokenizer: str | None = None,
    reference_model: str | Mapping[str, Any] | None = None,
    reward_model: str | Mapping[str, Any] | None = None,
    teacher_model: str | Mapping[str, Any] | None = None,
    target_model: str | Mapping[str, Any] | None = None,
    sharding: Mapping[str, Any] | None = None,
    num_devices: int | None = None,
    dtype: str = "bfloat16",
    config_path: str = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """Render a runnable eLarge launch: YAML config, command line and a self-contained shell script.

    The command is ``python -m easydel.scripts.elarge --config <config_path>``; the YAML holds
    ``model``, auxiliary ``<role>_model`` blocks, ``loader``, ``sharding``, ``trainer``
    (``trainer_type`` + arguments), ``mixture`` and ``actions: [validate, train]``.

    Returns:
        ``runnable`` (False when the arguments fail validation errors, a required auxiliary
        model is missing, the mesh is inconsistent or the trainer cannot launch from YAML),
        ``blocking`` reasons, ``command``, ``argv``, ``config_path``, ``config_yaml``,
        ``config`` (the same data as a dict), ``script`` (writes the YAML then runs the
        command), ``dry_run_command``, ``validation`` (see :func:`validate_trainer_arguments`)
        and ``assumptions``.

    Raises:
        UnknownTrainerError: ``trainer_id`` is not in the catalog.
        ValueError: ``model``/``dataset`` are malformed or arguments are not JSON/YAML data.
    """

    tid = resolve_trainer_id(trainer_id)
    info = _catalog()["trainers"][tid]
    etype = info["elarge_trainer_type"]
    try:
        trainer_args = json.loads(json.dumps(dict(arguments)))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"trainer arguments must be JSON-compatible data: {exc}") from exc
    validation = validate_trainer_arguments(tid, trainer_args)
    assumptions: list[str] = [
        f"Entry point: python -m {ELARGE_MODULE} (EasyDeL easydel/scripts/elarge.py, YAML runner for eLargeModel).",
        "EasyDeL, its dependencies and PyYAML must be installed on the worker.",
    ]
    blocking: list[str] = []

    model_block = _model_block(model, role="model")
    model_block.setdefault("tokenizer", tokenizer or model_block["name_or_path"])
    if etype == "reward" and "task" not in model_block:
        model_block["task"] = "sequence-classification"
        model_block.setdefault("extra_kwargs", {"num_labels": 1})
        assumptions.append("reward trainer: model loaded as sequence-classification with num_labels=1.")

    config: dict[str, Any] = {"model": model_block}
    aux_values = {
        "reference_model": reference_model,
        "reward_model": reward_model,
        "teacher_model": teacher_model,
        "target_model": target_model,
    }
    launch_inputs = _launch_inputs(tid)
    for role in _AUX_ROLES:
        value = aux_values[role]
        if value is None:
            spec = launch_inputs.get(role)
            if spec and spec.get("required"):
                blocking.append(f"{role} is required for {tid}: {spec['why']}")
            continue
        block = _model_block(value, role=role)
        if role == "reward_model" and not isinstance(value, Mapping):
            block.update({"task": "sequence-classification", "extra_kwargs": {"num_labels": 1}})
            assumptions.append("reward_model loaded as a sequence-classification head with num_labels=1.")
        if role not in launch_inputs:
            assumptions.append(f"{role} given, but {tid} is not known to use it; eLarge may ignore it.")
        config[role] = block
    if "reference_model" in launch_inputs and reference_model is None:
        assumptions.append("No reference_model: the trainer uses a frozen copy of the starting model.")

    config["loader"] = {"dtype": dtype, "param_dtype": dtype}
    if sharding is None:
        mesh: dict[str, Any] = copy.deepcopy(DEFAULT_SHARDING)
        assumptions.append("sharding not given: default mesh pp=1, dp=1, fsdp=-1 (all chips), ep=tp=sp=1.")
    else:
        mesh = json.loads(json.dumps(dict(sharding)))
        if "axis_names" not in mesh:
            dims = mesh.get("axis_dims")
            if isinstance(dims, list) and len(dims) == 5:
                mesh["axis_names"] = ["dp", "fsdp", "ep", "tp", "sp"]
            else:
                mesh["axis_names"] = list(DEFAULT_SHARDING["axis_names"])
        mesh.setdefault("auto_shard_model", True)
    blocking.extend(_sharding_problems(mesh, num_devices))
    config["sharding"] = mesh

    config["trainer"] = {"trainer_type": etype, **{k: v for k, v in trainer_args.items() if k != "trainer_type"}}
    if isinstance(dataset, Mapping) or isinstance(dataset, str):
        informs = [
            _dataset_inform(
                dataset,
                split=dataset_split,
                dataset_type=dataset_type,
                subset=dataset_subset,
                content_field=content_field,
                assumptions=assumptions,
            )
        ]
    elif isinstance(dataset, Sequence) and dataset and all(isinstance(item, Mapping) for item in dataset):
        informs = [dict(item) for item in dataset if isinstance(item, Mapping)]
    else:
        raise ValueError("dataset must be a dataset id, a file path/glob, or eLarge mixture inform mapping(s)")
    config["mixture"] = {"informs": json.loads(json.dumps(informs))}
    config["actions"] = ["validate", "train"]

    if etype in _YAML_UNSUPPORTED:
        blocking.append(_YAML_UNSUPPORTED[etype])
    if validation["unknown"]:
        blocking.append(f"unknown trainer arguments (eLarge would silently drop them): {validation['unknown']}")
    if validation["invalid_choices"]:
        blocking.append(f"invalid choices for {[item['field'] for item in validation['invalid_choices']]}")
    if validation["type_warnings"]:
        blocking.append(f"wrong value types for {[item['field'] for item in validation['type_warnings']]}")
    if "save_directory" not in trainer_args:
        assumptions.append("save_directory not set: checkpoints go to the relative EasyDeL-Checkpoints directory.")
    # eLarge loads Hugging Face checkpoints through EasyDeL's torch bridge; a
    # job without torch dies before its first step ("install torch first").
    dependencies = torch_cpu_requirements()
    assumptions.append(
        f"Hugging Face checkpoints load through torch: the draft declares the CPU-only torch {TORCH_CPU_VERSION} "
        "wheel for the worker's Python (no CUDA libraries); a torch requirement you list yourself replaces it."
    )

    config_yaml = yaml.safe_dump(config, sort_keys=False, allow_unicode=True, default_flow_style=False)
    if _HEREDOC in config_yaml:
        raise ValueError("rendered configuration contains the heredoc delimiter")
    argv = ["python", "-m", ELARGE_MODULE, "--config", config_path]
    command = shlex.join(argv)
    script = f"cat > {shlex.quote(config_path)} <<'{_HEREDOC}'\n{config_yaml}{_HEREDOC}\n{command}\n"
    return {
        "trainer": tid,
        "elarge_trainer_type": etype,
        "runnable": not blocking,
        "blocking": blocking,
        "entry_point": ELARGE_MODULE,
        "command": command,
        "argv": argv,
        "dry_run_command": f"{command} --dry-run",
        "config_path": config_path,
        "config_yaml": config_yaml,
        "config": config,
        "script": script,
        "validation": validation,
        "assumptions": assumptions,
        "dependencies": dependencies,
    }


# --------------------------------------------------------------------------- workflow catalog & validation

_WORKFLOW_REQUIRES_REWARD = _REQUIRES_REWARD | frozenset({"gdpo", "gmpo", "reinforce_plus_plus"})
_ENV_CAPABLE_RL = frozenset(
    {
        "agent_flow",
        "async_grpo",
        "compaction_rl",
        "dppo",
        "gdpo",
        "gfpo",
        "gmpo",
        "grpo",
        "grpo_with_replay_buffer",
        "gspo",
        "gspo_token",
        "papo",
        "reinforce_plus_plus",
        "rloo",
        "rlvr",
        "sao",
        "vapo",
    }
)
_REQUIRES_TEACHER = frozenset(
    {
        "distillation",
        "gkd",
        "gold",
        "minillm",
        "on_policy_distillation",
        "seq_kd",
        "sparse_distillation",
    }
)
_MODE_ORDER: tuple[str, ...] = (
    "sft",
    "preference",
    "online_rl",
    "agent_flow",
    "distillation",
    "reward",
    "eval",
    "serve",
)
_MODEL_PARAMS_RE = re.compile(r"(?i)(?:^|[-_/])(\d+(?:\.\d+)?)\s*([bm])(?=$|[-_/.])")
_GPU_SHAPE_RE = re.compile(
    r"(?i)(?:^|[-_])(\d+)x(?:h100|h200|a100|b200|l4|l40|gpu)"
    r"|(?:h100|h200|a100|b200|l4|l40|gpu)[-_](\d+)$"
)
_HOST_PORT_RE = re.compile(r"^[^:\s]+:[1-9][0-9]*$")


_elarge_schema: _LazyValue[dict[str, Any]] = _LazyValue(lambda: _load(SCHEMA_RESOURCE))


def _compute_catalog_sha256() -> str:
    digest = hashlib.sha256()
    pkg = resources.files(__name__)
    for name in (CATALOG_RESOURCE, SCHEMA_RESOURCE, ESSENTIALS_RESOURCE):
        raw = pkg.joinpath(name).read_bytes()
        digest.update(name.encode("utf-8") + b"\0" + str(len(raw)).encode("ascii") + b"\0" + raw + b"\0")
    return digest.hexdigest()


_catalog_sha256_cache: _LazyValue[str] = _LazyValue(_compute_catalog_sha256)


def catalog_sha256() -> str:
    """Deterministic SHA-256 hex ETag over all shipped EasyDeL knowledge JSON resources."""

    return _catalog_sha256_cache()


def _build_trainer_family_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    modes = _essentials().get("modes", {})
    for mode_id, mode_spec in modes.items():
        if isinstance(mode_spec, Mapping):
            for tid in mode_spec.get("trainers", ()):
                mapping[str(tid)] = str(mode_id)
    return mapping


_trainer_family_map: _LazyValue[dict[str, str]] = _LazyValue(_build_trainer_family_map)

_ALL_LAZY_CACHES: tuple[_LazyValue[Any], ...] = (
    _catalog,
    _essentials,
    _elarge_schema,
    _alias_map,
    _trainer_family_map,
    _catalog_sha256_cache,
)


def is_catalog_loaded() -> bool:
    """Return whether any of the shipped EasyDeL JSON catalogs are currently loaded in memory."""

    return any(cache.loaded for cache in (_catalog, _essentials, _elarge_schema))


def clear_catalog_cache() -> None:
    """Release all lazily loaded EasyDeL knowledge JSON catalogs and derived indices."""

    for cache in _ALL_LAZY_CACHES:
        cache.cache_clear()


def get_full_catalog() -> dict[str, Any]:
    """Return the complete static EasyDeL workflow catalog (cached JSON resources + ETag).

    Includes:
        * ``etag`` / ``catalog_sha256``: SHA-256 ETag for HTTP caching.
        * ``modes``: curated mode presets (``sft``, ``preference``, ``online_rl``,
          ``agent_flow``, ``distillation``, ``reward``, ``eval``, ``serve``).
        * ``trainers`` and ``trainers_by_family``: all registered trainers grouped by mode family.
        * ``elarge_schema``: root keys, sections, auxiliary roles, enums, and eLarge-only trainer keys.
        * ``environments``: registered RL environments and CLI harness presets.
        * ``tool_parsers`` / ``reasoning_parsers``: registered eSurge parsers.
        * ``actions``: supported ``easydel.scripts.elarge`` actions.
    """

    catalog = _catalog()
    schema = _elarge_schema()
    essentials = _essentials()
    family_map = _trainer_family_map()
    etag = catalog_sha256()

    raw_modes = essentials.get("modes", {})
    modes: dict[str, Any] = {}
    for mode_id in _MODE_ORDER:
        if mode_id in raw_modes:
            modes[mode_id] = copy.deepcopy(raw_modes[mode_id])
    for mode_id, mode_spec in sorted(raw_modes.items()):
        if mode_id not in modes:
            modes[mode_id] = copy.deepcopy(mode_spec)

    trainers: list[dict[str, Any]] = []
    trainers_by_family: dict[str, list[dict[str, Any]]] = {
        mode_id: [] for mode_id in _MODE_ORDER if modes.get(mode_id, {}).get("trainers")
    }
    for entry in list_trainers():
        tid = entry["id"]
        family = family_map.get(tid, "custom")
        enriched = {
            **entry,
            "family": family,
            "launch_inputs": _launch_inputs(tid),
        }
        trainers.append(enriched)
        trainers_by_family.setdefault(family, []).append(enriched)

    return {
        "etag": etag,
        "catalog_sha256": etag,
        "easydel_revision": catalog.get("easydel_revision"),
        "schema_revision": schema.get("easydel_revision"),
        "generated_by": catalog.get("generated_by"),
        "modes": modes,
        "trainers": trainers,
        "trainers_by_family": trainers_by_family,
        "elarge_schema": {
            "root_keys": copy.deepcopy(schema.get("root_keys", {})),
            "sections": copy.deepcopy(schema.get("sections", {})),
            "auxiliary_roles": copy.deepcopy(schema.get("auxiliary_roles", {})),
            "enums": copy.deepcopy(schema.get("enums", {})),
            "elarge_only_trainer_keys": list(schema.get("elarge_only_trainer_keys", [])),
            "elarge_environment_trainer_keys": list(schema.get("elarge_environment_trainer_keys", [])),
        },
        "environments": copy.deepcopy(schema.get("environments", {"registered": [], "harnesses": []})),
        "tool_parsers": copy.deepcopy(schema.get("tool_parsers", [])),
        "reasoning_parsers": copy.deepcopy(schema.get("reasoning_parsers", [])),
        "benchmarks": copy.deepcopy(schema.get("benchmarks", [])),
        "benchmarks_by_category": copy.deepcopy(schema.get("benchmarks_by_category", {})),
        "actions": copy.deepcopy(schema.get("actions", {})),
    }


def get_trainer_schema(trainer_id: str) -> dict[str, Any]:
    """Return the complete untruncated field, constraint, and default schema for one trainer.

    Raises:
        UnknownTrainerError: ``trainer_id`` is not in the catalog.
    """

    tid = resolve_trainer_id(trainer_id)
    catalog = _catalog()
    schema = _elarge_schema()
    info = catalog["trainers"][tid]
    own_class = info["class"]
    spec = _essential_spec(tid)
    essential_fields: dict[str, str] = spec["fields"]
    elarge_defaults = _elarge_defaults(tid)
    resolved = _resolved_fields(tid)
    classes = catalog["classes"]

    elarge_aliases = [
        alias
        for alias, target in sorted(catalog.get("elarge", {}).get("trainer_type_aliases", {}).items())
        if target == info["elarge_trainer_type"] and alias != tid
    ]
    all_aliases = list(dict.fromkeys([*info.get("aliases", ()), *elarge_aliases]))

    ordered_fields = sorted(
        ((name, entry, owner) for name, (entry, owner) in resolved.items()),
        key=lambda item: (item[0] not in essential_fields, item[2] != own_class, item[0]),
    )
    fields_out: list[dict[str, Any]] = []
    for name, entry, owner in ordered_fields:
        item: dict[str, Any] = {
            "name": name,
            "type": entry["type"],
            "required": bool(entry.get("required", False)),
        }
        if "default" in entry:
            item["default"] = copy.deepcopy(entry["default"])
        elif "default_expr" in entry:
            item["default_expr"] = entry["default_expr"]
        elif "default_factory" in entry:
            item["default_factory"] = entry["default_factory"]
        if name in elarge_defaults:
            item["elarge_default"] = copy.deepcopy(elarge_defaults[name])
        if entry.get("init_only"):
            item["init_only"] = True
        if entry.get("help"):
            item["help"] = entry["help"]
        if entry.get("doc"):
            item["doc"] = entry["doc"]
        if entry.get("accepts") is not None:
            item["accepts"] = list(entry["accepts"])
        choice_spec = _choices_for(tid, name, entry)
        if choice_spec is not None:
            choices, allow_list = choice_spec
            item["choices"] = copy.deepcopy(choices)
            if allow_list:
                item["choices_allow_list"] = True
        if owner != own_class:
            item["inherited_from"] = owner
        if name in essential_fields:
            item["essential"] = essential_fields[name]
        fields_out.append(item)

    constraints: list[dict[str, Any]] = []
    for cls_name in info["mro"]:
        for check in classes[cls_name].get("checks", []):
            constraints.append(
                {
                    "if": check["if"],
                    "message": check.get("message"),
                    "fields": list(check.get("fields", ())),
                    "declared_in": cls_name,
                }
            )

    launch_inputs: dict[str, dict[str, Any]] = {
        key: {"required": True, "why": why} for key, why in spec["launch"].items()
    }
    for role, role_spec in _launch_inputs(tid).items():
        launch_inputs[role] = dict(role_spec)

    result: dict[str, Any] = {
        "id": tid,
        "trainer": tid,
        "class": own_class,
        "module": info["module"],
        "family": _trainer_family_map().get(tid, "custom"),
        "summary": info.get("summary") or "",
        "mro": list(info["mro"]),
        "aliases": all_aliases,
        "elarge_trainer_type": info["elarge_trainer_type"],
        "easydel_revision": catalog.get("easydel_revision"),
        "essential": [{"field": name, "why": why} for name, why in essential_fields.items()],
        "essential_one_of": spec["one_of"],
        "launch_inputs": launch_inputs,
        "elarge_defaults": elarge_defaults,
        "elarge_only_keys": list(schema.get("elarge_only_trainer_keys", [])),
        "elarge_environment_keys": list(schema.get("elarge_environment_trainer_keys", [])),
        "constraints": constraints,
        "total_fields": len(fields_out),
        "fields": fields_out,
    }
    if info["elarge_trainer_type"] in _YAML_UNSUPPORTED:
        result["yaml_launch_note"] = _YAML_UNSUPPORTED[info["elarge_trainer_type"]]
    return result


# --------------------------------------------------------------------------- validate_elarge_document helpers


def _hardware_chip_count(hardware: Mapping[str, Any] | None) -> int | None:
    """Resolve total accelerator chip count from a hardware template mapping."""

    if not isinstance(hardware, Mapping):
        return None
    for direct_key in ("num_devices", "chips"):
        val = hardware.get(direct_key)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
    tpu_chips = hardware.get("tpu_chips")
    if isinstance(tpu_chips, int) and not isinstance(tpu_chips, bool) and tpu_chips > 0:
        return tpu_chips
    if isinstance(tpu_chips, Mapping):
        for sub_key in ("chips", "count", "chip_count"):
            val = tpu_chips.get(sub_key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return val

    shape = hardware.get("shape")
    if not isinstance(shape, str) or not shape.strip():
        return None
    pods_raw = hardware.get("pods", 1)
    pods = pods_raw if isinstance(pods_raw, int) and not isinstance(pods_raw, bool) and pods_raw >= 1 else 1
    shape_clean = shape.strip().lower()
    parsed_tpu = parse_tpu_accelerator_type(shape_clean)
    if parsed_tpu is not None and parsed_tpu.generation in TPU_SUFFIX_UNITS_PER_CHIP:
        units_per_chip = TPU_SUFFIX_UNITS_PER_CHIP[parsed_tpu.generation]
        if parsed_tpu.size % units_per_chip == 0:
            return (parsed_tpu.size // units_per_chip) * pods
    gpu_match = _GPU_SHAPE_RE.search(shape_clean)
    if gpu_match is not None:
        raw_count = gpu_match.group(1) or gpu_match.group(2)
        if raw_count and raw_count.isdigit():
            return int(raw_count) * pods
    return None


def _check_mapping_keys(
    mapping: Mapping[str, Any],
    known_keys: Sequence[str] | set[str],
    *,
    path_prefix: str,
    target: list[dict[str, Any]],
    code: str = "unknown_key",
) -> None:
    known_list = sorted(known_keys)
    known_set = set(known_list)
    for raw_key in sorted(mapping, key=str):
        key = str(raw_key)
        if key in known_set:
            continue
        suggestion = _suggest(key, known_list)
        entry: dict[str, Any] = {
            "code": code,
            "path": f"{path_prefix}.{key}" if path_prefix else key,
            "message": f"Unknown key {key!r} under {path_prefix or 'root'}.",
        }
        if suggestion:
            entry["suggestion"] = suggestion
            entry["message"] = f"Unknown key {key!r} under {path_prefix or 'root'}; did you mean {suggestion!r}?"
        target.append(entry)


def _all_parser_names(entries: Sequence[Mapping[str, Any]]) -> set[str]:
    names: set[str] = set()
    for entry in entries:
        if entry.get("id"):
            names.add(str(entry["id"]))
        for alias in entry.get("aliases") or ():
            names.add(str(alias))
    return names


def _parse_yaml_action(item: Any) -> tuple[str | None, Any]:
    if isinstance(item, str):
        return item.strip(), None
    if isinstance(item, Mapping):
        if len(item) == 1:
            name, value = next(iter(item.items()))
            return (str(name).strip() if isinstance(name, str) else None), value
        none_keys = [k for k, v in item.items() if v is None and isinstance(k, str)]
        if len(none_keys) == 1:
            name = none_keys[0]
            params = {k: v for k, v in item.items() if k != name}
            return name.strip(), params or None
    return None, None


def _infer_model_parameters(cfg: Mapping[str, Any], hardware: Mapping[str, Any] | None) -> int | None:
    if isinstance(hardware, Mapping):
        explicit = hardware.get("model_parameters")
        if isinstance(explicit, int) and not isinstance(explicit, bool) and explicit > 0:
            return explicit
    model = cfg.get("model")
    name = model.get("name_or_path") if isinstance(model, Mapping) else None
    if not isinstance(name, str) or not name.strip():
        return None
    matches = _MODEL_PARAMS_RE.findall(name)
    if not matches:
        return None
    raw_num, unit = matches[-1]
    scale = 1_000_000_000 if unit.lower() == "b" else 1_000_000
    params = round(float(raw_num) * scale)
    return params if params > 0 else None


def _estimate_workflow_sizing(
    cfg: Mapping[str, Any],
    *,
    actions: Sequence[Any],
    hardware: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    params = _infer_model_parameters(cfg, hardware)
    if params is None:
        return None

    loader_raw = cfg.get("loader")
    loader: Mapping[str, Any] = loader_raw if isinstance(loader_raw, Mapping) else {}
    raw_dtype = str(loader.get("dtype") or "bfloat16").strip().lower()
    dtype_map = {
        "bf16": "bfloat16",
        "bfloat16": "bfloat16",
        "fp16": "float16",
        "float16": "float16",
        "fp32": "float32",
        "float32": "float32",
    }
    sizing_dtype = dtype_map.get(raw_dtype, "bfloat16")

    trainer_raw = cfg.get("trainer")
    trainer: Mapping[str, Any] = trainer_raw if isinstance(trainer_raw, Mapping) else {}
    has_train = any(
        (isinstance(a, str) and a.strip().lower() == "train") or (isinstance(a, Mapping) and "train" in a)
        for a in actions
    )
    esurge_raw = cfg.get("esurge")
    esurge: Mapping[str, Any] = esurge_raw if isinstance(esurge_raw, Mapping) else {}
    esurge_rt_raw = esurge.get("runtime")
    esurge_rt: Mapping[str, Any] = esurge_rt_raw if isinstance(esurge_rt_raw, Mapping) else {}

    if has_train and trainer:
        raw_t = str(trainer.get("trainer_type") or "sft").strip().lower()
        if raw_t in {"dpo", "kto", "bco", "online_dpo", "xpo", "nash-md", "nash_md"}:
            sizing_trainer = "dpo"
        elif raw_t in {"orpo", "cpo", "tpo"}:
            sizing_trainer = "orpo"
        elif raw_t in _WORKFLOW_REQUIRES_REWARD or raw_t in {"agent_flow", "agentic-moshpit", "rlvr", "vapo"}:
            sizing_trainer = "grpo"
        else:
            sizing_trainer = "sft"
        raw_opt = str(trainer.get("optimizer") or "adamw").strip().lower()
        opt_map = {
            "adamw": "adamw",
            "fused_adamw": "adamw",
            "lion": "lion",
            "fused_lion": "lion",
            "adafactor": "adafactor",
            "sgd": "sgd",
            "none": "none",
        }
        sizing_opt = opt_map.get(raw_opt, "adamw")
        max_len = trainer.get("max_length")
        if not isinstance(max_len, int) or max_len <= 0:
            p_len = trainer.get("max_prompt_length")
            c_len = trainer.get("max_completion_length")
            if isinstance(p_len, int) and isinstance(c_len, int) and p_len > 0 and c_len > 0:
                max_len = p_len + c_len
            else:
                max_len = 2048
        gbs = trainer.get("total_batch_size")
        global_batch_size = gbs if isinstance(gbs, int) and not isinstance(gbs, bool) and gbs > 0 else 8
        gen_tokens = trainer.get("max_completion_length")
        generation_tokens = (
            gen_tokens if isinstance(gen_tokens, int) and not isinstance(gen_tokens, bool) and gen_tokens >= 0 else 0
        )
        num_gens_raw = trainer.get("num_generations") or trainer.get("num_return_sequences") or 1
        num_generations = (
            num_gens_raw
            if isinstance(num_gens_raw, int) and not isinstance(num_gens_raw, bool) and num_gens_raw >= 1
            else 1
        )
        bc_vals = (cfg.get("base_config") or {}).get("values") if isinstance(cfg.get("base_config"), Mapping) else {}
        gc_val = (
            bc_vals.get("gradient_checkpointing", "nothing_saveable")
            if isinstance(bc_vals, Mapping)
            else "nothing_saveable"
        )
        grad_ckpt = bool(gc_val) and str(gc_val).lower() != "none"
        lora_cfg = trainer.get("lora_config")
        lora_rank: int | None = None
        if isinstance(lora_cfg, Mapping):
            raw_r = lora_cfg.get("r") or lora_cfg.get("rank")
            if isinstance(raw_r, int) and not isinstance(raw_r, bool) and raw_r > 0:
                lora_rank = raw_r
    else:
        sizing_trainer = "inference"
        sizing_opt = "none"
        raw_ml = esurge_rt.get("max_model_len")
        max_len = raw_ml if isinstance(raw_ml, int) and not isinstance(raw_ml, bool) and raw_ml > 0 else 4096
        raw_seqs = esurge_rt.get("max_num_seqs")
        global_batch_size = (
            raw_seqs if isinstance(raw_seqs, int) and not isinstance(raw_seqs, bool) and raw_seqs > 0 else 16
        )
        generation_tokens = 0
        num_generations = 1
        grad_ckpt = False
        lora_rank = None

    try:
        req = SizingRequest(
            shape=shape_from_parameter_count(params),
            dtype=sizing_dtype,
            optimizer=sizing_opt,
            trainer=sizing_trainer,
            sequence_length=max_len,
            global_batch_size=global_batch_size,
            gradient_checkpointing=grad_ckpt,
            lora_rank=lora_rank,
            generation_tokens=generation_tokens,
            num_generations=num_generations,
        )
        result = size_job(req)
    except ValueError:
        return None

    result["inferred_parameters"] = params
    if isinstance(hardware, Mapping) and isinstance(hardware.get("shape"), str):
        parsed_tpu = parse_tpu_accelerator_type(hardware["shape"].strip().lower())
        pods_raw = hardware.get("pods", 1)
        pods = pods_raw if isinstance(pods_raw, int) and not isinstance(pods_raw, bool) and pods_raw >= 1 else 1
        if parsed_tpu is not None and parsed_tpu.generation in TPU_HBM_GIB:
            units_per_chip = TPU_SUFFIX_UNITS_PER_CHIP[parsed_tpu.generation]
            if parsed_tpu.size % units_per_chip == 0:
                chips = (parsed_tpu.size // units_per_chip) * pods
                hbm_per_chip = TPU_HBM_GIB[parsed_tpu.generation]
                total_gib = result["estimate"]["total_gib"]
                per_chip_gib = round(total_gib / chips, 2)
                utilization = round(per_chip_gib / hbm_per_chip, 3)
                result["selected_hardware"] = {
                    "shape": hardware["shape"].strip(),
                    "pods": pods,
                    "chips": chips,
                    "hbm_per_chip_gib": hbm_per_chip,
                    "total_hbm_gib": round(hbm_per_chip * chips, 2),
                    "per_chip_gib": per_chip_gib,
                    "utilization": utilization,
                    "fits": utilization <= DEFAULT_HEADROOM,
                }
    return result


def _coerce_elarge_doc(raw: object) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if isinstance(raw, str):
        try:
            loaded = yaml.safe_load(raw)
        except yaml.YAMLError as exc:
            err: dict[str, Any] = {
                "code": "yaml_syntax_error",
                "path": "",
                "message": f"Invalid YAML syntax: {exc}",
            }
            mark = getattr(exc, "problem_mark", None)
            if mark is not None:
                err["line"] = int(mark.line) + 1
                err["column"] = int(mark.column) + 1
            return None, err
        if not isinstance(loaded, dict):
            return None, {
                "code": "invalid_document",
                "path": "",
                "message": f"eLarge YAML root must be a mapping/dict, got {type(loaded).__name__}.",
            }
        return copy.deepcopy(loaded), None
    if isinstance(raw, Mapping):
        return copy.deepcopy(dict(raw)), None
    return None, {
        "code": "invalid_document",
        "path": "",
        "message": "elarge document must be a mapping or YAML string.",
    }


def validate_elarge_document(
    elarge_yaml_or_dict: Mapping[str, Any] | str,
    *,
    runtime: Mapping[str, Any] | None = None,
    hardware: Mapping[str, Any] | None = None,
    environment: Mapping[str, str] | None = None,
    secret_mounts: Mapping[str, str] | None = None,
    allowed_git_hosts: Sequence[str] = DEFAULT_ALLOWED_GIT_HOSTS,
) -> dict[str, Any]:
    """Validate a complete ``eLarge`` workflow document alongside runtime, hardware, and secrets.

    Checks:
        * YAML syntax & root/section schemas (unknown keys with close-match suggestions).
        * Plaintext secret-literal scan across ``elarge_config``, ``environment``, and ``runtime``.
        * Trainer arguments, types, choices, ``__post_init__`` constraints
          (``generation_batch_size % total_batch_size == 0``, ``dynamic_sampling`` needing
          ``num_generations >= 2``), and RL reward/environment satisfaction (accepting
          ``reward_model``, ``trainer.environment`` / ``prime_hub_envs``, or enabled
          ``reward_func`` / ``env_factory`` Python hooks).
        * Deprecation error for ``serve.tool_parser_name`` (prefer ``esurge.parsing.tool_parser``).
        * 6-axis sharding chip-product divisibility against ``hardware`` chip count if provided.
        * Runtime ``extra_packages`` (SSRF host allowlist, no embedded credentials),
          ``python_imports``, and ``python_hooks`` syntax.
        * Optional memory sizing estimate via :mod:`eyvan.domain.sizing`.

    Returns:
        ``{valid, normalized_config, canonical_yaml, errors, warnings, sizing}``.
    """

    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    schema = _elarge_schema()

    # 1. Parse YAML / copy mapping
    doc, parse_error = _coerce_elarge_doc(elarge_yaml_or_dict)
    if parse_error is not None or doc is None:
        return {
            "valid": False,
            "normalized_config": None,
            "canonical_yaml": None,
            "errors": [parse_error] if parse_error is not None else [],
            "warnings": [],
            "sizing": None,
        }

    # 2. Extract config block and actions
    wrapper_key = next((k for k in ("config", "elarge_model", "elm") if k in doc), None)
    if wrapper_key is not None:
        raw_cfg = doc.get(wrapper_key)
        if not isinstance(raw_cfg, Mapping):
            errors.append(
                {
                    "code": "invalid_section",
                    "path": wrapper_key,
                    "message": f"`{wrapper_key}` must be a mapping/dict.",
                }
            )
            cfg: dict[str, Any] = {}
        else:
            cfg = dict(raw_cfg)
        cfg_prefix: str = wrapper_key
    else:
        cfg = {k: v for k, v in doc.items() if k != "actions"}
        cfg_prefix = ""

    def _p(sub: str) -> str:
        return f"{cfg_prefix}.{sub}" if cfg_prefix else sub

    raw_actions = doc.get("actions")
    actions: list[Any]
    if raw_actions is None:
        actions = []
        warnings.append(
            {
                "code": "missing_actions",
                "path": "actions",
                "message": "No `actions:` list specified; runner will require actions (e.g. `['validate', 'train']`).",
            }
        )
    elif isinstance(raw_actions, list):
        actions = list(raw_actions)
    elif isinstance(raw_actions, str | Mapping):
        actions = [raw_actions]
    else:
        actions = []
        errors.append(
            {
                "code": "invalid_actions",
                "path": "actions",
                "message": f"`actions` must be a list of actions, got {type(raw_actions).__name__}.",
            }
        )

    # 3. Secret-literal scan & secret mount collision check
    for finding in scan_workflow_secrets(elarge_config=doc, environment=environment, runtime=runtime):
        errors.append(dict(finding))
    if isinstance(environment, Mapping) and isinstance(secret_mounts, Mapping):
        for key in sorted(set(environment) & set(secret_mounts), key=str):
            errors.append(
                {
                    "code": "secret_mount_collision",
                    "path": f"secret_mounts.{key}",
                    "message": f"Secret mount {key!r} collides with plaintext environment variable {key!r}.",
                }
            )

    # 4. Validate runtime extensions (packages, imports, hooks)
    rt = dict(runtime) if isinstance(runtime, Mapping) else {}
    enabled_hook_targets: set[str] = set()
    has_python_imports = False
    if rt:
        install_mode = str(rt.get("install_mode", "easydel_setup"))
        if install_mode not in {"easydel_setup", "preinstalled", "custom_setup"}:
            errors.append(
                {
                    "code": "invalid_runtime",
                    "path": "runtime.install_mode",
                    "message": f"Invalid install_mode {install_mode!r}.",
                }
            )
        elif install_mode == "easydel_setup":
            if rt.get("repo"):
                try:
                    validate_git_repository_url(
                        str(rt["repo"]),
                        allowed_hosts=allowed_git_hosts,
                        resolve_dns=False,
                    )
                except ValueError as exc:
                    errors.append({"code": "invalid_runtime", "path": "runtime.repo", "message": str(exc)})
            if rt.get("ref"):
                try:
                    validate_git_ref(str(rt["ref"]))
                except ValueError as exc:
                    errors.append({"code": "invalid_runtime", "path": "runtime.ref", "message": str(exc)})
        elif install_mode == "custom_setup":
            custom_script = rt.get("custom_setup_script")
            if not isinstance(custom_script, str) or not custom_script.strip():
                errors.append(
                    {
                        "code": "invalid_runtime",
                        "path": "runtime.custom_setup_script",
                        "message": (
                            "`runtime.custom_setup_script` is required when `runtime.install_mode='custom_setup'`."
                        ),
                    }
                )

        raw_extra_args = rt.get("extra_elarge_args") or ()
        if isinstance(raw_extra_args, str) or not isinstance(raw_extra_args, Sequence):
            errors.append(
                {
                    "code": "invalid_runtime",
                    "path": "runtime.extra_elarge_args",
                    "message": "runtime.extra_elarge_args must be a list of strings.",
                }
            )
        else:
            supported_args = ", ".join(sorted(SUPPORTED_EXTRA_ELARGE_ARGS))
            for idx, raw_arg in enumerate(raw_extra_args):
                arg_str = str(raw_arg)
                if "\x00" in arg_str or "\n" in arg_str or "\r" in arg_str:
                    errors.append(
                        {
                            "code": "invalid_runtime",
                            "path": f"runtime.extra_elarge_args[{idx}]",
                            "message": "runtime.extra_elarge_args entries must not contain NUL or newline characters.",
                        }
                    )
                elif arg_str not in SUPPORTED_EXTRA_ELARGE_ARGS:
                    errors.append(
                        {
                            "code": "invalid_runtime",
                            "path": f"runtime.extra_elarge_args[{idx}]",
                            "message": (
                                f"Unsupported runtime.extra_elarge_args entry {arg_str!r}; "
                                f"only {supported_args} is supported."
                            ),
                        }
                    )

        raw_imports = rt.get("python_imports") or ()
        if isinstance(raw_imports, str) or not isinstance(raw_imports, Sequence):
            errors.append(
                {
                    "code": "invalid_runtime",
                    "path": "runtime.python_imports",
                    "message": "runtime.python_imports must be a list of dotted module paths.",
                }
            )
        else:
            has_python_imports = len(raw_imports) > 0
            for idx, mod in enumerate(raw_imports):
                try:
                    validate_python_import(str(mod))
                except ValueError as exc:
                    errors.append(
                        {"code": "invalid_python_import", "path": f"runtime.python_imports[{idx}]", "message": str(exc)}
                    )

        raw_hooks = rt.get("python_hooks") or ()
        if isinstance(raw_hooks, str) or not isinstance(raw_hooks, Sequence):
            errors.append(
                {
                    "code": "invalid_runtime",
                    "path": "runtime.python_hooks",
                    "message": "runtime.python_hooks must be a list of hook objects.",
                }
            )
        else:
            valid_targets = {
                "pre_init",
                "register_optimizer",
                "reward_func",
                "env_factory",
                "data_transform",
                "pre_action",
                "post_action",
                "custom_step",
            }
            for idx, hook in enumerate(raw_hooks):
                if not isinstance(hook, Mapping):
                    errors.append(
                        {
                            "code": "invalid_hook",
                            "path": f"runtime.python_hooks[{idx}]",
                            "message": "Each python_hooks entry must be a mapping.",
                        }
                    )
                    continue
                target = str(hook.get("target") or "")
                if target not in valid_targets:
                    errors.append(
                        {
                            "code": "invalid_hook",
                            "path": f"runtime.python_hooks[{idx}].target",
                            "message": f"Invalid hook target {target!r}; expected one of {sorted(valid_targets)}.",
                        }
                    )
                entrypoint = str(hook.get("entrypoint") or "")
                try:
                    validate_hook_entrypoint(entrypoint)
                except ValueError as exc:
                    errors.append(
                        {
                            "code": "invalid_hook_entrypoint",
                            "path": f"runtime.python_hooks[{idx}].entrypoint",
                            "message": str(exc),
                        }
                    )
                if hook.get("enabled", True) and target in valid_targets:
                    enabled_hook_targets.add(target)

        raw_packages = rt.get("extra_packages") or ()
        if isinstance(raw_packages, str) or not isinstance(raw_packages, Sequence):
            errors.append(
                {
                    "code": "invalid_runtime",
                    "path": "runtime.extra_packages",
                    "message": "runtime.extra_packages must be a list of package mappings.",
                }
            )
        else:
            for idx, pkg in enumerate(raw_packages):
                if not isinstance(pkg, Mapping):
                    errors.append(
                        {
                            "code": "invalid_package",
                            "path": f"runtime.extra_packages[{idx}]",
                            "message": "Each extra_packages entry must be a mapping.",
                        }
                    )
                    continue
                kind = str(pkg.get("kind") or "git")
                if kind == "git":
                    repo = pkg.get("repo")
                    if not isinstance(repo, str) or not repo.strip():
                        errors.append(
                            {
                                "code": "invalid_package",
                                "path": f"runtime.extra_packages[{idx}].repo",
                                "message": "Git package requires a non-empty `repo`.",
                            }
                        )
                    else:
                        try:
                            validate_git_repository_url(
                                repo.strip(),
                                allowed_hosts=allowed_git_hosts,
                                resolve_dns=False,
                            )
                        except ValueError as exc:
                            errors.append(
                                {
                                    "code": "invalid_package_repo",
                                    "path": f"runtime.extra_packages[{idx}].repo",
                                    "message": str(exc),
                                }
                            )
                    if pkg.get("ref"):
                        try:
                            validate_git_ref(str(pkg["ref"]))
                        except ValueError as exc:
                            errors.append(
                                {
                                    "code": "invalid_package_ref",
                                    "path": f"runtime.extra_packages[{idx}].ref",
                                    "message": str(exc),
                                }
                            )
                    auth_mount = pkg.get("auth_secret_mount")
                    if isinstance(auth_mount, str) and auth_mount.strip() and isinstance(secret_mounts, Mapping):
                        if auth_mount.strip() not in secret_mounts:
                            warnings.append(
                                {
                                    "code": "missing_secret_mount",
                                    "path": f"runtime.extra_packages[{idx}].auth_secret_mount",
                                    "message": (
                                        f"Package references auth_secret_mount={auth_mount.strip()!r}, which is not "
                                        "bound in secret_mounts."
                                    ),
                                }
                            )
                elif kind == "pypi":
                    spec_str = pkg.get("package_spec")
                    if not isinstance(spec_str, str) or not spec_str.strip():
                        errors.append(
                            {
                                "code": "invalid_package",
                                "path": f"runtime.extra_packages[{idx}].package_spec",
                                "message": "PyPI package requires a non-empty `package_spec`.",
                            }
                        )
                else:
                    errors.append(
                        {
                            "code": "invalid_package",
                            "path": f"runtime.extra_packages[{idx}].kind",
                            "message": f"Package kind must be 'git' or 'pypi', got {kind!r}.",
                        }
                    )

    # 4b. Validate hardware checkpointing invariant (mirrors WorkloadDefinition.validate_checkpoint)
    if isinstance(hardware, Mapping):
        checkpointable = bool(hardware.get("checkpointable", False))
        ckpt_hook = hardware.get("checkpoint_hook")
        ckpt_uri = hardware.get("checkpoint_output_uri")
        has_hook = isinstance(ckpt_hook, str) and bool(ckpt_hook.strip())
        has_uri = isinstance(ckpt_uri, str) and bool(ckpt_uri.strip())
        if checkpointable:
            if not has_hook:
                errors.append(
                    {
                        "code": "invalid_hardware",
                        "path": "hardware.checkpoint_hook",
                        "message": "`hardware.checkpoint_hook` is required when `hardware.checkpointable=true`.",
                    }
                )
            if not has_uri:
                errors.append(
                    {
                        "code": "invalid_hardware",
                        "path": "hardware.checkpoint_output_uri",
                        "message": "`hardware.checkpoint_output_uri` is required when `hardware.checkpointable=true`.",
                    }
                )
        else:
            if has_hook:
                errors.append(
                    {
                        "code": "invalid_hardware",
                        "path": "hardware.checkpoint_hook",
                        "message": "`hardware.checkpoint_hook` requires `hardware.checkpointable=true`.",
                    }
                )
            if has_uri:
                errors.append(
                    {
                        "code": "invalid_hardware",
                        "path": "hardware.checkpoint_output_uri",
                        "message": "`hardware.checkpoint_output_uri` requires `hardware.checkpointable=true`.",
                    }
                )

    # 5. Root & section schema checks
    sections = schema.get("sections", {})
    known_root = set(schema.get("root_keys", {}))
    _check_mapping_keys(cfg, known_root, path_prefix=cfg_prefix, target=warnings)

    # Primary & auxiliary model blocks
    for model_key in ("model", *_AUX_ROLES):
        if model_key not in cfg or cfg[model_key] is None:
            continue
        block = cfg[model_key]
        if not isinstance(block, Mapping):
            errors.append(
                {
                    "code": "invalid_section",
                    "path": _p(model_key),
                    "message": f"`{model_key}` must be a mapping containing `name_or_path`.",
                }
            )
            continue
        _check_mapping_keys(block, sections["model"]["fields"], path_prefix=_p(model_key), target=warnings)
        if not isinstance(block.get("name_or_path"), str) or not block["name_or_path"].strip():
            errors.append(
                {
                    "code": "missing_required_field",
                    "path": _p(f"{model_key}.name_or_path"),
                    "message": f"`{model_key}.name_or_path` is required and must be a non-empty string.",
                }
            )

    if "model" not in cfg:
        errors.append(
            {
                "code": "missing_required_section",
                "path": _p("model"),
                "message": "eLarge configuration requires a `model` section with `name_or_path`.",
            }
        )

    # Loader & auxiliary loaders
    for loader_key in ("loader", "reference_loader", "reward_loader", "teacher_loader", "target_loader"):
        if isinstance(cfg.get(loader_key), Mapping):
            _check_mapping_keys(
                cfg[loader_key],
                sections["loader"]["fields"],
                path_prefix=_p(loader_key),
                target=warnings,
            )

    # Platform
    if isinstance(cfg.get("platform"), Mapping):
        _check_mapping_keys(cfg["platform"], sections["platform"]["fields"], path_prefix=_p("platform"), target=warnings)

    # Quantization
    if isinstance(cfg.get("quantization"), Mapping):
        q_cfg = cfg["quantization"]
        _check_mapping_keys(q_cfg, sections["quantization"]["fields"], path_prefix=_p("quantization"), target=warnings)
        q_sub_fields = sections["quantization"].get("model_quantization_fields", {})
        for sub_q in ("model", "kv_cache"):
            if isinstance(q_cfg.get(sub_q), Mapping):
                _check_mapping_keys(
                    q_cfg[sub_q], q_sub_fields, path_prefix=_p(f"quantization.{sub_q}"), target=warnings
                )

    # Base config & auxiliary base_configs
    bc_schema = sections.get("base_config", {})
    for bc_key in (
        "base_config",
        "reference_base_config",
        "reward_base_config",
        "teacher_base_config",
        "target_base_config",
    ):
        bc_val = cfg.get(bc_key)
        if not isinstance(bc_val, Mapping):
            continue
        _check_mapping_keys(bc_val, bc_schema.get("fields", {}), path_prefix=_p(bc_key), target=warnings)
        if isinstance(bc_val.get("values"), Mapping) and bc_schema.get("values_fields"):
            _check_mapping_keys(
                bc_val["values"], bc_schema["values_fields"], path_prefix=_p(f"{bc_key}.values"), target=warnings
            )
        if isinstance(bc_val.get("operation_configs"), Mapping) and bc_schema.get("operation_configs_fields"):
            _check_mapping_keys(
                bc_val["operation_configs"],
                bc_schema["operation_configs_fields"],
                path_prefix=_p(f"{bc_key}.operation_configs"),
                target=warnings,
            )

    # Mixture
    if isinstance(cfg.get("mixture"), Mapping):
        mix = cfg["mixture"]
        mix_schema = sections.get("mixture", {})
        _check_mapping_keys(mix, mix_schema.get("fields", {}), path_prefix=_p("mixture"), target=warnings)
        inform_known = set(mix_schema.get("inform_text_fields", {})) | set(mix_schema.get("inform_visual_fields", {}))
        informs = mix.get("informs")
        if informs is not None:
            if not isinstance(informs, list):
                errors.append(
                    {
                        "code": "invalid_type",
                        "path": _p("mixture.informs"),
                        "message": "`mixture.informs` must be a list of dataset inform mappings.",
                    }
                )
            else:
                for idx, inform in enumerate(informs):
                    if isinstance(inform, Mapping):
                        _check_mapping_keys(
                            inform, inform_known, path_prefix=_p(f"mixture.informs[{idx}]"), target=warnings
                        )
        if isinstance(mix.get("tokenization"), Mapping):
            _check_mapping_keys(
                mix["tokenization"],
                mix_schema.get("tokenization_fields", {}),
                path_prefix=_p("mixture.tokenization"),
                target=warnings,
            )
        if isinstance(mix.get("save"), Mapping):
            _check_mapping_keys(
                mix["save"], mix_schema.get("save_fields", {}), path_prefix=_p("mixture.save"), target=warnings
            )

    # Eval section
    if isinstance(cfg.get("eval"), Mapping):
        _check_mapping_keys(cfg["eval"], sections["eval"]["fields"], path_prefix=_p("eval"), target=warnings)

    # eSurge section & parser registration checks
    tool_parser_names = _all_parser_names(schema.get("tool_parsers", ()))
    reasoning_parser_names = _all_parser_names(schema.get("reasoning_parsers", ()))
    if isinstance(cfg.get("esurge"), Mapping):
        esurge_cfg = cfg["esurge"]
        esurge_schema = sections.get("esurge", {})
        _check_mapping_keys(esurge_cfg, esurge_schema.get("fields", {}), path_prefix=_p("esurge"), target=warnings)
        for sub_name, sub_schema in esurge_schema.get("subsections", {}).items():
            sub_val = esurge_cfg.get(sub_name)
            if isinstance(sub_val, Mapping):
                _check_mapping_keys(
                    sub_val, sub_schema.get("fields", {}), path_prefix=_p(f"esurge.{sub_name}"), target=warnings
                )
        parsing_cfg = esurge_cfg.get("parsing") if isinstance(esurge_cfg.get("parsing"), Mapping) else {}
        for parser_field, valid_names, label in (
            ("tool_parser", tool_parser_names, "tool parser"),
            ("reasoning_parser", reasoning_parser_names, "reasoning parser"),
        ):
            pval = parsing_cfg.get(parser_field)
            if isinstance(pval, str) and pval.strip() and pval.strip().lower() != "auto":
                if pval.strip() not in valid_names:
                    suggestion = _suggest(pval.strip(), sorted(valid_names))
                    target_bucket = warnings if has_python_imports else errors
                    rec: dict[str, Any] = {
                        "code": "unknown_parser",
                        "path": _p(f"esurge.parsing.{parser_field}"),
                        "message": f"Unknown {label} {pval!r}.",
                    }
                    if suggestion:
                        rec["suggestion"] = suggestion
                        rec["message"] = f"Unknown {label} {pval!r}; did you mean {suggestion!r}?"
                    target_bucket.append(rec)

    # Top-level serve block deprecation check (if user placed serve at root)
    if isinstance(cfg.get("serve"), Mapping) and cfg["serve"].get("tool_parser_name") is not None:
        errors.append(
            {
                "code": "deprecated_field",
                "path": _p("serve.tool_parser_name"),
                "message": "`serve.tool_parser_name` is deprecated; configure `esurge.parsing.tool_parser` instead.",
            }
        )

    # 6. 6-axis sharding & hardware chip-product divisibility check
    hardware_chips = _hardware_chip_count(hardware)
    primary_sharding = cfg.get("sharding")
    if isinstance(primary_sharding, Mapping):
        _check_mapping_keys(
            primary_sharding, sections["sharding"]["fields"], path_prefix=_p("sharding"), target=warnings
        )
        if "axis_dims" in primary_sharding:
            for prob in _sharding_problems(primary_sharding, hardware_chips):
                errors.append({"code": "sharding_invalid", "path": _p("sharding.axis_dims"), "message": prob})
    elif primary_sharding is not None:
        errors.append(
            {
                "code": "invalid_section",
                "path": _p("sharding"),
                "message": "`sharding` must be a mapping.",
            }
        )

    for aux_shard_key in ("reference_sharding", "reward_sharding", "teacher_sharding", "target_sharding"):
        aux_s = cfg.get(aux_shard_key)
        if not isinstance(aux_s, Mapping):
            continue
        _check_mapping_keys(aux_s, sections["sharding"]["fields"], path_prefix=_p(aux_shard_key), target=warnings)
        if "axis_dims" in aux_s:
            for prob in _sharding_problems(aux_s, hardware_chips):
                errors.append({"code": "sharding_invalid", "path": _p(f"{aux_shard_key}.axis_dims"), "message": prob})
            if (
                isinstance(primary_sharding, Mapping)
                and primary_sharding.get("axis_dims") is not None
                and list(aux_s["axis_dims"]) != list(primary_sharding["axis_dims"])
            ):
                warnings.append(
                    {
                        "code": "auxiliary_sharding_mismatch",
                        "path": _p(f"{aux_shard_key}.axis_dims"),
                        "message": (
                            f"`{aux_shard_key}.axis_dims` differs from primary `sharding.axis_dims`; "
                            "EasyDeL expects auxiliary roles to share the primary mesh."
                        ),
                    }
                )

    # 7. Actions validation (including serve.tool_parser_name deprecation error & serve.replicas)
    known_actions: set[str] = {"custom_step"}
    for act_name, act_spec in schema.get("actions", {}).items():
        known_actions.add(act_name)
        known_actions.update(act_spec.get("aliases", ()))
    serve_schema = sections.get("serve", {})
    serve_fields = serve_schema.get("fields", {})
    replicas_fields = serve_schema.get("replicas_fields", {})

    for idx, item in enumerate(actions):
        act_name, act_val = _parse_yaml_action(item)
        if not act_name:
            errors.append(
                {
                    "code": "invalid_action",
                    "path": f"actions[{idx}]",
                    "message": f"Invalid action item at actions[{idx}]: {item!r}.",
                }
            )
            continue
        norm_act = act_name.lower().replace("-", "_")
        if norm_act not in known_actions:
            suggestion = _suggest(norm_act, sorted(known_actions))
            err = {
                "code": "unknown_action",
                "path": f"actions[{idx}]",
                "message": f"Unknown eLarge action {act_name!r}.",
            }
            if suggestion:
                err["suggestion"] = suggestion
                err["message"] = f"Unknown eLarge action {act_name!r}; did you mean {suggestion!r}?"
            errors.append(err)
            continue

        if norm_act == "eval":
            if not isinstance(act_val, Mapping) or not act_val.get("tasks"):
                errors.append(
                    {
                        "code": "missing_required_field",
                        "path": f"actions[{idx}].eval.tasks",
                        "message": "`eval` action requires `tasks` (string or list of benchmark task names).",
                    }
                )
            elif "num_fewshot" in act_val and (
                isinstance(act_val["num_fewshot"], bool) or not isinstance(act_val["num_fewshot"], int)
            ):
                errors.append(
                    {
                        "code": "invalid_type",
                        "path": f"actions[{idx}].eval.num_fewshot",
                        "message": "`eval.num_fewshot` must be an integer.",
                    }
                )
        elif norm_act == "serve_replica":
            if not isinstance(act_val, Mapping):
                errors.append(
                    {
                        "code": "invalid_action",
                        "path": f"actions[{idx}].serve_replica",
                        "message": "`serve_replica` action requires a mapping with `control_port` and `auth_token`.",
                    }
                )
            else:
                if "control_port" not in act_val or isinstance(act_val["control_port"], bool):
                    errors.append(
                        {
                            "code": "missing_required_field",
                            "path": f"actions[{idx}].serve_replica.control_port",
                            "message": "`serve_replica.control_port` (int) is required.",
                        }
                    )
                if not act_val.get("auth_token"):
                    errors.append(
                        {
                            "code": "missing_required_field",
                            "path": f"actions[{idx}].serve_replica.auth_token",
                            "message": "`serve_replica.auth_token` is required (use a ${ENV_VAR} placeholder).",
                        }
                    )
        elif norm_act in {"serve", "server"} and act_val is not None:
            if not isinstance(act_val, Mapping):
                errors.append(
                    {
                        "code": "invalid_action",
                        "path": f"actions[{idx}].serve",
                        "message": "`serve` action parameters must be a mapping.",
                    }
                )
            else:
                _check_mapping_keys(act_val, serve_fields, path_prefix=f"actions[{idx}].serve", target=warnings)
                if "tool_parser_name" in act_val and act_val["tool_parser_name"] is not None:
                    errors.append(
                        {
                            "code": "deprecated_field",
                            "path": f"actions[{idx}].serve.tool_parser_name",
                            "message": (
                                "`serve.tool_parser_name` is deprecated; configure `esurge.parsing.tool_parser` "
                                "instead."
                            ),
                        }
                    )
                if "workers" in act_val and act_val["workers"] != 1:
                    errors.append(
                        {
                            "code": "invalid_value",
                            "path": f"actions[{idx}].serve.workers",
                            "message": "`serve.workers` must be 1 for in-process eSurge serving.",
                        }
                    )
                if act_val.get("reload") is True:
                    errors.append(
                        {
                            "code": "invalid_value",
                            "path": f"actions[{idx}].serve.reload",
                            "message": "`serve.reload` is not supported for in-process eSurge servers.",
                        }
                    )
                if "replicas" in act_val and act_val["replicas"] is not None:
                    rep = act_val["replicas"]
                    if not isinstance(rep, Mapping):
                        errors.append(
                            {
                                "code": "invalid_type",
                                "path": f"actions[{idx}].serve.replicas",
                                "message": "`serve.replicas` must be a mapping.",
                            }
                        )
                    else:
                        _check_mapping_keys(
                            rep, replicas_fields, path_prefix=f"actions[{idx}].serve.replicas", target=warnings
                        )
                        endpoints = rep.get("endpoints")
                        if endpoints is not None:
                            if not isinstance(endpoints, list) or not endpoints:
                                errors.append(
                                    {
                                        "code": "invalid_value",
                                        "path": f"actions[{idx}].serve.replicas.endpoints",
                                        "message": "`serve.replicas.endpoints` must be a non-empty list of 'host:port'.",
                                    }
                                )
                            else:
                                for ep_idx, ep in enumerate(endpoints):
                                    if not isinstance(ep, str) or not _HOST_PORT_RE.fullmatch(ep.strip()):
                                        errors.append(
                                            {
                                                "code": "invalid_value",
                                                "path": f"actions[{idx}].serve.replicas.endpoints[{ep_idx}]",
                                                "message": (
                                                    f"Replica endpoint {ep!r} must match 'host:port' format."
                                                ),
                                            }
                                        )
                        elif "count" in rep and rep["count"] is not None:
                            cnt = rep["count"]
                            if isinstance(cnt, bool) or not isinstance(cnt, int) or cnt < 2:
                                errors.append(
                                    {
                                        "code": "invalid_value",
                                        "path": f"actions[{idx}].serve.replicas.count",
                                        "message": "`serve.replicas.count` must be an integer >= 2.",
                                    }
                                )

    # 8. Trainer arguments & constraints validation
    trainer_cfg = cfg.get("trainer")
    if isinstance(trainer_cfg, Mapping):
        raw_trainer_type = trainer_cfg.get("trainer_type")
        if raw_trainer_type is None:
            raw_trainer_type = "sft"
            warnings.append(
                {
                    "code": "defaulted_trainer_type",
                    "path": _p("trainer.trainer_type"),
                    "message": "`trainer.trainer_type` omitted; assuming 'sft'.",
                }
            )
        try:
            tid = resolve_trainer_id(str(raw_trainer_type))
        except UnknownTrainerError as exc:
            err = {
                "code": "unknown_trainer",
                "path": _p("trainer.trainer_type"),
                "message": str(exc),
            }
            if exc.suggestions:
                err["suggestion"] = exc.suggestions[0]
            errors.append(err)
            tid = None

        if tid is not None:
            info = _catalog()["trainers"][tid]
            etype = info["elarge_trainer_type"]
            elarge_only_keys = set(schema.get("elarge_only_trainer_keys", ()))
            trainer_args_for_check = {
                k: v for k, v in trainer_cfg.items() if k != "trainer_type" and k not in elarge_only_keys
            }
            t_val = validate_trainer_arguments(tid, trainer_args_for_check)

            for unk in t_val["unknown"]:
                rec = {
                    "code": "unknown_trainer_field",
                    "path": _p(f"trainer.{unk}"),
                    "message": f"Unknown trainer argument {unk!r} for trainer {tid!r} (eLarge would silently drop it).",
                }
                if unk in t_val["suggestions"]:
                    rec["suggestion"] = t_val["suggestions"][unk]
                    rec["message"] = (
                        f"Unknown trainer argument {unk!r} for trainer {tid!r}; "
                        f"did you mean {t_val['suggestions'][unk]!r}?"
                    )
                errors.append(rec)

            for tw in t_val["type_warnings"]:
                errors.append(
                    {
                        "code": "invalid_type",
                        "path": _p(f"trainer.{tw['field']}"),
                        "message": (
                            f"Invalid type {tw['value_type']!r} for trainer.{tw['field']}; "
                            f"expected {tw.get('expected')}."
                        ),
                    }
                )

            allow_custom_opt = has_python_imports or ("register_optimizer" in enabled_hook_targets)
            for ic in t_val["invalid_choices"]:
                if ic["field"] == "optimizer" and allow_custom_opt and isinstance(ic["value"], str):
                    warnings.append(
                        {
                            "code": "custom_optimizer",
                            "path": _p("trainer.optimizer"),
                            "message": (
                                f"Optimizer {ic['value']!r} is not a built-in EasyDeL optimizer; assuming it is "
                                "registered via python_imports or register_optimizer hook."
                            ),
                        }
                    )
                    continue
                rec = {
                    "code": "invalid_choice",
                    "path": _p(f"trainer.{ic['field']}"),
                    "message": f"Invalid value {ic['value']!r} for trainer.{ic['field']}; allowed: {ic['allowed']}.",
                }
                if ic.get("did_you_mean"):
                    rec["suggestion"] = ic["did_you_mean"][0]
                errors.append(rec)

            # Explicit cross-field trainer constraints
            elarge_defaults = _elarge_defaults(tid)
            gbs = trainer_cfg.get("generation_batch_size")
            spg = trainer_cfg.get("steps_per_generation")
            tbs_raw = trainer_cfg.get("total_batch_size", elarge_defaults.get("total_batch_size", 32))
            if gbs is not None and not isinstance(gbs, bool) and isinstance(gbs, int):
                if spg is not None:
                    errors.append(
                        {
                            "code": "trainer_constraint",
                            "path": _p("trainer.generation_batch_size"),
                            "message": "`generation_batch_size` and `steps_per_generation` are mutually exclusive.",
                        }
                    )
                if gbs <= 0:
                    errors.append(
                        {
                            "code": "trainer_constraint",
                            "path": _p("trainer.generation_batch_size"),
                            "message": "`generation_batch_size` must be a positive integer.",
                        }
                    )
                elif isinstance(tbs_raw, int) and not isinstance(tbs_raw, bool) and tbs_raw > 0:
                    if gbs % tbs_raw != 0:
                        errors.append(
                            {
                                "code": "trainer_constraint",
                                "path": _p("trainer.generation_batch_size"),
                                "message": (
                                    f"`generation_batch_size` ({gbs}) must be evenly divisible by "
                                    f"`total_batch_size` ({tbs_raw})."
                                ),
                            }
                        )

            if trainer_cfg.get("dynamic_sampling") is True:
                num_gens = trainer_cfg.get("num_generations")
                if num_gens is None:
                    num_gens = trainer_cfg.get("num_return_sequences")
                if num_gens is None:
                    num_gens = elarge_defaults.get("num_generations", elarge_defaults.get("num_return_sequences"))
                if num_gens is not None and not isinstance(num_gens, bool) and isinstance(num_gens, int):
                    if num_gens < 2:
                        errors.append(
                            {
                                "code": "trainer_constraint",
                                "path": _p("trainer.dynamic_sampling"),
                                "message": (
                                    f"`dynamic_sampling=True` requires `num_generations >= 2`, got {num_gens}."
                                ),
                            }
                        )

            if etype == "agent_flow":
                base_tt = str(trainer_cfg.get("base_trainer_type") or "grpo").strip().lower()
                if base_tt in {"agent_flow", "agent-flow"}:
                    errors.append(
                        {
                            "code": "trainer_constraint",
                            "path": _p("trainer.base_trainer_type"),
                            "message": "`base_trainer_type` cannot be 'agent_flow' (recursive wrapping is disallowed).",
                        }
                    )
                max_turns = trainer_cfg.get("max_turns")
                if isinstance(max_turns, int) and not isinstance(max_turns, bool) and max_turns <= 0:
                    errors.append(
                        {
                            "code": "trainer_constraint",
                            "path": _p("trainer.max_turns"),
                            "message": f"`max_turns` must be positive, got {max_turns}.",
                        }
                    )

            # RL reward / environment & auxiliary model satisfaction
            has_reward_model = isinstance(cfg.get("reward_model"), Mapping) and bool(cfg["reward_model"])
            has_reward_hook = "reward_func" in enabled_hook_targets
            has_env_hook = "env_factory" in enabled_hook_targets
            has_env_cfg = bool(trainer_cfg.get("environment")) or bool(trainer_cfg.get("prime_hub_envs"))

            if etype in _WORKFLOW_REQUIRES_REWARD:
                satisfied = has_reward_model or has_reward_hook or has_env_hook or (
                    etype in _ENV_CAPABLE_RL and has_env_cfg
                )
                if not satisfied:
                    errors.append(
                        {
                            "code": "missing_reward_signal",
                            "path": _p("trainer"),
                            "message": (
                                f"Trainer {tid!r} requires a reward signal: configure `reward_model`, "
                                "`trainer.environment` / `trainer.prime_hub_envs`, or attach a `reward_func` / "
                                "`env_factory` Python hook."
                            ),
                        }
                    )

            if etype == "agentic-moshpit" and not has_env_hook:
                errors.append(
                    {
                        "code": "missing_env_factory",
                        "path": _p("trainer"),
                        "message": (
                            "Trainer 'agentic-moshpit' requires an enabled `env_factory` Python hook in runtime."
                        ),
                    }
                )

            if etype in _REQUIRES_TARGET and not cfg.get("target_model"):
                errors.append(
                    {
                        "code": "missing_auxiliary_model",
                        "path": _p("target_model"),
                        "message": f"Trainer {tid!r} requires a `target_model` configuration block.",
                    }
                )

            if etype in _REQUIRES_TEACHER and not cfg.get("teacher_model"):
                errors.append(
                    {
                        "code": "missing_auxiliary_model",
                        "path": _p("teacher_model"),
                        "message": f"Trainer {tid!r} requires a `teacher_model` configuration block.",
                    }
                )
    elif trainer_cfg is not None:
        errors.append(
            {
                "code": "invalid_section",
                "path": _p("trainer"),
                "message": "`trainer` must be a mapping.",
            }
        )

    canonical_yaml = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, default_flow_style=False)
    sizing = _estimate_workflow_sizing(cfg, actions=actions, hardware=hardware)

    return {
        "valid": not errors,
        "normalized_config": doc,
        "canonical_yaml": canonical_yaml,
        "errors": errors,
        "warnings": warnings,
        "sizing": sizing,
    }
