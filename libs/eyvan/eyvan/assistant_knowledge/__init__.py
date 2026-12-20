# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""EasyDeL trainer knowledge, eLarge workflow validator, and launch renderer for Eyvan.

Reads static package-data JSON catalogs lazily via :mod:`importlib.resources` so the
control plane never imports EasyDeL/JAX and cold import loads neither JSON catalogs nor PyYAML.
"""

from __future__ import annotations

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
from typing import Any, NamedTuple

from eyvan.assistant_knowledge import runtime as _rt
from eyvan.assistant_knowledge.runtime import (
    ELARGE_MODULE,
    HOOK_TARGETS,
    INSTALL_MODES,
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
_JSON_RESOURCES = (CATALOG_RESOURCE, SCHEMA_RESOURCE, ESSENTIALS_RESOURCE)
DEFAULT_MAX_CHARS, _MIN_MAX_CHARS, _MAX_MAX_CHARS = 12_000, 2_000, 60_000
_HELP_CHARS, _TYPE_CHARS, _MAX_CHOICES, _MAX_CONSTRAINTS = 300, 120, 24, 10
DEFAULT_CONFIG_PATH, _HEREDOC = "easydel-launch.yaml", "EASYDEL_ELARGE_CONFIG_EOF"
DEFAULT_SHARDING: dict[str, Any] = {
    "axis_dims": [1, 1, -1, 1, 1, 1],
    "axis_names": ["pp", "dp", "fsdp", "ep", "tp", "sp"],
    "auto_shard_model": True,
}
_ROLE_PREFIXES = ("reference", "reward", "teacher", "target")
_AUX_ROLES = tuple(f"{r}_model" for r in _ROLE_PREFIXES)
_KIND_TYPES = ((bool, "bool"), (int, "int"), (float, "float"), (str, "str"), (list | tuple, "list"), (Mapping, "dict"))


def _kv(spec: str) -> dict[str, str]:
    return dict(item.split(":", 1) for item in spec.split())


_REQUIRES_REWARD = frozenset(
    "async_grpo compaction_rl dppo gfpo grpo grpo_with_replay_buffer gspo gspo_token "
    "nash-md online_dpo papo ppo rloo sao sdpo xpo".split()
)
_WORKFLOW_REQUIRES_REWARD = _REQUIRES_REWARD | frozenset(("gdpo", "gmpo", "reinforce_plus_plus"))
_ENV_CAPABLE_RL = frozenset(
    "agent_flow async_grpo compaction_rl dppo gdpo gfpo gmpo grpo grpo_with_replay_buffer "
    "gspo gspo_token papo reinforce_plus_plus rloo rlvr sao vapo".split()
)
_REQUIRES_TEACHER = frozenset("distillation gkd gold minillm on_policy_distillation seq_kd sparse_distillation".split())
_REQUIRES_TARGET = frozenset(("speculative_decoding",))
_YAML_UNSUPPORTED = {
    "agentic-moshpit": "eLarge requires a Python `env_factory` callable for agentic-moshpit; YAML cannot provide it.",
}
_MODE_ORDER: tuple[str, ...] = tuple("sft preference online_rl agent_flow distillation reward eval serve".split())
_COMMON_RENAMES = _kv(
    "batch_size:total_batch_size per_device_train_batch_size:total_batch_size train_batch_size:total_batch_size "
    "lr:learning_rate epochs:num_train_epochs num_epochs:num_train_epochs max_steps:max_training_steps "
    "output_dir:save_directory lr_scheduler_type:scheduler lr_scheduler:scheduler max_seq_length:max_length "
    "max_seq_len:max_length warmup_ratio:warmup_steps logging_steps:log_steps eval_steps:evaluation_steps "
    "max_grad_norm:clip_grad report_to:use_wandb optim:optimizer"
)
_FILE_TYPES = tuple(
    p.split(":", 1) for p in ".jsonl:json .json:json .parquet:parquet .csv:csv .tsv:tsv .arrow:arrow .txt:text".split()
)
_SIZING_DTYPE = _kv("bf16:bfloat16 bfloat16:bfloat16 fp16:float16 float16:float16 fp32:float32 float32:float32")
_SIZING_OPT = _kv("adamw:adamw fused_adamw:adamw lion:lion fused_lion:lion adafactor:adafactor sgd:sgd none:none")
_DPO_SIZING = frozenset("dpo kto bco online_dpo xpo nash-md nash_md".split())
_ORPO_SIZING = frozenset(("orpo", "cpo", "tpo"))
_GRPO_SIZING = _WORKFLOW_REQUIRES_REWARD | frozenset(("agent_flow", "agentic-moshpit", "rlvr", "vapo"))
_SECTION_RULES = (
    ("loader", True, ()),
    ("platform", False, ()),
    ("eval", False, ()),
    ("base_config", True, (("values", "values_fields"), ("operation_configs", "operation_configs_fields"))),
    ("mixture", False, (("tokenization", "tokenization_fields"), ("save", "save_fields"))),
)
_MODEL_PARAMS_RE = re.compile(r"(?i)(?:^|[-_/])(\d+(?:\.\d+)?)\s*([bm])(?=$|[-_/.])")
_GPU_SHAPE_RE = re.compile(
    r"(?i)(?:^|[-_])(\d+)x(?:h100|h200|a100|b200|l4|l40|gpu)|(?:h100|h200|a100|b200|l4|l40|gpu)[-_](\d+)$"
)
_HOST_PORT_RE = re.compile(r"^[^:\s]+:[1-9][0-9]*$")


class UnknownTrainerError(ValueError):
    """The trainer id is not in the EasyDeL catalog."""

    def __init__(self, trainer_id: object, suggestions: Sequence[str]) -> None:
        self.trainer_id, self.suggestions = trainer_id, list(suggestions)
        hint = f"; did you mean {', '.join(self.suggestions)}?" if self.suggestions else ""
        super().__init__(f"unknown EasyDeL trainer {trainer_id!r}{hint}")


# --------------------------------------------------------------------------- lazy cache & pre-indexed catalog records


class _Cache:
    """Thread-safe bounded-TTL lazy cache so JSON catalogs never load on import."""

    def __init__(self, ttl_s: float = 600.0) -> None:
        self._ttl, self._lock, self._data, self._exp = ttl_s, threading.RLock(), {}, 0.0

    def has_any(self, keys: tuple[str, ...]) -> bool:
        with self._lock:
            if self._data and self._ttl > 0 and time.monotonic() >= self._exp:
                self._data.clear()
            return any(k in self._data for k in keys)

    def get(self, key: str, build: Callable[[], Any]) -> Any:
        now = time.monotonic()
        with self._lock:
            if self._data and self._ttl > 0 and now >= self._exp:
                self._data.clear()
            if key not in self._data:
                if not self._data and self._ttl > 0:
                    self._exp = now + self._ttl
                self._data[key] = build()
            return self._data[key]

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._exp = 0.0


class _TrainerRecord(NamedTuple):
    tid: str
    own_class: str
    etype: str
    header: dict[str, Any]
    fields: dict[str, tuple[dict[str, Any], str]]
    lowered_names: dict[str, str]
    elarge_defaults: dict[str, Any]
    essential_fields: dict[str, str]
    launch_inputs: dict[str, dict[str, Any]]
    choices: dict[str, tuple[tuple[Any, ...], frozenset[str], bool]]
    constraints: tuple[tuple[frozenset[str], dict[str, Any]], ...]
    ordered: tuple[tuple[str, dict[str, Any], str, str, dict[str, Any], int], ...]


_cache = _Cache()
_sizing_cache: tuple[Any, Any] | None = None


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False))


def _kind(v: Any) -> str:
    return "none" if v is None else next((n for t, n in _KIND_TYPES if isinstance(v, t)), type(v).__name__)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _pos_int(v: Any, default: int | None = None, *, min_value: int = 1) -> int | None:
    return v if _is_int(v) and v >= min_value else default


def _first_pos(m: Mapping[str, Any], keys: tuple[str, ...]) -> int | None:
    return next((v for k in keys if (v := _pos_int(m.get(k))) is not None), None)


def _load_json(name: str) -> dict[str, Any]:
    def _read() -> dict[str, Any]:
        data = json.loads(resources.files(__name__).joinpath(name).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise RuntimeError(f"{name} must hold a JSON object")
        return data

    return _cache.get(name, _read)


def _sizing_mods() -> tuple[Any, Any]:
    global _sizing_cache
    if _sizing_cache is None:
        import eyvan.domain.accelerators as acc
        import eyvan.domain.sizing as sz

        _sizing_cache = (acc, sz)
    return _sizing_cache


def _launch_inputs_raw(tid: str, catalog: Mapping[str, Any], essentials: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    etype = catalog["trainers"][tid]["elarge_trainer_type"]
    curated = essentials.get("trainers", {}).get(tid, {}).get("launch_inputs", {})
    inputs = {r: {"required": bool(s["required"]), "why": s["why"]} for r, s in curated.items()}
    for roles, rkey, msg in (
        (_REQUIRES_REWARD, "reward_model", "eLarge build_trainer raises without a reward model."),
        (_REQUIRES_TARGET, "target_model", "eLarge build_trainer raises without a target model."),
    ):
        if etype in roles:
            inputs.setdefault(rkey, {"why": msg})["required"] = True
    return inputs


def _catalog_index() -> tuple[dict[str, str], tuple[str, ...], dict[str, str], tuple[dict[str, Any], ...]]:
    def _build() -> tuple[dict[str, str], tuple[str, ...], dict[str, str], tuple[dict[str, Any], ...]]:
        catalog, essentials = _load_json(CATALOG_RESOURCE), _load_json(ESSENTIALS_RESOURCE)
        trainers: dict[str, Any] = catalog["trainers"]
        aliases = {
            a.lower(): c for a, c in catalog.get("elarge", {}).get("trainer_type_aliases", {}).items() if c in trainers
        }
        for tid, info in trainers.items():
            aliases.update({a.lower(): tid for a in info.get("aliases", ())})
        fams = {
            str(tid): str(mid)
            for mid, ms in essentials.get("modes", {}).items()
            if isinstance(ms, Mapping)
            for tid in ms.get("trainers", ())
        }
        curated, entries = essentials.get("trainers", {}), []
        for tid in sorted(trainers):
            info, etype = trainers[tid], trainers[tid]["elarge_trainer_type"]
            e: dict[str, Any] = {
                "id": tid,
                "class": info["class"],
                "summary": info.get("summary") or "",
                "essential": sorted(curated.get(tid, {}).get("fields", {})),
            }
            if info.get("aliases"):
                e["aliases"] = list(info["aliases"])
            if etype != tid:
                e["elarge_trainer_type"] = etype
            if req := sorted(r for r, s in _launch_inputs_raw(tid, catalog, essentials).items() if s["required"]):
                e["requires"] = req
            if etype in _YAML_UNSUPPORTED:
                e["yaml_launch"] = False
            entries.append(e)
        return aliases, tuple(sorted(set(trainers) | set(aliases))), fams, tuple(entries)

    return _cache.get("cat_idx", _build)


def _format_field(
    name: str,
    entry: Mapping[str, Any],
    owner: str,
    own: str,
    why: str | None,
    defs: Mapping[str, Any],
    ch: Any,
    *,
    compact: bool,
) -> dict[str, Any]:
    out: dict[str, Any] = {"name": name, "type": _clip(entry["type"], _TYPE_CHARS) if compact else entry["type"]}
    if not compact or entry.get("required"):
        out["required"] = bool(entry.get("required", False))
    if "default" in entry:
        d = entry["default"]
        if compact and _size(d) > 200:
            out["default_expr"] = _clip(json.dumps(d, ensure_ascii=False), 120)
        else:
            out["default"] = _rt._clone(d)
    elif (dk := next((k for k in ("default_expr", "default_factory") if k in entry), None)) is not None:
        out[dk] = _clip(entry[dk], 120) if compact else entry[dk]
    if name in defs:
        val = defs[name]
        if not compact or (("default" not in entry or val != entry["default"]) and _size(val) <= 200):
            out["elarge_default"] = _rt._clone(val)
    if entry.get("init_only"):
        out["init_only"] = True
    if compact:
        if ht := (entry.get("help") or entry.get("doc")):
            out["help"] = _clip(ht, _HELP_CHARS)
    else:
        out.update({k: entry[k] for k in ("help", "doc") if entry.get(k)})
        if entry.get("accepts") is not None:
            out["accepts"] = list(entry["accepts"])
    raw_ch = entry.get("choices") if compact else (ch[0] if ch else None)
    if raw_ch:
        out["choices"] = _rt._clone(list(raw_ch[:_MAX_CHOICES] if compact else raw_ch))
        if compact and len(raw_ch) > _MAX_CHOICES:
            out["choices_omitted"] = len(raw_ch) - _MAX_CHOICES
        if entry.get("choices_allow_list") if compact else (ch is not None and ch[2]):
            out["choices_allow_list"] = True
    if owner != own:
        out["inherited_from"] = owner
    if why:
        out["essential"] = why
    return out


def _trainer_record(tid: str) -> _TrainerRecord:
    def _build() -> _TrainerRecord:
        catalog, essentials = _load_json(CATALOG_RESOURCE), _load_json(ESSENTIALS_RESOURCE)
        info, classes, elarge = catalog["trainers"][tid], catalog["classes"], catalog.get("elarge", {})
        own, etype = info["class"], info["elarge_trainer_type"]
        fields = {n: (e, cls) for cls in reversed(info["mro"]) for n, e in classes[cls]["fields"].items()}
        defs = {**elarge.get("base_defaults", {}), **elarge.get("trainer_defaults", {}).get(etype, {})}
        common, specific = essentials.get("common", {}), essentials.get("trainers", {}).get(tid, {})
        ess = {n: w for n, w in {**common.get("fields", {}), **specific.get("fields", {})}.items() if n in fields}
        launch = _launch_inputs_raw(tid, catalog, essentials)
        all_launch = {
            **{k: {"required": True, "why": w} for k, w in common.get("launch", {}).items()},
            **{r: dict(s) for r, s in launch.items()},
        }
        one_of = [_rt._clone(g) for g in (*common.get("one_of", ()), *specific.get("one_of", ()))]
        header = {
            "trainer": tid,
            "class": own,
            "module": info["module"],
            "summary": info.get("summary") or "",
            "mro": list(info["mro"]),
            "elarge_trainer_type": etype,
            "easydel_revision": catalog.get("easydel_revision"),
            "essential": [{"field": n, "why": w} for n, w in ess.items()],
            "essential_one_of": one_of,
            "launch_inputs": all_launch,
        }
        ch: dict[str, tuple[tuple[Any, ...], frozenset[str], bool]] = {}
        for name, (entry, _o) in fields.items():
            raw_c, allow_list = entry.get("choices"), bool(entry.get("choices_allow_list"))
            if not raw_c:
                for cls in info["mro"]:
                    if name in (vc := classes[cls].get("validated_choices", {})):
                        raw_c, allow_list = vc[name], "list" in entry.get("accepts", ())
                        break
            if raw_c:
                ct = tuple(raw_c)
                ch[name] = (ct, frozenset(_kind(c) for c in ct), allow_list)
        chk = tuple(
            (
                frozenset(c.get("fields", ())),
                {"if": c["if"], "message": c.get("message"), "fields": list(c.get("fields", ())), "declared_in": cls},
            )
            for cls in info["mro"]
            for c in classes[cls].get("checks", ())
        )
        ordered = []
        for n, (e, o) in sorted(fields.items(), key=lambda kv: (kv[0] not in ess, kv[1][1] != own, kv[0])):
            hay = f"{n} {n.replace('_', ' ')} {e.get('help') or ''} {e.get('doc') or ''}".lower()
            comp = _format_field(n, e, o, own, ess.get(n), defs, ch.get(n), compact=True)
            ordered.append((n, e, o, hay, comp, _size(comp)))
        low = {n.lower(): n for n in sorted(fields)}
        return _TrainerRecord(tid, own, etype, header, fields, low, defs, ess, launch, ch, chk, tuple(ordered))

    return _cache.get(f"tr:{tid}", _build)


def _schema_index() -> tuple[frozenset[str], ...]:
    def _build() -> tuple[frozenset[str], ...]:
        schema = _load_json(SCHEMA_RESOURCE)
        mix, raw_acts = schema.get("sections", {}).get("mixture", {}), schema.get("actions", {})
        actions = {"custom_step", *raw_acts, *(a for s in raw_acts.values() for a in s.get("aliases", ()))}

        def _pids(entries: Sequence[Mapping[str, Any]]) -> frozenset[str]:
            return frozenset(
                str(v) for e in entries for v in ([e["id"]] if e.get("id") else []) + list(e.get("aliases") or ())
            )

        inf = frozenset(mix.get("inform_text_fields", {})) | frozenset(mix.get("inform_visual_fields", {}))
        tp, rp = _pids(schema.get("tool_parsers", ())), _pids(schema.get("reasoning_parsers", ()))
        return (
            frozenset(schema.get("root_keys", {})),
            frozenset(schema.get("elarge_only_trainer_keys", ())),
            inf,
            tp,
            rp,
            frozenset(actions),
        )

    return _cache.get("sch_idx", _build)


def is_catalog_loaded() -> bool:
    """Return whether any of the shipped EasyDeL JSON catalogs are currently loaded in memory."""

    return _cache.has_any(_JSON_RESOURCES)


def clear_catalog_cache() -> None:
    """Release all lazily loaded EasyDeL knowledge JSON catalogs and derived indices."""

    _cache.clear()


def catalog_sha256() -> str:
    """Deterministic SHA-256 hex ETag over all shipped EasyDeL knowledge JSON resources."""

    def _digest() -> str:
        h, pkg = hashlib.sha256(), resources.files(__name__)
        for name in _JSON_RESOURCES:
            raw = pkg.joinpath(name).read_bytes()
            h.update(name.encode("utf-8") + b"\0" + str(len(raw)).encode("ascii") + b"\0" + raw + b"\0")
        return h.hexdigest()

    return _cache.get("sha256", _digest)


# --------------------------------------------------------------------------- lookup, list, describe, schema


def resolve_trainer_id(trainer_id: str) -> str:
    """Return the canonical catalog id for ``trainer_id`` (case, ``-``/``_`` and alias tolerant)."""

    trainers: dict[str, Any] = _load_json(CATALOG_RESOURCE)["trainers"]
    if not (raw := _rt._nonempty_str(trainer_id)):
        raise UnknownTrainerError(trainer_id, [])
    key, (aliases, pool, _, _) = raw.lower(), _catalog_index()
    for cand in (raw, key, key.replace("-", "_"), key.replace("_", "-")):
        if cand in trainers:
            return cand
        if cand in aliases:
            return aliases[cand]
    suggs = list(
        dict.fromkeys(m if m in trainers else aliases[m] for m in difflib.get_close_matches(key, pool, n=4, cutoff=0.5))
    )
    raise UnknownTrainerError(trainer_id, suggs[:3])


def catalog_info() -> dict[str, Any]:
    """Catalog provenance plus the essentials every trainer shares (training length, model, data, mesh)."""

    cat, common = _load_json(CATALOG_RESOURCE), _load_json(ESSENTIALS_RESOURCE).get("common", {})
    ce = {
        "fields": dict(common.get("fields", {})),
        "one_of": _rt._clone(list(common.get("one_of", ()))),
        "launch": dict(common.get("launch", {})),
    }
    return {
        "easydel_revision": cat.get("easydel_revision"),
        "generated_by": cat.get("generated_by"),
        "trainer_count": len(cat["trainers"]),
        "launcher": f"python -m {ELARGE_MODULE} --config <file.yaml>",
        "common_essential": ce,
    }


def list_trainers() -> list[dict[str, Any]]:
    """Every EasyDeL trainer: id, config class, one-line summary and its trainer-specific essentials."""

    return [{k: (list(v) if isinstance(v, list) else v) for k, v in e.items()} for e in _catalog_index()[3]]


def describe_trainer(
    trainer_id: str, *, include_inherited: bool = True, query: str | None = None, max_chars: int = DEFAULT_MAX_CHARS
) -> dict[str, Any]:
    """Describe a trainer's arguments compactly enough for an LLM tool result."""

    budget = max(_MIN_MAX_CHARS, min(int(max_chars), _MAX_MAX_CHARS))
    rec = _trainer_record(resolve_trainer_id(trainer_id))
    terms = query.lower().split() if query else []
    selected = [
        (n, comp, sz)
        for n, _e, o, hay, comp, sz in rec.ordered
        if (include_inherited or o == rec.own_class) and (not terms or any(t in hay for t in terms))
    ]
    result = {**_rt._clone(rec.header), "total_fields": len(rec.fields), "matched_fields": len(selected), "fields": []}
    if query:
        result["query"] = query
    if rec.etype in _YAML_UNSUPPORTED:
        result["yaml_launch"] = _YAML_UNSUPPORTED[rec.etype]
    if any("elarge_default" in comp for _n, comp, _sz in selected):
        result["defaults_note"] = "`elarge_default` overrides the dataclass `default` when omitted in eLarge YAML."
    size, split_at = _size(result) + 600, 0
    detailed = budget - min(3_000, 24 * len(selected)) if len(selected) > 12 else budget
    for idx, (_n, comp, sz) in enumerate(selected):
        if size + sz + 2 > detailed and result["fields"]:
            break
        result["fields"].append(_rt._clone(comp))
        size, split_at = size + sz + 2, idx + 1
    remaining, more, omitted = selected[split_at:], [], 0
    for name, _c, _s in remaining:
        if size + len(name) + 4 <= budget:
            more.append(name)
            size += len(name) + 4
        else:
            omitted += 1
    if more:
        result["more_fields"] = more
    result["shown_fields"], result["truncated"] = len(result["fields"]), bool(remaining)
    if remaining:
        extra = f" and {omitted} omitted" if omitted else ""
        shown, tot = len(result["fields"]), len(selected)
        result["note"] = f"{shown}/{tot} fields shown; {len(more)} in more_fields{extra}. Use query=<term> for details."
    while _size(result) > budget and result.get("more_fields"):
        result["more_fields"].pop()
    return result


def get_full_catalog() -> dict[str, Any]:
    """Return the complete static EasyDeL workflow catalog (cached JSON resources + ETag)."""

    def _build() -> dict[str, Any]:
        catalog, schema = _load_json(CATALOG_RESOURCE), _load_json(SCHEMA_RESOURCE)
        essentials, (_, _, fams, entries), etag = _load_json(ESSENTIALS_RESOURCE), _catalog_index(), catalog_sha256()
        raw_modes = essentials.get("modes", {})
        modes = {m: raw_modes[m] for m in _MODE_ORDER if m in raw_modes}
        modes.update({m: raw_modes[m] for m in sorted(raw_modes) if m not in modes})
        trainers, by_family = [], {m: [] for m in _MODE_ORDER if modes.get(m, {}).get("trainers")}
        for entry in entries:
            tid, fam = entry["id"], fams.get(entry["id"], "custom")
            enriched = {**entry, "family": fam, "launch_inputs": _launch_inputs_raw(tid, catalog, essentials)}
            trainers.append(enriched)
            by_family.setdefault(fam, []).append(enriched)
        return {
            "etag": etag,
            "catalog_sha256": etag,
            "easydel_revision": catalog.get("easydel_revision"),
            "schema_revision": schema.get("easydel_revision"),
            "generated_by": catalog.get("generated_by"),
            "modes": modes,
            "trainers": trainers,
            "trainers_by_family": by_family,
            "elarge_schema": {
                **{k: schema.get(k, {}) for k in ("root_keys", "sections", "auxiliary_roles", "enums")},
                **{k: list(schema.get(k, ())) for k in ("elarge_only_trainer_keys", "elarge_environment_trainer_keys")},
            },
            "environments": schema.get("environments", {"registered": [], "harnesses": []}),
            **{k: schema.get(k, []) for k in ("tool_parsers", "reasoning_parsers", "benchmarks")},
            **{k: schema.get(k, {}) for k in ("benchmarks_by_category", "actions")},
        }

    return _rt._clone(_cache.get("full_cat", _build))


def get_trainer_schema(trainer_id: str) -> dict[str, Any]:
    """Return the complete untruncated field, constraint, and default schema for one trainer."""

    rec = _trainer_record(resolve_trainer_id(trainer_id))
    cat, schema = _load_json(CATALOG_RESOURCE), _load_json(SCHEMA_RESOURCE)
    ta = cat.get("elarge", {}).get("trainer_type_aliases", {})
    ea = [a for a, t in sorted(ta.items()) if t == rec.etype and a != rec.tid]
    own, ess, defs, ch = rec.own_class, rec.essential_fields, rec.elarge_defaults, rec.choices
    fields_out = [_format_field(n, e, o, own, ess.get(n), defs, ch.get(n), compact=False) for n, e, o, *_ in rec.ordered]
    result: dict[str, Any] = {
        "id": rec.tid,
        **_rt._clone(rec.header),
        "family": _catalog_index()[2].get(rec.tid, "custom"),
        "aliases": list(dict.fromkeys([*cat["trainers"][rec.tid].get("aliases", ()), *ea])),
        "elarge_defaults": _rt._clone(defs),
        "elarge_only_keys": list(schema.get("elarge_only_trainer_keys", ())),
        "elarge_environment_keys": list(schema.get("elarge_environment_trainer_keys", ())),
        "constraints": [_rt._clone(chk) for _fs, chk in rec.constraints],
        "total_fields": len(fields_out),
        "fields": fields_out,
    }
    if rec.etype in _YAML_UNSUPPORTED:
        result["yaml_launch_note"] = _YAML_UNSUPPORTED[rec.etype]
    return result


# --------------------------------------------------------------------------- validate_trainer_arguments & render_launch


def _has_nonfinite(v: Any) -> bool:
    if isinstance(v, float):
        return not math.isfinite(v)
    if isinstance(v, list | tuple):
        return any(_has_nonfinite(i) for i in v)
    return isinstance(v, Mapping) and any(_has_nonfinite(x) for x in v.values())


def _suggest(name: str, names: Sequence[str], *, lowered: Mapping[str, str] | None = None) -> str | None:
    low, lmap = name.lower(), lowered if lowered is not None else {c.lower(): c for c in names}
    if (renamed := _COMMON_RENAMES.get(low)) and renamed.lower() in lmap:
        return lmap[renamed.lower()]
    if low in lmap:
        return lmap[low]
    if match := difflib.get_close_matches(name, names, n=1, cutoff=0.6):
        return match[0]
    containing = [c for c in names if low in c.lower()]
    return min(containing, key=len) if len(name) >= 4 and containing else None


def validate_trainer_arguments(trainer_id: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Check proposed trainer arguments against the catalog before drafting a job."""

    rec = _trainer_record(resolve_trainer_id(trainer_id))
    if not isinstance(arguments, Mapping):
        raise TypeError("arguments must be a mapping of EasyDeL field name to value")

    unknown, suggestions, type_warnings, invalid_choices, notes = [], {}, [], [], []
    for key in sorted(str(k) for k in arguments):
        val = arguments[key]
        if key == "trainer_type":
            notes.append("trainer_type is set from the trainer id; drop it from the arguments.")
            continue
        if key not in rec.fields:
            unknown.append(key)
            if sugg := _suggest(key, tuple(rec.lowered_names.values()), lowered=rec.lowered_names):
                suggestions[key] = sugg
            continue
        entry = rec.fields[key][0]
        if _has_nonfinite(val):
            tw = {"field": key, "value_type": "non-finite number", "expected": entry.get("type"), "accepts": ["finite"]}
            type_warnings.append(tw)
            continue
        kind, accepts = _kind(val), entry.get("accepts")
        if accepts is not None and kind not in accepts:
            type_warnings.append({"field": key, "value_type": kind, "expected": entry["type"], "accepts": accepts})
            continue
        if (choice_spec := rec.choices.get(key)) is None:
            continue
        choices, choice_kinds, allow_list = choice_spec
        vals = list(val) if (kind == "list" and allow_list) else ([val] if kind in choice_kinds else [])
        if bad := [i for i in vals if _kind(i) in choice_kinds and i not in choices]:
            record: dict[str, Any] = {"field": key, "value": _rt._clone(val), "allowed": list(choices)}
            sc = [str(c) for c in choices]
            if close := [
                m for i in bad if isinstance(i, str) for m in difflib.get_close_matches(i, sc, n=1, cutoff=0.5)
            ]:
                record["did_you_mean"] = close
            invalid_choices.append(record)

    missing: list[dict[str, Any]] = [
        {"field": n, "why": w} for n, w in rec.essential_fields.items() if n not in arguments
    ]
    for grp in rec.header["essential_one_of"]:
        if (gf := [n for n in grp.get("fields", ()) if n in rec.fields]) and not any(n in arguments for n in gf):
            missing.append({"any_of": gf, "why": grp.get("why", "")})
    given = set(arguments)
    constraints = [
        {"if": c["if"], "message": c["message"], "declared_in": c["declared_in"]}
        for fs, c in rec.constraints
        if given & fs
    ][:_MAX_CONSTRAINTS]
    if unknown:
        notes.append("eLarge silently drops unknown trainer keys without raising; fix or remove them.")
    if rec.etype in _YAML_UNSUPPORTED:
        notes.append(_YAML_UNSUPPORTED[rec.etype])
    r0 = {"ok": not (unknown or type_warnings or invalid_choices or missing), "trainer": rec.tid, "unknown": unknown}
    r1 = {
        "suggestions": suggestions,
        "missing_essential": missing,
        "type_warnings": type_warnings,
        "invalid_choices": invalid_choices,
    }
    launch = [{"input": k, **s} for k, s in rec.header["launch_inputs"].items()]
    return {**r0, **r1, "constraints": constraints, "launch_inputs_to_confirm": launch, "notes": notes}


def _model_block(value: str | Mapping[str, Any], *, role: str) -> dict[str, Any]:
    if isinstance(value, Mapping):
        if not (block := dict(value)).get("name_or_path"):
            raise ValueError(f"{role} needs name_or_path")
        return block
    if not (s := _rt._nonempty_str(value)):
        raise ValueError(f"{role} must be a model id/path or a model mapping")
    return {"name_or_path": s}


def _sharding_problems(sharding: Mapping[str, Any], num_devices: int | None) -> list[str]:
    dims, axis_names = sharding.get("axis_dims"), sharding.get("axis_names")
    if not isinstance(dims, list | tuple) or not all(_is_int(d) for d in dims):
        return ["sharding.axis_dims must be a list of integers"]
    problems: list[str] = []
    if isinstance(axis_names, list | tuple) and len(axis_names) != len(dims):
        problems.append("sharding.axis_dims and axis_names must have the same length")
    if sum(d == -1 for d in dims) > 1:
        problems.append("sharding.axis_dims may contain at most one -1")
    if any(d == 0 or d < -1 for d in dims):
        problems.append("sharding.axis_dims entries must be positive or -1")
    if num_devices is not None and not problems:
        fixed = math.prod(d for d in dims if d != -1)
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
    """Render a runnable eLarge launch: YAML config, command line and a self-contained shell script."""

    rec = _trainer_record(resolve_trainer_id(trainer_id))
    try:
        trainer_args = json.loads(json.dumps(dict(arguments)))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"trainer arguments must be JSON-compatible data: {exc}") from exc
    validation = validate_trainer_arguments(rec.tid, trainer_args)
    assumptions = [
        f"Entry point: python -m {ELARGE_MODULE} (EasyDeL YAML runner for eLargeModel).",
        "EasyDeL, its dependencies and PyYAML must be installed on the worker.",
    ]
    blocking: list[str] = []

    model_block = _model_block(model, role="model")
    model_block.setdefault("tokenizer", tokenizer or model_block["name_or_path"])
    if rec.etype == "reward" and "task" not in model_block:
        model_block["task"] = "sequence-classification"
        model_block.setdefault("extra_kwargs", {"num_labels": 1})
        assumptions.append("reward trainer: model loaded as sequence-classification with num_labels=1.")

    config: dict[str, Any] = {"model": model_block}
    for role, val in zip(_AUX_ROLES, (reference_model, reward_model, teacher_model, target_model), strict=True):
        if val is None:
            if (spec := rec.launch_inputs.get(role)) and spec.get("required"):
                blocking.append(f"{role} is required for {rec.tid}: {spec['why']}")
            continue
        block = _model_block(val, role=role)
        if role == "reward_model" and not isinstance(val, Mapping):
            block.update({"task": "sequence-classification", "extra_kwargs": {"num_labels": 1}})
            assumptions.append("reward_model loaded as a sequence-classification head with num_labels=1.")
        if role not in rec.launch_inputs:
            assumptions.append(f"{role} given, but {rec.tid} is not known to use it; eLarge may ignore it.")
        config[role] = block
    if "reference_model" in rec.launch_inputs and reference_model is None:
        assumptions.append("No reference_model: the trainer uses a frozen copy of the starting model.")

    if sharding is None:
        mesh: dict[str, Any] = _rt._clone(DEFAULT_SHARDING)
        assumptions.append("sharding not given: default mesh pp=1, dp=1, fsdp=-1 (all chips), ep=tp=sp=1.")
    else:
        mesh = json.loads(json.dumps(dict(sharding)))
        dims, names = mesh.get("axis_dims"), DEFAULT_SHARDING["axis_names"]
        mesh.setdefault("axis_names", list(names[1:] if isinstance(dims, list) and len(dims) == 5 else names))
        mesh.setdefault("auto_shard_model", True)
    blocking.extend(_sharding_problems(mesh, num_devices))

    if isinstance(dataset, Mapping):
        informs = [dict(dataset)]
    elif isinstance(dataset, str):
        if not (loc := _rt._nonempty_str(dataset)):
            raise ValueError("dataset must be a dataset id, file path/glob, or mixture inform mapping")
        src = dataset_type or next((k for suf, k in _FILE_TYPES if loc.lower().rstrip("*/").endswith(suf)), None)
        if src is None:
            is_path = "*" in loc or "://" in loc or loc.startswith(("/", ".", "~"))
            src = None if is_path else "huggingface"
            assumptions.append(
                f"dataset {loc!r} has no file suffix; set dataset_type." if is_path else f"{loc!r} treated as HF id."
            )
        inf: dict[str, Any] = {"data_files": loc, **({"type": src} if src else {})}
        if src in ("huggingface", "hf"):
            inf.update({"split": dataset_split, **({"dataset_split_name": dataset_subset} if dataset_subset else {})})
        if content_field:
            inf["content_field"] = content_field
        informs = [inf]
    elif isinstance(dataset, Sequence) and dataset and all(isinstance(i, Mapping) for i in dataset):
        informs = [dict(i) for i in dataset]
    else:
        raise ValueError("dataset must be a dataset id, file path/glob, or mixture inform mapping(s)")
    t_body = {"trainer_type": rec.etype, **{k: v for k, v in trainer_args.items() if k != "trainer_type"}}
    config["loader"], config["sharding"], config["trainer"] = {"dtype": dtype, "param_dtype": dtype}, mesh, t_body
    config["mixture"], config["actions"] = {"informs": json.loads(json.dumps(informs))}, ["validate", "train"]

    if rec.etype in _YAML_UNSUPPORTED:
        blocking.append(_YAML_UNSUPPORTED[rec.etype])
    if validation["unknown"]:
        blocking.append(f"unknown trainer arguments (silently dropped): {validation['unknown']}")
    if validation["invalid_choices"]:
        blocking.append(f"invalid choices for {[i['field'] for i in validation['invalid_choices']]}")
    if validation["type_warnings"]:
        blocking.append(f"wrong value types for {[i['field'] for i in validation['type_warnings']]}")
    if "save_directory" not in trainer_args:
        assumptions.append("save_directory not set: checkpoints go to EasyDeL-Checkpoints.")
    assumptions.append(f"HF checkpoints load via CPU-only torch {TORCH_CPU_VERSION} wheel declared for the worker.")

    config_yaml = _rt._dump_yaml(config)
    if _HEREDOC in config_yaml:
        raise ValueError("rendered configuration contains the heredoc delimiter")
    argv = ["python", "-m", ELARGE_MODULE, "--config", config_path]
    command = shlex.join(argv)
    script = f"cat > {shlex.quote(config_path)} <<'{_HEREDOC}'\n{config_yaml}{_HEREDOC}\n{command}\n"
    r0 = {"trainer": rec.tid, "elarge_trainer_type": rec.etype, "runnable": not blocking, "blocking": blocking}
    r1 = {"entry_point": ELARGE_MODULE, "command": command, "argv": argv, "dry_run_command": f"{command} --dry-run"}
    r2 = {"config_path": config_path, "config_yaml": config_yaml, "config": config, "script": script}
    return {
        **r0,
        **r1,
        **r2,
        "validation": validation,
        "assumptions": assumptions,
        "dependencies": torch_cpu_requirements(),
    }


# --------------------------------------------------------------------------- hardware, sizing & workflow validation


def _tpu_gen_chips(shape: str, pods: int) -> tuple[str, int] | None:
    acc, sz = _sizing_mods()
    p = acc.parse_tpu_accelerator_type(shape.strip().lower())
    u = sz.TPU_SUFFIX_UNITS_PER_CHIP.get(p.generation) if p is not None else None
    return (p.generation, (p.size // u) * pods) if (p and u and p.size % u == 0) else None


def _hardware_chip_count(hardware: Mapping[str, Any] | None) -> int | None:
    if not isinstance(hardware, Mapping):
        return None
    if (val := _first_pos(hardware, ("num_devices", "chips", "tpu_chips"))) is not None:
        return val
    tc = hardware.get("tpu_chips")
    if isinstance(tc, Mapping) and (val := _first_pos(tc, ("chips", "count", "chip_count"))) is not None:
        return val
    if not (shape := _rt._nonempty_str(hardware.get("shape"))):
        return None
    pods = _pos_int(hardware.get("pods"), 1) or 1
    if (tpu := _tpu_gen_chips(shape, pods)) is not None:
        return tpu[1]
    if (m := _GPU_SHAPE_RE.search(shape.lower())) and (cnt := m.group(1) or m.group(2)) and cnt.isdigit():
        return int(cnt) * pods
    return None


def _estimate_workflow_sizing(
    cfg: Mapping[str, Any], *, actions: Sequence[Any], hardware: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    _, sz = _sizing_mods()
    params = _pos_int(hardware.get("model_parameters")) if isinstance(hardware, Mapping) else None
    if params is None:
        name = cfg["model"].get("name_or_path") if isinstance(cfg.get("model"), Mapping) else None
        if not isinstance(name, str) or not (matches := _MODEL_PARAMS_RE.findall(name.strip())):
            return None
        num, unit = matches[-1]
        if (params := round(float(num) * (1_000_000_000 if unit.lower() == "b" else 1_000_000))) <= 0:
            return None

    loader = cfg.get("loader") if isinstance(cfg.get("loader"), Mapping) else {}
    dtype = _SIZING_DTYPE.get(str(loader.get("dtype") or "bfloat16").strip().lower(), "bfloat16")
    trainer = cfg.get("trainer") if isinstance(cfg.get("trainer"), Mapping) else {}
    if _rt._has_train_action(actions) and trainer:
        rt = str(trainer.get("trainer_type") or "sft").strip().lower()
        st = "dpo" if rt in _DPO_SIZING else "orpo" if rt in _ORPO_SIZING else "grpo" if rt in _GRPO_SIZING else "sft"
        p_len, c_len = _pos_int(trainer.get("max_prompt_length")), _pos_int(trainer.get("max_completion_length"))
        bc_v = cfg["base_config"].get("values") if isinstance(cfg.get("base_config"), Mapping) else {}
        gc = bc_v.get("gradient_checkpointing", "nothing_saveable") if isinstance(bc_v, Mapping) else "nothing_saveable"
        lora = trainer.get("lora_config")
        seq_len = _pos_int(trainer.get("max_length")) or ((p_len + c_len) if (p_len and c_len) else 2048)
        opt = _SIZING_OPT.get(str(trainer.get("optimizer") or "adamw").strip().lower(), "adamw")
        req_kw: dict[str, Any] = dict(
            optimizer=opt,
            trainer=st,
            sequence_length=seq_len,
            global_batch_size=_pos_int(trainer.get("total_batch_size"), 8) or 8,
            gradient_checkpointing=bool(gc) and str(gc).lower() != "none",
            lora_rank=_first_pos(lora, ("r", "rank")) if isinstance(lora, Mapping) else None,
            generation_tokens=_pos_int(trainer.get("max_completion_length"), 0, min_value=0) or 0,
            num_generations=_first_pos(trainer, ("num_generations", "num_return_sequences")) or 1,
        )
    else:
        es = cfg.get("esurge")
        ert = es["runtime"] if isinstance(es, Mapping) and isinstance(es.get("runtime"), Mapping) else {}
        seq_len, gbs = _pos_int(ert.get("max_model_len"), 4096) or 4096, _pos_int(ert.get("max_num_seqs"), 16) or 16
        req_kw = dict(
            optimizer="none",
            trainer="inference",
            sequence_length=seq_len,
            global_batch_size=gbs,
            gradient_checkpointing=False,
        )
    try:
        res = sz.size_job(sz.SizingRequest(shape=sz.shape_from_parameter_count(params), dtype=dtype, **req_kw))
    except ValueError:
        return None
    res["inferred_parameters"] = params
    if isinstance(hardware, Mapping) and isinstance(hardware.get("shape"), str):
        pods = _pos_int(hardware.get("pods"), 1) or 1
        if (tpu := _tpu_gen_chips(hardware["shape"], pods)) is not None and tpu[0] in sz.TPU_HBM_GIB:
            gen, chips = tpu
            hbm, per_chip = sz.TPU_HBM_GIB[gen], round(res["estimate"]["total_gib"] / chips, 2)
            util = round(per_chip / hbm, 3)
            s0 = {"shape": hardware["shape"].strip(), "pods": pods, "chips": chips, "hbm_per_chip_gib": hbm}
            s1 = {"total_hbm_gib": round(hbm * chips, 2), "per_chip_gib": per_chip, "utilization": util}
            res["selected_hardware"] = {**s0, **s1, "fits": util <= sz.DEFAULT_HEADROOM}
    return res


def _parse_yaml_action(item: Any) -> tuple[str | None, Any]:
    if isinstance(item, str):
        return item.strip(), None
    if isinstance(item, Mapping):
        if len(item) == 1:
            name, val = next(iter(item.items()))
            return (str(name).strip() if isinstance(name, str) else None), val
        none_keys = [k for k, v in item.items() if v is None and isinstance(k, str)]
        if len(none_keys) == 1:
            return none_keys[0].strip(), {k: v for k, v in item.items() if k != none_keys[0]} or None
    return None, None


class _V:
    __slots__ = ("errors", "prefix", "schema", "sidx", "warnings")

    def __init__(self, prefix: str) -> None:
        self.errors: list[dict[str, Any]] = []
        self.warnings: list[dict[str, Any]] = []
        self.prefix, self.schema, self.sidx = prefix, _load_json(SCHEMA_RESOURCE), _schema_index()

    def _p(self, path: str, r: bool) -> str:
        return path if (r or not self.prefix) else (f"{self.prefix}.{path}" if path else self.prefix)

    def _add(self, out: list[dict[str, Any]], code: str, path: str, msg: str, sugg: str | None, r: bool) -> None:
        out.append({"code": code, "path": self._p(path, r), "message": msg, **({"suggestion": sugg} if sugg else {})})

    def e(self, code: str, path: str, msg: str, sugg: str | None = None, *, r: bool = False) -> None:
        self._add(self.errors, code, path, msg, sugg, r)

    def w(self, code: str, path: str, msg: str, sugg: str | None = None, *, r: bool = False) -> None:
        self._add(self.warnings, code, path, msg, sugg, r)

    def map(self, val: Any, code: str, path: str, msg: str, r: bool = False) -> Mapping[str, Any] | None:
        if isinstance(val, Mapping):
            return val
        self.e(code, path, msg, r=r)
        return None

    def try_r(self, code: str, path: str, fn: Callable[..., Any], *args: Any, **kw: Any) -> None:
        try:
            fn(*args, **kw)
        except ValueError as exc:
            self.e(code, path, str(exc), r=True)

    def keys(self, m: Mapping[str, Any], known: Any, path: str, *, r: bool = False) -> None:
        kset, klist, pref = set(known), None, self._p(path, r)
        for rk in sorted(m, key=str):
            if (k := str(rk)) in kset:
                continue
            klist = sorted(kset) if klist is None else klist
            sugg = _suggest(k, klist)
            tail = f"; did you mean {sugg!r}?" if sugg else "."
            p = f"{pref}.{k}" if pref else k
            report = self.e if not r and _PRECISION_KEY.search(k) else self.w
            report("unknown_key", p, f"Unknown key {k!r} under {pref or 'root'}{tail}", sugg, r=True)

    def seq(self, rt: Mapping[str, Any], key: str, desc: str) -> Sequence[Any] | None:
        val = rt.get(key) or ()
        if isinstance(val, str) or not isinstance(val, Sequence):
            self.e("invalid_runtime", f"runtime.{key}", f"runtime.{key} must be a list of {desc}.", r=True)
            return None
        return val


def _validate_runtime(
    v: _V, rt: Mapping[str, Any], secret_mounts: Mapping[str, str] | None, allowed_hosts: Sequence[str]
) -> tuple[set[str], bool]:
    hooks_enabled, has_imports = set(), False
    if not rt:
        return hooks_enabled, has_imports

    def check_git(m: Mapping[str, Any], p: str, rc: str, fc: str, req_repo: bool = False) -> None:
        if req_repo and not _rt._nonempty_str(m.get("repo")):
            v.e("invalid_package", f"{p}.repo", "Git package requires non-empty `repo`.", r=True)
        elif m.get("repo"):
            v.try_r(
                rc,
                f"{p}.repo",
                validate_git_repository_url,
                str(m["repo"]).strip() if req_repo else str(m["repo"]),
                allowed_hosts=allowed_hosts,
                resolve_dns=False,
            )
        if m.get("ref"):
            v.try_r(fc, f"{p}.ref", validate_git_ref, str(m["ref"]))

    mode = str(rt.get("install_mode", "easydel_setup"))
    if mode not in INSTALL_MODES:
        v.e("invalid_runtime", "runtime.install_mode", f"Invalid install_mode {mode!r}.", r=True)
    elif mode == "easydel_setup":
        check_git(rt, "runtime", "invalid_runtime", "invalid_runtime")
    elif mode == "custom_setup" and not _rt._nonempty_str(rt.get("custom_setup_script")):
        v.e("invalid_runtime", "runtime.custom_setup_script", "custom_setup_script required.", r=True)

    for key, desc, code, fn in (
        ("extra_elarge_args", "strings", "invalid_runtime", _rt._check_extra_elarge_arg),
        ("python_imports", "dotted module paths", "invalid_python_import", validate_python_import),
    ):
        if (items := v.seq(rt, key, desc)) is not None:
            has_imports = has_imports or (key == "python_imports" and len(items) > 0)
            for i, item in enumerate(items):
                v.try_r(code, f"runtime.{key}[{i}]", fn, str(item))

    valid_t = set(HOOK_TARGETS)
    for i, raw in enumerate(v.seq(rt, "python_hooks", "hook objects") or ()):
        p = f"runtime.python_hooks[{i}]"
        if (h := v.map(raw, "invalid_hook", p, "Hook entry must be a mapping.", True)) is None:
            continue
        target = str(h.get("target") or "")
        if target not in valid_t:
            v.e("invalid_hook", f"{p}.target", f"Invalid target {target!r}; expected {sorted(valid_t)}.", r=True)
        v.try_r("invalid_hook_entrypoint", f"{p}.entrypoint", validate_hook_entrypoint, str(h.get("entrypoint") or ""))
        if h.get("enabled", True) and target in valid_t:
            hooks_enabled.add(target)

    for i, raw in enumerate(v.seq(rt, "extra_packages", "package mappings") or ()):
        p = f"runtime.extra_packages[{i}]"
        if (pkg := v.map(raw, "invalid_package", p, "Package entry must be a mapping.", True)) is None:
            continue
        kind = str(pkg.get("kind") or "git")
        if kind == "git":
            check_git(pkg, p, "invalid_package_repo", "invalid_package_ref", req_repo=True)
            auth = _rt._nonempty_str(pkg.get("auth_secret_mount"))
            if auth and isinstance(secret_mounts, Mapping) and auth not in secret_mounts:
                v.w("missing_secret_mount", f"{p}.auth_secret_mount", f"auth_secret_mount={auth!r} not mounted.", r=True)
        elif kind == "pypi":
            if not _rt._nonempty_str(pkg.get("package_spec")):
                v.e("invalid_package", f"{p}.package_spec", "PyPI package requires `package_spec`.", r=True)
        else:
            v.e("invalid_package", f"{p}.kind", f"Kind must be 'git' or 'pypi', got {kind!r}.", r=True)
    return hooks_enabled, has_imports


# Additional runtime constraints not expressed by the eLarge TypedDict catalog.
# QuantProvider.from_preset takes strings, not QuantizationConfig dtypes.
_TRAINING_PRESETS = frozenset(
    "w4a16 w8a16 nf4a16 nf4 int4 int8 fp8 fp8_e4m3 fp8_e4m3b11 fp8_e5m2 fp4 fp4_e2m1 mxfp4 deepseek_fp8".split()
)
_QUANT_GROUPS = (16, 32, 64, 128, 256, 512, 1024)
_SERVE_ACTIONS = ("serve", "server", "serve_replica")
_PRECISION_KEY = re.compile(r"(?:^|_)(?:quant\w*|dtype|precision)(?:_|$)", re.I)
# coerce_dtype silently falls back to float32 on unknown input. Include the
# eLarge abbreviations and explicit numeric dtype names used by manual YAML.
_LOADER_DTYPE = re.compile(
    r"bf16|bfloat16|(?:f|fp|float)(?:16|32|64)|mxfp[48]|nvfp8|float4_e2m1fn|"
    r"(?:fp|float)8(?:_e(?:3m4|4m3(?:fn|fnuz|b11fnuz)?|5m2(?:fnuz)?|8m0fnu))?|u?int(?:4|8|16|32|64)",
    re.I,
)


def _validate_loader_precision(v: _V, block: Mapping[str, object], path: str) -> None:
    for key in ("dtype", "param_dtype"):
        value = block.get(key)
        if value is not None and (not isinstance(value, str) or not _LOADER_DTYPE.fullmatch(value)):
            v.e("invalid_choice", f"{path}.{key}", "Unsupported dtype; unknown names can fall back to float32.")
    precision = block.get("precision")
    choices = v.schema["sections"]["loader"]["fields"]["precision"]["suggested_choices"]
    if precision is None or (_is_int(precision) and precision in (0, 1, 2)):
        return
    if not isinstance(precision, str) or precision.strip().lower() not in choices:
        v.e("invalid_choice", f"{path}.precision", "Unsupported precision; unknown names can fall back to DEFAULT.")


def _quant_fields(v: _V, value: object, path: str, fields: Mapping[str, dict]) -> dict:
    """Check before interpreting: in particular, bool('false') would turn quantization on."""
    block = v.map(value, "invalid_type", path, f"`{path}` must be a mapping.")
    checked = {}
    for key, raw in (block or {}).items():
        field = fields.get(key)
        location = f"{path}.{key}"
        if field is None:
            hint = "dtype" if key == "quant_type" and "dtype" in fields else _suggest(str(key), sorted(fields))
            tail = f" Review `{hint}` in YAML; no automatic conversion was made." if hint else ""
            v.e("unknown_key", location, f"Unknown quantization field {key!r}.{tail}", hint)
        elif raw is None and key in ("runtime_dtype", "bits", "group_size", "activation_bits") and "dtype" in fields:
            continue  # QuantizationConfig.to_dict() includes null optional parameters.
        elif field.get("accepts") and _kind(raw) not in field["accepts"]:
            v.e("invalid_type", location, f"Expected {field['type']}.")
        elif raw is not None and field.get("choices") and raw not in field["choices"]:
            v.e("invalid_choice", location, f"Unsupported {key}; catalog choices: {field['choices']}.")
        else:
            checked[key] = raw
    return checked


def _validate_quant_tensor(v: _V, q: dict, key: str, path: str) -> None:
    fields = v.schema["sections"]["quantization"]["model_quantization_fields"]
    tensor = _quant_fields(v, q[key] if q.get(key) is not None else {}, path, fields)
    kv = key == "kv_cache"

    def error(field: str, message: str) -> None:
        v.e("invalid_value", f"{path}.{field}", message)

    method = None if kv else q.get("method")
    shorthand = "int8" if method == "a8bit" else method
    dtype = tensor.get("dtype", shorthand)
    if shorthand is not None and (shorthand not in fields["dtype"]["choices"] or shorthand != dtype):
        v.e("invalid_choice", "quantization.method", "Unknown method or conflict with `model.dtype`.")
        return
    if not dtype:
        if isinstance(q.get(key), Mapping) and "dtype" not in q[key]:
            error("dtype", "Specify dtype explicitly; do not rely on implicit NF4.")
        return

    # Packed EasyQuantizer outputs are tuples, not cache arrays. TurboQuant needs
    # a distinct TurboQuantConfig which eLarge YAML cannot construct here.
    if tensor.get("jax_native"):
        error("jax_native", "Native array dispatch is not supported by this workflow contract.")
    if kv:
        if tensor.get("simulate") is not True:
            error("simulate", "KV cache requires explicit simulate: true; this does not compress storage.")
        for field in ("pattern", "runtime_dtype", "activation_bits", "activation_policy"):
            if tensor.get(field) is not None:
                error(field, "This weight-only option has no effect on KV cache writes.")
    elif tensor.get("simulate"):
        error("simulate", "Model loading packs weights; it does not simulate quantization.")

    preset = re.fullmatch(r"w([48])a(4|8|16)", dtype)
    if dtype in ("binary", "ternary") or (kv and preset):
        error("dtype", f"{dtype} is not a supported {key} storage format for this workflow.")
        return
    bits, group, activation = tensor.get("bits"), tensor.get("group_size"), tensor.get("activation_bits")
    if not kv:
        for option, target in (("linear_pattern", "pattern"), ("linear_group_size", "group_size")):
            if q.get(option) is not None and tensor.get(target) not in (None, q[option]):
                error(target, f"Overridden by `quantization.{option}`.")
        if q.get("group_size") is not None and (group is not None or q.get("linear_group_size") is not None):
            v.e("invalid_value", "quantization.group_size", "Shadowed by model.group_size or linear_group_size.")
        if q.get("linear_group_size") is not None:
            group = q["linear_group_size"]
        elif group is None:
            group = q.get("group_size")
        if group is None and method is not None and not preset and dtype != "channelwise":
            group = 128  # eLarge's method shorthand injects its default group size.
    if preset or dtype == "channelwise":
        if group is not None:
            error("group_size", "Channelwise storage ignores group_size.")
        if bits is not None and (bits not in (4, 8) or (preset and bits != int(preset[1]))):
            error("bits", "Channelwise weights require 4 or 8 bits matching the preset.")
    elif dtype.startswith(("mxfp", "nvfp")):
        required = 32 if dtype.startswith("mx") else 16
        if group not in (None, required):
            error("group_size", f"{dtype} requires group_size={required}.")
        if bits not in (None, int(dtype[-1])):
            error("bits", f"{dtype} requires bits={dtype[-1]}.")
    else:
        if group is not None and group not in _QUANT_GROUPS:
            error("group_size", f"Expected a group size in {_QUANT_GROUPS}.")
        if bits is not None and (bits not in range(2, 9) or (dtype == "nf4" and bits != 4)):
            error("bits", "NF4 requires 4 bits; affine/int8 support 2 through 8.")
    if preset or tensor.get("activation_policy") == "explicit":
        if not preset and dtype != "channelwise":
            error("activation_policy", "Explicit activations require channelwise weights.")
        if tensor.get("runtime_dtype") not in (None, "channelwise"):
            error("runtime_dtype", "Explicit activations require channelwise dispatch.")
        if preset and activation not in (None, int(preset[2])):
            error("activation_bits", "Activation bits must match the matmul preset.")
        if not preset and (activation is None or (activation == 4 and bits != 4)):
            error("activation_bits", "Explicit activations require bits; 4-bit activations need 4-bit weights.")
    elif not kv and activation is not None:
        error("activation_bits", "Ignored unless activation_policy is explicit.")


def _validate_quantization(v: _V, cfg: Mapping[str, object], actions: Sequence[object]) -> None:
    schema = v.schema["sections"]["quantization"]
    q = _quant_fields(v, cfg.get("quantization", {}), "quantization", schema["fields"])
    base = cfg.get("base_config")
    values = base.get("values") if isinstance(base, Mapping) else None
    values = values if isinstance(values, Mapping) else {}

    def error(field: str, message: str) -> None:
        v.e("invalid_value", f"quantization.{field}", message)

    has_model = q.get("model") is not None or q.get("method") is not None
    if has_model:
        if q.get("apply_quantization", q.get("method") is not None) is not True:
            error("apply_quantization", "Set apply_quantization: true to apply weights or remove the weight request.")
        _validate_quant_tensor(v, q, "model", "quantization.model")
    for key in ("group_size", "linear_group_size", "linear_pattern"):
        if q.get(key) is not None and not has_model:
            error(key, "Ignored without a model dtype or method.")
    if q.get("platform") is not None:
        error("platform", "Ignored by the eLarge loader; use the platform section instead.")
    if q.get("kv_cache") is not None:
        _validate_quant_tensor(v, q, "kv_cache", "quantization.kv_cache")
    if q.get("kv_cache") is not None or values.get("kv_cache_quantization_config") is not None:
        if values.get("use_sharded_kv_caching"):
            error("kv_cache", "Incompatible with use_sharded_kv_caching.")
        if any((_parse_yaml_action(a)[0] or "").lower().replace("-", "_") in _SERVE_ACTIONS for a in actions):
            error("kv_cache", "KV simulation is not supported for eSurge paged serving.")
    for key, field in (("model", "quantization_config"), ("kv_cache", "kv_cache_quantization_config")):
        if field in values and (has_model if key == "model" else q.get(key) is not None):
            error(key, f"Conflicting precision source: base_config.values.{field}.")
        if values.get(field) is not None:
            _validate_quant_tensor(v, {key: values[field]}, key, f"base_config.values.{field}")
            if key == "model" and not q.get("apply_quantization"):
                error("apply_quantization", "Applying a base weight quantizer requires apply_quantization: true.")

    training = q.get("training")
    if training == "intmp":
        if not _rt._nonempty_str(q.get("training_config_path")):
            error("training_config_path", "intmp requires a per-module JSON configuration path.")
    elif training is not None and training.lower() not in _TRAINING_PRESETS:
        error("training", f"Expected a training preset: {', '.join(sorted(_TRAINING_PRESETS))}, intmp.")
    if "training_config_path" in q and training != "intmp":
        error("training_config_path", "Only intmp reads training_config_path.")
    for field, check in (("training_module_path", _rt._nonempty_str), ("training_tile_size", _pos_int)):
        if field in q and (not training or training == "intmp" or not check(q[field])):
            error(field, "Requires a training preset other than intmp and a non-empty path or positive tile size.")


def _validate_sections(v: _V, cfg: Mapping[str, Any], hw_chips: int | None, has_imports: bool) -> None:
    sections, (known_root, _, inform_known, tool_p, reason_p, _) = v.schema.get("sections", {}), v.sidx
    v.keys(cfg, known_root, "")
    for mk in ("model", *_AUX_ROLES):
        if cfg.get(mk) is None or (blk := v.map(cfg[mk], "invalid_section", mk, f"`{mk}` must be a mapping.")) is None:
            continue
        v.keys(blk, sections["model"]["fields"], mk)
        if not _rt._nonempty_str(blk.get("name_or_path")):
            v.e("missing_required_field", f"{mk}.name_or_path", f"`{mk}.name_or_path` is required.")
    if "model" not in cfg:
        v.e("missing_required_section", "model", "eLarge config requires a `model` section with `name_or_path`.")

    for skey, with_roles, subs in _SECTION_RULES:
        sec = sections.get(skey, {})
        keys = (skey, *(f"{r}_{skey}" for r in _ROLE_PREFIXES)) if with_roles else (skey,)
        for k in keys:
            if isinstance(blk := cfg.get(k), Mapping):
                v.keys(blk, sec.get("fields", {}), k)
                if skey == "loader":
                    _validate_loader_precision(v, blk, k)
                for sub_k, sf_k in subs:
                    if isinstance(blk.get(sub_k), Mapping) and sec.get(sf_k):
                        v.keys(blk[sub_k], sec[sf_k], f"{k}.{sub_k}")

    if isinstance(mix := cfg.get("mixture"), Mapping) and (informs := mix.get("informs")) is not None:
        if not isinstance(informs, list):
            v.e("invalid_type", "mixture.informs", "`mixture.informs` must be a list of inform mappings.")
        else:
            for i, inf in enumerate(informs):
                if isinstance(inf, Mapping):
                    v.keys(inf, inform_known, f"mixture.informs[{i}]")

    if isinstance(es := cfg.get("esurge"), Mapping):
        es_sch = sections.get("esurge", {})
        v.keys(es, es_sch.get("fields", {}), "esurge")
        for sn, ss in es_sch.get("subsections", {}).items():
            if isinstance(es.get(sn), Mapping):
                v.keys(es[sn], ss.get("fields", {}), f"esurge.{sn}")
        parsing = es.get("parsing") if isinstance(es.get("parsing"), Mapping) else {}
        for field, valid, label in (
            ("tool_parser", tool_p, "tool parser"),
            ("reasoning_parser", reason_p, "reasoning parser"),
        ):
            if (pval := _rt._nonempty_str(parsing.get(field))) and pval.lower() != "auto" and pval not in valid:
                sugg = _suggest(pval, sorted(valid))
                msg = f"Unknown {label} {parsing[field]!r}" + (f"; did you mean {sugg!r}?" if sugg else ".")
                (v.w if has_imports else v.e)("unknown_parser", f"esurge.parsing.{field}", msg, sugg)

    if isinstance(cfg.get("serve"), Mapping) and cfg["serve"].get("tool_parser_name") is not None:
        v.e("deprecated_field", "serve.tool_parser_name", "Deprecated; use `esurge.parsing.tool_parser`.")

    primary = cfg.get("sharding")
    if primary is not None:
        v.map(primary, "invalid_section", "sharding", "`sharding` must be a mapping.")
    p_dims = (
        list(primary["axis_dims"]) if isinstance(primary, Mapping) and primary.get("axis_dims") is not None else None
    )
    for sk in ("sharding", *(f"{r}_sharding" for r in _ROLE_PREFIXES)):
        if not isinstance(sh := cfg.get(sk), Mapping):
            continue
        v.keys(sh, sections["sharding"]["fields"], sk)
        if "axis_dims" in sh:
            for prob in _sharding_problems(sh, hw_chips):
                v.e("sharding_invalid", f"{sk}.axis_dims", prob)
            if sk != "sharding" and p_dims is not None and list(sh["axis_dims"]) != p_dims:
                v.w("auxiliary_sharding_mismatch", f"{sk}.axis_dims", f"`{sk}.axis_dims` differs from primary.")


def _validate_actions(v: _V, actions: Sequence[Any]) -> None:
    serve_sch, known_actions = v.schema.get("sections", {}).get("serve", {}), v.sidx[5]
    serve_f, rep_f, known_sorted = serve_sch.get("fields", {}), serve_sch.get("replicas_fields", {}), None
    for i, item in enumerate(actions):
        name, val = _parse_yaml_action(item)
        if not name:
            v.e("invalid_action", f"actions[{i}]", f"Invalid action item: {item!r}.", r=True)
            continue
        norm = name.lower().replace("-", "_")
        if norm not in known_actions:
            known_sorted = sorted(known_actions) if known_sorted is None else known_sorted
            sugg = _suggest(norm, known_sorted)
            tail = f"; did you mean {sugg!r}?" if sugg else "."
            v.e("unknown_action", f"actions[{i}]", f"Unknown action {name!r}{tail}", sugg, r=True)
            continue
        if norm == "eval":
            if not isinstance(val, Mapping) or not val.get("tasks"):
                v.e("missing_required_field", f"actions[{i}].eval.tasks", "`eval` requires `tasks`.", r=True)
            elif "num_fewshot" in val and not _is_int(val["num_fewshot"]):
                v.e("invalid_type", f"actions[{i}].eval.num_fewshot", "`eval.num_fewshot` must be int.", r=True)
        elif norm == "serve_replica":
            p = f"actions[{i}].serve_replica"
            if (m := v.map(val, "invalid_action", p, "`serve_replica` requires a mapping.", True)) is None:
                continue
            if "control_port" not in m or isinstance(m["control_port"], bool):
                v.e("missing_required_field", f"{p}.control_port", "`control_port` is required.", r=True)
            if not m.get("auth_token"):
                v.e("missing_required_field", f"{p}.auth_token", "`auth_token` is required.", r=True)
        elif norm in {"serve", "server"} and val is not None:
            p = f"actions[{i}].serve"
            if (m := v.map(val, "invalid_action", p, "`serve` action must be a mapping.", True)) is None:
                continue
            v.keys(m, serve_f, p, r=True)
            if m.get("tool_parser_name") is not None:
                v.e("deprecated_field", f"{p}.tool_parser_name", "Use `esurge.parsing.tool_parser`.", r=True)
            if "workers" in m and m["workers"] != 1:
                v.e("invalid_value", f"{p}.workers", "`serve.workers` must be 1.", r=True)
            if m.get("reload") is True:
                v.e("invalid_value", f"{p}.reload", "`serve.reload` is not supported.", r=True)
            if m.get("replicas") is not None:
                rp = f"{p}.replicas"
                if (rep := v.map(m["replicas"], "invalid_type", rp, "`serve.replicas` must be mapping.", True)) is None:
                    continue
                v.keys(rep, rep_f, rp, r=True)
                if (eps := rep.get("endpoints")) is not None:
                    if not isinstance(eps, list) or not eps:
                        v.e("invalid_value", f"{rp}.endpoints", "endpoints must be non-empty.", r=True)
                    else:
                        for j, ep in enumerate(eps):
                            if not isinstance(ep, str) or not _HOST_PORT_RE.fullmatch(ep.strip()):
                                v.e("invalid_value", f"{rp}.endpoints[{j}]", f"{ep!r} must be host:port.", r=True)
                elif (cnt := rep.get("count")) is not None and not (_is_int(cnt) and cnt >= 2):
                    v.e("invalid_value", f"{rp}.count", "`serve.replicas.count` must be >= 2.", r=True)


def _validate_trainer(v: _V, cfg: Mapping[str, Any], hooks_enabled: set[str], has_imports: bool) -> None:
    if (raw_t := cfg.get("trainer")) is None:
        return
    if (tcfg := v.map(raw_t, "invalid_section", "trainer", "`trainer` must be a mapping.")) is None:
        return
    if (raw_tt := tcfg.get("trainer_type")) is None:
        raw_tt = "sft"
        v.w("defaulted_trainer_type", "trainer.trainer_type", "`trainer.trainer_type` omitted; assuming 'sft'.")
    try:
        rec = _trainer_record(resolve_trainer_id(str(raw_tt)))
    except UnknownTrainerError as exc:
        v.e("unknown_trainer", "trainer.trainer_type", str(exc), exc.suggestions[0] if exc.suggestions else None)
        return

    t_val = validate_trainer_arguments(
        rec.tid, {k: val for k, val in tcfg.items() if k != "trainer_type" and k not in v.sidx[1]}
    )
    for unk in t_val["unknown"]:
        sugg = t_val["suggestions"].get(unk)
        tail = f"; did you mean {sugg!r}?" if sugg else " (silently dropped)."
        v.e("unknown_trainer_field", f"trainer.{unk}", f"Unknown trainer arg {unk!r} for {rec.tid!r}{tail}", sugg)
    for tw in t_val["type_warnings"]:
        v.e("invalid_type", f"trainer.{tw['field']}", f"Invalid type {tw['value_type']!r}; want {tw.get('expected')}.")
    allow_opt = has_imports or ("register_optimizer" in hooks_enabled)
    for ic in t_val["invalid_choices"]:
        if ic["field"] == "optimizer" and allow_opt and isinstance(ic["value"], str):
            v.w("custom_optimizer", "trainer.optimizer", f"Optimizer {ic['value']!r} assumed registered via extension.")
        else:
            sugg = ic["did_you_mean"][0] if ic.get("did_you_mean") else None
            v.e("invalid_choice", f"trainer.{ic['field']}", f"Invalid {ic['value']!r}; allowed: {ic['allowed']}.", sugg)

    def tc(field: str, msg: str) -> None:
        v.e("trainer_constraint", f"trainer.{field}", msg)

    if _is_int(gbs := tcfg.get("generation_batch_size")):
        tbs = tcfg.get("total_batch_size", rec.elarge_defaults.get("total_batch_size", 32))
        if tcfg.get("steps_per_generation") is not None:
            tc("generation_batch_size", "`generation_batch_size` and `steps_per_generation` conflict.")
        if gbs <= 0:
            tc("generation_batch_size", "`generation_batch_size` must be > 0.")
        elif _is_int(tbs) and tbs > 0 and gbs % tbs != 0:
            tc("generation_batch_size", f"`generation_batch_size` ({gbs}) is not divisible by {tbs}.")
    if tcfg.get("dynamic_sampling") is True:
        keys = ("num_generations", "num_return_sequences")
        ng = next((m[k] for m in (tcfg, rec.elarge_defaults) for k in keys if m.get(k) is not None), None)
        if _is_int(ng) and ng < 2:
            tc("dynamic_sampling", f"`dynamic_sampling=True` requires num_generations >= 2, got {ng}.")
    if rec.etype == "agent_flow":
        if str(tcfg.get("base_trainer_type") or "grpo").strip().lower() in {"agent_flow", "agent-flow"}:
            tc("base_trainer_type", "`base_trainer_type` cannot be 'agent_flow'.")
        if _is_int(mt := tcfg.get("max_turns")) and mt <= 0:
            tc("max_turns", f"`max_turns` must be positive, got {mt}.")

    has_rm = isinstance(cfg.get("reward_model"), Mapping) and bool(cfg["reward_model"])
    has_env_hook = "env_factory" in hooks_enabled
    has_env_cfg = bool(tcfg.get("environment") or tcfg.get("prime_hub_envs"))
    if rec.etype in _WORKFLOW_REQUIRES_REWARD and not (
        has_rm or "reward_func" in hooks_enabled or has_env_hook or (rec.etype in _ENV_CAPABLE_RL and has_env_cfg)
    ):
        v.e("missing_reward_signal", "trainer", f"Trainer {rec.tid!r} requires reward_model, env, or reward/env hook.")
    if rec.etype == "agentic-moshpit" and not has_env_hook:
        v.e("missing_env_factory", "trainer", "Trainer 'agentic-moshpit' requires an enabled `env_factory` hook.")
    for rset, akey in ((_REQUIRES_TARGET, "target_model"), (_REQUIRES_TEACHER, "teacher_model")):
        if rec.etype in rset and not cfg.get(akey):
            v.e("missing_auxiliary_model", akey, f"Trainer {rec.tid!r} requires `{akey}`.")


def validate_elarge_document(
    elarge_yaml_or_dict: Mapping[str, Any] | str,
    *,
    runtime: Mapping[str, Any] | None = None,
    hardware: Mapping[str, Any] | None = None,
    environment: Mapping[str, str] | None = None,
    secret_mounts: Mapping[str, str] | None = None,
    allowed_git_hosts: Sequence[str] = DEFAULT_ALLOWED_GIT_HOSTS,
) -> dict[str, Any]:
    """Validate a complete ``eLarge`` workflow document alongside runtime, hardware, and secrets."""

    def _fail(err: dict[str, Any]) -> dict[str, Any]:
        return dict(valid=False, normalized_config=None, canonical_yaml=None, errors=[err], warnings=[], sizing=None)

    if isinstance(elarge_yaml_or_dict, str):
        import yaml

        try:
            loaded = _rt._load_yaml(elarge_yaml_or_dict)
        except yaml.YAMLError as exc:
            err: dict[str, Any] = {"code": "yaml_syntax_error", "path": "", "message": f"Invalid YAML syntax: {exc}"}
            if (mark := getattr(exc, "problem_mark", None)) is not None:
                err["line"], err["column"] = int(mark.line) + 1, int(mark.column) + 1
            return _fail(err)
        if not isinstance(loaded, dict):
            return _fail(
                {"code": "invalid_document", "path": "", "message": f"Root must be dict, got {type(loaded).__name__}."}
            )
        doc: dict[str, Any] = _rt._clone(loaded)
    elif isinstance(elarge_yaml_or_dict, Mapping):
        doc = _rt._clone(dict(elarge_yaml_or_dict))
    else:
        return _fail({"code": "invalid_document", "path": "", "message": "Document must be mapping or YAML string."})

    wkey = next((k for k in ("config", "elarge_model", "elm") if k in doc), None)
    v = _V(wkey or "")
    if wkey is not None:
        wrapped = v.map(doc.get(wkey), "invalid_section", wkey, f"`{wkey}` must be a mapping.", True)
        cfg: dict[str, Any] = dict(wrapped) if wrapped is not None else {}
    else:
        cfg = {k: val for k, val in doc.items() if k != "actions"}

    raw_actions, actions = doc.get("actions"), []
    if raw_actions is None:
        v.w("missing_actions", "actions", "No `actions:` list specified (e.g. `['validate', 'train']`).", r=True)
    elif isinstance(raw_actions, list):
        actions = list(raw_actions)
    elif isinstance(raw_actions, str | Mapping):
        actions = [raw_actions]
    else:
        v.e("invalid_actions", "actions", f"`actions` must be a list, got {type(raw_actions).__name__}.", r=True)

    v.errors.extend(dict(f) for f in scan_workflow_secrets(elarge_config=doc, environment=environment, runtime=runtime))
    if isinstance(environment, Mapping) and isinstance(secret_mounts, Mapping):
        for k in sorted(set(environment) & set(secret_mounts), key=str):
            v.e("secret_mount_collision", f"secret_mounts.{k}", f"Secret mount {k!r} collides with env var.", r=True)

    hooks_enabled, has_imports = _validate_runtime(
        v, dict(runtime) if isinstance(runtime, Mapping) else {}, secret_mounts, allowed_git_hosts
    )
    if isinstance(hardware, Mapping):
        ckpt = bool(hardware.get("checkpointable", False))
        for field in ("checkpoint_hook", "checkpoint_output_uri"):
            if ckpt != (_rt._nonempty_str(hardware.get(field)) is not None):
                v.e("invalid_hardware", f"hardware.{field}", f"{field} requires checkpointable={ckpt}.", r=True)

    _validate_sections(v, cfg, _hardware_chip_count(hardware), has_imports)
    _validate_quantization(v, cfg, actions)
    _validate_actions(v, actions)
    _validate_trainer(v, cfg, hooks_enabled, has_imports)
    sizing = _estimate_workflow_sizing(cfg, actions=actions, hardware=hardware)
    r0 = {"valid": not v.errors, "normalized_config": doc, "canonical_yaml": _rt._dump_yaml(doc)}
    return {**r0, "errors": v.errors, "warnings": v.warnings, "sizing": sizing}
