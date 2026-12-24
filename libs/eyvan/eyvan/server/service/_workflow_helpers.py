# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pure, non-transactional helpers for EasyDeL workflows."""

from __future__ import annotations

import asyncio
import base64
import copy
import difflib
import hashlib
import inspect
import json
import logging
import math
import re
import secrets
import typing as tp
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ValidationError

from eyvan import records as rec
from eyvan.assistant_knowledge import get_full_catalog, render_elarge_workflow, validate_elarge_document
from eyvan.assistant_knowledge.runtime import resolve_git_ref
from eyvan.assistant_knowledge.security import (
    SECRET_TOKEN_PREFIXES,
    DnsResolver,
    validate_env_var_name,
    validate_git_ref,
    validate_git_repository_url,
)
from eyvan.domain.spend import spend_of
from eyvan.secrets import matching_secret_reference_root
from eyvan.server.service._control_plane.shared import (
    RepositorySession,
    _fingerprint,
    build_audit_event,
    coerce_enum,
    coerce_model,
    coerce_string_dict,
    validate_secret_mounts_policy,
)
from eyvan.server.service.authz import Authorizer
from eyvan.server.service.errors import AuthorizationError, InputError
from eyvan.server.service.state import TERMINAL_WORKLOAD_STATES

logger = logging.getLogger(__name__)
_M = tp.TypeVar("_M", bound=BaseModel)

_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_SAFE_OVERRIDE_SEGMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{0,95}$")
_ACTIVE_PERMS = (
    rec.Permission.READ,
    rec.Permission.SUBMIT,
    rec.Permission.OPERATE,
    rec.Permission.MANAGE_PROJECT,
    rec.Permission.MANAGE_FLEET,
)
_STARTED_STATES = frozenset(
    {rec.WorkloadState.RUNNING, rec.WorkloadState.CHECKPOINTING, rec.WorkloadState.CANCELLING, *TERMINAL_WORKLOAD_STATES}
)
_INHERITED_SECTIONS = ("model", "loader", "sharding", "quantization", "base_config", "esurge")
_SUBMIT_HW_FIELDS = (
    "pods zone max_retries max_failure_retries max_preemption_retries checkpointable checkpoint_hook "
    "checkpoint_output_uri priority_band checkpoint_grace_seconds reclaim_policy estimated_duration_seconds "
    "named_assets tpu_chips cross_region_transfer_policy"
).split()
_SECURITY_MARKERS = (
    "not permitted",
    "non-public ip",
    "ssrf",
    "only https port 443",
    "https://",
    "redirected away from https",
    "embedded username/password",
    "not a valid git",
    "whitespace or control characters",
    "must not contain query",
    "must include a hostname",
    "not owner/name",
)
_EVAL_OPTION_SPECS: dict[str, tuple[str, float, float]] = {
    "max_tokens": ("int", 1, 2_097_152),
    "k": ("int", 1, 256),
    "concurrency": ("int", 1, 1024),
    "claude_max_output_tokens": ("int", 1, 2_097_152),
    "max_retries": ("int", 0, 100),
    "num_fewshot": ("int", 0, 100),
    "limit": ("int", 1, 1_000_000),
    "temperature": ("float", 0.0, 5.0),
    "top_p": ("float_open_lo", 0.0, 1.0),
    "reasoning_effort": ("str", 0, 64),
    "agent": ("str", 0, 128),
    "output_dir": ("str", 0, 512),
}
_DICT_FIELDS = ("environment", "secret_mounts", "labels")
_RUNNABLE_KEYS = ("elarge_config", "elarge_yaml", "runtime", "hardware", "tracking", *_DICT_FIELDS)
_REV_FIELDS = ("elarge_config", "elarge_yaml_raw", "runtime", "hardware", "tracking", *_DICT_FIELDS)
_UNSET: tp.Any = object()

RefResolverFn: tp.TypeAlias = tp.Callable[[str, str], str | tuple[str, str] | tp.Awaitable[str | tuple[str, str]]]


@dataclass(frozen=True, slots=True)
class WorkflowLaunchEnrichment:
    launch: rec.WorkflowLaunchRecord
    workload_state: str | None
    workload_spend_usd: float | None
    workload_duration_seconds: float | None
    workload_cell_id: str | None
    workload_generation: int | None = None


@dataclass(frozen=True, slots=True)
class WorkflowDetailView:
    workflow: rec.WorkflowRecord
    latest_revision: rec.WorkflowRevisionRecord
    can_manage: bool
    fork_parent: dict[str, tp.Any] | None
    forks: list[dict[str, tp.Any]]
    recent_launches: list[WorkflowLaunchEnrichment]


@dataclass(frozen=True, slots=True)
class WorkflowSummaryItem:
    workflow: rec.WorkflowRecord
    latest_workload_state: str | None
    latest_workload_id: str | None
    has_extensions: bool
    packages_count: int
    hooks_count: int
    can_manage: bool


@dataclass(frozen=True, slots=True)
class EvaluationRunRow:
    workload_id: str
    org_id: str
    project_id: str
    name: str
    state: str
    submitted_by: str
    fleet: str | None
    shape: str | None
    pods: int
    created_at: datetime
    spend_usd: float | None
    duration_seconds: float | None
    inference_workflow_id: str | None
    inference_workflow_name: str | None
    workflow_id: str | None
    benchmarks: tuple[str, ...]
    launch_id: str | None
    inference_version: int | None
    generation: int
    model: str | None


@dataclass(frozen=True, slots=True)
class LaunchPlan:
    org_id: str
    project_id: str
    subject: str
    config: dict[str, tp.Any]
    rt: rec.EasyDeLRuntimeSpec
    hw: rec.WorkflowHardwareTemplate
    tr: rec.WorkflowTrackingTemplate
    env: dict[str, str]
    secrets: dict[str, str]
    name: str
    exp_id: str | None
    fp: str
    launch_id: str | None
    pool_key: str
    wf_meta: dict[str, tp.Any]
    wl_meta: dict[str, str]
    summary: dict[str, tp.Any]
    saved_wf_id: str | None = None
    tags: tuple[str, ...] = ()
    vis: rec.WorkflowVisibility = rec.WorkflowVisibility.PRIVATE
    benchmarks: tuple[str, ...] = ()
    live_openai: str | None = None
    live_anthropic: str | None = None


def workflow_event(
    actor: str, wf: rec.WorkflowRecord, action: str, payload: dict[str, tp.Any] | None = None
) -> rec.AuditEvent:
    return build_audit_event(
        actor=actor,
        org_id=wf.org_id,
        project_id=wf.project_id,
        entity_type="workflow",
        entity_id=wf.id,
        action=action,
        payload=payload,
    )


def workflow_launched_event(
    actor: str, wf: rec.WorkflowRecord, launch: rec.WorkflowLaunchRecord, ver: int
) -> rec.AuditEvent:
    return workflow_event(
        actor,
        wf,
        "workflow.launched",
        {
            "launch_id": launch.id,
            "workload_id": launch.workload_id,
            "version": ver,
            "fleet": launch.fleet,
            "shape": launch.shape,
            "pods": launch.pods,
        },
    )


def check_workflow_list_limit(limit: int) -> None:
    if limit < 1 or limit > 200:
        raise InputError("limit must be between 1 and 200")


def aware_utc(moment: datetime) -> datetime:
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def brief_validation_error(exc: BaseException) -> str:
    if isinstance(exc, ValidationError):
        return "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'value'}: {e['msg']}"
            for e in exc.errors(include_input=False, include_url=False)[:4]
        )[:600]
    return str(exc)[:600]


def format_validation_failure(validation: Mapping[str, tp.Any]) -> str:
    errors = validation.get("errors")
    if not (isinstance(errors, Sequence) and errors):
        return "invalid EasyDeL workflow configuration"
    parts = [
        (f"{p}: {m}" if (p := str(e.get("path") or "").strip()) else m)
        if isinstance(e, Mapping) and (m := str(e.get("message") or "validation error").strip()) is not None
        else str(e)
        for e in errors[:4]
    ]
    return f"invalid EasyDeL workflow configuration: {'; '.join(parts)}" + (
        f" (+{len(errors) - 4} more)" if len(errors) > 4 else ""
    )


def _clean_opt(val: tp.Any) -> str | None:
    return val.strip() if isinstance(val, str) and val.strip() else None


def coerce_wf_model(cls: type[_M], raw: _M | Mapping[str, tp.Any] | None, label: str) -> _M:
    return coerce_model(cls, raw, label=label, error_formatter=brief_validation_error)


def _coerce_vis(raw: rec.WorkflowVisibility | str | None) -> rec.WorkflowVisibility:
    return coerce_enum(rec.WorkflowVisibility, raw, label="workflow visibility", default=rec.WorkflowVisibility.PRIVATE)


# --------------------------------------------------------------------------- permissions & secrets


def _is_admin(authz: Authorizer, principal: rec.Principal, org_id: str, project_id: str) -> bool:
    return bool(
        authz.allows(principal, rec.Permission.MANAGE_FLEET)
        or authz.allows(principal, rec.Permission.MANAGE_PROJECT, org_id=org_id, project_id=project_id)
    )


def has_scope_permission(authz: Authorizer, principal: rec.Principal, *, org_id: str | None = None) -> bool:
    return bool(
        authz.allows(principal, rec.Permission.MANAGE_FLEET)
        or any(
            authz.allows(principal, perm, org_id=g.org_id, project_id=g.project_id)
            for g in principal.grants
            if org_id is None or g.org_id == org_id
            for perm in _ACTIVE_PERMS
        )
    )


def has_any_active_permission(authorizer: Authorizer, principal: rec.Principal) -> bool:
    return has_scope_permission(authorizer, principal)


def _has_project_access(authz: Authorizer, principal: rec.Principal, wf: rec.WorkflowRecord) -> tuple[bool, bool]:
    can_read = bool(authz.allows(principal, rec.Permission.READ, org_id=wf.org_id, project_id=wf.project_id))
    can_submit = bool(authz.allows(principal, rec.Permission.SUBMIT, org_id=wf.org_id, project_id=wf.project_id))
    return can_read, can_submit


def visible_workflow_lookup(
    tx: RepositorySession, authorizer: Authorizer, principal: rec.Principal, org_id: str, project_id: str
) -> tp.Callable[[str | None], tp.Awaitable[rec.WorkflowRecord | None]]:
    """Cache visible workflow evidence only within this principal's scoped read view."""
    wfs: dict[str, rec.WorkflowRecord | None] = {}

    async def visible_workflow(wid: str | None) -> rec.WorkflowRecord | None:
        if not wid:
            return None
        if wid not in wfs:
            wf = await tx.get_workflow(wid)
            if wf and (
                (wf.org_id, wf.project_id) != (org_id, project_id) or not can_view_workflow(authorizer, principal, wf)
            ):
                wf = None
            wfs[wid] = wf
        return wfs[wid]

    return visible_workflow


def can_view_workflow(authorizer: Authorizer, principal: rec.Principal, wf: rec.WorkflowRecord) -> bool:
    if _is_admin(authorizer, principal, wf.org_id, wf.project_id):
        return True
    can_read, can_submit = _has_project_access(authorizer, principal, wf)
    if wf.owner == principal.subject and (can_read or can_submit):
        return True
    return can_read and (
        wf.visibility is rec.WorkflowVisibility.TEAM
        or (wf.visibility is rec.WorkflowVisibility.SHARED and principal.subject in wf.shared_with)
    )


def can_manage_workflow(authorizer: Authorizer, principal: rec.Principal, wf: rec.WorkflowRecord) -> bool:
    return _is_admin(authorizer, principal, wf.org_id, wf.project_id) or (
        wf.owner == principal.subject and any(_has_project_access(authorizer, principal, wf))
    )


def filter_allowed_secret_mounts(secret_mounts: Mapping[str, str], policy: rec.PolicyRecord | None) -> dict[str, str]:
    allowed = () if policy is None else policy.allowed_secret_references
    return {k: v for k, v in secret_mounts.items() if matching_secret_reference_root(v, allowed) is not None}


def sanitize_runtime_secret_links(rt: rec.EasyDeLRuntimeSpec, kept: Mapping[str, str]) -> rec.EasyDeLRuntimeSpec:
    if not rt.extra_packages:
        return rt
    cleaned = tuple(
        p.model_copy(update={"auth_secret_mount": None})
        if p.auth_secret_mount is not None and p.auth_secret_mount not in kept
        else p
        for p in rt.extra_packages
    )
    return rt if cleaned == rt.extra_packages else rt.model_copy(update={"extra_packages": cleaned})


# --------------------------------------------------------------------------- git ref resolution & doc render


async def _resolve_git_ref(
    repo: str, ref: str, existing: str | None, label: str, ctx: Mapping[str, tp.Any]
) -> str | None:
    hosts = ctx["hosts"]
    dns_res = ctx["dns"]
    ref_res = ctx["ref"]
    force = ctx["force"]
    warnings = ctx["warnings"]
    try:
        v_ref = validate_git_ref(ref)
        url = validate_git_repository_url(repo, allowed_hosts=hosts, resolve_dns=False)
    except ValueError as exc:
        raise InputError(f"{label}: {exc}") from exc
    if _COMMIT_SHA_RE.fullmatch(v_ref):
        return v_ref
    if existing is not None and not force:
        if not _COMMIT_SHA_RE.fullmatch(existing):
            raise InputError(f"{label}.resolved_commit must be a 40-character lowercase hex SHA")
        return existing
    if not ctx["should_resolve"] and not force:
        return None
    fallback = None if force else existing
    try:
        if ref_res is None:
            _, commit = await asyncio.to_thread(
                resolve_git_ref, url, v_ref, allowed_hosts=hosts, resolve_dns=True, resolver=dns_res
            )
            return commit
        if dns_res is not None:
            validate_git_repository_url(url, allowed_hosts=hosts, resolve_dns=True, resolver=dns_res)
        raw = ref_res(url, v_ref)
        resolved = await raw if inspect.isawaitable(raw) else raw
        commit = resolved[1] if isinstance(resolved, tuple) else resolved
        if not isinstance(commit, str) or not _COMMIT_SHA_RE.fullmatch(commit):
            raise InputError(f"{label}: ref resolver returned invalid commit SHA {commit!r}")
        return commit
    except OSError as exc:
        warnings.append(f"Could not resolve {label} ref {v_ref!r} offline: {exc}")
        return fallback
    except ValueError as exc:
        if ref_res is not None or any(m in str(exc).lower() for m in _SECURITY_MARKERS):
            raise InputError(f"{label}: {exc}") from exc
        logger.warning("Offline/unreachable git ref resolution for %s (%s@%s): %s", label, url, ref, exc)
        warnings.append(f"Could not resolve {label} ref {v_ref!r}: {exc}")
        return fallback


async def resolve_runtime_refs(
    rt: rec.EasyDeLRuntimeSpec,
    hosts: tuple[str, ...],
    dns_resolver: DnsResolver | None,
    ref_resolver: RefResolverFn | None,
    *,
    force: bool = False,
    for_launch: bool = False,
) -> tuple[rec.EasyDeLRuntimeSpec, list[str]]:
    warnings: list[str] = []
    ctx = dict(
        should_resolve=rt.pin_ref or for_launch,
        force=force,
        warnings=warnings,
        hosts=hosts,
        dns=dns_resolver,
        ref=ref_resolver,
    )
    commit = (
        await _resolve_git_ref(rt.repo, rt.ref, rt.resolved_commit, "runtime", ctx)
        if rt.install_mode == "easydel_setup"
        else rt.resolved_commit
    )
    pkgs: list[rec.WorkflowPackageSpec] = []
    for idx, pkg in enumerate(rt.extra_packages):
        if pkg.kind != "git":
            pkgs.append(pkg)
            continue
        sha = await _resolve_git_ref(
            pkg.repo or "", pkg.ref or "main", pkg.resolved_commit, f"runtime.extra_packages[{idx}] ({pkg.id})", ctx
        )
        pkgs.append(pkg.model_copy(update={"resolved_commit": sha}) if sha != pkg.resolved_commit else pkg)
    return rt.model_copy(update={"resolved_commit": commit, "extra_packages": tuple(pkgs)}), warnings


def require_resolved_easydel_commit(rt: rec.EasyDeLRuntimeSpec, warnings: Sequence[str], action_label: str) -> None:
    if rt.install_mode == "easydel_setup" and rt.resolved_commit is None:
        detail = "; ".join(warnings) if warnings else f"ref {rt.ref!r} on {rt.repo!r} could not be resolved"
        raise InputError(
            f"Cannot {action_label} with install_mode='easydel_setup': failed to resolve EasyDeL Git ref "
            f"{rt.ref!r} ({rt.repo!r}) to a 40-character commit SHA ({detail}). "
            "Pin a 40-character commit SHA or use install_mode='preinstalled'."
        )


def validate_workflow_request(
    raw: Mapping[str, tp.Any], policy: rec.PolicyRecord | None, check_policy: bool, hosts: tuple[str, ...]
) -> dict[str, tp.Any]:
    source = raw["elarge_yaml"] if raw["elarge_yaml"] is not None else raw["elarge_config"]
    if source is None:
        return {
            "valid": False,
            "normalized_config": None,
            "canonical_yaml": None,
            "errors": [
                {"code": "missing_config", "path": "", "message": "Provide either elarge_config or elarge_yaml."}
            ],
            "warnings": [],
            "sizing": None,
        }
    env = raw["environment"]
    sec = raw["secret_mounts"]
    res = validate_elarge_document(
        source,
        runtime=raw["runtime"],
        hardware=raw["hardware"],
        environment=env,
        secret_mounts=sec,
        allowed_git_hosts=hosts,
    )
    errors: list[dict[str, tp.Any]] = list(res.get("errors") or [])
    if env is not None or sec is not None:
        try:
            rec.validate_secret_mount_contract(env or {}, sec or {})
        except ValueError as exc:
            errors.append({"code": "invalid_secret_mount", "path": "secret_mounts", "message": str(exc)})
    if check_policy and sec:
        try:
            validate_secret_mounts_policy(sec, policy)
        except AuthorizationError as exc:
            errors.append({"code": "secret_policy_denied", "path": "secret_mounts", "message": str(exc)})
    res["errors"] = errors
    res["valid"] = not errors
    return res


def validate_workflow_doc(
    source: Mapping[str, tp.Any] | str,
    rt: rec.EasyDeLRuntimeSpec,
    hw: rec.WorkflowHardwareTemplate,
    env: Mapping[str, str],
    sec: Mapping[str, str],
    hosts: tuple[str, ...],
) -> tuple[dict[str, tp.Any], str]:
    try:
        rec.validate_secret_mount_contract(env, sec)
    except ValueError as exc:
        raise InputError(str(exc)) from exc
    val = validate_elarge_document(
        source,
        runtime=rt.model_dump(mode="json"),
        hardware=hw.model_dump(mode="json"),
        environment=env,
        secret_mounts=sec,
        allowed_git_hosts=hosts,
    )
    if not val["valid"] or val["normalized_config"] is None:
        raise InputError(format_validation_failure(val))
    return val["normalized_config"], str(val.get("canonical_yaml") or "")


def _render_elarge(source: Mapping[str, tp.Any] | str, err_prefix: str = "", **kw: tp.Any) -> dict[str, tp.Any]:
    try:
        return render_elarge_workflow(source, resolve_refs=False, resolve_dns=False, **kw)
    except Exception as exc:
        raise InputError(f"{err_prefix}{exc}") from exc


def render_workflow_preview(
    source: Mapping[str, tp.Any] | str,
    raw: Mapping[str, tp.Any],
    eff_rt: Mapping[str, tp.Any] | None,
    hosts: tuple[str, ...],
    ref_warnings: Sequence[str],
) -> dict[str, tp.Any]:
    r = _render_elarge(
        source,
        runtime=eff_rt,
        allowed_git_hosts=hosts,
        **{k: raw[k] for k in ("tracking", "hardware", "environment", "secret_mounts", "workflow_meta")},
    )
    out = {k: r[k] for k in ("yaml", "launcher_python", "command", "setup_summary", "dependencies", "tracking_env")}
    out["setup"] = r["setup"].model_dump(mode="json") if r.get("setup") is not None else None
    out["warnings"] = [*ref_warnings, *r["warnings"]]
    return out


def build_pool_submit_kwargs(
    plan: LaunchPlan,
    norm_cfg: Mapping[str, tp.Any],
    rt: rec.EasyDeLRuntimeSpec,
    hosts: tuple[str, ...],
    render_err: str,
) -> dict[str, tp.Any]:
    r = _render_elarge(
        norm_cfg,
        f"failed to render {render_err}: ",
        runtime=rt.model_dump(mode="json"),
        tracking=plan.tr.model_dump(mode="json"),
        hardware=plan.hw.model_dump(mode="json"),
        environment=plan.env,
        secret_mounts=plan.secrets,
        workflow_meta=plan.wf_meta,
        allowed_git_hosts=hosts,
    )
    assert plan.hw.fleet is not None and plan.hw.shape is not None
    return {
        "fleet_name": plan.hw.fleet,
        "node_type": plan.hw.shape,
        "org_id": plan.org_id,
        "project_id": plan.project_id,
        "command": r["command"].strip(),
        "name": plan.name,
        "environment": {k: v for k, v in {**plan.env, **r["tracking_env"]}.items() if k not in plan.secrets},
        "secret_mounts": plan.secrets,
        "metadata": plan.wl_meta,
        "workspace": rt.workspace,
        "dependencies": tuple(r["dependencies"]),
        "setup": r["setup"],
        "idempotency_key": plan.pool_key,
        **{f: getattr(plan.hw, f) for f in _SUBMIT_HW_FIELDS},
    }


# --------------------------------------------------------------------------- normalization & metadata


def _norm_str_tuple(values: Sequence[str], field_name: str, max_items: int, max_len: int) -> tuple[str, ...]:
    if isinstance(values, str):
        raise InputError(f"{field_name} must be a list of strings")
    result: set[str] = set()
    for raw in values:
        if not isinstance(raw, str):
            raise InputError(f"{field_name} entries must be strings")
        if not (c := raw.strip()):
            continue
        if len(c) > max_len:
            raise InputError(f"{field_name} entry {c[:32]!r}... exceeds {max_len} characters")
        result.add(c)
    if len(result) > max_items:
        raise InputError(f"{field_name} accepts at most {max_items} entries")
    return tuple(sorted(result))


def unwrap_elarge_config(doc: Mapping[str, tp.Any]) -> Mapping[str, tp.Any]:
    return next((inner for k in ("config", "elarge_model", "elm") if isinstance(inner := doc.get(k), Mapping)), doc)


def extract_action_names(doc: Mapping[str, tp.Any]) -> tuple[str, ...]:
    raw = doc.get("actions")
    items = list(raw) if isinstance(raw, list | tuple) else ([raw] if isinstance(raw, str | Mapping) else [])
    names: list[str] = []
    for item in items:
        if isinstance(item, str) and (s := item.strip()):
            names.append(s)
        elif isinstance(item, Mapping):
            keys = list(item) if len(item) == 1 else [k for k, v in item.items() if v is None]
            if len(keys) == 1 and isinstance(keys[0], str) and (s := keys[0].strip()):
                names.append(s)
    return tuple(names) or (
        ("train",) if isinstance(unwrap_elarge_config(doc).get("trainer"), Mapping) else ("validate",)
    )


def extract_workflow_metadata(doc: Mapping[str, tp.Any]) -> tuple[str | None, tuple[str, ...], str | None]:
    cfg = unwrap_elarge_config(doc)
    tt = _clean_opt(cfg["trainer"].get("trainer_type") if isinstance(cfg.get("trainer"), Mapping) else None)
    model = _clean_opt(cfg["model"].get("name_or_path") if isinstance(cfg.get("model"), Mapping) else None)
    return (tt[:96] if tt else None), extract_action_names(doc), (model[:256] if model else None)


def infer_workflow_mode(doc: Mapping[str, tp.Any]) -> rec.EasyDeLWorkflowMode:
    tt, actions, _ = extract_workflow_metadata(doc)
    lower = {a.lower().replace("-", "_") for a in actions}
    has_train = "train" in lower
    if not has_train and (lower & {"serve", "server", "serve_replica"}):
        return rec.EasyDeLWorkflowMode.SERVE
    if not has_train and "eval" in lower:
        return rec.EasyDeLWorkflowMode.EVAL
    if tt:
        key = tt.lower().replace("-", "_")
        for entry in get_full_catalog().get("trainers", ()):
            eid = str(entry.get("id") or "").lower().replace("-", "_")
            ett = str(entry.get("elarge_trainer_type") or eid).lower().replace("-", "_")
            if key in {eid, ett, *(str(a).lower().replace("-", "_") for a in entry.get("aliases", ()))}:
                try:
                    return rec.EasyDeLWorkflowMode(str(entry.get("family") or "custom"))
                except ValueError:
                    return rec.EasyDeLWorkflowMode.CUSTOM
    return rec.EasyDeLWorkflowMode.SFT if has_train else rec.EasyDeLWorkflowMode.CUSTOM


def compute_revision_content_sha256(rev_data: Mapping[str, tp.Any]) -> str:
    payload = {
        "elarge_config": rev_data["elarge_config"],
        **{k: rev_data[k].model_dump(mode="json") for k in ("runtime", "hardware", "tracking")},
        **{k: dict(sorted(rev_data[k].items())) for k in _DICT_FIELDS},
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    ).hexdigest()


# --------------------------------------------------------------------------- record builders, views & planners


def make_workflow_pair(
    wf_fields: Mapping[str, tp.Any],
    rev_fields: Mapping[str, tp.Any],
    now: datetime,
    error_prefix: str = "invalid workflow record",
) -> tuple[rec.WorkflowRecord, rec.WorkflowRevisionRecord]:
    wf_id = str(wf_fields.get("id") or f"wf_{secrets.token_hex(12)}")
    rev_copy = {**rev_fields, **{k: dict(rev_fields[k]) for k in ("elarge_config", *_DICT_FIELDS)}}
    try:
        wf = rec.WorkflowRecord(
            **{"id": wf_id, "latest_version": 1, "fork_count": 0, "created_at": now, "updated_at": now, **wf_fields}
        )
        rev = rec.WorkflowRevisionRecord(
            **{
                **rev_copy,
                "workflow_id": wf_id,
                "version": 1,
                "author": wf.owner,
                "change_note": str(rev_copy.get("change_note") or "").strip()[:512],
                "content_sha256": compute_revision_content_sha256(rev_copy),
                "created_at": now,
            }
        )
    except (ValidationError, ValueError) as exc:
        raise InputError(f"{error_prefix}: {brief_validation_error(exc)}") from exc
    return wf, rev


async def _prepare_runnable_spec(
    raw: Mapping[str, tp.Any],
    prev: rec.WorkflowRevisionRecord | None,
    hosts: tuple[str, ...],
    dns_resolver: DnsResolver | None,
    ref_resolver: RefResolverFn | None,
    *,
    force_resolve: bool = False,
) -> dict[str, tp.Any]:
    raw_rt = raw["runtime"]
    rt = (
        prev.runtime
        if prev is not None and raw_rt is _UNSET
        else coerce_wf_model(rec.EasyDeLRuntimeSpec, raw_rt, "workflow runtime")
    )
    if prev is not None and raw_rt is not _UNSET:
        rt = clear_stale_resolved_commits(prev.runtime, rt)
    hw = (
        prev.hardware
        if prev is not None and raw["hardware"] is _UNSET
        else coerce_wf_model(rec.WorkflowHardwareTemplate, raw["hardware"], "workflow hardware template")
    )
    tr = (
        prev.tracking
        if prev is not None and raw["tracking"] is _UNSET
        else coerce_wf_model(rec.WorkflowTrackingTemplate, raw["tracking"], "workflow tracking template")
    )
    dvals = {
        k: getattr(prev, k) if prev is not None and raw[k] is _UNSET else coerce_string_dict(raw[k], label=k)
        for k in _DICT_FIELDS
    }
    ey = raw["elarge_yaml"]
    ec = raw["elarge_config"]
    if ey is not _UNSET and ey is not None:
        source: Mapping[str, tp.Any] | str = str(ey)
        next_yaml: str | None = str(ey)
    elif ec is not _UNSET and ec is not None:
        source = ec
        next_yaml = None
    elif prev is not None:
        source = prev.elarge_config
        next_yaml = prev.elarge_yaml_raw
    else:
        raise InputError("Provide either elarge_config or elarge_yaml")
    norm_cfg, _ = validate_workflow_doc(source, rt, hw, dvals["environment"], dvals["secret_mounts"], hosts)
    res_rt, _ = await resolve_runtime_refs(rt, hosts, dns_resolver, ref_resolver, force=force_resolve)
    return {
        "elarge_config": norm_cfg,
        "elarge_yaml_raw": next_yaml,
        "runtime": res_rt,
        "hardware": hw,
        "tracking": tr,
        **dvals,
    }


async def prepare_created_workflow(
    raw: Mapping[str, tp.Any],
    owner: str,
    hosts: tuple[str, ...],
    dns_resolver: DnsResolver | None,
    ref_resolver: RefResolverFn | None,
) -> tuple[rec.WorkflowRecord, rec.WorkflowRevisionRecord, dict[str, str]]:
    if not (clean_name := raw["name"].strip()):
        raise InputError("workflow name must not be empty")
    spec = await _prepare_runnable_spec(raw, None, hosts, dns_resolver, ref_resolver)
    tt, actions, model = extract_workflow_metadata(spec["elarge_config"])
    mode = raw["mode"]
    wf_mode = (
        infer_workflow_mode(spec["elarge_config"])
        if mode is None
        else coerce_enum(rec.EasyDeLWorkflowMode, mode, label="workflow mode")
    )
    wf, rev = make_workflow_pair(
        dict(
            org_id=raw["org_id"],
            project_id=raw["project_id"],
            owner=owner,
            name=clean_name,
            description=raw["description"].strip(),
            mode=wf_mode,
            trainer_type=tt,
            actions=actions,
            model_name=model,
            tags=_norm_str_tuple(raw["tags"], "tags", 32, 64),
            visibility=_coerce_vis(raw["visibility"]),
            shared_with=_norm_str_tuple(raw["shared_with"], "shared_with", 64, 128),
        ),
        {"change_note": raw["change_note"], **spec},
        rec.utcnow(),
    )
    return wf, rev, spec["secret_mounts"]


async def prepare_revision_update(
    prev: rec.WorkflowRevisionRecord,
    raw: Mapping[str, tp.Any],
    hosts: tuple[str, ...],
    dns_resolver: DnsResolver | None,
    ref_resolver: RefResolverFn | None,
) -> tuple[dict[str, tp.Any] | None, tuple[str | None, tuple[str, ...], str | None] | None]:
    re_resolve = bool(raw["re_resolve_refs"])
    has_runnable = any(raw.get(k, _UNSET) is not _UNSET for k in _RUNNABLE_KEYS)
    if not has_runnable and not re_resolve:
        return None, None
    cand = await _prepare_runnable_spec(raw, prev, hosts, dns_resolver, ref_resolver, force_resolve=re_resolve)
    sha = compute_revision_content_sha256(cand)
    if not has_runnable and re_resolve and sha == prev.content_sha256:
        return None, None
    return {**cand, "content_sha256": sha}, extract_workflow_metadata(cand["elarge_config"])


def build_fork_pair(
    src: rec.WorkflowRecord,
    src_rev: rec.WorkflowRevisionRecord,
    raw: Mapping[str, tp.Any],
    owner: str,
    dst_org: str,
    dst_project: str,
    ver: int,
    kept_secrets: dict[str, str],
    now: datetime,
) -> tuple[rec.WorkflowRecord, rec.WorkflowRevisionRecord]:
    same_ver = ver == src.latest_version
    tt, actions, model = (
        (src.trainer_type, src.actions, src.model_name) if same_ver else extract_workflow_metadata(src_rev.elarge_config)
    )
    rev_base = {
        **{k: getattr(src_rev, k) for k in _REV_FIELDS},
        "change_note": f"Forked from {src.name} (v{ver})",
        "runtime": sanitize_runtime_secret_links(src_rev.runtime, kept_secrets),
        "secret_mounts": kept_secrets,
    }
    vis = raw["visibility"]
    return make_workflow_pair(
        dict(
            org_id=dst_org,
            project_id=dst_project,
            owner=owner,
            name=_clean_opt(raw["name"]) or f"{src.name} (fork)"[:160],
            description=raw["description"].strip() if raw["description"] is not None else src.description,
            mode=src.mode if same_ver else infer_workflow_mode(src_rev.elarge_config),
            trainer_type=tt,
            actions=actions,
            model_name=model,
            tags=src.tags,
            visibility=_coerce_vis(vis) if vis is not None else rec.WorkflowVisibility.PRIVATE,
            forked_from_id=src.id,
            forked_from_version=ver,
        ),
        rev_base,
        now,
        "invalid workflow fork",
    )


def build_launch_record(
    plan: LaunchPlan,
    wf_id: str,
    version: int,
    workload_id: str,
    resolved_commit: str | None,
    now: datetime,
    overrides_summary: dict[str, tp.Any] | None = None,
) -> rec.WorkflowLaunchRecord:
    assert plan.hw.fleet is not None and plan.hw.shape is not None and plan.launch_id is not None
    return rec.WorkflowLaunchRecord(
        id=plan.launch_id,
        workflow_id=wf_id,
        workflow_version=version,
        org_id=plan.org_id,
        project_id=plan.project_id,
        launched_by=plan.subject,
        workload_id=workload_id,
        fleet=plan.hw.fleet,
        shape=plan.hw.shape,
        pods=plan.hw.pods,
        zone=plan.hw.zone,
        resolved_commit=resolved_commit,
        experiment_id=plan.exp_id,
        overrides_summary=plan.summary if overrides_summary is None else overrides_summary,
        created_at=now,
    )


def build_saved_eval_records(
    plan: LaunchPlan,
    workload_id: str,
    src_wf: rec.WorkflowRecord | None,
    norm_cfg: Mapping[str, tp.Any],
    canon_yaml: str,
    resolved_rt: rec.EasyDeLRuntimeSpec,
    now: datetime,
) -> tuple[rec.WorkflowRecord, rec.WorkflowRevisionRecord, rec.WorkflowLaunchRecord]:
    _, actions, model_name = extract_workflow_metadata(norm_cfg)
    # The saved evaluation can be shared more widely than its source.
    desc = f"Evaluation kickoff ({', '.join(plan.benchmarks[:4])}{'...' if len(plan.benchmarks) > 4 else ''})"
    labels = {"eyvan.eval_kickoff": "true"}
    if src_wf is not None:
        labels["eyvan.inference_workflow_id"] = src_wf.id
    wf, rev = make_workflow_pair(
        dict(
            id=plan.saved_wf_id,
            org_id=plan.org_id,
            project_id=plan.project_id,
            owner=plan.subject,
            name=plan.name[:160],
            description=desc[:4000],
            mode=rec.EasyDeLWorkflowMode.EVAL,
            trainer_type=None,
            actions=actions or ("eval",),
            model_name=model_name,
            tags=plan.tags,
            visibility=plan.vis,
            launch_count=1,
            last_launched_at=now,
            last_workload_id=workload_id,
        ),
        dict(
            change_note="Created from evaluation kickoff",
            elarge_config=norm_cfg,
            elarge_yaml_raw=canon_yaml,
            runtime=resolved_rt,
            hardware=plan.hw,
            tracking=plan.tr,
            environment=plan.env,
            secret_mounts=plan.secrets,
            labels=labels,
        ),
        now,
        "invalid evaluation workflow",
    )
    try:
        launch = build_launch_record(
            plan, wf.id, 1, workload_id, resolved_rt.resolved_commit, now, {"benchmarks": list(plan.benchmarks)}
        )
    except (ValidationError, ValueError) as exc:
        raise InputError(f"invalid evaluation workflow: {brief_validation_error(exc)}") from exc
    return wf, rev, launch


def apply_workflow_update_records(
    cur: rec.WorkflowRecord,
    prev_rev: rec.WorkflowRevisionRecord,
    raw: Mapping[str, tp.Any],
    actor: str,
    now: datetime,
    candidate: Mapping[str, tp.Any] | None,
    derived: tuple[str | None, tuple[str, ...], str | None] | None,
) -> tuple[rec.WorkflowRecord, rec.WorkflowRevisionRecord | None, dict[str, tp.Any]]:
    updates: dict[str, tp.Any] = {"updated_at": now}
    if (name := raw.get("name", _UNSET)) is not _UNSET and name is not None:
        if not (cleaned := str(name).strip()):
            raise InputError("workflow name must not be empty")
        updates["name"] = cleaned
    for key, fn in (
        ("description", lambda v: str(v).strip()),
        ("mode", lambda v: coerce_enum(rec.EasyDeLWorkflowMode, v, label="workflow mode")),
        ("tags", lambda v: _norm_str_tuple(v, "tags", 32, 64)),
        ("visibility", _coerce_vis),
        ("shared_with", lambda v: _norm_str_tuple(v, "shared_with", 64, 128)),
        ("archived", bool),
    ):
        if (val := raw.get(key, _UNSET)) is not _UNSET and val is not None:
            updates[key] = fn(val)
    has_rev = candidate is not None and derived is not None
    if has_rev:
        assert candidate is not None and derived is not None
        tt, actions, model = derived
        updates.update(latest_version=cur.latest_version + 1, trainer_type=tt, actions=actions, model_name=model)
        if "mode" not in updates and candidate["elarge_config"] != prev_rev.elarge_config:
            updates["mode"] = infer_workflow_mode(candidate["elarge_config"])
    try:
        wf = rec.WorkflowRecord.model_validate({**cur.model_dump(), **updates})
        rev = (
            rec.WorkflowRevisionRecord(
                workflow_id=cur.id,
                version=cur.latest_version + 1,
                author=actor,
                change_note=str(raw["change_note"]).strip()[:512],
                created_at=now,
                **candidate,
            )
            if has_rev and candidate is not None
            else None
        )
    except (ValidationError, ValueError) as exc:
        lbl = "invalid workflow update" if has_rev else "invalid workflow metadata update"
        raise InputError(f"{lbl}: {brief_validation_error(exc)}") from exc
    return wf, rev, updates


def normalize_list_filters(raw: Mapping[str, tp.Any]) -> dict[str, tp.Any]:
    if raw["scope"] not in {"all", "mine", "shared", "team"}:
        raise InputError("scope must be one of: all, mine, shared, team")
    if raw["limit"] < 1 or raw["limit"] > 200:
        raise InputError("limit must be between 1 and 200")
    mode = raw["mode"]
    return {
        "mode": coerce_enum(rec.EasyDeLWorkflowMode, mode, label="mode filter") if mode and mode.strip() else None,
        "trainer": (t.lower() if (t := _clean_opt(raw["trainer_type"])) else None),
        "tag": (g.lower() if (g := _clean_opt(raw["tag"])) else None),
        "owner": _clean_opt(raw["owner"]),
        "parent": _clean_opt(raw["forked_from_id"]),
        "q": (qs.lower() if (qs := _clean_opt(raw["q"])) else None),
    }


def matches_workflow_filters(wf: rec.WorkflowRecord, subject: str, scope: str, filters: Mapping[str, tp.Any]) -> bool:
    if (
        (scope == "mine" and wf.owner != subject)
        or (scope == "shared" and wf.visibility is not rec.WorkflowVisibility.SHARED)
        or (scope == "team" and wf.visibility is not rec.WorkflowVisibility.TEAM)
        or (filters["mode"] is not None and wf.mode is not filters["mode"])
        or (filters["trainer"] is not None and (wf.trainer_type or "").lower() != filters["trainer"])
        or (filters["tag"] is not None and filters["tag"] not in {t.lower() for t in wf.tags})
        or (filters["owner"] is not None and wf.owner != filters["owner"])
        or (filters["parent"] is not None and wf.forked_from_id != filters["parent"])
    ):
        return False
    if (q := filters["q"]) is None:
        return True
    haystack = " ".join(
        [wf.name, wf.description, wf.model_name or "", wf.trainer_type or "", wf.owner, wf.mode.value, *wf.tags]
    ).lower()
    return str(q) in haystack


def make_summary_item(
    wf: rec.WorkflowRecord, rev: rec.WorkflowRevisionRecord | None, wl: rec.WorkloadRecord | None, can_manage: bool
) -> WorkflowSummaryItem:
    rt = rev.runtime if rev is not None else None
    state = wl.state.value if wl is not None and (wl.org_id, wl.project_id) == (wf.org_id, wf.project_id) else None
    return WorkflowSummaryItem(
        wf,
        state,
        wf.last_workload_id,
        bool(rt and (rt.extra_packages or rt.python_imports or rt.python_hooks)),
        len(rt.extra_packages) if rt else 0,
        len(rt.python_hooks) if rt else 0,
        can_manage,
    )


def project_fork_parent(wf: rec.WorkflowRecord, parent: rec.WorkflowRecord | None, visible: bool) -> dict[str, tp.Any]:
    ok = visible and parent is not None
    return {
        "id": parent.id if ok and parent else wf.forked_from_id,
        "name": parent.name if ok and parent else None,
        "owner": parent.owner if ok and parent else None,
        "version": wf.forked_from_version,
        "viewable": ok,
    }


def project_fork_row(c: rec.WorkflowRecord) -> dict[str, tp.Any]:
    return {
        "id": c.id,
        "name": c.name,
        "owner": c.owner,
        "latest_version": c.latest_version,
        "forked_from_version": c.forked_from_version,
        "updated_at": c.updated_at.isoformat(),
        "launch_count": c.launch_count,
    }


def _hw_fp_fields(hw: rec.WorkflowHardwareTemplate) -> dict[str, tp.Any]:
    return {
        "fleet": hw.fleet,
        "shape": hw.shape,
        "pods": hw.pods,
        "zone": hw.zone,
        "tpu_chips": hw.tpu_chips.model_dump(mode="json") if hw.tpu_chips is not None else None,
        "priority_band": hw.priority_band.value,
        "estimated_duration_seconds": hw.estimated_duration_seconds,
    }


def _resolve_effective_hardware(
    base: rec.WorkflowHardwareTemplate, ov: Mapping[str, tp.Any], hint: str, error_prefix: str
) -> rec.WorkflowHardwareTemplate:
    eff_fleet = _clean_opt(ov.get("fleet")) or base.fleet
    eff_shape = _clean_opt(ov.get("shape")) or base.shape
    if not eff_fleet:
        raise InputError(f"fleet is required ({hint})")
    if not eff_shape:
        raise InputError(f"shape is required ({hint})")
    eff_pods = base.pods if ov.get("pods") is None else ov["pods"]
    if eff_pods < 1:
        raise InputError("pods must be >= 1")
    eff_dur = (
        base.estimated_duration_seconds
        if ov.get("estimated_duration_seconds") is None
        else ov["estimated_duration_seconds"]
    )
    if eff_dur < 60:
        raise InputError("estimated_duration_seconds must be >= 60")
    try:
        return rec.WorkflowHardwareTemplate.model_validate(
            {
                **base.model_dump(),
                "fleet": eff_fleet,
                "shape": eff_shape,
                "pods": eff_pods,
                "zone": _clean_opt(ov["zone"]) if ov.get("zone") is not None else base.zone,
                "tpu_chips": base.tpu_chips
                if ov.get("tpu_chips") is None
                else coerce_wf_model(rec.TpuChipRequest, ov["tpu_chips"], "tpu_chips"),
                "priority_band": base.priority_band
                if ov.get("priority_band") is None
                else coerce_enum(rec.PriorityBand, ov["priority_band"], label="priority_band"),
                "estimated_duration_seconds": eff_dur,
            }
        )
    except (ValidationError, ValueError) as exc:
        raise InputError(f"{error_prefix}: {brief_validation_error(exc)}") from exc


def prepare_launch_plan(
    wf: rec.WorkflowRecord,
    rev: rec.WorkflowRevisionRecord,
    subject: str,
    scope: str,
    explicit_key: str | None,
    ov: Mapping[str, tp.Any],
) -> LaunchPlan:
    hw = _resolve_effective_hardware(
        rev.hardware,
        ov,
        "configure it on the workflow hardware template or pass it on launch",
        "invalid launch hardware overrides",
    )
    eff_name = (_clean_opt(ov["name"]) or f"{wf.name}-v{rev.version}")[:200]
    eff_exp = rev.tracking.experiment_id if ov["experiment_id"] is None else _clean_opt(ov["experiment_id"])
    eff_sec = (
        coerce_string_dict(ov["secret_mounts_override"], label="secret_mounts_override")
        if ov["secret_mounts_override"] is not None
        else dict(rev.secret_mounts)
    )
    cfg_ov = ov["config_overrides"]
    hook_ov = ov["hook_inputs_overrides"]
    ref_ov = ov["ref_override"]
    hw_vals = _hw_fp_fields(hw)
    fp = _fingerprint(
        {
            "workflow_id": wf.id,
            "version": rev.version,
            "launched_by": subject,
            "name": eff_name,
            **hw_vals,
            "experiment_id": eff_exp,
            "config_overrides": dict(cfg_ov or {}),
            "hook_inputs_overrides": {k: dict(v) for k, v in (hook_ov or {}).items()},
            "ref_override": ref_ov,
            "secret_mounts": dict(eff_sec),
        }
    )
    if explicit_key is not None:
        d = hashlib.sha256(f"{scope}:{wf.id}:{explicit_key}".encode()).hexdigest()
        launch_id = f"wfl_{d[:24]}"
        pool_key = f"wfl:{d[:48]}"
    else:
        launch_id = f"wfl_{secrets.token_hex(12)}"
        pool_key = f"wfl:{launch_id}"
    summary: dict[str, tp.Any] = {
        k: hw_vals[k] for k in hw_vals if ov[k] is not None and (k != "tpu_chips" or hw.tpu_chips is not None)
    }
    if ov["experiment_id"] is not None:
        summary["experiment_id"] = eff_exp
    if ref_ov is not None:
        summary["ref_override"] = ref_ov
    if cfg_ov:
        summary["config_overrides"] = dict(cfg_ov)
    if hook_ov:
        summary["hook_inputs_overrides"] = {h: dict(p) for h, p in hook_ov.items()}
    if ov["secret_mounts_override"] is not None:
        summary["secret_mounts_keys"] = sorted(eff_sec)
    wl_meta = {
        **rev.labels,
        "eyvan.workflow_id": wf.id,
        "eyvan.workflow_version": str(rev.version),
        "eyvan.workflow_launch_id": launch_id,
        "eyvan.workflow_mode": wf.mode.value,
    }
    if wf.forked_from_id is not None:
        wl_meta["eyvan.workflow_forked_from_id"] = wf.forked_from_id
    return LaunchPlan(
        wf.org_id,
        wf.project_id,
        subject,
        apply_dotted_config_overrides(rev.elarge_config, cfg_ov),
        apply_ref_override(apply_hook_inputs_overrides(rev.runtime, hook_ov), ref_ov),
        hw,
        rev.tracking.model_copy(update={"experiment_id": eff_exp}),
        dict(rev.environment),
        eff_sec,
        eff_name,
        eff_exp,
        fp,
        launch_id,
        pool_key,
        dict(
            workflow_id=wf.id,
            version=rev.version,
            launch_id=launch_id,
            launch_name=eff_name,
            name=wf.name,
            owner=subject,
            visibility=wf.visibility.value,
        ),
        wl_meta,
        summary,
    )


# --------------------------------------------------------------------------- eval kickoff helpers


def _check_clean_token(
    val: tp.Any, label: str, max_len: int, *, forbid_space: bool = True, forbid_comma: bool = False
) -> str:
    if not isinstance(val, str):
        raise InputError(f"{label} must be a string")
    if not (c := val.strip()):
        raise InputError(f"{label} must be non-empty")
    if len(c) > max_len:
        raise InputError(f"{label} exceeds {max_len} characters")
    if any(
        (ord(ch) <= 0x20 if forbid_space else ord(ch) < 0x20) or ord(ch) == 0x7F or (forbid_comma and ch == ",")
        for ch in c
    ):
        kind = (
            "whitespace, commas, or control characters"
            if forbid_comma
            else ("whitespace or control characters" if forbid_space else "control characters")
        )
        raise InputError(f"{label} must not contain {kind}")
    return c


def normalize_eval_options(raw: Mapping[str, tp.Any] | None) -> dict[str, tp.Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise InputError("eval_options must be a mapping")
    cleaned: dict[str, tp.Any] = {}
    for key, val in raw.items():
        if (spec := _EVAL_OPTION_SPECS.get(key)) is None:
            raise InputError(f"unsupported eval_options key {key!r}")
        if val is None:
            continue
        kind, lo, hi = spec
        if kind == "str":
            if not isinstance(val, str):
                raise InputError(f"eval_options.{key} must be a string")
            if val.strip():
                cleaned[key] = _check_clean_token(val, f"eval_options.{key}", int(hi), forbid_space=False)
            continue
        is_int = kind == "int"
        if isinstance(val, bool) or not isinstance(val, int if is_int else (int, float)):
            raise InputError(f"eval_options.{key} must be {'an integer' if is_int else 'a number'}")
        num: int | float = val if is_int else float(val)
        if kind == "float_open_lo":
            if not (lo < num <= hi):
                raise InputError("eval_options.top_p must be in (0, 1]")
        elif not (lo <= num <= hi):
            bounds = f"{int(lo)} and {int(hi)}" if is_int else f"{lo} and {hi}"
            raise InputError(f"eval_options.{key} must be between {bounds}")
        cleaned[key] = num
    return cleaned


def validate_live_endpoint_url(url: str, label: str) -> str:
    if not isinstance(url, str):
        raise InputError(f"{label} must be a string URL")
    c = _check_clean_token(url, label, 512)
    p = urlsplit(c)
    if p.scheme.lower() not in {"http", "https"}:
        raise InputError(f"{label} must use http:// or https://")
    if not p.hostname:
        raise InputError(f"{label} must include a valid hostname")
    if p.username is not None or p.password is not None:
        raise InputError(f"{label} must not embed username/password credentials; use api_key_secret_mount instead")
    try:
        port = p.port
    except ValueError as exc:
        raise InputError(f"{label} contains an invalid port") from exc
    if port is not None and not (1 <= port <= 65535):
        raise InputError(f"{label} port must be between 1 and 65535")
    return c.rstrip("/")


def _validate_live_endpoint_spec(live: Mapping[str, tp.Any], secret_mounts: dict[str, str]) -> dict[str, tp.Any]:
    if not isinstance(raw_oai := live.get("openai_url"), str):
        raise InputError("live_endpoint.openai_url is required")
    oai = validate_live_endpoint_url(raw_oai, "live_endpoint.openai_url")
    anth: str | None = None
    if (raw_a := live.get("anthropic_url")) is not None:
        if not isinstance(raw_a, str):
            raise InputError("live_endpoint.anthropic_url must be a string URL")
        if raw_a.strip():
            anth = validate_live_endpoint_url(raw_a, "live_endpoint.anthropic_url")
    if not isinstance(raw_m := live.get("served_model"), str) or not (model := raw_m.strip()):
        raise InputError("live_endpoint.served_model is required")
    if len(model) > 256 or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in model):
        raise InputError("live_endpoint.served_model must be a valid model identifier")
    raw_k = live.get("api_key_secret_mount")
    api_key = None
    if raw_k is not None and not isinstance(raw_k, str):
        raise InputError("live_endpoint.api_key_secret_mount must be a string")
    if isinstance(raw_k, str) and raw_k.strip():
        c = _check_clean_token(raw_k, "live_endpoint.api_key_secret_mount", 256)
        if any(c.startswith(p) for p in SECRET_TOKEN_PREFIXES):
            raise InputError(
                "live_endpoint.api_key_secret_mount must be a secret reference URI (e.g. 'gcp-secret://...' or "
                "'file:///...') or secret_mounts env key, never a plaintext credential"
            )
        if "://" in c:
            secret_mounts["EVAL_API_KEY"] = c
            api_key = "${EVAL_API_KEY}"
        else:
            try:
                api_key = f"${{{validate_env_var_name(c)}}}"
            except ValueError as exc:
                raise InputError(
                    "live_endpoint.api_key_secret_mount must be a secret reference URI (e.g. 'gcp-secret://...' or "
                    f"'file:///...') or valid environment variable name: {exc}"
                ) from exc
    return {"openai_url": oai, "anthropic_url": anth, "served_model": model, "api_key": api_key}


def evaluation_name(stem: str, benchmarks: Sequence[str]) -> str:
    suffix = benchmarks[0] if len(benchmarks) == 1 else f"{len(benchmarks)}-benchmarks"
    return f"{stem}-{suffix}"[:200]


def legacy_evaluation_default(
    source: rec.WorkflowRecord, original: rec.WorkloadRecord, benchmarks: Sequence[str]
) -> bool:
    """Recognize the previous generated name, not an arbitrary caller-supplied label."""
    name = original.spec.name
    tasks = normalize_benchmark_list(benchmarks)
    if name == evaluation_name(f"eval-{source.name}", tasks):
        return True
    if source.updated_at <= original.created_at or not name.startswith("eval-"):
        return False
    # A rename may have erased the old display name. Check the persisted label
    # against the old 1..160 character stem and the possibly truncated task suffix.
    for i, char in enumerate(name):
        if char == "-" and 1 <= i - len("eval-") <= 160 and name == evaluation_name(name[:i], tasks):
            return True
    return False


def assemble_eval_kickoff_plan(
    ov: Mapping[str, tp.Any],
    subject: str,
    target_org: str,
    target_project: str,
    scope: str,
    src_wf: rec.WorkflowRecord | None,
    src_rev: rec.WorkflowRevisionRecord | None,
    explicit_key: str | None,
) -> LaunchPlan:
    norm_b = normalize_benchmark_list(ov["benchmarks"])
    norm_opts = normalize_eval_options(ov["eval_options"])
    norm_tags = _norm_str_tuple(ov["run_tags"], "tags", 32, 64) if ov["run_tags"] is not None else ()
    eff_vis = _coerce_vis(ov["visibility"])
    save_as_wf = bool(ov["save_as_workflow"])
    # Validate the final workflow tags before any submission commits; the
    # implicit marker counts toward the limit but is not a tracking run tag.
    saved_tags = _norm_str_tuple(["eval", *norm_tags], "tags", 32, 64) if save_as_wf else ()
    sec_ov = ov["secret_mounts_override"]
    live_info: dict[str, tp.Any] | None = None
    eff_env: dict[str, str] = {}
    eff_sec = coerce_string_dict(sec_ov, label="secret_mounts_override") if sec_ov is not None else {}
    base_hw = rec.WorkflowHardwareTemplate()
    base_rt = rec.EasyDeLRuntimeSpec()
    if src_wf is not None and src_rev is not None:
        src_cfg = unwrap_elarge_config(src_rev.elarge_config)
        # A training recipe names its input model, not the output of any particular run.
        # Inspect the pinned revision itself: the workflow's mutable mode may be inaccurate.
        if any(
            action.lower() == "train" for doc in (src_rev.elarge_config, src_cfg) for action in extract_action_names(doc)
        ):
            raise InputError("A training workflow is not a trained model. Select a saved inference workflow instead.")
        elarge_cfg: dict[str, tp.Any] = {
            s: copy.deepcopy(src_cfg[s]) for s in _INHERITED_SECTIONS if src_cfg.get(s) is not None
        }
        if "model" not in elarge_cfg:
            raise InputError(f"inference workflow {src_wf.id!r} is missing a 'model' section")
        base_hw = src_rev.hardware
        base_rt = src_rev.runtime
        eff_env = dict(src_rev.environment)
        if sec_ov is None:
            if (src_wf.org_id, src_wf.project_id) == (target_org, target_project):
                eff_sec = dict(src_rev.secret_mounts)
            else:
                base_rt = sanitize_runtime_secret_links(base_rt, {})
        # A project-visible workload must not embed the private source name.
        # Stable IDs also survive renames and handoff transport-key expiry.
        stem = f"eval-{src_wf.id}"
    else:
        live_info = _validate_live_endpoint_spec(ov["live_endpoint"], eff_sec)
        elarge_cfg = {"model": {"name_or_path": live_info["served_model"]}}
        stem = "eval-live"
    eff_rt = (
        coerce_wf_model(rec.EasyDeLRuntimeSpec, ov["runtime"], "workflow runtime")
        if ov["runtime"] is not None
        else base_rt
    )
    eff_hw = _resolve_effective_hardware(
        base_hw,
        ov,
        "inherit it from the inference workflow hardware template or pass it directly",
        "invalid evaluation hardware configuration",
    )
    eff_name = (_clean_opt(ov["name"]) or evaluation_name(stem, norm_b))[:200]
    eff_exp = _clean_opt(ov["experiment_id"])
    eff_grp = _clean_opt(ov["run_group"])
    eval_action: dict[str, tp.Any] = {
        "tasks": list(norm_b),
        "use_eyvan_track": True,
        "eyvan_track_owner": subject,
        "eyvan_track_project": target_project,
        "eyvan_track_name": eff_name,
        **{k: v for k, v in (live_info or {}).items() if v is not None},
        **norm_opts,
    }
    if eff_exp:
        eval_action["eyvan_track_experiment"] = eff_exp
    if eff_grp:
        eval_action["eyvan_track_group"] = eff_grp
    if norm_tags:
        eval_action["eyvan_track_tags"] = list(norm_tags)
    elarge_cfg["actions"] = [{"eval": eval_action}]
    fp = _fingerprint(
        {
            "org_id": target_org,
            "project_id": target_project,
            "launched_by": subject,
            "name": eff_name,
            "inference_workflow_id": src_wf.id if src_wf else None,
            "inference_version": src_rev.version if src_rev else None,
            "live_endpoint": live_info,
            "benchmarks": list(norm_b),
            "eval_options": norm_opts,
            **_hw_fp_fields(eff_hw),
            "runtime": eff_rt.model_dump(mode="json"),
            "experiment_id": eff_exp,
            "run_group": eff_grp,
            "run_tags": list(norm_tags),
            "save_as_workflow": save_as_wf,
            "visibility": eff_vis.value,
            "secret_mounts": dict(sorted(eff_sec.items())),
        }
    )
    if explicit_key is not None:
        d = hashlib.sha256(f"{scope}:eval:{explicit_key}".encode()).hexdigest()
        saved_wf_id, launch_id = (f"wf_{d[:24]}", f"wfl_{d[24:48]}") if save_as_wf else (None, None)
        pool_key = f"eval:{d[:48]}"
    else:
        saved_wf_id, launch_id = (
            (f"wf_{secrets.token_hex(12)}", f"wfl_{secrets.token_hex(12)}") if save_as_wf else (None, None)
        )
        pool_key = f"eval:{secrets.token_hex(16)}"
    wf_meta: dict[str, tp.Any] = {
        "launch_name": eff_name,
        "name": eff_name,
        "owner": subject,
        "visibility": eff_vis.value,
    }
    wl_meta: dict[str, str] = {
        "eyvan.eval_kickoff": "true",
        "eyvan.workflow_mode": rec.EasyDeLWorkflowMode.EVAL.value,
        "eyvan.eval_benchmarks": ",".join(norm_b),
    }
    if live_info:
        # A one-time run of a live endpoint has no saved config to read the model from later.
        wl_meta["eyvan.eval_model"] = live_info["served_model"]
    if src_wf and src_rev:
        wl_meta["eyvan.inference_workflow_id"] = src_wf.id
        wl_meta["eyvan.inference_workflow_version"] = str(src_rev.version)
    if saved_wf_id and launch_id:
        wf_meta.update(workflow_id=saved_wf_id, version=1, launch_id=launch_id)
        wl_meta.update(
            {"eyvan.workflow_id": saved_wf_id, "eyvan.workflow_version": "1", "eyvan.workflow_launch_id": launch_id}
        )
    tr = rec.WorkflowTrackingTemplate(
        auto_link_eyvan_track=True,
        experiment_id=eff_exp,
        run_group=eff_grp,
        run_tags=norm_tags,
        run_visibility=eff_vis,
        report_progress=True,
    )
    return LaunchPlan(
        target_org,
        target_project,
        subject,
        elarge_cfg,
        eff_rt,
        eff_hw,
        tr,
        eff_env,
        eff_sec,
        eff_name,
        eff_exp,
        fp,
        launch_id,
        pool_key,
        wf_meta,
        wl_meta,
        {},
        saved_wf_id,
        saved_tags,
        eff_vis,
        norm_b,
        live_info["openai_url"] if live_info else None,
        live_info["anthropic_url"] if live_info else None,
    )


def normalize_benchmark_list(benchmarks: Sequence[str]) -> tuple[str, ...]:
    if isinstance(benchmarks, str):
        raise InputError("benchmarks must be a list of benchmark names")
    ordered: list[str] = []
    for raw in benchmarks:
        if not isinstance(raw, str):
            raise InputError("benchmarks entries must be strings")
        if (c := _check_clean_token(raw, "benchmark name", 128, forbid_comma=True)) not in ordered:
            ordered.append(c)
    if not ordered:
        raise InputError("benchmarks must contain at least one benchmark or task name")
    if len(ordered) > 64:
        raise InputError("benchmarks accepts at most 64 entries per kickoff")
    return tuple(ordered)


def extract_eval_benchmarks_from_config(elarge_config: Mapping[str, tp.Any]) -> tuple[str, ...]:
    raw_actions = unwrap_elarge_config(elarge_config).get("actions")
    if not isinstance(raw_actions, list):
        return ()
    ordered: list[str] = []
    for item in raw_actions:
        tasks = (
            item["eval"].get("tasks") if isinstance(item, Mapping) and isinstance(item.get("eval"), Mapping) else None
        )
        for entry in [tasks] if isinstance(tasks, str) else (tasks if isinstance(tasks, list) else []):
            raw_n = (
                entry
                if isinstance(entry, str)
                else (entry.get("task") or entry.get("name") or entry.get("id") if isinstance(entry, Mapping) else None)
            )
            if isinstance(raw_n, str) and (n := raw_n.strip()) and n not in ordered:
                ordered.append(n)
    return tuple(ordered)


def extract_model_name_from_config(elarge_config: Mapping[str, tp.Any]) -> str | None:
    model = unwrap_elarge_config(elarge_config).get("model")
    name = model.get("name_or_path") if isinstance(model, Mapping) else None
    return (name.strip() or None) if isinstance(name, str) else None


def metadata_version(meta: Mapping[str, str], key: str) -> int | None:
    raw = meta.get(key, "")
    return int(raw) if len(raw) <= 18 and raw.isdecimal() else None


def is_eval_workload(wl: rec.WorkloadRecord, linked_wf: rec.WorkflowRecord | None) -> bool:
    meta = wl.spec.metadata
    return bool(
        meta.get("eyvan.eval_kickoff") == "true"
        or meta.get("eyvan.workflow_mode") == rec.EasyDeLWorkflowMode.EVAL.value
        or (linked_wf is not None and (linked_wf.mode is rec.EasyDeLWorkflowMode.EVAL or "eval" in linked_wf.actions))
    )


def build_eval_run_row(
    wl: rec.WorkloadRecord,
    leases: Sequence[rec.LeaseRecord],
    launch: rec.WorkflowLaunchRecord | None,
    pool: rec.CapacityPoolRecord | None,
    inf_wf_id: str | None,
    inf_wf_name: str | None,
    benchmarks: tuple[str, ...],
    model: str | None,
    now: datetime,
) -> EvaluationRunRow:
    state, spend, dur, _ = compute_workload_telemetry(wl, leases, now=now)
    # Older automatically generated names embedded the source display name.
    name = wl.spec.name if not inf_wf_id or inf_wf_name is not None else f"eval-{wl.id}"
    return EvaluationRunRow(
        wl.id,
        wl.org_id,
        wl.project_id,
        name,
        state,
        wl.created_by,
        (launch.fleet if launch else None) or (pool.fleet_name if pool else None),
        (launch.shape if launch else None) or (pool.node_type if pool else None) or wl.spec.accelerator_type,
        launch.pods if launch is not None else wl.spec.worker_count,
        wl.created_at,
        spend,
        dur,
        inf_wf_id,
        inf_wf_name,
        wl.spec.metadata.get("eyvan.workflow_id") or None,
        benchmarks,
        launch.id if launch else None,
        metadata_version(wl.spec.metadata, "eyvan.inference_workflow_version"),
        wl.generation,
        model,
    )


# --------------------------------------------------------------------------- pagination, overrides, telemetry, diff


def encode_list_cursor(offset: int) -> str:
    raw = json.dumps({"offset": offset}, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def decode_list_cursor(cursor: str | None) -> int:
    if not (c := _clean_opt(cursor)):
        return 0
    try:
        parsed = json.loads(base64.urlsafe_b64decode((c + "=" * (-len(c) % 4)).encode("ascii")).decode())
    except (ValueError, UnicodeDecodeError) as exc:
        raise InputError("invalid pagination cursor") from exc
    off = parsed.get("offset") if isinstance(parsed, dict) else None
    if isinstance(off, bool) or not isinstance(off, int) or off < 0:
        raise InputError("invalid pagination cursor")
    return off


def apply_dotted_config_overrides(
    cfg: Mapping[str, tp.Any], overrides: Mapping[str, tp.Any] | None
) -> dict[str, tp.Any]:
    result = copy.deepcopy(dict(cfg))
    if not overrides:
        return result
    wrapper = next((k for k in ("config", "elarge_model", "elm") if isinstance(result.get(k), dict)), None)
    for raw_path, value in overrides.items():
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise InputError("config_overrides keys must be non-empty dotted paths")
        parts = raw_path.strip().split(".")
        if len(parts) > 12:
            raise InputError(f"config_overrides path {raw_path!r} exceeds maximum depth of 12")
        for seg in parts:
            if not _SAFE_OVERRIDE_SEGMENT_RE.fullmatch(seg) or (seg.startswith("__") and seg.endswith("__")):
                raise InputError(f"config_overrides path {raw_path!r} contains invalid segment {seg!r}")
        cur: dict[str, tp.Any] = (
            result[wrapper] if wrapper is not None and parts[0] not in {wrapper, "actions"} else result
        )
        for seg in parts[:-1]:
            if (ex := cur.get(seg)) is None:
                cur = cur.setdefault(seg, {})
            elif isinstance(ex, dict):
                cur = ex
            else:
                raise InputError(f"cannot apply config override {raw_path!r}: {seg!r} is not a mapping")
        cur[parts[-1]] = copy.deepcopy(value)
    return result


def apply_hook_inputs_overrides(
    rt: rec.EasyDeLRuntimeSpec, overrides: Mapping[str, Mapping[str, tp.Any]] | None
) -> rec.EasyDeLRuntimeSpec:
    if not overrides:
        return rt
    if unknown := sorted(set(overrides) - {h.id for h in rt.python_hooks}):
        raise InputError(f"hook_inputs_overrides references unknown hook id(s): {', '.join(unknown)}")
    updated: list[rec.WorkflowCallableHook] = []
    for hook in rt.python_hooks:
        if (ov := overrides.get(hook.id)) is None:
            updated.append(hook)
            continue
        if not isinstance(ov, Mapping):
            raise InputError(f"hook_inputs_overrides[{hook.id!r}] must be a mapping of parameter values")
        try:
            updated.append(
                rec.WorkflowCallableHook.model_validate(
                    {**hook.model_dump(), "inputs": {**hook.inputs, **copy.deepcopy(dict(ov))}}
                )
            )
        except ValueError as exc:
            raise InputError(f"invalid hook_inputs_overrides for {hook.id!r}: {brief_validation_error(exc)}") from exc
    return rt.model_copy(update={"python_hooks": tuple(updated)})


def apply_ref_override(rt: rec.EasyDeLRuntimeSpec, ref_override: str | None) -> rec.EasyDeLRuntimeSpec:
    if ref_override is None:
        return rt
    c = ref_override.strip()
    try:
        validate_git_ref(c)
    except ValueError as exc:
        raise InputError(str(exc)) from exc
    return rt.model_copy(update={"ref": c, "resolved_commit": c if _COMMIT_SHA_RE.fullmatch(c) else None})


def clear_stale_resolved_commits(prev: rec.EasyDeLRuntimeSpec, nxt: rec.EasyDeLRuntimeSpec) -> rec.EasyDeLRuntimeSpec:
    def _stale(a: tp.Any, b: tp.Any) -> bool:
        return bool(
            (b.repo != a.repo or b.ref != a.ref) and b.resolved_commit and b.resolved_commit == a.resolved_commit
        )

    updates: dict[str, tp.Any] = {"resolved_commit": None} if _stale(prev, nxt) else {}
    prev_pkgs = {p.id: p for p in prev.extra_packages if p.kind == "git"}
    cleaned = tuple(
        p.model_copy(update={"resolved_commit": None})
        if p.kind == "git" and (pp := prev_pkgs.get(p.id)) is not None and _stale(pp, p)
        else p
        for p in nxt.extra_packages
    )
    if cleaned != nxt.extra_packages:
        updates["extra_packages"] = cleaned
    return nxt.model_copy(update=updates) if updates else nxt


def compute_workload_telemetry(
    wl: rec.WorkloadRecord, leases: Sequence[rec.LeaseRecord], *, now: datetime
) -> tuple[str, float | None, float | None, str | None]:
    cell_id: str | None = None
    spend_usd: float | None = None
    dur_s: float | None = None
    if leases:
        matched = next((ls for ls in leases if ls.id == wl.lease_id), None) if wl.lease_id else None
        cell_id = (
            matched.cell_id
            if matched is not None
            else max(leases, key=lambda ls: (aware_utc(ls.created_at), ls.id)).cell_id
        )
        priced = (
            {ls.cell_id for ls in leases}
            if all(math.isfinite(ls.hourly_cost) and ls.hourly_cost > 0 for ls in leases)
            else None
        )
        if (rs := spend_of([ls.model_dump(mode="json") for ls in leases], priced_cells=priced)).priced:
            spend_usd = round(rs.settled + rs.reserved, 6)
        settled = [
            max(0.0, (aware_utc(ls.settled_at) - aware_utc(ls.created_at)).total_seconds())
            for ls in leases
            if ls.settled_at is not None
        ]
        if len(settled) == len(leases):
            dur_s = round(sum(settled), 3)
    if dur_s is None and wl.state in _STARTED_STATES:
        start = min(aware_utc(ls.created_at) for ls in leases) if leases else aware_utc(wl.created_at)
        end = aware_utc(wl.updated_at if wl.state in TERMINAL_WORKLOAD_STATES else now)
        dur_s = round(max(0.0, (end - start).total_seconds()), 3)
    return wl.state.value, spend_usd, dur_s, cell_id


def _change(category: str, path: str, kind: str, before: tp.Any, after: tp.Any) -> dict[str, tp.Any]:
    return {"category": category, "path": path, "kind": kind, "before": before, "after": after}


def _diff_mappings(left: tp.Any, right: tp.Any, category: str, prefix: str, out: list[dict[str, tp.Any]]) -> None:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        for key in sorted(set(left) | set(right), key=str):
            k = str(key)
            path = f"{prefix}.{k}" if prefix else k
            sub = category or k
            if key not in left or key not in right:
                kind = "added" if key not in left else "removed"
                b_val = copy.deepcopy(left[key]) if key in left else None
                a_val = copy.deepcopy(right[key]) if key in right else None
                out.append(_change(sub, path, kind, b_val, a_val))
            else:
                _diff_mappings(left[key], right[key], sub, path, out)
        return
    if left != right:
        out.append(_change(category or "config", prefix, "changed", copy.deepcopy(left), copy.deepcopy(right)))


def _diff_named_items(
    left_items: Sequence[tp.Any],
    right_items: Sequence[tp.Any],
    category: str,
    base_path: str,
    out: list[dict[str, tp.Any]],
    *,
    is_hook: bool = False,
) -> list[dict[str, tp.Any]]:
    lmap = {i.id: i.model_dump(mode="json") for i in left_items}
    rmap = {i.id: i.model_dump(mode="json") for i in right_items}
    diffs: list[dict[str, tp.Any]] = []
    for iid in sorted(set(lmap) | set(rmap)):
        b = lmap.get(iid)
        a = rmap.get(iid)
        if b == a:
            continue
        kind = "added" if b is None else ("removed" if a is None else "changed")
        entry: dict[str, tp.Any] = {
            "id": iid,
            "label": (a or {}).get("label") or (b or {}).get("label") or iid,
            "kind": kind,
            "before": b,
            "after": a,
        }
        if is_hook:
            entry["target"] = (a or {}).get("target") or (b or {}).get("target")
        if kind != "changed":
            entry["input_changes" if is_hook else "changed_fields"] = []
            out.append(_change(category, f"{base_path}.{iid}", kind, b, a))
        else:
            assert b is not None and a is not None
            fields = sorted(k for k in set(b) | set(a) if b.get(k) != a.get(k))
            for f in fields:
                if not (is_hook and f == "inputs"):
                    out.append(_change(category, f"{base_path}.{iid}.{f}", "changed", b.get(f), a.get(f)))
            if is_hook:
                bi = b.get("inputs") if isinstance(b.get("inputs"), Mapping) else {}
                ai = a.get("inputs") if isinstance(a.get("inputs"), Mapping) else {}
                inp_diffs: list[dict[str, tp.Any]] = []
                for p in sorted(set(bi) | set(ai)):
                    if p not in bi or p not in ai or bi[p] != ai[p]:
                        pk = "added" if p not in bi else ("removed" if p not in ai else "changed")
                        inp_diffs.append({"name": p, "kind": pk, "before": bi.get(p), "after": ai.get(p)})
                        out.append(_change(category, f"{base_path}.{iid}.inputs.{p}", pk, bi.get(p), ai.get(p)))
                entry["input_changes"] = inp_diffs
            else:
                entry["changed_fields"] = fields
        diffs.append(entry)
    return diffs


def _yaml_lines(cfg: Mapping[str, tp.Any]) -> list[str]:
    return yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True, default_flow_style=False).splitlines(keepends=True)


def compute_workflow_diff(
    left: rec.WorkflowRevisionRecord, right: rec.WorkflowRevisionRecord, left_label: str, right_label: str
) -> dict[str, tp.Any]:
    changes: list[dict[str, tp.Any]] = []
    _diff_mappings(left.elarge_config, right.elarge_config, "", "", changes)
    skip = {"extra_packages", "python_hooks"}
    _diff_mappings(
        {k: v for k, v in left.runtime.model_dump(mode="json").items() if k not in skip},
        {k: v for k, v in right.runtime.model_dump(mode="json").items() if k not in skip},
        "runtime",
        "runtime",
        changes,
    )
    for name in ("hardware", "tracking"):
        _diff_mappings(
            getattr(left, name).model_dump(mode="json"),
            getattr(right, name).model_dump(mode="json"),
            name,
            name,
            changes,
        )
    for name in _DICT_FIELDS:
        _diff_mappings(getattr(left, name), getattr(right, name), name, name, changes)
    pkgs = _diff_named_items(
        left.runtime.extra_packages, right.runtime.extra_packages, "packages", "runtime.extra_packages", changes
    )
    hooks = _diff_named_items(
        left.runtime.python_hooks, right.runtime.python_hooks, "hooks", "runtime.python_hooks", changes, is_hook=True
    )
    udiff = difflib.unified_diff(
        _yaml_lines(left.elarge_config), _yaml_lines(right.elarge_config), fromfile=left_label, tofile=right_label
    )
    return {
        "left_label": left_label,
        "right_label": right_label,
        "semantic_changes": changes,
        "yaml_unified_diff": "".join(udiff),
        "packages_diff": pkgs,
        "hooks_diff": hooks,
    }
