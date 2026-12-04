# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pure, non-transactional helpers for EasyDeL workflows.

Kept beside :mod:`eyvan.server.service._control_plane.workflows` so the
transactional mixin stays focused and reviewable without introducing cross-mixin
dependencies. Every function here is transport-free and performs no repository
mutations.
"""

from __future__ import annotations

import base64
import copy
import difflib
import hashlib
import json
import math
import re
import typing as tp
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from urllib.parse import urlsplit

import yaml
from pydantic import ValidationError

from eyvan.assistant_knowledge import get_full_catalog
from eyvan.assistant_knowledge.security import validate_git_ref
from eyvan.domain.spend import spend_of
from eyvan.records import (
    AuditEvent,
    EasyDeLRuntimeSpec,
    EasyDeLWorkflowMode,
    LeaseRecord,
    Permission,
    PolicyRecord,
    Principal,
    WorkflowCallableHook,
    WorkflowHardwareTemplate,
    WorkflowLaunchRecord,
    WorkflowPackageSpec,
    WorkflowRecord,
    WorkflowRevisionRecord,
    WorkflowTrackingTemplate,
    WorkflowVisibility,
    WorkloadRecord,
    WorkloadState,
)
from eyvan.secrets import matching_secret_reference_root
from eyvan.server.service.authz import Authorizer
from eyvan.server.service.errors import AuthorizationError, InputError
from eyvan.server.service.state import TERMINAL_WORKLOAD_STATES

_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_SAFE_OVERRIDE_SEGMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{0,95}$")
_MAX_OVERRIDE_DEPTH = 12
_MAX_TAGS = 32
_MAX_TAG_LEN = 64
_MAX_SHARED_WITH = 64
_MAX_SUBJECT_LEN = 128

_ACTIVE_PERMISSIONS: tuple[Permission, ...] = (
    Permission.READ,
    Permission.SUBMIT,
    Permission.OPERATE,
    Permission.MANAGE_PROJECT,
    Permission.MANAGE_FLEET,
)

_WORKFLOW_STARTED_STATES: frozenset[WorkloadState] = frozenset(
    {
        WorkloadState.RUNNING,
        WorkloadState.CHECKPOINTING,
        WorkloadState.CANCELLING,
        *TERMINAL_WORKLOAD_STATES,
    }
)

_UNSET: tp.Any = object()

#: Ref resolver callable returning either a 40-char commit SHA or ``(canonical_url, commit_sha)``.
RefResolverFn: tp.TypeAlias = tp.Callable[
    [str, str],
    str | tuple[str, str] | tp.Awaitable[str | tuple[str, str]],
]


@dataclass(frozen=True, slots=True)
class WorkflowLaunchEnrichment:
    """One launch record paired with live control-plane workload telemetry."""

    launch: WorkflowLaunchRecord
    workload_state: str | None
    workload_spend_usd: float | None
    workload_duration_seconds: float | None
    workload_cell_id: str | None


@dataclass(frozen=True, slots=True)
class WorkflowSummaryItem:
    """One workflow library row paired with derived latest-revision and workload metadata."""

    workflow: WorkflowRecord
    latest_workload_state: str | None
    latest_workload_id: str | None
    has_extensions: bool
    packages_count: int
    hooks_count: int
    can_manage: bool


@dataclass(frozen=True, slots=True)
class EvaluationRunRow:
    """One evaluation workload paired with control-plane telemetry and linked workflow info."""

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


def aware_utc(moment: datetime) -> datetime:
    """Attach UTC when a datetime is naive; return aware datetimes unchanged."""

    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def read_view(repository: tp.Any) -> tp.AsyncContextManager[tp.Any]:
    """Return a lock-free committed snapshot when supported, else a transaction."""

    snapshot = getattr(repository, "snapshot", None)
    return tp.cast(tp.AsyncContextManager[tp.Any], snapshot() if snapshot is not None else repository.transaction())


def brief_validation_error(exc: BaseException) -> str:
    """Return a compact, input-free summary of a Pydantic or ValueError failure."""

    if isinstance(exc, ValidationError):
        parts = [
            f"{'.'.join(str(part) for part in error['loc']) or 'value'}: {error['msg']}"
            for error in exc.errors(include_input=False, include_url=False)[:4]
        ]
        return "; ".join(parts)[:600]
    return str(exc)[:600]


# --------------------------------------------------------------------------- permissions & visibility


def is_workflow_admin(authorizer: Authorizer, principal: Principal, *, org_id: str, project_id: str) -> bool:
    """Return whether ``principal`` holds fleet or project management authority for ``(org_id, project_id)``."""

    return bool(
        authorizer.allows(principal, Permission.MANAGE_FLEET)
        or authorizer.allows(principal, Permission.MANAGE_PROJECT, org_id=org_id, project_id=project_id)
    )


def has_any_active_permission(authorizer: Authorizer, principal: Principal) -> bool:
    """Return whether ``principal`` holds at least one active Eyvan permission in any scope."""

    if authorizer.allows(principal, Permission.MANAGE_FLEET):
        return True
    for grant in principal.grants:
        for permission in _ACTIVE_PERMISSIONS:
            if authorizer.allows(principal, permission, org_id=grant.org_id, project_id=grant.project_id):
                return True
    return False


def has_org_access(authorizer: Authorizer, principal: Principal, org_id: str) -> bool:
    """Return whether ``principal`` holds any active permission within ``org_id``."""

    if authorizer.allows(principal, Permission.MANAGE_FLEET):
        return True
    for grant in principal.grants:
        if grant.org_id != org_id:
            continue
        for permission in _ACTIVE_PERMISSIONS:
            if authorizer.allows(principal, permission, org_id=grant.org_id, project_id=grant.project_id):
                return True
    return False


def can_view_workflow(authorizer: Authorizer, principal: Principal, workflow: WorkflowRecord) -> bool:
    """Return whether ``principal`` may view ``workflow`` within its ``(org_id, project_id)`` scope.

    Enforces strict project-level multi-tenancy:
    * Fleet admins and project/org admins for ``(org_id, project_id)`` may view every workflow in scope.
    * The owner may view their own workflow while they still hold ``READ`` or ``SUBMIT`` in scope.
    * ``shared`` workflows are visible to subjects in ``shared_with`` who hold ``Permission.READ`` in scope.
    * ``team`` workflows are visible to anyone holding ``Permission.READ`` in scope.
    """

    org_id = workflow.org_id
    project_id = workflow.project_id
    if is_workflow_admin(authorizer, principal, org_id=org_id, project_id=project_id):
        return True
    can_read = authorizer.allows(principal, Permission.READ, org_id=org_id, project_id=project_id)
    can_submit = authorizer.allows(principal, Permission.SUBMIT, org_id=org_id, project_id=project_id)
    if workflow.owner == principal.subject and (can_read or can_submit):
        return True
    if not can_read:
        return False
    if workflow.visibility is WorkflowVisibility.TEAM:
        return True
    if workflow.visibility is WorkflowVisibility.SHARED and principal.subject in workflow.shared_with:
        return True
    return False


def can_manage_workflow(authorizer: Authorizer, principal: Principal, workflow: WorkflowRecord) -> bool:
    """Return whether ``principal`` may edit, share, archive, or delete ``workflow``."""

    if is_workflow_admin(authorizer, principal, org_id=workflow.org_id, project_id=workflow.project_id):
        return True
    if workflow.owner != principal.subject:
        return False
    return bool(
        authorizer.allows(principal, Permission.SUBMIT, org_id=workflow.org_id, project_id=workflow.project_id)
        or authorizer.allows(principal, Permission.READ, org_id=workflow.org_id, project_id=workflow.project_id)
    )


def validate_secret_mounts_policy(
    secret_mounts: Mapping[str, str],
    policy: PolicyRecord | None,
) -> None:
    """Enforce project ``PolicyRecord.allowed_secret_references`` against workflow ``secret_mounts``."""

    if not secret_mounts:
        return
    allowed = () if policy is None else policy.allowed_secret_references
    for name, reference in sorted(secret_mounts.items()):
        if matching_secret_reference_root(reference, allowed) is None:
            raise AuthorizationError(
                f"secret reference {reference!r} for {name} is not permitted in this project; "
                "add a scheme-aware root to the project policy's allowed_secret_references"
            )


def filter_allowed_secret_mounts(
    secret_mounts: Mapping[str, str],
    policy: PolicyRecord | None,
) -> dict[str, str]:
    """Retain only secret mounts whose reference matches the target project's ``PolicyRecord``."""

    if not secret_mounts:
        return {}
    allowed = () if policy is None else policy.allowed_secret_references
    return {
        name: reference
        for name, reference in secret_mounts.items()
        if matching_secret_reference_root(reference, allowed) is not None
    }


def sanitize_runtime_secret_links(
    runtime: EasyDeLRuntimeSpec,
    kept_secret_mounts: Mapping[str, str],
) -> EasyDeLRuntimeSpec:
    """Clear ``auth_secret_mount`` on any extra package whose mount key is no longer present."""

    if not runtime.extra_packages:
        return runtime
    changed = False
    cleaned_packages: list[WorkflowPackageSpec] = []
    for pkg in runtime.extra_packages:
        if pkg.auth_secret_mount is not None and pkg.auth_secret_mount not in kept_secret_mounts:
            cleaned_packages.append(pkg.model_copy(update={"auth_secret_mount": None}))
            changed = True
        else:
            cleaned_packages.append(pkg)
    if not changed:
        return runtime
    return runtime.model_copy(update={"extra_packages": tuple(cleaned_packages)})


# --------------------------------------------------------------------------- normalization & derivation


def normalize_string_tuple(
    values: Sequence[str],
    *,
    field_name: str,
    max_items: int,
    max_len: int,
) -> tuple[str, ...]:
    """Strip, bound, deduplicate, and deterministically sort a string sequence."""

    if isinstance(values, str):
        raise InputError(f"{field_name} must be a list of strings")
    result: set[str] = set()
    for raw in values:
        if not isinstance(raw, str):
            raise InputError(f"{field_name} entries must be strings")
        cleaned = raw.strip()
        if not cleaned:
            continue
        if len(cleaned) > max_len:
            raise InputError(f"{field_name} entry {cleaned[:32]!r}... exceeds {max_len} characters")
        result.add(cleaned)
    if len(result) > max_items:
        raise InputError(f"{field_name} accepts at most {max_items} entries")
    return tuple(sorted(result))


def normalize_tags(values: Sequence[str]) -> tuple[str, ...]:
    """Normalize workflow tags."""

    return normalize_string_tuple(values, field_name="tags", max_items=_MAX_TAGS, max_len=_MAX_TAG_LEN)


def normalize_shared_with(values: Sequence[str]) -> tuple[str, ...]:
    """Normalize ``shared_with`` principal subjects."""

    return normalize_string_tuple(
        values,
        field_name="shared_with",
        max_items=_MAX_SHARED_WITH,
        max_len=_MAX_SUBJECT_LEN,
    )


def unwrap_elarge_config(doc: Mapping[str, tp.Any]) -> Mapping[str, tp.Any]:
    """Return the inner eLarge config mapping whether wrapped or flat."""

    for key in ("config", "elarge_model", "elm"):
        inner = doc.get(key)
        if isinstance(inner, Mapping):
            return inner
    return doc


def extract_action_names(doc: Mapping[str, tp.Any]) -> tuple[str, ...]:
    """Extract normalized non-empty action names from an eLarge document."""

    raw_actions = doc.get("actions")
    items: list[tp.Any]
    if isinstance(raw_actions, list | tuple):
        items = list(raw_actions)
    elif isinstance(raw_actions, str | Mapping):
        items = [raw_actions]
    else:
        items = []

    names: list[str] = []
    for item in items:
        action_name: str | None = None
        if isinstance(item, str):
            action_name = item.strip()
        elif isinstance(item, Mapping):
            if len(item) == 1:
                first_key = next(iter(item))
                if isinstance(first_key, str):
                    action_name = first_key.strip()
            else:
                none_keys = [k for k, v in item.items() if v is None and isinstance(k, str)]
                if len(none_keys) == 1:
                    action_name = none_keys[0].strip()
        if action_name:
            names.append(action_name)

    if names:
        return tuple(names)
    cfg = unwrap_elarge_config(doc)
    return ("train",) if isinstance(cfg.get("trainer"), Mapping) else ("validate",)


def extract_workflow_metadata(doc: Mapping[str, tp.Any]) -> tuple[str | None, tuple[str, ...], str | None]:
    """Extract ``(trainer_type, actions, model_name)`` from a validated eLarge config."""

    cfg = unwrap_elarge_config(doc)
    trainer_type: str | None = None
    trainer_block = cfg.get("trainer")
    if isinstance(trainer_block, Mapping):
        raw_tt = trainer_block.get("trainer_type")
        if isinstance(raw_tt, str) and raw_tt.strip():
            trainer_type = raw_tt.strip()[:96]

    model_name: str | None = None
    model_block = cfg.get("model")
    if isinstance(model_block, Mapping):
        raw_model = model_block.get("name_or_path")
        if isinstance(raw_model, str) and raw_model.strip():
            model_name = raw_model.strip()[:256]

    actions = extract_action_names(doc)
    return trainer_type, actions, model_name


def infer_workflow_mode(doc: Mapping[str, tp.Any]) -> EasyDeLWorkflowMode:
    """Deterministically infer :class:`EasyDeLWorkflowMode` from an eLarge document."""

    trainer_type, actions, _model_name = extract_workflow_metadata(doc)
    lower_actions = {action.lower().replace("-", "_") for action in actions}
    has_train = "train" in lower_actions
    has_serve = bool(lower_actions & {"serve", "server", "serve_replica"})
    has_eval = "eval" in lower_actions

    if has_serve and not has_train:
        return EasyDeLWorkflowMode.SERVE
    if has_eval and not has_train:
        return EasyDeLWorkflowMode.EVAL
    if trainer_type:
        key = trainer_type.lower().replace("-", "_")
        catalog = get_full_catalog()
        for entry in catalog.get("trainers", ()):
            entry_id = str(entry.get("id") or "").lower().replace("-", "_")
            elarge_tt = str(entry.get("elarge_trainer_type") or entry_id).lower().replace("-", "_")
            aliases = {str(alias).lower().replace("-", "_") for alias in entry.get("aliases", ())}
            if key == entry_id or key == elarge_tt or key in aliases:
                family = str(entry.get("family") or "custom")
                try:
                    return EasyDeLWorkflowMode(family)
                except ValueError:
                    return EasyDeLWorkflowMode.CUSTOM
    if has_train:
        return EasyDeLWorkflowMode.SFT
    return EasyDeLWorkflowMode.CUSTOM


def compute_revision_content_sha256(
    *,
    elarge_config: Mapping[str, tp.Any],
    runtime: EasyDeLRuntimeSpec,
    hardware: WorkflowHardwareTemplate,
    tracking: WorkflowTrackingTemplate,
    environment: Mapping[str, str],
    secret_mounts: Mapping[str, str],
    labels: Mapping[str, str],
) -> str:
    """Compute a deterministic SHA-256 hex digest over a workflow revision's runnable snapshot."""

    payload = {
        "elarge_config": elarge_config,
        "runtime": runtime.model_dump(mode="json"),
        "hardware": hardware.model_dump(mode="json"),
        "tracking": tracking.model_dump(mode="json"),
        "environment": dict(sorted(environment.items())),
        "secret_mounts": dict(sorted(secret_mounts.items())),
        "labels": dict(sorted(labels.items())),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def workflow_audit_event(
    *,
    actor: str,
    workflow: WorkflowRecord,
    action: str,
    payload: dict[str, tp.Any] | None = None,
    previous_state: str | None = None,
    new_state: str | None = None,
) -> AuditEvent:
    """Build one scoped :class:`AuditEvent` for a workflow lifecycle action."""

    return AuditEvent(
        id=f"evt_{uuid.uuid4().hex}",
        actor=actor,
        org_id=workflow.org_id,
        project_id=workflow.project_id,
        entity_type="workflow",
        entity_id=workflow.id,
        action=action,
        previous_state=previous_state,
        new_state=new_state,
        payload=payload or {},
    )


def evaluation_audit_event(
    *,
    actor: str,
    org_id: str,
    project_id: str,
    workload_id: str,
    action: str = "evaluation.launched",
    payload: dict[str, tp.Any] | None = None,
) -> AuditEvent:
    """Build one scoped :class:`AuditEvent` for an evaluation kickoff action."""

    return AuditEvent(
        id=f"evt_{uuid.uuid4().hex}",
        actor=actor,
        org_id=org_id,
        project_id=project_id,
        entity_type="workload",
        entity_id=workload_id,
        action=action,
        payload=payload or {},
    )


def normalize_benchmark_list(benchmarks: Sequence[str]) -> tuple[str, ...]:
    """Validate and deduplicate (preserving order) a non-empty benchmark task list."""

    if isinstance(benchmarks, str):
        raise InputError("benchmarks must be a list of benchmark names")
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in benchmarks:
        if not isinstance(raw, str):
            raise InputError("benchmarks entries must be strings")
        cleaned = raw.strip()
        if not cleaned:
            raise InputError("benchmarks entries must be non-empty")
        if len(cleaned) > 128:
            raise InputError(f"benchmark name {cleaned[:32]!r}... exceeds 128 characters")
        if any(ord(ch) <= 0x20 or ord(ch) == 0x7F or ch == "," for ch in cleaned):
            raise InputError(f"benchmark name {cleaned!r} must not contain whitespace, commas, or control characters")
        if cleaned not in seen:
            seen.add(cleaned)
            ordered.append(cleaned)
    if not ordered:
        raise InputError("benchmarks must contain at least one benchmark or task name")
    if len(ordered) > 64:
        raise InputError("benchmarks accepts at most 64 entries per kickoff")
    return tuple(ordered)


def extract_eval_benchmarks_from_config(elarge_config: Mapping[str, tp.Any]) -> tuple[str, ...]:
    """Extract ordered benchmark/task names from ``actions[*].eval.tasks`` when present."""

    cfg = unwrap_elarge_config(elarge_config)
    raw_actions = cfg.get("actions")
    if not isinstance(raw_actions, list):
        return ()
    seen: set[str] = set()
    ordered: list[str] = []
    for item in raw_actions:
        if not isinstance(item, Mapping):
            continue
        eval_val = item.get("eval")
        if not isinstance(eval_val, Mapping):
            continue
        tasks = eval_val.get("tasks")
        if isinstance(tasks, str):
            candidates: list[tp.Any] = [tasks]
        elif isinstance(tasks, list):
            candidates = list(tasks)
        else:
            candidates = []
        for entry in candidates:
            name: str | None = None
            if isinstance(entry, str):
                name = entry.strip()
            elif isinstance(entry, Mapping):
                raw_name = entry.get("task") or entry.get("name") or entry.get("id")
                if isinstance(raw_name, str):
                    name = raw_name.strip()
            if name and name not in seen:
                seen.add(name)
                ordered.append(name)
    return tuple(ordered)


def validate_live_endpoint_url(url: str, *, label: str) -> str:
    """Validate an ``http(s)://`` inference endpoint URL without embedded credentials."""

    if not isinstance(url, str):
        raise InputError(f"{label} must be a string URL")
    cleaned = url.strip()
    if not cleaned:
        raise InputError(f"{label} must be non-empty")
    if len(cleaned) > 512:
        raise InputError(f"{label} exceeds 512 characters")
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in cleaned):
        raise InputError(f"{label} must not contain whitespace or control characters")
    parsed = urlsplit(cleaned)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise InputError(f"{label} must use http:// or https://")
    if not parsed.hostname:
        raise InputError(f"{label} must include a valid hostname")
    if parsed.username is not None or parsed.password is not None:
        raise InputError(f"{label} must not embed username/password credentials; use api_key_secret_mount instead")
    try:
        port = parsed.port
    except ValueError as exc:
        raise InputError(f"{label} contains an invalid port") from exc
    if port is not None and not (1 <= port <= 65535):
        raise InputError(f"{label} port must be between 1 and 65535")
    return cleaned.rstrip("/")


# --------------------------------------------------------------------------- pagination


def encode_list_cursor(offset: int) -> str:
    """Encode a deterministic opaque pagination cursor for an offset."""

    raw = json.dumps({"offset": offset}, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def decode_list_cursor(cursor: str | None) -> int:
    """Decode a pagination cursor back to a non-negative integer offset."""

    if cursor is None:
        return 0
    cleaned = cursor.strip()
    if not cleaned:
        return 0
    padded = cleaned + "=" * (-len(cleaned) % 4)
    try:
        decoded = base64.urlsafe_b64decode(padded.encode("ascii"))
        parsed = json.loads(decoded.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise InputError("invalid pagination cursor") from exc
    if not isinstance(parsed, dict) or not isinstance(parsed.get("offset"), int) or isinstance(parsed["offset"], bool):
        raise InputError("invalid pagination cursor")
    offset = int(parsed["offset"])
    if offset < 0:
        raise InputError("invalid pagination cursor")
    return offset


# --------------------------------------------------------------------------- launch overrides


def apply_dotted_config_overrides(
    elarge_config: Mapping[str, tp.Any],
    overrides: Mapping[str, tp.Any] | None,
) -> dict[str, tp.Any]:
    """Return a deep copy of ``elarge_config`` with dotted ``path -> value`` overrides applied."""

    result = copy.deepcopy(dict(elarge_config))
    if not overrides:
        return result

    wrapper_key = next((k for k in ("config", "elarge_model", "elm") if isinstance(result.get(k), dict)), None)

    for raw_path, value in overrides.items():
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise InputError("config_overrides keys must be non-empty dotted paths")
        parts = raw_path.strip().split(".")
        if len(parts) > _MAX_OVERRIDE_DEPTH:
            raise InputError(f"config_overrides path {raw_path!r} exceeds maximum depth of {_MAX_OVERRIDE_DEPTH}")
        for segment in parts:
            if not _SAFE_OVERRIDE_SEGMENT_RE.fullmatch(segment) or (
                segment.startswith("__") and segment.endswith("__")
            ):
                raise InputError(f"config_overrides path {raw_path!r} contains invalid segment {segment!r}")

        target_root: dict[str, tp.Any]
        if wrapper_key is not None and parts[0] not in {wrapper_key, "actions"}:
            target_root = result[wrapper_key]
        else:
            target_root = result

        cursor: dict[str, tp.Any] = target_root
        for segment in parts[:-1]:
            existing = cursor.get(segment)
            if existing is None:
                nxt: dict[str, tp.Any] = {}
                cursor[segment] = nxt
                cursor = nxt
            elif isinstance(existing, dict):
                cursor = existing
            else:
                raise InputError(f"cannot apply config override {raw_path!r}: {segment!r} is not a mapping")
        cursor[parts[-1]] = copy.deepcopy(value)
    return result


def apply_hook_inputs_overrides(
    runtime: EasyDeLRuntimeSpec,
    hook_inputs_overrides: Mapping[str, Mapping[str, tp.Any]] | None,
) -> EasyDeLRuntimeSpec:
    """Merge per-hook input overrides onto ``runtime.python_hooks`` and revalidate each hook."""

    if not hook_inputs_overrides:
        return runtime
    hooks_by_id = {hook.id: hook for hook in runtime.python_hooks}
    unknown_ids = sorted(set(hook_inputs_overrides) - set(hooks_by_id))
    if unknown_ids:
        raise InputError(f"hook_inputs_overrides references unknown hook id(s): {', '.join(unknown_ids)}")

    updated_hooks: list[WorkflowCallableHook] = []
    for hook in runtime.python_hooks:
        override = hook_inputs_overrides.get(hook.id)
        if override is None:
            updated_hooks.append(hook)
            continue
        if not isinstance(override, Mapping):
            raise InputError(f"hook_inputs_overrides[{hook.id!r}] must be a mapping of parameter values")
        merged_inputs = {**hook.inputs, **copy.deepcopy(dict(override))}
        try:
            updated_hooks.append(WorkflowCallableHook.model_validate({**hook.model_dump(), "inputs": merged_inputs}))
        except ValueError as exc:
            raise InputError(f"invalid hook_inputs_overrides for {hook.id!r}: {brief_validation_error(exc)}") from exc
    return runtime.model_copy(update={"python_hooks": tuple(updated_hooks)})


def apply_ref_override(runtime: EasyDeLRuntimeSpec, ref_override: str | None) -> EasyDeLRuntimeSpec:
    """Override ``runtime.ref`` for one launch, clearing any pinned SHA unless ``ref_override`` is a SHA."""

    if ref_override is None:
        return runtime
    cleaned = ref_override.strip()
    try:
        validate_git_ref(cleaned)
    except ValueError as exc:
        raise InputError(str(exc)) from exc
    resolved = cleaned if _COMMIT_SHA_RE.fullmatch(cleaned) else None
    return runtime.model_copy(update={"ref": cleaned, "resolved_commit": resolved})


def clear_stale_resolved_commits(
    prev_runtime: EasyDeLRuntimeSpec,
    next_runtime: EasyDeLRuntimeSpec,
) -> EasyDeLRuntimeSpec:
    """Clear carried-over ``resolved_commit`` values when ``repo`` or ``ref`` changed.

    Preserves a brand-new ``resolved_commit`` explicitly supplied by the caller (distinct
    from the previous revision's commit). Applies to both the primary EasyDeL runtime
    and each Git entry in ``extra_packages`` matched by ``id``.
    """

    updates: dict[str, tp.Any] = {}
    if (
        (next_runtime.repo != prev_runtime.repo or next_runtime.ref != prev_runtime.ref)
        and next_runtime.resolved_commit is not None
        and next_runtime.resolved_commit == prev_runtime.resolved_commit
    ):
        updates["resolved_commit"] = None

    prev_pkgs_by_id = {pkg.id: pkg for pkg in prev_runtime.extra_packages}
    cleaned_pkgs: list[WorkflowPackageSpec] = []
    pkgs_changed = False
    for pkg in next_runtime.extra_packages:
        prev_pkg = prev_pkgs_by_id.get(pkg.id)
        if (
            pkg.kind == "git"
            and prev_pkg is not None
            and prev_pkg.kind == "git"
            and (pkg.repo != prev_pkg.repo or pkg.ref != prev_pkg.ref)
            and pkg.resolved_commit is not None
            and pkg.resolved_commit == prev_pkg.resolved_commit
        ):
            cleaned_pkgs.append(pkg.model_copy(update={"resolved_commit": None}))
            pkgs_changed = True
        else:
            cleaned_pkgs.append(pkg)

    if pkgs_changed:
        updates["extra_packages"] = tuple(cleaned_pkgs)
    return next_runtime.model_copy(update=updates) if updates else next_runtime


# --------------------------------------------------------------------------- workload telemetry


def compute_workload_telemetry(
    workload: WorkloadRecord,
    leases: Sequence[LeaseRecord],
    *,
    now: datetime,
) -> tuple[str, float | None, float | None, str | None]:
    """Compute live ``(state, spend_usd, duration_seconds, cell_id)`` for one workload."""

    workload_state = workload.state.value

    cell_id: str | None = None
    if leases:
        if workload.lease_id is not None:
            matched = next((lease for lease in leases if lease.id == workload.lease_id), None)
            if matched is not None:
                cell_id = matched.cell_id
        if cell_id is None:
            latest_lease = max(leases, key=lambda lease: (aware_utc(lease.created_at), lease.id))
            cell_id = latest_lease.cell_id

    spend_usd: float | None = None
    if leases:
        priced_cells = (
            {lease.cell_id for lease in leases}
            if all(math.isfinite(lease.hourly_cost) and lease.hourly_cost > 0 for lease in leases)
            else None
        )
        run_spend = spend_of([lease.model_dump(mode="json") for lease in leases], priced_cells=priced_cells)
        if run_spend.priced:
            spend_usd = round(run_spend.settled + run_spend.reserved, 6)

    duration_seconds: float | None = None
    if leases:
        settled_durations = [
            max(0.0, (aware_utc(lease.settled_at) - aware_utc(lease.created_at)).total_seconds())
            for lease in leases
            if lease.settled_at is not None
        ]
        if settled_durations and all(lease.settled_at is not None for lease in leases):
            duration_seconds = round(sum(settled_durations), 3)
        elif workload.state in _WORKFLOW_STARTED_STATES:
            earliest = min(aware_utc(lease.created_at) for lease in leases)
            end_at = aware_utc(workload.updated_at) if workload.state in TERMINAL_WORKLOAD_STATES else aware_utc(now)
            duration_seconds = round(max(0.0, (end_at - earliest).total_seconds()), 3)
    elif workload.state in _WORKFLOW_STARTED_STATES:
        start_at = aware_utc(workload.created_at)
        end_at = aware_utc(workload.updated_at) if workload.state in TERMINAL_WORKLOAD_STATES else aware_utc(now)
        duration_seconds = round(max(0.0, (end_at - start_at).total_seconds()), 3)

    return workload_state, spend_usd, duration_seconds, cell_id


def compute_launch_enrichment(
    launch: WorkflowLaunchRecord,
    workload: WorkloadRecord | None,
    leases: Sequence[LeaseRecord],
    *,
    now: datetime,
) -> WorkflowLaunchEnrichment:
    """Compute live workload state, spend, duration, and active cell id for one launch."""

    if workload is None:
        return WorkflowLaunchEnrichment(
            launch=launch,
            workload_state=None,
            workload_spend_usd=None,
            workload_duration_seconds=None,
            workload_cell_id=None,
        )

    workload_state, spend_usd, duration_seconds, cell_id = compute_workload_telemetry(workload, leases, now=now)
    return WorkflowLaunchEnrichment(
        launch=launch,
        workload_state=workload_state,
        workload_spend_usd=spend_usd,
        workload_duration_seconds=duration_seconds,
        workload_cell_id=cell_id,
    )


# --------------------------------------------------------------------------- semantic & YAML diff


def _diff_mappings(
    left: tp.Any,
    right: tp.Any,
    *,
    category: str,
    prefix: str,
    out: list[dict[str, tp.Any]],
) -> None:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        all_keys = sorted(set(left) | set(right), key=str)
        for key in all_keys:
            key_str = str(key)
            path = f"{prefix}.{key_str}" if prefix else key_str
            sub_category = key_str if not category else category
            if key not in left:
                out.append(
                    {
                        "category": sub_category,
                        "path": path,
                        "kind": "added",
                        "before": None,
                        "after": copy.deepcopy(right[key]),
                    }
                )
            elif key not in right:
                out.append(
                    {
                        "category": sub_category,
                        "path": path,
                        "kind": "removed",
                        "before": copy.deepcopy(left[key]),
                        "after": None,
                    }
                )
            else:
                _diff_mappings(left[key], right[key], category=sub_category, prefix=path, out=out)
        return

    if left != right:
        out.append(
            {
                "category": category or "config",
                "path": prefix,
                "kind": "changed",
                "before": copy.deepcopy(left),
                "after": copy.deepcopy(right),
            }
        )


def _diff_packages(
    left_pkgs: Sequence[WorkflowPackageSpec],
    right_pkgs: Sequence[WorkflowPackageSpec],
    semantic_changes: list[dict[str, tp.Any]],
) -> list[dict[str, tp.Any]]:
    left_map = {pkg.id: pkg.model_dump(mode="json") for pkg in left_pkgs}
    right_map = {pkg.id: pkg.model_dump(mode="json") for pkg in right_pkgs}
    diffs: list[dict[str, tp.Any]] = []
    for pkg_id in sorted(set(left_map) | set(right_map)):
        before = left_map.get(pkg_id)
        after = right_map.get(pkg_id)
        if before is None and after is not None:
            diffs.append(
                {
                    "id": pkg_id,
                    "label": after.get("label") or pkg_id,
                    "kind": "added",
                    "before": None,
                    "after": after,
                    "changed_fields": [],
                }
            )
            semantic_changes.append(
                {
                    "category": "packages",
                    "path": f"runtime.extra_packages.{pkg_id}",
                    "kind": "added",
                    "before": None,
                    "after": after,
                }
            )
        elif after is None and before is not None:
            diffs.append(
                {
                    "id": pkg_id,
                    "label": before.get("label") or pkg_id,
                    "kind": "removed",
                    "before": before,
                    "after": None,
                    "changed_fields": [],
                }
            )
            semantic_changes.append(
                {
                    "category": "packages",
                    "path": f"runtime.extra_packages.{pkg_id}",
                    "kind": "removed",
                    "before": before,
                    "after": None,
                }
            )
        elif before is not None and after is not None and before != after:
            changed_fields = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
            diffs.append(
                {
                    "id": pkg_id,
                    "label": after.get("label") or before.get("label") or pkg_id,
                    "kind": "changed",
                    "before": before,
                    "after": after,
                    "changed_fields": changed_fields,
                }
            )
            for field in changed_fields:
                semantic_changes.append(
                    {
                        "category": "packages",
                        "path": f"runtime.extra_packages.{pkg_id}.{field}",
                        "kind": "changed",
                        "before": before.get(field),
                        "after": after.get(field),
                    }
                )
    return diffs


def _diff_hooks(
    left_hooks: Sequence[WorkflowCallableHook],
    right_hooks: Sequence[WorkflowCallableHook],
    semantic_changes: list[dict[str, tp.Any]],
) -> list[dict[str, tp.Any]]:
    left_map = {hook.id: hook.model_dump(mode="json") for hook in left_hooks}
    right_map = {hook.id: hook.model_dump(mode="json") for hook in right_hooks}
    diffs: list[dict[str, tp.Any]] = []
    for hook_id in sorted(set(left_map) | set(right_map)):
        before = left_map.get(hook_id)
        after = right_map.get(hook_id)
        if before is None and after is not None:
            diffs.append(
                {
                    "id": hook_id,
                    "label": after.get("label") or hook_id,
                    "target": after.get("target"),
                    "kind": "added",
                    "before": None,
                    "after": after,
                    "input_changes": [],
                }
            )
            semantic_changes.append(
                {
                    "category": "hooks",
                    "path": f"runtime.python_hooks.{hook_id}",
                    "kind": "added",
                    "before": None,
                    "after": after,
                }
            )
        elif after is None and before is not None:
            diffs.append(
                {
                    "id": hook_id,
                    "label": before.get("label") or hook_id,
                    "target": before.get("target"),
                    "kind": "removed",
                    "before": before,
                    "after": None,
                    "input_changes": [],
                }
            )
            semantic_changes.append(
                {
                    "category": "hooks",
                    "path": f"runtime.python_hooks.{hook_id}",
                    "kind": "removed",
                    "before": before,
                    "after": None,
                }
            )
        elif before is not None and after is not None and before != after:
            raw_b_inputs = before.get("inputs")
            raw_a_inputs = after.get("inputs")
            b_inputs: Mapping[str, tp.Any] = raw_b_inputs if isinstance(raw_b_inputs, Mapping) else {}
            a_inputs: Mapping[str, tp.Any] = raw_a_inputs if isinstance(raw_a_inputs, Mapping) else {}
            input_changes: list[dict[str, tp.Any]] = []
            for param in sorted(set(b_inputs) | set(a_inputs)):
                if param not in b_inputs:
                    change = {"name": param, "kind": "added", "before": None, "after": a_inputs[param]}
                    input_changes.append(change)
                    semantic_changes.append(
                        {
                            "category": "hooks",
                            "path": f"runtime.python_hooks.{hook_id}.inputs.{param}",
                            "kind": "added",
                            "before": None,
                            "after": a_inputs[param],
                        }
                    )
                elif param not in a_inputs:
                    change = {"name": param, "kind": "removed", "before": b_inputs[param], "after": None}
                    input_changes.append(change)
                    semantic_changes.append(
                        {
                            "category": "hooks",
                            "path": f"runtime.python_hooks.{hook_id}.inputs.{param}",
                            "kind": "removed",
                            "before": b_inputs[param],
                            "after": None,
                        }
                    )
                elif b_inputs[param] != a_inputs[param]:
                    change = {"name": param, "kind": "changed", "before": b_inputs[param], "after": a_inputs[param]}
                    input_changes.append(change)
                    semantic_changes.append(
                        {
                            "category": "hooks",
                            "path": f"runtime.python_hooks.{hook_id}.inputs.{param}",
                            "kind": "changed",
                            "before": b_inputs[param],
                            "after": a_inputs[param],
                        }
                    )
            for field in sorted(set(before) | set(after)):
                if field == "inputs":
                    continue
                if before.get(field) != after.get(field):
                    semantic_changes.append(
                        {
                            "category": "hooks",
                            "path": f"runtime.python_hooks.{hook_id}.{field}",
                            "kind": "changed",
                            "before": before.get(field),
                            "after": after.get(field),
                        }
                    )
            diffs.append(
                {
                    "id": hook_id,
                    "label": after.get("label") or before.get("label") or hook_id,
                    "target": after.get("target") or before.get("target"),
                    "kind": "changed",
                    "before": before,
                    "after": after,
                    "input_changes": input_changes,
                }
            )
    return diffs


def compute_workflow_diff(
    left: WorkflowRevisionRecord,
    right: WorkflowRevisionRecord,
    *,
    left_label: str,
    right_label: str,
) -> dict[str, tp.Any]:
    """Compute structured semantic changes, package/hook diffs, and unified YAML diff."""

    semantic_changes: list[dict[str, tp.Any]] = []
    _diff_mappings(left.elarge_config, right.elarge_config, category="", prefix="", out=semantic_changes)

    left_rt = left.runtime.model_dump(mode="json")
    right_rt = right.runtime.model_dump(mode="json")
    left_rt_scalar = {k: v for k, v in left_rt.items() if k not in {"extra_packages", "python_hooks"}}
    right_rt_scalar = {k: v for k, v in right_rt.items() if k not in {"extra_packages", "python_hooks"}}
    _diff_mappings(left_rt_scalar, right_rt_scalar, category="runtime", prefix="runtime", out=semantic_changes)

    packages_diff = _diff_packages(left.runtime.extra_packages, right.runtime.extra_packages, semantic_changes)
    hooks_diff = _diff_hooks(left.runtime.python_hooks, right.runtime.python_hooks, semantic_changes)

    _diff_mappings(
        left.hardware.model_dump(mode="json"),
        right.hardware.model_dump(mode="json"),
        category="hardware",
        prefix="hardware",
        out=semantic_changes,
    )
    _diff_mappings(
        left.tracking.model_dump(mode="json"),
        right.tracking.model_dump(mode="json"),
        category="tracking",
        prefix="tracking",
        out=semantic_changes,
    )
    _diff_mappings(
        left.environment,
        right.environment,
        category="environment",
        prefix="environment",
        out=semantic_changes,
    )
    _diff_mappings(
        left.secret_mounts,
        right.secret_mounts,
        category="secret_mounts",
        prefix="secret_mounts",
        out=semantic_changes,
    )
    _diff_mappings(
        left.labels,
        right.labels,
        category="labels",
        prefix="labels",
        out=semantic_changes,
    )

    left_yaml = yaml.safe_dump(left.elarge_config, sort_keys=False, allow_unicode=True, default_flow_style=False)
    right_yaml = yaml.safe_dump(right.elarge_config, sort_keys=False, allow_unicode=True, default_flow_style=False)
    yaml_unified_diff = "".join(
        difflib.unified_diff(
            left_yaml.splitlines(keepends=True),
            right_yaml.splitlines(keepends=True),
            fromfile=left_label,
            tofile=right_label,
        )
    )

    return {
        "left_label": left_label,
        "right_label": right_label,
        "semantic_changes": semantic_changes,
        "yaml_unified_diff": yaml_unified_diff,
        "packages_diff": packages_diff,
        "hooks_diff": hooks_diff,
    }


__all__ = (
    "_COMMIT_SHA_RE",
    "_UNSET",
    "EvaluationRunRow",
    "RefResolverFn",
    "WorkflowLaunchEnrichment",
    "WorkflowSummaryItem",
    "apply_dotted_config_overrides",
    "apply_hook_inputs_overrides",
    "apply_ref_override",
    "aware_utc",
    "brief_validation_error",
    "can_manage_workflow",
    "can_view_workflow",
    "clear_stale_resolved_commits",
    "compute_launch_enrichment",
    "compute_revision_content_sha256",
    "compute_workflow_diff",
    "compute_workload_telemetry",
    "decode_list_cursor",
    "encode_list_cursor",
    "evaluation_audit_event",
    "extract_action_names",
    "extract_eval_benchmarks_from_config",
    "extract_workflow_metadata",
    "filter_allowed_secret_mounts",
    "has_any_active_permission",
    "has_org_access",
    "infer_workflow_mode",
    "is_workflow_admin",
    "normalize_benchmark_list",
    "normalize_shared_with",
    "normalize_tags",
    "read_view",
    "sanitize_runtime_secret_links",
    "unwrap_elarge_config",
    "validate_live_endpoint_url",
    "validate_secret_mounts_policy",
    "workflow_audit_event",
)
