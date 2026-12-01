# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Transactional control-plane operations for EasyDeL workflows.

Provides durable CRUD, visibility-enforced multi-tenant sharing, immutable
versioned revisions with optimistic concurrency (``expected_version``),
lineage-preserving forks with default secret-mount sanitization, semantic/YAML
diffing, and atomic 1-click launches delegating to ``submit_pool_workload``.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import logging
import secrets
import typing as tp
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pydantic import ValidationError

from eyvan.assistant_knowledge import render_elarge_workflow, validate_elarge_document
from eyvan.assistant_knowledge.runtime import resolve_git_ref
from eyvan.assistant_knowledge.security import (
    DEFAULT_ALLOWED_GIT_HOSTS,
    SECRET_TOKEN_PREFIXES,
    DnsResolver,
    validate_env_var_name,
    validate_git_ref,
    validate_git_repository_url,
)
from eyvan.records import (
    CapacityPoolRecord,
    EasyDeLRuntimeSpec,
    EasyDeLWorkflowMode,
    IdempotencyRecord,
    Permission,
    PolicyRecord,
    Principal,
    PriorityBand,
    TpuChipRequest,
    WorkflowHardwareTemplate,
    WorkflowLaunchRecord,
    WorkflowPackageSpec,
    WorkflowRecord,
    WorkflowRevisionRecord,
    WorkflowTrackingTemplate,
    WorkflowVisibility,
    WorkloadRecord,
    utcnow,
    validate_secret_mount_contract,
)
from eyvan.server.persistence.base import Repository, RepositorySession
from eyvan.server.service._control_plane.shared import (
    AuthorizationError,
    ConflictError,
    InputError,
    NotFoundError,
    _fingerprint,
    _scope,
    _validate_idempotency_key,
)
from eyvan.server.service._workflow_helpers import (
    _COMMIT_SHA_RE,
    _UNSET,
    EvaluationRunRow,
    RefResolverFn,
    WorkflowLaunchEnrichment,
    WorkflowSummaryItem,
    apply_dotted_config_overrides,
    apply_hook_inputs_overrides,
    apply_ref_override,
    aware_utc,
    brief_validation_error,
    can_manage_workflow,
    can_view_workflow,
    clear_stale_resolved_commits,
    compute_launch_enrichment,
    compute_revision_content_sha256,
    compute_workflow_diff,
    compute_workload_telemetry,
    decode_list_cursor,
    encode_list_cursor,
    evaluation_audit_event,
    extract_eval_benchmarks_from_config,
    extract_workflow_metadata,
    filter_allowed_secret_mounts,
    has_any_active_permission,
    has_org_access,
    infer_workflow_mode,
    normalize_benchmark_list,
    normalize_shared_with,
    normalize_tags,
    read_view,
    sanitize_runtime_secret_links,
    unwrap_elarge_config,
    validate_live_endpoint_url,
    validate_secret_mounts_policy,
    workflow_audit_event,
)
from eyvan.server.service.authz import Authorizer

logger = logging.getLogger(__name__)

_SECURITY_REF_ERROR_MARKERS: tuple[str, ...] = (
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


@dataclass(frozen=True, slots=True)
class WorkflowDetailView:
    """Full workflow read snapshot before optional API-side tracker enrichment."""

    workflow: WorkflowRecord
    latest_revision: WorkflowRevisionRecord
    can_manage: bool
    fork_parent: dict[str, tp.Any] | None
    forks: list[dict[str, tp.Any]]
    recent_launches: list[WorkflowLaunchEnrichment]


_INFERENCE_INHERITED_SECTIONS: tuple[str, ...] = (
    "model",
    "loader",
    "sharding",
    "quantization",
    "base_config",
    "esurge",
)

_EVAL_OPTION_INT_BOUNDS: dict[str, tuple[int, int]] = {
    "max_tokens": (1, 2_097_152),
    "k": (1, 256),
    "concurrency": (1, 1024),
    "claude_max_output_tokens": (1, 2_097_152),
    "max_retries": (0, 100),
    "num_fewshot": (0, 100),
    "limit": (1, 1_000_000),
}
_EVAL_OPTION_FLOAT_BOUNDS: dict[str, tuple[float, float]] = {
    "temperature": (0.0, 5.0),
    "top_p": (0.0, 1.0),
}
_EVAL_OPTION_STR_MAX_LEN: dict[str, int] = {
    "reasoning_effort": 64,
    "agent": 128,
    "output_dir": 512,
}
_EVAL_OPTION_ALLOWED_KEYS: frozenset[str] = frozenset(
    {*_EVAL_OPTION_INT_BOUNDS, *_EVAL_OPTION_FLOAT_BOUNDS, *_EVAL_OPTION_STR_MAX_LEN}
)


def _normalize_eval_options(raw: Mapping[str, tp.Any] | None) -> dict[str, tp.Any]:
    """Validate and normalize optional ``eval_options`` for evaluation kickoff."""

    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise InputError("eval_options must be a mapping")
    cleaned: dict[str, tp.Any] = {}
    for key, value in raw.items():
        if key not in _EVAL_OPTION_ALLOWED_KEYS:
            raise InputError(f"unsupported eval_options key {key!r}")
        if value is None:
            continue
        if key in _EVAL_OPTION_INT_BOUNDS:
            lo, hi = _EVAL_OPTION_INT_BOUNDS[key]
            if isinstance(value, bool) or not isinstance(value, int):
                raise InputError(f"eval_options.{key} must be an integer")
            if not (lo <= value <= hi):
                raise InputError(f"eval_options.{key} must be between {lo} and {hi}")
            cleaned[key] = value
        elif key in _EVAL_OPTION_FLOAT_BOUNDS:
            lo_f, hi_f = _EVAL_OPTION_FLOAT_BOUNDS[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise InputError(f"eval_options.{key} must be a number")
            fval = float(value)
            if key == "top_p":
                if not (lo_f < fval <= hi_f):
                    raise InputError("eval_options.top_p must be in (0, 1]")
            elif not (lo_f <= fval <= hi_f):
                raise InputError(f"eval_options.{key} must be between {lo_f} and {hi_f}")
            cleaned[key] = fval
        else:
            max_len = _EVAL_OPTION_STR_MAX_LEN[key]
            if not isinstance(value, str):
                raise InputError(f"eval_options.{key} must be a string")
            sval = value.strip()
            if not sval:
                continue
            if len(sval) > max_len:
                raise InputError(f"eval_options.{key} exceeds {max_len} characters")
            if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in sval):
                raise InputError(f"eval_options.{key} must not contain control characters")
            cleaned[key] = sval
    return cleaned


def _resolve_live_endpoint_api_key(
    api_key_secret_mount: str | None,
    secret_mounts: dict[str, str],
) -> str | None:
    """Resolve ``live_endpoint.api_key_secret_mount`` to a ``${ENV_VAR}`` placeholder."""

    if api_key_secret_mount is None:
        return None
    cleaned = api_key_secret_mount.strip()
    if not cleaned:
        return None
    if len(cleaned) > 256:
        raise InputError("live_endpoint.api_key_secret_mount exceeds 256 characters")
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in cleaned):
        raise InputError("live_endpoint.api_key_secret_mount must not contain whitespace or control characters")
    if any(cleaned.startswith(prefix) for prefix in SECRET_TOKEN_PREFIXES):
        raise InputError(
            "live_endpoint.api_key_secret_mount must be a secret reference URI (e.g. 'gcp-secret://...' or "
            "'file:///...') or secret_mounts env key, never a plaintext credential"
        )
    if "://" in cleaned:
        secret_mounts["EVAL_API_KEY"] = cleaned
        return "${EVAL_API_KEY}"
    try:
        env_name = validate_env_var_name(cleaned)
    except ValueError as exc:
        raise InputError(
            "live_endpoint.api_key_secret_mount must be a secret reference URI (e.g. 'gcp-secret://...' or "
            f"'file:///...') or valid environment variable name: {exc}"
        ) from exc
    return f"${{{env_name}}}"


def _is_security_git_error(exc: ValueError) -> bool:
    lowered = str(exc).lower()
    return any(marker in lowered for marker in _SECURITY_REF_ERROR_MARKERS)


def _format_validation_failure(validation: Mapping[str, tp.Any]) -> str:
    errors = validation.get("errors")
    if isinstance(errors, Sequence) and errors:
        parts: list[str] = []
        for item in errors[:4]:
            if isinstance(item, Mapping):
                path = str(item.get("path") or "").strip()
                msg = str(item.get("message") or "validation error").strip()
                parts.append(f"{path}: {msg}" if path else msg)
            else:
                parts.append(str(item))
        suffix = f" (+{len(errors) - 4} more)" if len(errors) > 4 else ""
        return f"invalid EasyDeL workflow configuration: {'; '.join(parts)}{suffix}"
    return "invalid EasyDeL workflow configuration"


def _coerce_runtime(raw: EasyDeLRuntimeSpec | Mapping[str, tp.Any] | None) -> EasyDeLRuntimeSpec:
    if raw is None:
        return EasyDeLRuntimeSpec()
    if isinstance(raw, EasyDeLRuntimeSpec):
        return raw
    try:
        return EasyDeLRuntimeSpec.model_validate(dict(raw))
    except (ValidationError, ValueError) as exc:
        raise InputError(f"invalid workflow runtime: {brief_validation_error(exc)}") from exc


def _coerce_hardware(raw: WorkflowHardwareTemplate | Mapping[str, tp.Any] | None) -> WorkflowHardwareTemplate:
    if raw is None:
        return WorkflowHardwareTemplate()
    if isinstance(raw, WorkflowHardwareTemplate):
        return raw
    try:
        return WorkflowHardwareTemplate.model_validate(dict(raw))
    except (ValidationError, ValueError) as exc:
        raise InputError(f"invalid workflow hardware template: {brief_validation_error(exc)}") from exc


def _coerce_tracking(raw: WorkflowTrackingTemplate | Mapping[str, tp.Any] | None) -> WorkflowTrackingTemplate:
    if raw is None:
        return WorkflowTrackingTemplate()
    if isinstance(raw, WorkflowTrackingTemplate):
        return raw
    try:
        return WorkflowTrackingTemplate.model_validate(dict(raw))
    except (ValidationError, ValueError) as exc:
        raise InputError(f"invalid workflow tracking template: {brief_validation_error(exc)}") from exc


def _coerce_string_dict(raw: Mapping[str, tp.Any] | None, *, label: str) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise InputError(f"{label} must be a mapping of string keys to string values")
    out: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise InputError(f"{label} entries must be string key/value pairs")
        out[key] = value
    return out


def _coerce_mode(raw: EasyDeLWorkflowMode | str | None, *, doc: Mapping[str, tp.Any]) -> EasyDeLWorkflowMode:
    if raw is None:
        return infer_workflow_mode(doc)
    if isinstance(raw, EasyDeLWorkflowMode):
        return raw
    try:
        return EasyDeLWorkflowMode(str(raw).strip().lower())
    except ValueError as exc:
        allowed = ", ".join(item.value for item in EasyDeLWorkflowMode)
        raise InputError(f"invalid workflow mode {raw!r}; expected one of: {allowed}") from exc


def _coerce_visibility(raw: WorkflowVisibility | str | None) -> WorkflowVisibility:
    if raw is None:
        return WorkflowVisibility.PRIVATE
    if isinstance(raw, WorkflowVisibility):
        return raw
    try:
        return WorkflowVisibility(str(raw).strip().lower())
    except ValueError as exc:
        allowed = ", ".join(item.value for item in WorkflowVisibility)
        raise InputError(f"invalid workflow visibility {raw!r}; expected one of: {allowed}") from exc


class WorkflowsMixin:
    """Transactional control-plane operations for saved EasyDeL workflows."""

    if tp.TYPE_CHECKING:
        repository: Repository
        authorizer: Authorizer
        allowed_git_hosts: tuple[str, ...]
        ref_resolver: RefResolverFn | None
        dns_resolver: DnsResolver | None

        async def _require_registered_scope(
            self, tx: RepositorySession, org_id: str, project_id: str | None
        ) -> None: ...

        async def submit_pool_workload(
            self,
            principal: Principal,
            *,
            fleet_name: str,
            node_type: str,
            org_id: str,
            project_id: str,
            command: str,
            pods: int = ...,
            zone: str | None = ...,
            name: str | None = ...,
            environment: Mapping[str, str] | None = ...,
            secret_mounts: Mapping[str, str] | None = ...,
            metadata: Mapping[str, str] | None = ...,
            max_retries: int = ...,
            max_failure_retries: int = ...,
            max_preemption_retries: int = ...,
            workspace: tp.Any = ...,
            checkpointable: bool = ...,
            checkpoint_hook: str | None = ...,
            checkpoint_output_uri: str | None = ...,
            can_submit_children: bool = ...,
            priority_band: PriorityBand = ...,
            intra_band_priority: int = ...,
            checkpoint_grace_seconds: int = ...,
            reclaim_policy: tp.Literal["requeue", "stop"] = ...,
            estimated_duration_seconds: int = ...,
            named_assets: tuple[str, ...] = ...,
            dependencies: tuple[str, ...] = ...,
            tpu_chips: TpuChipRequest | None = ...,
            setup: tp.Any = ...,
            cross_region_transfer_policy: tp.Any = ...,
            idempotency_key: str,
        ) -> tuple[WorkloadRecord, bool]: ...

    # --------------------------------------------------------------- internal helpers

    def _allowed_git_hosts(self) -> tuple[str, ...]:
        hosts = getattr(self, "allowed_git_hosts", DEFAULT_ALLOWED_GIT_HOSTS)
        return tuple(hosts) if hosts else DEFAULT_ALLOWED_GIT_HOSTS

    def _ref_resolver(self) -> RefResolverFn | None:
        return getattr(self, "ref_resolver", None)

    def _dns_resolver(self) -> DnsResolver | None:
        return getattr(self, "dns_resolver", None)

    def _require_scope_access(
        self,
        principal: Principal,
        *,
        org_id: str | None,
        project_id: str | None,
    ) -> None:
        if org_id is not None and project_id is not None:
            can_read = self.authorizer.allows(principal, Permission.READ, org_id=org_id, project_id=project_id)
            can_submit = self.authorizer.allows(principal, Permission.SUBMIT, org_id=org_id, project_id=project_id)
            if not (can_read or can_submit):
                raise AuthorizationError(f"{principal.subject!r} lacks access for {org_id}/{project_id}")
            return
        if org_id is None and project_id is not None:
            raise InputError("org_id is required when project_id is provided")
        if org_id is not None:
            if not has_org_access(self.authorizer, principal, org_id):
                raise AuthorizationError(f"{principal.subject!r} lacks access for organization {org_id!r}")
            return
        if not has_any_active_permission(self.authorizer, principal):
            raise AuthorizationError(f"{principal.subject!r} holds no active Eyvan permissions")

    def _require_visible_workflow(
        self,
        principal: Principal,
        workflow: WorkflowRecord | None,
        workflow_id: str,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
    ) -> WorkflowRecord:
        if workflow is None:
            raise NotFoundError(f"workflow {workflow_id!r} not found")
        if org_id is not None and workflow.org_id != org_id:
            raise NotFoundError(f"workflow {workflow_id!r} not found")
        if project_id is not None and workflow.project_id != project_id:
            raise NotFoundError(f"workflow {workflow_id!r} not found")
        if not can_view_workflow(self.authorizer, principal, workflow):
            raise NotFoundError(f"workflow {workflow_id!r} not found")
        return workflow

    async def _resolve_single_git_ref(
        self,
        repo: str,
        ref: str,
        *,
        existing_commit: str | None,
        should_resolve: bool,
        force_resolve: bool,
        warnings: list[str],
        label: str,
    ) -> str | None:
        allowed_hosts = self._allowed_git_hosts()
        dns_resolver = self._dns_resolver()
        ref_resolver = self._ref_resolver()

        try:
            validated_ref = validate_git_ref(ref)
            repo_url = validate_git_repository_url(
                repo,
                allowed_hosts=allowed_hosts,
                resolve_dns=False,
            )
        except ValueError as exc:
            raise InputError(f"{label}: {exc}") from exc

        if _COMMIT_SHA_RE.fullmatch(validated_ref):
            return validated_ref

        if existing_commit is not None and not force_resolve:
            if not _COMMIT_SHA_RE.fullmatch(existing_commit):
                raise InputError(f"{label}.resolved_commit must be a 40-character lowercase hex SHA")
            return existing_commit

        if not should_resolve and not force_resolve:
            return None

        if ref_resolver is not None:
            if dns_resolver is not None:
                try:
                    validate_git_repository_url(
                        repo_url,
                        allowed_hosts=allowed_hosts,
                        resolve_dns=True,
                        resolver=dns_resolver,
                    )
                except ValueError as exc:
                    if _is_security_git_error(exc):
                        raise InputError(f"{label}: {exc}") from exc
                    warnings.append(f"Could not resolve {label} host offline: {exc}")
                    return existing_commit if not force_resolve else None
            try:
                raw_result = ref_resolver(repo_url, validated_ref)
                resolved_raw = await raw_result if inspect.isawaitable(raw_result) else raw_result
            except ValueError as exc:
                raise InputError(f"{label}: {exc}") from exc
            except OSError as exc:
                warnings.append(f"Could not resolve {label} ref {validated_ref!r} offline: {exc}")
                return existing_commit if not force_resolve else None
            commit = resolved_raw[1] if isinstance(resolved_raw, tuple) else resolved_raw
            if not isinstance(commit, str) or not _COMMIT_SHA_RE.fullmatch(commit):
                raise InputError(f"{label}: ref resolver returned invalid commit SHA {commit!r}")
            return commit

        try:
            _, commit = await asyncio.to_thread(
                resolve_git_ref,
                repo_url,
                validated_ref,
                allowed_hosts=allowed_hosts,
                resolve_dns=True,
                resolver=dns_resolver,
            )
            return commit
        except ValueError as exc:
            if _is_security_git_error(exc):
                raise InputError(f"{label}: {exc}") from exc
            logger.warning("Offline/unreachable git ref resolution for %s (%s@%s): %s", label, repo_url, ref, exc)
            warnings.append(f"Could not resolve {label} ref {validated_ref!r}: {exc}")
            return existing_commit if not force_resolve else None

    async def _resolve_runtime_refs(
        self,
        runtime: EasyDeLRuntimeSpec,
        *,
        force_resolve: bool = False,
        resolve_for_launch: bool = False,
    ) -> tuple[EasyDeLRuntimeSpec, list[str]]:
        """Validate all runtime git URLs (SSRF-safe) and pin commits according to ``pin_ref``."""

        warnings: list[str] = []
        should_resolve = runtime.pin_ref or resolve_for_launch

        new_easydel_commit = runtime.resolved_commit
        if runtime.install_mode == "easydel_setup":
            new_easydel_commit = await self._resolve_single_git_ref(
                runtime.repo,
                runtime.ref,
                existing_commit=runtime.resolved_commit,
                should_resolve=should_resolve,
                force_resolve=force_resolve,
                warnings=warnings,
                label="runtime",
            )

        updated_packages: list[WorkflowPackageSpec] = []
        for idx, pkg in enumerate(runtime.extra_packages):
            if pkg.kind != "git":
                updated_packages.append(pkg)
                continue
            pkg_repo = pkg.repo or ""
            pkg_ref = pkg.ref or "main"
            resolved_pkg_commit = await self._resolve_single_git_ref(
                pkg_repo,
                pkg_ref,
                existing_commit=pkg.resolved_commit,
                should_resolve=should_resolve,
                force_resolve=force_resolve,
                warnings=warnings,
                label=f"runtime.extra_packages[{idx}] ({pkg.id})",
            )
            if resolved_pkg_commit != pkg.resolved_commit:
                updated_packages.append(pkg.model_copy(update={"resolved_commit": resolved_pkg_commit}))
            else:
                updated_packages.append(pkg)

        updated_runtime = runtime.model_copy(
            update={
                "resolved_commit": new_easydel_commit,
                "extra_packages": tuple(updated_packages),
            }
        )
        return updated_runtime, warnings

    @staticmethod
    def _require_resolved_easydel_commit(
        resolved_runtime: EasyDeLRuntimeSpec,
        ref_warnings: Sequence[str],
        *,
        action_label: str,
    ) -> None:
        """Refuse ``install_mode='easydel_setup'`` execution when no 40-char commit SHA was resolved."""

        if resolved_runtime.install_mode == "easydel_setup" and resolved_runtime.resolved_commit is None:
            detail = (
                "; ".join(ref_warnings)
                if ref_warnings
                else f"ref {resolved_runtime.ref!r} on {resolved_runtime.repo!r} could not be resolved"
            )
            raise InputError(
                f"Cannot {action_label} with install_mode='easydel_setup': failed to resolve EasyDeL Git ref "
                f"{resolved_runtime.ref!r} ({resolved_runtime.repo!r}) to a 40-character commit SHA ({detail}). "
                "Pin a 40-character commit SHA or use install_mode='preinstalled'."
            )

    async def _enrich_launches_from_tx(
        self,
        tx: RepositorySession,
        workflow: WorkflowRecord,
        launches: Sequence[WorkflowLaunchRecord],
    ) -> list[WorkflowLaunchEnrichment]:
        now = utcnow()
        enriched: list[WorkflowLaunchEnrichment] = []
        for launch in launches:
            workload = await tx.get_workload(launch.workload_id)
            if workload is not None and (
                workload.org_id != workflow.org_id or workload.project_id != workflow.project_id
            ):
                workload = None
            leases = await tx.list_leases(workload_id=launch.workload_id) if workload is not None else []
            enriched.append(compute_launch_enrichment(launch, workload, leases, now=now))
        return enriched

    # --------------------------------------------------------------- stateless validate / render

    async def validate_easydel_workflow(
        self,
        principal: Principal,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        elarge_config: Mapping[str, tp.Any] | None = None,
        elarge_yaml: str | None = None,
        runtime: Mapping[str, tp.Any] | None = None,
        hardware: Mapping[str, tp.Any] | None = None,
        environment: Mapping[str, str] | None = None,
        secret_mounts: Mapping[str, str] | None = None,
    ) -> dict[str, tp.Any]:
        """Validate an EasyDeL workflow document plus optional project secret policy."""

        self._require_scope_access(principal, org_id=org_id, project_id=project_id)
        source: Mapping[str, tp.Any] | str | None = elarge_yaml if elarge_yaml is not None else elarge_config
        if source is None:
            return {
                "valid": False,
                "normalized_config": None,
                "canonical_yaml": None,
                "errors": [
                    {
                        "code": "missing_config",
                        "path": "",
                        "message": "Provide either elarge_config or elarge_yaml.",
                    }
                ],
                "warnings": [],
                "sizing": None,
            }

        result = validate_elarge_document(
            source,
            runtime=runtime,
            hardware=hardware,
            environment=environment,
            secret_mounts=secret_mounts,
            allowed_git_hosts=self._allowed_git_hosts(),
        )
        errors: list[dict[str, tp.Any]] = list(result.get("errors") or [])

        if environment is not None or secret_mounts is not None:
            try:
                validate_secret_mount_contract(environment or {}, secret_mounts or {})
            except ValueError as exc:
                errors.append({"code": "invalid_secret_mount", "path": "secret_mounts", "message": str(exc)})

        if secret_mounts and org_id is not None and project_id is not None:
            async with read_view(self.repository) as tx:
                policy: PolicyRecord | None = await tx.get_policy(org_id, project_id)
            try:
                validate_secret_mounts_policy(secret_mounts, policy)
            except AuthorizationError as exc:
                errors.append({"code": "secret_policy_denied", "path": "secret_mounts", "message": str(exc)})

        result["errors"] = errors
        result["valid"] = not errors
        return result

    async def render_easydel_workflow(
        self,
        principal: Principal,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        elarge_config: Mapping[str, tp.Any] | None = None,
        elarge_yaml: str | None = None,
        runtime: Mapping[str, tp.Any] | None = None,
        hardware: Mapping[str, tp.Any] | None = None,
        tracking: Mapping[str, tp.Any] | None = None,
        environment: Mapping[str, str] | None = None,
        secret_mounts: Mapping[str, str] | None = None,
        workflow_meta: Mapping[str, tp.Any] | None = None,
        resolve_refs: bool = False,
    ) -> dict[str, tp.Any]:
        """Dry-run render an EasyDeL workflow (optionally resolving Git refs for one-off launches)."""

        self._require_scope_access(principal, org_id=org_id, project_id=project_id)
        source: Mapping[str, tp.Any] | str | None = elarge_yaml if elarge_yaml is not None else elarge_config
        if source is None:
            raise InputError("Provide either elarge_config or elarge_yaml")

        effective_runtime: Mapping[str, tp.Any] | None = runtime
        ref_warnings: list[str] = []
        if resolve_refs:
            runtime_spec = _coerce_runtime(runtime)
            resolved_runtime, ref_warnings = await self._resolve_runtime_refs(
                runtime_spec,
                force_resolve=False,
                resolve_for_launch=True,
            )
            self._require_resolved_easydel_commit(
                resolved_runtime,
                ref_warnings,
                action_label="render workflow with resolve_refs=true",
            )
            effective_runtime = resolved_runtime.model_dump(mode="json")

        try:
            rendered = render_elarge_workflow(
                source,
                runtime=effective_runtime,
                tracking=tracking,
                hardware=hardware,
                environment=environment,
                secret_mounts=secret_mounts,
                workflow_meta=workflow_meta,
                allowed_git_hosts=self._allowed_git_hosts(),
                resolve_refs=False,
                resolve_dns=False,
            )
        except Exception as exc:
            raise InputError(str(exc)) from exc

        setup_obj = rendered.get("setup")
        return {
            "yaml": rendered["yaml"],
            "launcher_python": rendered["launcher_python"],
            "command": rendered["command"],
            "setup": setup_obj.model_dump(mode="json") if setup_obj is not None else None,
            "setup_summary": rendered["setup_summary"],
            "dependencies": rendered["dependencies"],
            "tracking_env": rendered["tracking_env"],
            "warnings": [*ref_warnings, *rendered["warnings"]],
        }

    # --------------------------------------------------------------- reads

    async def list_workflows(
        self,
        principal: Principal,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        scope: tp.Literal["all", "mine", "shared", "team"] = "all",
        mode: str | None = None,
        trainer_type: str | None = None,
        tag: str | None = None,
        owner: str | None = None,
        forked_from_id: str | None = None,
        include_archived: bool = False,
        q: str | None = None,
        limit: int = 50,
        cursor: str | None = None,
    ) -> tuple[list[WorkflowSummaryItem], int, str | None]:
        """List workflows visible to ``principal`` with filtering and cursor pagination."""

        self._require_scope_access(principal, org_id=org_id, project_id=project_id)
        if scope not in {"all", "mine", "shared", "team"}:
            raise InputError("scope must be one of: all, mine, shared, team")
        if limit < 1 or limit > 200:
            raise InputError("limit must be between 1 and 200")
        offset = decode_list_cursor(cursor)

        mode_filter: EasyDeLWorkflowMode | None = None
        if mode is not None and mode.strip():
            try:
                mode_filter = EasyDeLWorkflowMode(mode.strip().lower())
            except ValueError as exc:
                allowed = ", ".join(item.value for item in EasyDeLWorkflowMode)
                raise InputError(f"invalid mode filter {mode!r}; expected one of: {allowed}") from exc

        trainer_filter = trainer_type.strip().lower() if isinstance(trainer_type, str) and trainer_type.strip() else None
        tag_filter = tag.strip().lower() if isinstance(tag, str) and tag.strip() else None
        owner_filter = owner.strip() if isinstance(owner, str) and owner.strip() else None
        parent_filter = forked_from_id.strip() if isinstance(forked_from_id, str) and forked_from_id.strip() else None
        query_filter = q.strip().lower() if isinstance(q, str) and q.strip() else None

        async with read_view(self.repository) as tx:
            raw_items: list[WorkflowRecord] = await tx.list_workflows(
                org_id=org_id,
                project_id=project_id,
                include_archived=include_archived,
            )
            filtered: list[WorkflowRecord] = []
            for wf in raw_items:
                if not can_view_workflow(self.authorizer, principal, wf):
                    continue
                if scope == "mine" and wf.owner != principal.subject:
                    continue
                if scope == "shared" and wf.visibility is not WorkflowVisibility.SHARED:
                    continue
                if scope == "team" and wf.visibility is not WorkflowVisibility.TEAM:
                    continue
                if mode_filter is not None and wf.mode is not mode_filter:
                    continue
                if trainer_filter is not None and (wf.trainer_type or "").lower() != trainer_filter:
                    continue
                if tag_filter is not None and tag_filter not in {item.lower() for item in wf.tags}:
                    continue
                if owner_filter is not None and wf.owner != owner_filter:
                    continue
                if parent_filter is not None and wf.forked_from_id != parent_filter:
                    continue
                if query_filter is not None:
                    haystack = " ".join(
                        [
                            wf.name,
                            wf.description,
                            wf.model_name or "",
                            wf.trainer_type or "",
                            wf.owner,
                            wf.mode.value,
                            *wf.tags,
                        ]
                    ).lower()
                    if query_filter not in haystack:
                        continue
                filtered.append(wf)

            total = len(filtered)
            page = filtered[offset : offset + limit]
            next_cursor = encode_list_cursor(offset + limit) if offset + limit < total else None

            summaries: list[WorkflowSummaryItem] = []
            for wf in page:
                latest_rev: WorkflowRevisionRecord | None = await tx.get_workflow_revision(wf.id, wf.latest_version)
                packages_count = len(latest_rev.runtime.extra_packages) if latest_rev is not None else 0
                hooks_count = len(latest_rev.runtime.python_hooks) if latest_rev is not None else 0
                has_extensions = bool(
                    latest_rev is not None
                    and (
                        latest_rev.runtime.extra_packages
                        or latest_rev.runtime.python_imports
                        or latest_rev.runtime.python_hooks
                    )
                )
                latest_workload_state: str | None = None
                if wf.last_workload_id is not None:
                    workload: WorkloadRecord | None = await tx.get_workload(wf.last_workload_id)
                    if workload is not None and workload.org_id == wf.org_id and workload.project_id == wf.project_id:
                        latest_workload_state = workload.state.value
                summaries.append(
                    WorkflowSummaryItem(
                        workflow=wf,
                        latest_workload_state=latest_workload_state,
                        latest_workload_id=wf.last_workload_id,
                        has_extensions=has_extensions,
                        packages_count=packages_count,
                        hooks_count=hooks_count,
                        can_manage=can_manage_workflow(self.authorizer, principal, wf),
                    )
                )
            return summaries, total, next_cursor

    async def get_workflow_detail(
        self,
        principal: Principal,
        workflow_id: str,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        recent_launches_limit: int = 20,
    ) -> WorkflowDetailView:
        """Fetch one workflow with latest revision, lineage summary, and recent launches."""

        async with read_view(self.repository) as tx:
            workflow = self._require_visible_workflow(
                principal,
                await tx.get_workflow(workflow_id),
                workflow_id,
                org_id=org_id,
                project_id=project_id,
            )
            latest_revision: WorkflowRevisionRecord | None = await tx.get_workflow_revision(
                workflow.id, workflow.latest_version
            )
            if latest_revision is None:
                raise NotFoundError(f"workflow {workflow.id!r} revision {workflow.latest_version} not found")

            fork_parent: dict[str, tp.Any] | None = None
            if workflow.forked_from_id is not None:
                parent_wf: WorkflowRecord | None = await tx.get_workflow(workflow.forked_from_id)
                if parent_wf is not None and can_view_workflow(self.authorizer, principal, parent_wf):
                    fork_parent = {
                        "id": parent_wf.id,
                        "name": parent_wf.name,
                        "owner": parent_wf.owner,
                        "version": workflow.forked_from_version,
                        "viewable": True,
                    }
                else:
                    # Redacted tombstone: never leak private or deleted parent names/owners/content.
                    fork_parent = {
                        "id": workflow.forked_from_id,
                        "name": None,
                        "owner": None,
                        "version": workflow.forked_from_version,
                        "viewable": False,
                    }

            all_active: list[WorkflowRecord] = await tx.list_workflows(include_archived=False)
            forks: list[dict[str, tp.Any]] = [
                {
                    "id": child.id,
                    "name": child.name,
                    "owner": child.owner,
                    "latest_version": child.latest_version,
                    "forked_from_version": child.forked_from_version,
                    "updated_at": child.updated_at.isoformat(),
                    "launch_count": child.launch_count,
                }
                for child in all_active
                if child.forked_from_id == workflow.id and can_view_workflow(self.authorizer, principal, child)
            ]

            launches: list[WorkflowLaunchRecord] = await tx.list_workflow_launches(
                workflow.id, limit=recent_launches_limit
            )
            recent_launches = await self._enrich_launches_from_tx(tx, workflow, launches)

        return WorkflowDetailView(
            workflow=workflow,
            latest_revision=latest_revision,
            can_manage=can_manage_workflow(self.authorizer, principal, workflow),
            fork_parent=fork_parent,
            forks=forks,
            recent_launches=recent_launches,
        )

    async def list_workflow_revisions(
        self,
        principal: Principal,
        workflow_id: str,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
    ) -> tuple[WorkflowRecord, list[WorkflowRevisionRecord]]:
        """List all immutable revisions for one visible workflow."""

        async with read_view(self.repository) as tx:
            workflow = self._require_visible_workflow(
                principal,
                await tx.get_workflow(workflow_id),
                workflow_id,
                org_id=org_id,
                project_id=project_id,
            )
            revisions: list[WorkflowRevisionRecord] = await tx.list_workflow_revisions(workflow.id)
        return workflow, revisions

    async def get_workflow_revision(
        self,
        principal: Principal,
        workflow_id: str,
        version: int,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
    ) -> tuple[WorkflowRecord, WorkflowRevisionRecord]:
        """Fetch one specific immutable revision of a visible workflow."""

        if version < 1:
            raise InputError("version must be >= 1")
        async with read_view(self.repository) as tx:
            workflow = self._require_visible_workflow(
                principal,
                await tx.get_workflow(workflow_id),
                workflow_id,
                org_id=org_id,
                project_id=project_id,
            )
            revision: WorkflowRevisionRecord | None = await tx.get_workflow_revision(workflow.id, version)
            if revision is None:
                raise NotFoundError(f"workflow {workflow.id!r} revision {version} not found")
        return workflow, revision

    async def diff_workflow(
        self,
        principal: Principal,
        workflow_id: str,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        from_version: int | None = None,
        to_version: int | None = None,
        against: str | None = None,
    ) -> dict[str, tp.Any]:
        """Compute deterministic semantic + unified YAML diff between revisions or against fork parent."""

        if against is not None and against != "fork_parent":
            raise InputError("against must be 'fork_parent'")

        async with read_view(self.repository) as tx:
            workflow = self._require_visible_workflow(
                principal,
                await tx.get_workflow(workflow_id),
                workflow_id,
                org_id=org_id,
                project_id=project_id,
            )
            if against == "fork_parent":
                if workflow.forked_from_id is None or workflow.forked_from_version is None:
                    raise InputError(f"workflow {workflow.id!r} is not forked from another workflow")
                parent: WorkflowRecord | None = await tx.get_workflow(workflow.forked_from_id)
                if parent is None:
                    raise NotFoundError(f"fork parent workflow {workflow.forked_from_id!r} not found")
                if not can_view_workflow(self.authorizer, principal, parent):
                    raise AuthorizationError("you do not have permission to view the fork parent workflow")
                left_ver = from_version if from_version is not None else workflow.forked_from_version
                right_ver = to_version if to_version is not None else workflow.latest_version
                left_rev: WorkflowRevisionRecord | None = await tx.get_workflow_revision(parent.id, left_ver)
                if left_rev is None:
                    raise NotFoundError(f"fork parent workflow {parent.id!r} revision {left_ver} not found")
                right_rev: WorkflowRevisionRecord | None = await tx.get_workflow_revision(workflow.id, right_ver)
                if right_rev is None:
                    raise NotFoundError(f"workflow {workflow.id!r} revision {right_ver} not found")
                left_label = f"{parent.name}@v{left_ver}"
                right_label = f"{workflow.name}@v{right_ver}"
            else:
                right_ver = to_version if to_version is not None else workflow.latest_version
                left_ver = from_version if from_version is not None else max(1, right_ver - 1)
                left_rev = await tx.get_workflow_revision(workflow.id, left_ver)
                if left_rev is None:
                    raise NotFoundError(f"workflow {workflow.id!r} revision {left_ver} not found")
                right_rev = await tx.get_workflow_revision(workflow.id, right_ver)
                if right_rev is None:
                    raise NotFoundError(f"workflow {workflow.id!r} revision {right_ver} not found")
                left_label = f"v{left_ver}"
                right_label = f"v{right_ver}"

        return compute_workflow_diff(left_rev, right_rev, left_label=left_label, right_label=right_label)

    async def list_workflow_launches(
        self,
        principal: Principal,
        workflow_id: str,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        limit: int = 50,
    ) -> tuple[WorkflowRecord, list[WorkflowLaunchEnrichment]]:
        """List launches for one visible workflow enriched with live workload metadata."""

        if limit < 1 or limit > 200:
            raise InputError("limit must be between 1 and 200")
        async with read_view(self.repository) as tx:
            workflow = self._require_visible_workflow(
                principal,
                await tx.get_workflow(workflow_id),
                workflow_id,
                org_id=org_id,
                project_id=project_id,
            )
            launches: list[WorkflowLaunchRecord] = await tx.list_workflow_launches(workflow.id, limit=limit)
            enriched = await self._enrich_launches_from_tx(tx, workflow, launches)
        return workflow, enriched

    # --------------------------------------------------------------- mutations

    async def create_workflow(
        self,
        principal: Principal,
        *,
        org_id: str,
        project_id: str,
        name: str,
        description: str = "",
        mode: EasyDeLWorkflowMode | str | None = None,
        tags: Sequence[str] = (),
        visibility: WorkflowVisibility | str = WorkflowVisibility.PRIVATE,
        shared_with: Sequence[str] = (),
        elarge_config: Mapping[str, tp.Any] | None = None,
        elarge_yaml: str | None = None,
        runtime: EasyDeLRuntimeSpec | Mapping[str, tp.Any] | None = None,
        hardware: WorkflowHardwareTemplate | Mapping[str, tp.Any] | None = None,
        tracking: WorkflowTrackingTemplate | Mapping[str, tp.Any] | None = None,
        environment: Mapping[str, str] | None = None,
        secret_mounts: Mapping[str, str] | None = None,
        labels: Mapping[str, str] | None = None,
        change_note: str = "",
    ) -> tuple[WorkflowRecord, WorkflowRevisionRecord]:
        """Validate, pin refs, and durably create a workflow with immutable revision 1."""

        self.authorizer.require(principal, Permission.SUBMIT, org_id=org_id, project_id=project_id)

        source: Mapping[str, tp.Any] | str | None = elarge_yaml if elarge_yaml is not None else elarge_config
        if source is None:
            raise InputError("Provide either elarge_config or elarge_yaml")

        clean_name = name.strip()
        if not clean_name:
            raise InputError("workflow name must not be empty")
        clean_tags = normalize_tags(tags)
        clean_shared = normalize_shared_with(shared_with)
        vis_enum = _coerce_visibility(visibility)
        runtime_spec = _coerce_runtime(runtime)
        hardware_spec = _coerce_hardware(hardware)
        tracking_spec = _coerce_tracking(tracking)
        env_dict = _coerce_string_dict(environment, label="environment")
        secret_dict = _coerce_string_dict(secret_mounts, label="secret_mounts")
        labels_dict = _coerce_string_dict(labels, label="labels")

        try:
            validate_secret_mount_contract(env_dict, secret_dict)
        except ValueError as exc:
            raise InputError(str(exc)) from exc

        validation = validate_elarge_document(
            source,
            runtime=runtime_spec.model_dump(mode="json"),
            hardware=hardware_spec.model_dump(mode="json"),
            environment=env_dict,
            secret_mounts=secret_dict,
            allowed_git_hosts=self._allowed_git_hosts(),
        )
        if not validation["valid"] or validation["normalized_config"] is None:
            raise InputError(_format_validation_failure(validation))

        normalized_config: dict[str, tp.Any] = validation["normalized_config"]
        resolved_runtime, _ref_warnings = await self._resolve_runtime_refs(
            runtime_spec,
            force_resolve=False,
            resolve_for_launch=False,
        )

        trainer_type, actions, model_name = extract_workflow_metadata(normalized_config)
        mode_enum = _coerce_mode(mode, doc=normalized_config)
        now = utcnow()
        workflow_id = f"wf_{secrets.token_hex(12)}"
        content_sha = compute_revision_content_sha256(
            elarge_config=normalized_config,
            runtime=resolved_runtime,
            hardware=hardware_spec,
            tracking=tracking_spec,
            environment=env_dict,
            secret_mounts=secret_dict,
            labels=labels_dict,
        )

        try:
            workflow = WorkflowRecord(
                id=workflow_id,
                org_id=org_id,
                project_id=project_id,
                owner=principal.subject,
                name=clean_name,
                description=description.strip(),
                mode=mode_enum,
                trainer_type=trainer_type,
                actions=actions,
                model_name=model_name,
                tags=clean_tags,
                visibility=vis_enum,
                shared_with=clean_shared,
                latest_version=1,
                created_at=now,
                updated_at=now,
            )
            revision = WorkflowRevisionRecord(
                workflow_id=workflow_id,
                version=1,
                author=principal.subject,
                change_note=change_note.strip()[:512],
                elarge_config=normalized_config,
                elarge_yaml_raw=elarge_yaml,
                runtime=resolved_runtime,
                hardware=hardware_spec,
                tracking=tracking_spec,
                environment=env_dict,
                secret_mounts=secret_dict,
                labels=labels_dict,
                content_sha256=content_sha,
                created_at=now,
            )
        except (ValidationError, ValueError) as exc:
            raise InputError(f"invalid workflow record: {brief_validation_error(exc)}") from exc

        async with self.repository.transaction() as tx:
            await self._require_registered_scope(tx, org_id, project_id)
            policy = await tx.get_policy(org_id, project_id)
            validate_secret_mounts_policy(secret_dict, policy)
            await tx.put_workflow(workflow)
            await tx.put_workflow_revision(revision)
            await tx.append_event(
                workflow_audit_event(
                    actor=principal.subject,
                    workflow=workflow,
                    action="workflow.created",
                    payload={"version": 1, "mode": workflow.mode.value, "visibility": workflow.visibility.value},
                )
            )
        return workflow, revision

    async def update_workflow(
        self,
        principal: Principal,
        workflow_id: str,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        expected_version: int | None = None,
        name: tp.Any = _UNSET,
        description: tp.Any = _UNSET,
        mode: tp.Any = _UNSET,
        tags: tp.Any = _UNSET,
        visibility: tp.Any = _UNSET,
        shared_with: tp.Any = _UNSET,
        archived: tp.Any = _UNSET,
        elarge_config: tp.Any = _UNSET,
        elarge_yaml: tp.Any = _UNSET,
        runtime: tp.Any = _UNSET,
        hardware: tp.Any = _UNSET,
        tracking: tp.Any = _UNSET,
        environment: tp.Any = _UNSET,
        secret_mounts: tp.Any = _UNSET,
        labels: tp.Any = _UNSET,
        change_note: str = "",
        re_resolve_refs: bool = False,
    ) -> tuple[WorkflowRecord, WorkflowRevisionRecord, bool]:
        """Partially update workflow metadata in place or append a validated new revision."""

        async with read_view(self.repository) as tx:
            observed = self._require_visible_workflow(
                principal,
                await tx.get_workflow(workflow_id),
                workflow_id,
                org_id=org_id,
                project_id=project_id,
            )
            if not can_manage_workflow(self.authorizer, principal, observed):
                raise AuthorizationError(f"{principal.subject!r} is not allowed to modify workflow {workflow_id!r}")
            if expected_version is not None and observed.latest_version != expected_version:
                raise ConflictError(
                    f"workflow {workflow_id!r} is at version {observed.latest_version}, "
                    f"not expected version {expected_version}"
                )
            prev_rev: WorkflowRevisionRecord | None = await tx.get_workflow_revision(
                observed.id, observed.latest_version
            )
            if prev_rev is None:
                raise NotFoundError(f"workflow {workflow_id!r} revision {observed.latest_version} not found")

        has_explicit_runnable_change = any(
            value is not _UNSET
            for value in (elarge_config, elarge_yaml, runtime, hardware, tracking, environment, secret_mounts, labels)
        )

        # Prepare runnable revision snapshot outside the write lock when needed (supports async ref resolution).
        candidate_rev_fields: dict[str, tp.Any] | None = None
        derived_meta: tuple[str | None, tuple[str, ...], str | None] | None = None
        should_create_revision = has_explicit_runnable_change or re_resolve_refs

        if should_create_revision:
            next_runtime = (
                prev_rev.runtime
                if runtime is _UNSET
                else clear_stale_resolved_commits(prev_rev.runtime, _coerce_runtime(runtime))
            )
            next_hardware = prev_rev.hardware if hardware is _UNSET else _coerce_hardware(hardware)
            next_tracking = prev_rev.tracking if tracking is _UNSET else _coerce_tracking(tracking)
            next_env = (
                prev_rev.environment
                if environment is _UNSET
                else _coerce_string_dict(environment, label="environment")
            )
            next_secrets = (
                prev_rev.secret_mounts
                if secret_mounts is _UNSET
                else _coerce_string_dict(secret_mounts, label="secret_mounts")
            )
            next_labels = prev_rev.labels if labels is _UNSET else _coerce_string_dict(labels, label="labels")

            try:
                validate_secret_mount_contract(next_env, next_secrets)
            except ValueError as exc:
                raise InputError(str(exc)) from exc

            next_yaml_raw: str | None
            source: Mapping[str, tp.Any] | str
            if elarge_yaml is not _UNSET and elarge_yaml is not None:
                source = str(elarge_yaml)
                next_yaml_raw = str(elarge_yaml)
            elif elarge_config is not _UNSET and elarge_config is not None:
                source = elarge_config
                next_yaml_raw = None
            else:
                source = prev_rev.elarge_config
                next_yaml_raw = prev_rev.elarge_yaml_raw

            validation = validate_elarge_document(
                source,
                runtime=next_runtime.model_dump(mode="json"),
                hardware=next_hardware.model_dump(mode="json"),
                environment=next_env,
                secret_mounts=next_secrets,
                allowed_git_hosts=self._allowed_git_hosts(),
            )
            if not validation["valid"] or validation["normalized_config"] is None:
                raise InputError(_format_validation_failure(validation))

            normalized_config: dict[str, tp.Any] = validation["normalized_config"]
            resolved_runtime, _warnings = await self._resolve_runtime_refs(
                next_runtime,
                force_resolve=re_resolve_refs,
                resolve_for_launch=False,
            )

            next_sha = compute_revision_content_sha256(
                elarge_config=normalized_config,
                runtime=resolved_runtime,
                hardware=next_hardware,
                tracking=next_tracking,
                environment=next_env,
                secret_mounts=next_secrets,
                labels=next_labels,
            )

            if not has_explicit_runnable_change and re_resolve_refs and next_sha == prev_rev.content_sha256:
                should_create_revision = False
            else:
                derived_meta = extract_workflow_metadata(normalized_config)
                candidate_rev_fields = {
                    "elarge_config": normalized_config,
                    "elarge_yaml_raw": next_yaml_raw,
                    "runtime": resolved_runtime,
                    "hardware": next_hardware,
                    "tracking": next_tracking,
                    "environment": next_env,
                    "secret_mounts": next_secrets,
                    "labels": next_labels,
                    "content_sha256": next_sha,
                }

        async with self.repository.transaction() as tx:
            current = self._require_visible_workflow(
                principal,
                await tx.get_workflow(workflow_id),
                workflow_id,
                org_id=org_id,
                project_id=project_id,
            )
            if not can_manage_workflow(self.authorizer, principal, current):
                raise AuthorizationError(f"{principal.subject!r} is not allowed to modify workflow {workflow_id!r}")
            if expected_version is not None and current.latest_version != expected_version:
                raise ConflictError(
                    f"workflow {workflow_id!r} is at version {current.latest_version}, "
                    f"not expected version {expected_version}"
                )
            if should_create_revision and current.latest_version != observed.latest_version:
                raise ConflictError(
                    f"workflow {workflow_id!r} was updated concurrently to version {current.latest_version}; retry"
                )

            now = utcnow()
            updates: dict[str, tp.Any] = {"updated_at": now}
            if name is not _UNSET and name is not None:
                cleaned_name = str(name).strip()
                if not cleaned_name:
                    raise InputError("workflow name must not be empty")
                updates["name"] = cleaned_name
            if description is not _UNSET and description is not None:
                updates["description"] = str(description).strip()
            if mode is not _UNSET and mode is not None:
                updates["mode"] = _coerce_mode(mode, doc=prev_rev.elarge_config)
            if tags is not _UNSET and tags is not None:
                updates["tags"] = normalize_tags(tags)
            if visibility is not _UNSET and visibility is not None:
                updates["visibility"] = _coerce_visibility(visibility)
            if shared_with is not _UNSET and shared_with is not None:
                updates["shared_with"] = normalize_shared_with(shared_with)
            if archived is not _UNSET and archived is not None:
                updates["archived"] = bool(archived)

            if should_create_revision and candidate_rev_fields is not None and derived_meta is not None:
                policy = await tx.get_policy(current.org_id, current.project_id)
                validate_secret_mounts_policy(candidate_rev_fields["secret_mounts"], policy)

                new_version = current.latest_version + 1
                trainer_type, actions, model_name = derived_meta
                updates["latest_version"] = new_version
                updates["trainer_type"] = trainer_type
                updates["actions"] = actions
                updates["model_name"] = model_name
                if (mode is _UNSET or mode is None) and candidate_rev_fields["elarge_config"] != prev_rev.elarge_config:
                    updates["mode"] = infer_workflow_mode(candidate_rev_fields["elarge_config"])

                try:
                    updated_wf = WorkflowRecord.model_validate({**current.model_dump(), **updates})
                    new_rev = WorkflowRevisionRecord(
                        workflow_id=current.id,
                        version=new_version,
                        author=principal.subject,
                        change_note=change_note.strip()[:512],
                        created_at=now,
                        **candidate_rev_fields,
                    )
                except (ValidationError, ValueError) as exc:
                    raise InputError(f"invalid workflow update: {brief_validation_error(exc)}") from exc

                await tx.put_workflow(updated_wf)
                await tx.put_workflow_revision(new_rev)
                await tx.append_event(
                    workflow_audit_event(
                        actor=principal.subject,
                        workflow=updated_wf,
                        action="workflow.revision_created",
                        payload={"version": new_version, "re_resolved_refs": bool(re_resolve_refs)},
                    )
                )
                return updated_wf, new_rev, True

            try:
                updated_wf = WorkflowRecord.model_validate({**current.model_dump(), **updates})
            except (ValidationError, ValueError) as exc:
                raise InputError(f"invalid workflow metadata update: {brief_validation_error(exc)}") from exc

            latest_rev = await tx.get_workflow_revision(current.id, current.latest_version)
            if latest_rev is None:
                raise NotFoundError(f"workflow {workflow_id!r} revision {current.latest_version} not found")
            await tx.put_workflow(updated_wf)
            await tx.append_event(
                workflow_audit_event(
                    actor=principal.subject,
                    workflow=updated_wf,
                    action="workflow.updated",
                    payload={"fields": sorted(k for k in updates if k != "updated_at")},
                )
            )
            return updated_wf, latest_rev, False

    async def delete_workflow(
        self,
        principal: Principal,
        workflow_id: str,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        hard: bool = False,
    ) -> tuple[str, bool, bool]:
        """Archive a workflow by default, or hard-delete when ``hard=True`` and ``launch_count == 0``."""

        async with self.repository.transaction() as tx:
            workflow = self._require_visible_workflow(
                principal,
                await tx.get_workflow(workflow_id),
                workflow_id,
                org_id=org_id,
                project_id=project_id,
            )
            if not can_manage_workflow(self.authorizer, principal, workflow):
                raise AuthorizationError(f"{principal.subject!r} is not allowed to delete workflow {workflow_id!r}")

            if hard:
                existing_launches = await tx.list_workflow_launches(workflow.id, limit=1)
                if workflow.launch_count > 0 or existing_launches:
                    raise ConflictError(
                        f"workflow {workflow_id!r} has launch history and cannot be hard-deleted; archive it instead"
                    )
                await tx.delete_workflow(workflow.id)
                await tx.append_event(
                    workflow_audit_event(
                        actor=principal.subject,
                        workflow=workflow,
                        action="workflow.deleted",
                        payload={"hard": True},
                    )
                )
                return workflow.id, False, True

            if not workflow.archived:
                archived_wf = workflow.model_copy(update={"archived": True, "updated_at": utcnow()})
                await tx.put_workflow(archived_wf)
                await tx.append_event(
                    workflow_audit_event(
                        actor=principal.subject,
                        workflow=archived_wf,
                        action="workflow.archived",
                        payload={"hard": False},
                    )
                )
            return workflow.id, True, False

    async def fork_workflow(
        self,
        principal: Principal,
        workflow_id: str,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        target_org_id: str | None = None,
        target_project_id: str | None = None,
        source_version: int | None = None,
        name: str | None = None,
        description: str | None = None,
        visibility: WorkflowVisibility | str | None = None,
        preserve_allowed_secret_mounts: bool = False,
    ) -> tuple[WorkflowRecord, WorkflowRevisionRecord]:
        """Fork one visible workflow revision into a new workflow owned by ``principal``."""

        if source_version is not None and source_version < 1:
            raise InputError("source_version must be >= 1")

        async with self.repository.transaction() as tx:
            source = self._require_visible_workflow(
                principal,
                await tx.get_workflow(workflow_id),
                workflow_id,
                org_id=org_id,
                project_id=project_id,
            )
            dst_org = target_org_id or source.org_id
            dst_project = target_project_id or source.project_id
            self.authorizer.require(principal, Permission.SUBMIT, org_id=dst_org, project_id=dst_project)
            await self._require_registered_scope(tx, dst_org, dst_project)

            ver = source_version if source_version is not None else source.latest_version
            source_rev = await tx.get_workflow_revision(source.id, ver)
            if source_rev is None:
                raise NotFoundError(f"workflow {source.id!r} revision {ver} not found")

            if preserve_allowed_secret_mounts:
                target_policy = await tx.get_policy(dst_org, dst_project)
                kept_secrets = filter_allowed_secret_mounts(source_rev.secret_mounts, target_policy)
            else:
                kept_secrets = {}
            sanitized_runtime = sanitize_runtime_secret_links(source_rev.runtime, kept_secrets)

            fork_name = name.strip() if isinstance(name, str) and name.strip() else f"{source.name} (fork)"[:160]
            fork_desc = description.strip() if description is not None else source.description
            fork_vis = _coerce_visibility(visibility) if visibility is not None else WorkflowVisibility.PRIVATE

            now = utcnow()
            fork_id = f"wf_{secrets.token_hex(12)}"
            content_sha = compute_revision_content_sha256(
                elarge_config=source_rev.elarge_config,
                runtime=sanitized_runtime,
                hardware=source_rev.hardware,
                tracking=source_rev.tracking,
                environment=source_rev.environment,
                secret_mounts=kept_secrets,
                labels=source_rev.labels,
            )

            if ver != source.latest_version:
                fork_trainer_type, fork_actions, fork_model_name = extract_workflow_metadata(source_rev.elarge_config)
                fork_mode = infer_workflow_mode(source_rev.elarge_config)
            else:
                fork_trainer_type = source.trainer_type
                fork_actions = source.actions
                fork_model_name = source.model_name
                fork_mode = source.mode

            try:
                forked_wf = WorkflowRecord(
                    id=fork_id,
                    org_id=dst_org,
                    project_id=dst_project,
                    owner=principal.subject,
                    name=fork_name,
                    description=fork_desc,
                    mode=fork_mode,
                    trainer_type=fork_trainer_type,
                    actions=fork_actions,
                    model_name=fork_model_name,
                    tags=source.tags,
                    visibility=fork_vis,
                    shared_with=(),
                    forked_from_id=source.id,
                    forked_from_version=ver,
                    latest_version=1,
                    launch_count=0,
                    fork_count=0,
                    created_at=now,
                    updated_at=now,
                )
                forked_rev = WorkflowRevisionRecord(
                    workflow_id=fork_id,
                    version=1,
                    author=principal.subject,
                    change_note=f"Forked from {source.name} (v{ver})"[:512],
                    elarge_config=source_rev.elarge_config,
                    elarge_yaml_raw=source_rev.elarge_yaml_raw,
                    runtime=sanitized_runtime,
                    hardware=source_rev.hardware,
                    tracking=source_rev.tracking,
                    environment=dict(source_rev.environment),
                    secret_mounts=kept_secrets,
                    labels=dict(source_rev.labels),
                    content_sha256=content_sha,
                    created_at=now,
                )
            except (ValidationError, ValueError) as exc:
                raise InputError(f"invalid workflow fork: {brief_validation_error(exc)}") from exc

            updated_source = source.model_copy(
                update={
                    "fork_count": source.fork_count + 1,
                    "updated_at": now,
                }
            )
            await tx.put_workflow(updated_source)
            await tx.put_workflow(forked_wf)
            await tx.put_workflow_revision(forked_rev)
            await tx.append_event(
                workflow_audit_event(
                    actor=principal.subject,
                    workflow=forked_wf,
                    action="workflow.forked",
                    payload={
                        "forked_from_id": source.id,
                        "forked_from_version": ver,
                        "preserved_secret_mounts": sorted(kept_secrets),
                    },
                )
            )
            return forked_wf, forked_rev

    async def launch_workflow(
        self,
        principal: Principal,
        workflow_id: str,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        version: int | None = None,
        name: str | None = None,
        fleet: str | None = None,
        shape: str | None = None,
        pods: int | None = None,
        zone: str | None = None,
        tpu_chips: TpuChipRequest | Mapping[str, tp.Any] | None = None,
        priority_band: PriorityBand | str | None = None,
        estimated_duration_seconds: int | None = None,
        experiment_id: str | None = None,
        config_overrides: Mapping[str, tp.Any] | None = None,
        hook_inputs_overrides: Mapping[str, Mapping[str, tp.Any]] | None = None,
        ref_override: str | None = None,
        secret_mounts_override: Mapping[str, str] | None = None,
        idempotency_key: str | None = None,
    ) -> tuple[WorkflowLaunchRecord, WorkloadRecord, bool]:
        """Launch a visible workflow revision under the **launcher's** Principal/Policy/Quota."""

        if version is not None and version < 1:
            raise InputError("version must be >= 1")

        explicit_key = _validate_idempotency_key(idempotency_key) if idempotency_key is not None else None

        async with read_view(self.repository) as tx:
            workflow = self._require_visible_workflow(
                principal,
                await tx.get_workflow(workflow_id),
                workflow_id,
                org_id=org_id,
                project_id=project_id,
            )
            self.authorizer.require(
                principal,
                Permission.SUBMIT,
                org_id=workflow.org_id,
                project_id=workflow.project_id,
            )
            if workflow.archived:
                raise ConflictError(f"workflow {workflow.id!r} is archived; unarchive it before launching")

            target_version = version if version is not None else workflow.latest_version
            revision: WorkflowRevisionRecord | None = await tx.get_workflow_revision(workflow.id, target_version)
            if revision is None:
                raise NotFoundError(f"workflow {workflow.id!r} revision {target_version} not found")

            effective_tpu_chips: TpuChipRequest | None
            if tpu_chips is None:
                effective_tpu_chips = revision.hardware.tpu_chips
            elif isinstance(tpu_chips, TpuChipRequest):
                effective_tpu_chips = tpu_chips
            else:
                try:
                    effective_tpu_chips = TpuChipRequest.model_validate(dict(tpu_chips))
                except (ValidationError, ValueError) as exc:
                    raise InputError(f"invalid tpu_chips: {brief_validation_error(exc)}") from exc

            if priority_band is None:
                effective_priority = revision.hardware.priority_band
            elif isinstance(priority_band, PriorityBand):
                effective_priority = priority_band
            else:
                try:
                    effective_priority = PriorityBand(str(priority_band).strip().lower())
                except ValueError as exc:
                    raise InputError(f"invalid priority_band {priority_band!r}") from exc

            effective_fleet = (
                fleet.strip() if isinstance(fleet, str) and fleet.strip() else None
            ) or revision.hardware.fleet
            effective_shape = (
                shape.strip() if isinstance(shape, str) and shape.strip() else None
            ) or revision.hardware.shape
            if not effective_fleet:
                raise InputError(
                    "fleet is required (configure it on the workflow hardware template or pass it on launch)"
                )
            if not effective_shape:
                raise InputError(
                    "shape is required (configure it on the workflow hardware template or pass it on launch)"
                )

            effective_pods = pods if pods is not None else revision.hardware.pods
            if effective_pods < 1:
                raise InputError("pods must be >= 1")
            effective_zone = (
                (zone.strip() if isinstance(zone, str) and zone.strip() else None)
                if zone is not None
                else revision.hardware.zone
            )
            effective_duration = (
                estimated_duration_seconds
                if estimated_duration_seconds is not None
                else revision.hardware.estimated_duration_seconds
            )
            if effective_duration < 60:
                raise InputError("estimated_duration_seconds must be >= 60")
            effective_name = (
                name.strip() if isinstance(name, str) and name.strip() else f"{workflow.name}-v{revision.version}"
            )[:200]
            effective_experiment_id = (
                experiment_id.strip() if isinstance(experiment_id, str) and experiment_id.strip() else None
            )
            if experiment_id is None:
                effective_experiment_id = revision.tracking.experiment_id

            effective_secret_mounts = (
                _coerce_string_dict(secret_mounts_override, label="secret_mounts_override")
                if secret_mounts_override is not None
                else dict(revision.secret_mounts)
            )

            scope = _scope(workflow.org_id, workflow.project_id)
            launch_fingerprint = _fingerprint(
                {
                    "workflow_id": workflow.id,
                    "version": revision.version,
                    "launched_by": principal.subject,
                    "name": effective_name,
                    "fleet": effective_fleet,
                    "shape": effective_shape,
                    "pods": effective_pods,
                    "zone": effective_zone,
                    "tpu_chips": (
                        effective_tpu_chips.model_dump(mode="json") if effective_tpu_chips is not None else None
                    ),
                    "priority_band": effective_priority.value,
                    "estimated_duration_seconds": effective_duration,
                    "experiment_id": effective_experiment_id,
                    "config_overrides": dict(config_overrides or {}),
                    "hook_inputs_overrides": {
                        k: dict(v) for k, v in (hook_inputs_overrides or {}).items()
                    },
                    "ref_override": ref_override,
                    "secret_mounts": {k: v for k, v in effective_secret_mounts.items()},
                }
            )

            if explicit_key is not None:
                prior_idem: IdempotencyRecord | None = await tx.get_idempotency(scope, "workflow.launch", explicit_key)
                if prior_idem is not None:
                    if prior_idem.fingerprint != launch_fingerprint:
                        raise ConflictError("Idempotency-Key was already used with a different request")
                    prior_workload: WorkloadRecord | None = await tx.get_workload(prior_idem.resource_id)
                    prior_launch: WorkflowLaunchRecord | None = await tx.get_workflow_launch_by_workload(
                        prior_idem.resource_id
                    )
                    if prior_workload is not None and prior_launch is not None:
                        return prior_launch, prior_workload, True

        # Apply launch-time overrides and revalidate before compiling the command.
        effective_config = apply_dotted_config_overrides(revision.elarge_config, config_overrides)
        effective_runtime = apply_hook_inputs_overrides(revision.runtime, hook_inputs_overrides)
        effective_runtime = apply_ref_override(effective_runtime, ref_override)

        try:
            effective_hardware = WorkflowHardwareTemplate.model_validate(
                {
                    **revision.hardware.model_dump(),
                    "fleet": effective_fleet,
                    "shape": effective_shape,
                    "pods": effective_pods,
                    "zone": effective_zone,
                    "tpu_chips": effective_tpu_chips,
                    "priority_band": effective_priority,
                    "estimated_duration_seconds": effective_duration,
                }
            )
        except (ValidationError, ValueError) as exc:
            raise InputError(f"invalid launch hardware overrides: {brief_validation_error(exc)}") from exc

        try:
            validate_secret_mount_contract(revision.environment, effective_secret_mounts)
        except ValueError as exc:
            raise InputError(str(exc)) from exc

        validation = validate_elarge_document(
            effective_config,
            runtime=effective_runtime.model_dump(mode="json"),
            hardware=effective_hardware.model_dump(mode="json"),
            environment=revision.environment,
            secret_mounts=effective_secret_mounts,
            allowed_git_hosts=self._allowed_git_hosts(),
        )
        if not validation["valid"] or validation["normalized_config"] is None:
            raise InputError(_format_validation_failure(validation))

        resolved_runtime, ref_warnings = await self._resolve_runtime_refs(
            effective_runtime,
            force_resolve=ref_override is not None,
            resolve_for_launch=True,
        )
        self._require_resolved_easydel_commit(
            resolved_runtime,
            ref_warnings,
            action_label="launch workflow",
        )

        # Derive deterministic launch_id when an explicit Idempotency-Key is supplied so retries
        # produce an identical submit_pool_workload fingerprint even after a partial failure.
        if explicit_key is not None:
            key_digest = hashlib.sha256(f"{scope}:{workflow.id}:{explicit_key}".encode()).hexdigest()
            launch_id = f"wfl_{key_digest[:24]}"
            pool_idem_key = f"wfl:{key_digest[:48]}"
        else:
            launch_id = f"wfl_{secrets.token_hex(12)}"
            pool_idem_key = f"wfl:{launch_id}"

        effective_tracking = revision.tracking.model_copy(update={"experiment_id": effective_experiment_id})
        workflow_meta: dict[str, tp.Any] = {
            "workflow_id": workflow.id,
            "version": revision.version,
            "launch_id": launch_id,
            "launch_name": effective_name,
            "name": workflow.name,
            "owner": principal.subject,
            "visibility": workflow.visibility.value,
        }

        try:
            rendered = render_elarge_workflow(
                validation["normalized_config"],
                runtime=resolved_runtime.model_dump(mode="json"),
                tracking=effective_tracking.model_dump(mode="json"),
                hardware=effective_hardware.model_dump(mode="json"),
                environment=revision.environment,
                secret_mounts=effective_secret_mounts,
                workflow_meta=workflow_meta,
                allowed_git_hosts=self._allowed_git_hosts(),
                resolve_refs=False,
                resolve_dns=False,
            )
        except Exception as exc:
            raise InputError(f"failed to render EasyDeL workflow launch: {exc}") from exc

        merged_env = {**revision.environment, **rendered["tracking_env"]}
        for secret_key in effective_secret_mounts:
            merged_env.pop(secret_key, None)

        workload_metadata: dict[str, str] = {
            **revision.labels,
            "eyvan.workflow_id": workflow.id,
            "eyvan.workflow_version": str(revision.version),
            "eyvan.workflow_launch_id": launch_id,
            "eyvan.workflow_mode": workflow.mode.value,
        }
        if workflow.forked_from_id is not None:
            workload_metadata["eyvan.workflow_forked_from_id"] = workflow.forked_from_id

        workload, workload_replayed = await self.submit_pool_workload(
            principal,
            fleet_name=effective_fleet,
            node_type=effective_shape,
            org_id=workflow.org_id,
            project_id=workflow.project_id,
            command=rendered["command"].strip(),
            pods=effective_pods,
            zone=effective_zone,
            name=effective_name,
            environment=merged_env,
            secret_mounts=effective_secret_mounts,
            metadata=workload_metadata,
            max_retries=effective_hardware.max_retries,
            max_failure_retries=effective_hardware.max_failure_retries,
            max_preemption_retries=effective_hardware.max_preemption_retries,
            workspace=resolved_runtime.workspace,
            checkpointable=effective_hardware.checkpointable,
            checkpoint_hook=effective_hardware.checkpoint_hook,
            checkpoint_output_uri=effective_hardware.checkpoint_output_uri,
            priority_band=effective_priority,
            checkpoint_grace_seconds=effective_hardware.checkpoint_grace_seconds,
            reclaim_policy=effective_hardware.reclaim_policy,
            estimated_duration_seconds=effective_duration,
            named_assets=effective_hardware.named_assets,
            dependencies=tuple(rendered["dependencies"]),
            tpu_chips=effective_tpu_chips,
            setup=rendered["setup"],
            cross_region_transfer_policy=effective_hardware.cross_region_transfer_policy,
            idempotency_key=pool_idem_key,
        )

        overrides_summary: dict[str, tp.Any] = {}
        if fleet is not None:
            overrides_summary["fleet"] = effective_fleet
        if shape is not None:
            overrides_summary["shape"] = effective_shape
        if pods is not None:
            overrides_summary["pods"] = effective_pods
        if zone is not None:
            overrides_summary["zone"] = effective_zone
        if tpu_chips is not None and effective_tpu_chips is not None:
            overrides_summary["tpu_chips"] = effective_tpu_chips.model_dump(mode="json")
        if priority_band is not None:
            overrides_summary["priority_band"] = effective_priority.value
        if estimated_duration_seconds is not None:
            overrides_summary["estimated_duration_seconds"] = effective_duration
        if experiment_id is not None:
            overrides_summary["experiment_id"] = effective_experiment_id
        if config_overrides:
            overrides_summary["config_overrides"] = dict(config_overrides)
        if hook_inputs_overrides:
            overrides_summary["hook_inputs_overrides"] = {
                hook_id: dict(params) for hook_id, params in hook_inputs_overrides.items()
            }
        if ref_override is not None:
            overrides_summary["ref_override"] = ref_override
        if secret_mounts_override is not None:
            overrides_summary["secret_mounts_keys"] = sorted(effective_secret_mounts)

        now = utcnow()
        async with self.repository.transaction() as tx:
            existing_launch = await tx.get_workflow_launch_by_workload(workload.id)
            if existing_launch is not None:
                return existing_launch, workload, True

            launch = WorkflowLaunchRecord(
                id=launch_id,
                workflow_id=workflow.id,
                workflow_version=revision.version,
                org_id=workflow.org_id,
                project_id=workflow.project_id,
                launched_by=principal.subject,
                workload_id=workload.id,
                fleet=effective_fleet,
                shape=effective_shape,
                pods=effective_pods,
                zone=effective_zone,
                resolved_commit=resolved_runtime.resolved_commit,
                experiment_id=effective_experiment_id,
                overrides_summary=overrides_summary,
                created_at=now,
            )
            await tx.put_workflow_launch(launch)

            current_wf = await tx.get_workflow(workflow.id)
            if current_wf is not None:
                updated_wf = current_wf.model_copy(
                    update={
                        "launch_count": current_wf.launch_count + 1,
                        "last_launched_at": now,
                        "last_workload_id": workload.id,
                        "updated_at": now,
                    }
                )
                await tx.put_workflow(updated_wf)
                event_wf = updated_wf
            else:
                event_wf = workflow

            if explicit_key is not None:
                await tx.put_idempotency(
                    IdempotencyRecord(
                        scope=scope,
                        operation="workflow.launch",
                        key=explicit_key,
                        fingerprint=launch_fingerprint,
                        resource_type="workflow_launch",
                        resource_id=workload.id,
                    )
                )

            await tx.append_event(
                workflow_audit_event(
                    actor=principal.subject,
                    workflow=event_wf,
                    action="workflow.launched",
                    payload={
                        "launch_id": launch.id,
                        "workload_id": workload.id,
                        "version": revision.version,
                        "fleet": effective_fleet,
                        "shape": effective_shape,
                        "pods": effective_pods,
                    },
                )
            )
        return launch, workload, workload_replayed

    # --------------------------------------------------------------- evaluation kickoff & listing

    async def kickoff_evaluation(
        self,
        principal: Principal,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        name: str | None = None,
        inference_workflow_id: str | None = None,
        inference_version: int | None = None,
        live_endpoint: Mapping[str, tp.Any] | None = None,
        benchmarks: Sequence[str],
        eval_options: Mapping[str, tp.Any] | None = None,
        fleet: str | None = None,
        shape: str | None = None,
        pods: int | None = None,
        zone: str | None = None,
        tpu_chips: TpuChipRequest | Mapping[str, tp.Any] | None = None,
        priority_band: PriorityBand | str | None = None,
        estimated_duration_seconds: int | None = None,
        runtime: EasyDeLRuntimeSpec | Mapping[str, tp.Any] | None = None,
        experiment_id: str | None = None,
        run_group: str | None = None,
        run_tags: Sequence[str] | None = None,
        save_as_workflow: bool = False,
        visibility: WorkflowVisibility | str = WorkflowVisibility.PRIVATE,
        secret_mounts_override: Mapping[str, str] | None = None,
        idempotency_key: str | None = None,
    ) -> tuple[
        WorkloadRecord,
        WorkflowRecord | None,
        WorkflowLaunchRecord | None,
        dict[str, tp.Any],
        list[str],
        bool,
    ]:
        """Launch an EasyDeL evaluation workload from a saved inference workflow or live endpoint."""

        has_inf = inference_workflow_id is not None and bool(inference_workflow_id.strip())
        has_live = live_endpoint is not None
        if has_inf == has_live:
            raise InputError("Provide exactly one of 'inference_workflow_id' or 'live_endpoint'")
        if inference_version is not None:
            if not has_inf:
                raise InputError("'inference_version' requires 'inference_workflow_id'")
            if inference_version < 1:
                raise InputError("inference_version must be >= 1")

        normalized_benchmarks = normalize_benchmark_list(benchmarks)
        normalized_options = _normalize_eval_options(eval_options)
        normalized_tags = normalize_tags(run_tags) if run_tags is not None else ()
        effective_visibility = _coerce_visibility(visibility)
        explicit_key = _validate_idempotency_key(idempotency_key) if idempotency_key is not None else None

        source_wf: WorkflowRecord | None = None
        source_rev: WorkflowRevisionRecord | None = None
        effective_environment: dict[str, str] = {}
        effective_secret_mounts: dict[str, str] = {}
        base_hardware = WorkflowHardwareTemplate()
        base_runtime = EasyDeLRuntimeSpec()
        elarge_cfg: dict[str, tp.Any] = {}
        live_openai_url: str | None = None
        live_anthropic_url: str | None = None
        live_served_model: str | None = None
        live_api_key_placeholder: str | None = None
        default_name_stem = "eval"

        async with read_view(self.repository) as tx:
            if has_inf:
                assert inference_workflow_id is not None
                wf_id = inference_workflow_id.strip()
                raw_source = await tx.get_workflow(wf_id)
                if raw_source is None or not can_view_workflow(self.authorizer, principal, raw_source):
                    raise NotFoundError(f"workflow {wf_id!r} not found")
                if raw_source.archived:
                    raise ConflictError(
                        f"workflow {raw_source.id!r} is archived; unarchive it before launching evaluations"
                    )
                source_wf = raw_source
                target_org = org_id or source_wf.org_id
                target_project = project_id or source_wf.project_id
                self.authorizer.require(principal, Permission.SUBMIT, org_id=target_org, project_id=target_project)
                await self._require_registered_scope(tx, target_org, target_project)

                ver = inference_version if inference_version is not None else source_wf.latest_version
                source_rev = await tx.get_workflow_revision(source_wf.id, ver)
                if source_rev is None:
                    raise NotFoundError(f"workflow {source_wf.id!r} revision {ver} not found")

                source_cfg = unwrap_elarge_config(source_rev.elarge_config)
                for section in _INFERENCE_INHERITED_SECTIONS:
                    val = source_cfg.get(section)
                    if val is not None:
                        elarge_cfg[section] = copy.deepcopy(val)
                if "model" not in elarge_cfg:
                    raise InputError(f"inference workflow {source_wf.id!r} is missing a 'model' section")

                base_hardware = source_rev.hardware
                base_runtime = source_rev.runtime
                effective_environment = dict(source_rev.environment)
                if secret_mounts_override is not None:
                    effective_secret_mounts = _coerce_string_dict(
                        secret_mounts_override, label="secret_mounts_override"
                    )
                elif (source_wf.org_id, source_wf.project_id) == (target_org, target_project):
                    effective_secret_mounts = dict(source_rev.secret_mounts)
                else:
                    effective_secret_mounts = {}
                    base_runtime = sanitize_runtime_secret_links(base_runtime, effective_secret_mounts)
                default_name_stem = f"eval-{source_wf.name}"
            else:
                assert live_endpoint is not None
                if not org_id or not project_id:
                    raise InputError("org_id and project_id are required when attaching to a live_endpoint")
                target_org = org_id
                target_project = project_id
                self.authorizer.require(principal, Permission.SUBMIT, org_id=target_org, project_id=target_project)
                await self._require_registered_scope(tx, target_org, target_project)

                raw_openai = live_endpoint.get("openai_url")
                if not isinstance(raw_openai, str):
                    raise InputError("live_endpoint.openai_url is required")
                live_openai_url = validate_live_endpoint_url(raw_openai, label="live_endpoint.openai_url")

                raw_anthropic = live_endpoint.get("anthropic_url")
                if raw_anthropic is not None:
                    if not isinstance(raw_anthropic, str):
                        raise InputError("live_endpoint.anthropic_url must be a string URL")
                    if raw_anthropic.strip():
                        live_anthropic_url = validate_live_endpoint_url(
                            raw_anthropic, label="live_endpoint.anthropic_url"
                        )

                raw_model = live_endpoint.get("served_model")
                if not isinstance(raw_model, str) or not raw_model.strip():
                    raise InputError("live_endpoint.served_model is required")
                cleaned_model = raw_model.strip()
                if len(cleaned_model) > 256 or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned_model):
                    raise InputError("live_endpoint.served_model must be a valid model identifier")
                live_served_model = cleaned_model

                if secret_mounts_override is not None:
                    effective_secret_mounts = _coerce_string_dict(
                        secret_mounts_override, label="secret_mounts_override"
                    )

                raw_api_key_mount = live_endpoint.get("api_key_secret_mount")
                if raw_api_key_mount is not None and not isinstance(raw_api_key_mount, str):
                    raise InputError("live_endpoint.api_key_secret_mount must be a string")
                live_api_key_placeholder = _resolve_live_endpoint_api_key(raw_api_key_mount, effective_secret_mounts)

                elarge_cfg["model"] = {"name_or_path": live_served_model}
                default_name_stem = f"eval-{live_served_model.split('/')[-1]}"

            target_policy: PolicyRecord | None = await tx.get_policy(target_org, target_project)
            validate_secret_mounts_policy(effective_secret_mounts, target_policy)

            effective_runtime = _coerce_runtime(runtime) if runtime is not None else base_runtime

            effective_tpu_chips: TpuChipRequest | None
            if tpu_chips is None:
                effective_tpu_chips = base_hardware.tpu_chips
            elif isinstance(tpu_chips, TpuChipRequest):
                effective_tpu_chips = tpu_chips
            else:
                try:
                    effective_tpu_chips = TpuChipRequest.model_validate(dict(tpu_chips))
                except (ValidationError, ValueError) as exc:
                    raise InputError(f"invalid tpu_chips: {brief_validation_error(exc)}") from exc

            if priority_band is None:
                effective_priority = base_hardware.priority_band
            elif isinstance(priority_band, PriorityBand):
                effective_priority = priority_band
            else:
                try:
                    effective_priority = PriorityBand(str(priority_band).strip().lower())
                except ValueError as exc:
                    raise InputError(f"invalid priority_band {priority_band!r}") from exc

            effective_fleet = (
                fleet.strip() if isinstance(fleet, str) and fleet.strip() else None
            ) or base_hardware.fleet
            effective_shape = (
                shape.strip() if isinstance(shape, str) and shape.strip() else None
            ) or base_hardware.shape
            if not effective_fleet:
                raise InputError(
                    "fleet is required (inherit it from the inference workflow hardware template or pass it directly)"
                )
            if not effective_shape:
                raise InputError(
                    "shape is required (inherit it from the inference workflow hardware template or pass it directly)"
                )

            effective_pods = pods if pods is not None else base_hardware.pods
            if effective_pods < 1:
                raise InputError("pods must be >= 1")
            effective_zone = (
                (zone.strip() if isinstance(zone, str) and zone.strip() else None)
                if zone is not None
                else base_hardware.zone
            )
            effective_duration = (
                estimated_duration_seconds
                if estimated_duration_seconds is not None
                else base_hardware.estimated_duration_seconds
            )
            if effective_duration < 60:
                raise InputError("estimated_duration_seconds must be >= 60")

            bench_suffix = (
                normalized_benchmarks[0]
                if len(normalized_benchmarks) == 1
                else f"{len(normalized_benchmarks)}-benchmarks"
            )
            effective_name = (
                name.strip() if isinstance(name, str) and name.strip() else f"{default_name_stem}-{bench_suffix}"
            )[:200]
            effective_experiment_id = (
                experiment_id.strip() if isinstance(experiment_id, str) and experiment_id.strip() else None
            )
            effective_run_group = run_group.strip() if isinstance(run_group, str) and run_group.strip() else None

            eval_action: dict[str, tp.Any] = {
                "tasks": list(normalized_benchmarks),
                "use_eyvan_track": True,
                "eyvan_track_owner": principal.subject,
                "eyvan_track_project": target_project,
                "eyvan_track_name": effective_name,
            }
            if effective_experiment_id is not None:
                eval_action["eyvan_track_experiment"] = effective_experiment_id
            if effective_run_group is not None:
                eval_action["eyvan_track_group"] = effective_run_group
            if normalized_tags:
                eval_action["eyvan_track_tags"] = list(normalized_tags)
            if live_openai_url is not None:
                eval_action["openai_url"] = live_openai_url
            if live_anthropic_url is not None:
                eval_action["anthropic_url"] = live_anthropic_url
            if live_served_model is not None:
                eval_action["served_model"] = live_served_model
            if live_api_key_placeholder is not None:
                eval_action["api_key"] = live_api_key_placeholder
            eval_action.update(normalized_options)
            elarge_cfg["actions"] = [{"eval": eval_action}]

            scope = _scope(target_org, target_project)
            kickoff_fingerprint = _fingerprint(
                {
                    "org_id": target_org,
                    "project_id": target_project,
                    "launched_by": principal.subject,
                    "name": effective_name,
                    "inference_workflow_id": source_wf.id if source_wf is not None else None,
                    "inference_version": source_rev.version if source_rev is not None else None,
                    "live_endpoint": (
                        {
                            "openai_url": live_openai_url,
                            "anthropic_url": live_anthropic_url,
                            "served_model": live_served_model,
                            "api_key": live_api_key_placeholder,
                        }
                        if has_live
                        else None
                    ),
                    "benchmarks": list(normalized_benchmarks),
                    "eval_options": normalized_options,
                    "fleet": effective_fleet,
                    "shape": effective_shape,
                    "pods": effective_pods,
                    "zone": effective_zone,
                    "tpu_chips": (
                        effective_tpu_chips.model_dump(mode="json") if effective_tpu_chips is not None else None
                    ),
                    "priority_band": effective_priority.value,
                    "estimated_duration_seconds": effective_duration,
                    "runtime": effective_runtime.model_dump(mode="json"),
                    "experiment_id": effective_experiment_id,
                    "run_group": effective_run_group,
                    "run_tags": list(normalized_tags),
                    "save_as_workflow": bool(save_as_workflow),
                    "visibility": effective_visibility.value,
                    "secret_mounts": dict(sorted(effective_secret_mounts.items())),
                }
            )

            if explicit_key is not None:
                prior_idem: IdempotencyRecord | None = await tx.get_idempotency(
                    scope, "evaluation.kickoff", explicit_key
                )
                if prior_idem is not None:
                    if prior_idem.fingerprint != kickoff_fingerprint:
                        raise ConflictError("Idempotency-Key was already used with a different request")
                    prior_workload: WorkloadRecord | None = await tx.get_workload(prior_idem.resource_id)
                    if prior_workload is not None:
                        prior_wf: WorkflowRecord | None = None
                        prior_launch: WorkflowLaunchRecord | None = None
                        saved_wf_id = prior_workload.spec.metadata.get("eyvan.workflow_id")
                        if saved_wf_id:
                            prior_wf = await tx.get_workflow(saved_wf_id)
                            prior_launch = await tx.get_workflow_launch_by_workload(prior_workload.id)
                        return (
                            prior_workload,
                            prior_wf,
                            prior_launch,
                            copy.deepcopy(elarge_cfg),
                            list(normalized_benchmarks),
                            True,
                        )

        try:
            effective_hardware = WorkflowHardwareTemplate.model_validate(
                {
                    **base_hardware.model_dump(),
                    "fleet": effective_fleet,
                    "shape": effective_shape,
                    "pods": effective_pods,
                    "zone": effective_zone,
                    "tpu_chips": effective_tpu_chips,
                    "priority_band": effective_priority,
                    "estimated_duration_seconds": effective_duration,
                }
            )
        except (ValidationError, ValueError) as exc:
            raise InputError(f"invalid evaluation hardware configuration: {brief_validation_error(exc)}") from exc

        try:
            validate_secret_mount_contract(effective_environment, effective_secret_mounts)
        except ValueError as exc:
            raise InputError(str(exc)) from exc

        validation = validate_elarge_document(
            elarge_cfg,
            runtime=effective_runtime.model_dump(mode="json"),
            hardware=effective_hardware.model_dump(mode="json"),
            environment=effective_environment,
            secret_mounts=effective_secret_mounts,
            allowed_git_hosts=self._allowed_git_hosts(),
        )
        if not validation["valid"] or validation["normalized_config"] is None:
            raise InputError(_format_validation_failure(validation))
        normalized_eval_config: dict[str, tp.Any] = validation["normalized_config"]
        canonical_yaml: str = validation["canonical_yaml"]

        resolved_runtime, ref_warnings = await self._resolve_runtime_refs(
            effective_runtime,
            force_resolve=False,
            resolve_for_launch=True,
        )
        self._require_resolved_easydel_commit(
            resolved_runtime,
            ref_warnings,
            action_label="kick off evaluation",
        )

        if explicit_key is not None:
            key_digest = hashlib.sha256(f"{scope}:eval:{explicit_key}".encode()).hexdigest()
            saved_workflow_id = f"wf_{key_digest[:24]}" if save_as_workflow else None
            launch_id = f"wfl_{key_digest[24:48]}" if save_as_workflow else None
            pool_idem_key = f"eval:{key_digest[:48]}"
        else:
            saved_workflow_id = f"wf_{secrets.token_hex(12)}" if save_as_workflow else None
            launch_id = f"wfl_{secrets.token_hex(12)}" if save_as_workflow else None
            pool_idem_key = f"eval:{secrets.token_hex(16)}"

        effective_tracking = WorkflowTrackingTemplate(
            auto_link_eyvan_track=True,
            experiment_id=effective_experiment_id,
            run_group=effective_run_group,
            run_tags=normalized_tags,
            run_visibility=effective_visibility,
            report_progress=True,
        )
        workflow_meta: dict[str, tp.Any] = {
            "launch_name": effective_name,
            "name": effective_name,
            "owner": principal.subject,
            "visibility": effective_visibility.value,
        }
        if saved_workflow_id is not None and launch_id is not None:
            workflow_meta["workflow_id"] = saved_workflow_id
            workflow_meta["version"] = 1
            workflow_meta["launch_id"] = launch_id

        try:
            rendered = render_elarge_workflow(
                normalized_eval_config,
                runtime=resolved_runtime.model_dump(mode="json"),
                tracking=effective_tracking.model_dump(mode="json"),
                hardware=effective_hardware.model_dump(mode="json"),
                environment=effective_environment,
                secret_mounts=effective_secret_mounts,
                workflow_meta=workflow_meta,
                allowed_git_hosts=self._allowed_git_hosts(),
                resolve_refs=False,
                resolve_dns=False,
            )
        except Exception as exc:
            raise InputError(f"failed to render EasyDeL evaluation kickoff: {exc}") from exc

        merged_env = {**effective_environment, **rendered["tracking_env"]}
        for secret_key in effective_secret_mounts:
            merged_env.pop(secret_key, None)

        workload_metadata: dict[str, str] = {
            "eyvan.eval_kickoff": "true",
            "eyvan.workflow_mode": EasyDeLWorkflowMode.EVAL.value,
            "eyvan.eval_benchmarks": ",".join(normalized_benchmarks),
        }
        if source_wf is not None and source_rev is not None:
            workload_metadata["eyvan.inference_workflow_id"] = source_wf.id
            workload_metadata["eyvan.inference_workflow_version"] = str(source_rev.version)
        if saved_workflow_id is not None and launch_id is not None:
            workload_metadata["eyvan.workflow_id"] = saved_workflow_id
            workload_metadata["eyvan.workflow_version"] = "1"
            workload_metadata["eyvan.workflow_launch_id"] = launch_id

        workload, workload_replayed = await self.submit_pool_workload(
            principal,
            fleet_name=effective_fleet,
            node_type=effective_shape,
            org_id=target_org,
            project_id=target_project,
            command=rendered["command"].strip(),
            pods=effective_pods,
            zone=effective_zone,
            name=effective_name,
            environment=merged_env,
            secret_mounts=effective_secret_mounts,
            metadata=workload_metadata,
            max_retries=effective_hardware.max_retries,
            max_failure_retries=effective_hardware.max_failure_retries,
            max_preemption_retries=effective_hardware.max_preemption_retries,
            workspace=resolved_runtime.workspace,
            checkpointable=effective_hardware.checkpointable,
            checkpoint_hook=effective_hardware.checkpoint_hook,
            checkpoint_output_uri=effective_hardware.checkpoint_output_uri,
            priority_band=effective_priority,
            checkpoint_grace_seconds=effective_hardware.checkpoint_grace_seconds,
            reclaim_policy=effective_hardware.reclaim_policy,
            estimated_duration_seconds=effective_duration,
            named_assets=effective_hardware.named_assets,
            dependencies=tuple(rendered["dependencies"]),
            tpu_chips=effective_tpu_chips,
            setup=rendered["setup"],
            cross_region_transfer_policy=effective_hardware.cross_region_transfer_policy,
            idempotency_key=pool_idem_key,
        )

        now = utcnow()
        saved_workflow: WorkflowRecord | None = None
        saved_launch: WorkflowLaunchRecord | None = None
        async with self.repository.transaction() as tx:
            if save_as_workflow and saved_workflow_id is not None and launch_id is not None:
                existing_wf = await tx.get_workflow(saved_workflow_id)
                existing_launch = await tx.get_workflow_launch_by_workload(workload.id)
                if existing_wf is not None and existing_launch is not None:
                    saved_workflow = existing_wf
                    saved_launch = existing_launch
                    workload_replayed = True
                else:
                    _, actions, model_name = extract_workflow_metadata(normalized_eval_config)
                    wf_tags = normalize_tags(["eval", *normalized_tags])
                    saved_labels: dict[str, str] = {"eyvan.eval_kickoff": "true"}
                    if source_wf is not None:
                        saved_labels["eyvan.inference_workflow_id"] = source_wf.id
                    content_sha = compute_revision_content_sha256(
                        elarge_config=normalized_eval_config,
                        runtime=resolved_runtime,
                        hardware=effective_hardware,
                        tracking=effective_tracking,
                        environment=effective_environment,
                        secret_mounts=effective_secret_mounts,
                        labels=saved_labels,
                    )
                    description = (
                        f"Evaluation kickoff ({', '.join(normalized_benchmarks[:4])}"
                        f"{'...' if len(normalized_benchmarks) > 4 else ''})"
                    )
                    if source_wf is not None:
                        description = f"{description} from inference workflow {source_wf.name}"
                    try:
                        saved_workflow = WorkflowRecord(
                            id=saved_workflow_id,
                            org_id=target_org,
                            project_id=target_project,
                            owner=principal.subject,
                            name=effective_name[:160],
                            description=description[:4000],
                            mode=EasyDeLWorkflowMode.EVAL,
                            trainer_type=None,
                            actions=actions or ("eval",),
                            model_name=model_name,
                            tags=wf_tags,
                            visibility=effective_visibility,
                            shared_with=(),
                            latest_version=1,
                            launch_count=1,
                            fork_count=0,
                            last_launched_at=now,
                            last_workload_id=workload.id,
                            created_at=now,
                            updated_at=now,
                        )
                        saved_revision = WorkflowRevisionRecord(
                            workflow_id=saved_workflow_id,
                            version=1,
                            author=principal.subject,
                            change_note="Created from evaluation kickoff",
                            elarge_config=normalized_eval_config,
                            elarge_yaml_raw=canonical_yaml,
                            runtime=resolved_runtime,
                            hardware=effective_hardware,
                            tracking=effective_tracking,
                            environment=dict(effective_environment),
                            secret_mounts=dict(effective_secret_mounts),
                            labels=saved_labels,
                            content_sha256=content_sha,
                            created_at=now,
                        )
                        saved_launch = WorkflowLaunchRecord(
                            id=launch_id,
                            workflow_id=saved_workflow_id,
                            workflow_version=1,
                            org_id=target_org,
                            project_id=target_project,
                            launched_by=principal.subject,
                            workload_id=workload.id,
                            fleet=effective_fleet,
                            shape=effective_shape,
                            pods=effective_pods,
                            zone=effective_zone,
                            resolved_commit=resolved_runtime.resolved_commit,
                            experiment_id=effective_experiment_id,
                            overrides_summary={"benchmarks": list(normalized_benchmarks)},
                            created_at=now,
                        )
                    except (ValidationError, ValueError) as exc:
                        raise InputError(f"invalid evaluation workflow: {brief_validation_error(exc)}") from exc

                    await tx.put_workflow(saved_workflow)
                    await tx.put_workflow_revision(saved_revision)
                    await tx.put_workflow_launch(saved_launch)
                    await tx.append_event(
                        workflow_audit_event(
                            actor=principal.subject,
                            workflow=saved_workflow,
                            action="workflow.created",
                            payload={
                                "version": 1,
                                "mode": saved_workflow.mode.value,
                                "benchmarks": list(normalized_benchmarks),
                            },
                        )
                    )
                    await tx.append_event(
                        workflow_audit_event(
                            actor=principal.subject,
                            workflow=saved_workflow,
                            action="workflow.launched",
                            payload={
                                "launch_id": saved_launch.id,
                                "workload_id": workload.id,
                                "version": 1,
                                "fleet": effective_fleet,
                                "shape": effective_shape,
                                "pods": effective_pods,
                            },
                        )
                    )

            if explicit_key is not None:
                await tx.put_idempotency(
                    IdempotencyRecord(
                        scope=scope,
                        operation="evaluation.kickoff",
                        key=explicit_key,
                        fingerprint=kickoff_fingerprint,
                        resource_type="evaluation_kickoff",
                        resource_id=workload.id,
                    )
                )

            if not workload_replayed:
                await tx.append_event(
                    evaluation_audit_event(
                        actor=principal.subject,
                        org_id=target_org,
                        project_id=target_project,
                        workload_id=workload.id,
                        action="evaluation.launched",
                        payload={
                            "workload_id": workload.id,
                            "workflow_id": saved_workflow.id if saved_workflow is not None else None,
                            "inference_workflow_id": source_wf.id if source_wf is not None else None,
                            "live_endpoint_url": live_openai_url,
                            "benchmarks": list(normalized_benchmarks),
                            "fleet": effective_fleet,
                            "shape": effective_shape,
                            "pods": effective_pods,
                        },
                    )
                )

        return (
            workload,
            saved_workflow,
            saved_launch,
            normalized_eval_config,
            list(normalized_benchmarks),
            workload_replayed,
        )

    async def list_evaluation_runs(
        self,
        principal: Principal,
        *,
        org_id: str,
        project_id: str,
        limit: int = 50,
    ) -> tuple[list[EvaluationRunRow], int]:
        """List evaluation workloads in ``(org_id, project_id)`` ordered newest-first."""

        self.authorizer.require(principal, Permission.READ, org_id=org_id, project_id=project_id)
        if limit < 1 or limit > 200:
            raise InputError("limit must be between 1 and 200")

        now = utcnow()
        async with read_view(self.repository) as tx:
            workloads: list[WorkloadRecord] = await tx.list_workloads(org_id=org_id, project_id=project_id)
            workloads.sort(key=lambda w: (aware_utc(w.created_at), w.id), reverse=True)

            workflows_cache: dict[str, WorkflowRecord | None] = {}
            pools_cache: dict[str, CapacityPoolRecord | None] = {}

            async def _get_workflow_cached(wf_id: str) -> WorkflowRecord | None:
                if wf_id not in workflows_cache:
                    workflows_cache[wf_id] = await tx.get_workflow(wf_id)
                return workflows_cache[wf_id]

            async def _get_pool_cached(pool_id: str) -> CapacityPoolRecord | None:
                if pool_id not in pools_cache:
                    pools_cache[pool_id] = await tx.get_capacity_pool(pool_id)
                return pools_cache[pool_id]

            matched: list[tuple[WorkloadRecord, WorkflowRecord | None]] = []
            for workload in workloads:
                meta = workload.spec.metadata
                linked_wf_id = meta.get("eyvan.workflow_id")
                linked_wf = await _get_workflow_cached(linked_wf_id) if linked_wf_id else None
                is_eval = (
                    meta.get("eyvan.eval_kickoff") == "true"
                    or meta.get("eyvan.workflow_mode") == EasyDeLWorkflowMode.EVAL.value
                    or (
                        linked_wf is not None
                        and (linked_wf.mode is EasyDeLWorkflowMode.EVAL or "eval" in linked_wf.actions)
                    )
                )
                if is_eval:
                    matched.append((workload, linked_wf))

            total = len(matched)
            rows: list[EvaluationRunRow] = []
            for workload, linked_wf in matched[:limit]:
                meta = workload.spec.metadata
                leases = await tx.list_leases(workload_id=workload.id)
                state, spend_usd, duration_seconds, _ = compute_workload_telemetry(workload, leases, now=now)

                launch = await tx.get_workflow_launch_by_workload(workload.id)
                fleet: str | None = launch.fleet if launch is not None else None
                shape: str | None = launch.shape if launch is not None else None
                pods = launch.pods if launch is not None else workload.spec.worker_count

                if fleet is None or shape is None:
                    pool_id = meta.get("eyvan_pool")
                    if pool_id:
                        pool = await _get_pool_cached(pool_id)
                        if pool is not None:
                            if fleet is None:
                                fleet = pool.fleet_name
                            if shape is None:
                                shape = pool.node_type
                if shape is None:
                    shape = workload.spec.accelerator_type

                inf_wf_id = meta.get("eyvan.inference_workflow_id") or None
                inf_wf_name: str | None = None
                if inf_wf_id is not None:
                    inf_wf = await _get_workflow_cached(inf_wf_id)
                    if inf_wf is not None and can_view_workflow(self.authorizer, principal, inf_wf):
                        inf_wf_name = inf_wf.name

                raw_benchmarks = meta.get("eyvan.eval_benchmarks")
                benchmarks: tuple[str, ...] = ()
                if raw_benchmarks:
                    benchmarks = tuple(item.strip() for item in raw_benchmarks.split(",") if item.strip())
                if (
                    not benchmarks
                    and linked_wf is not None
                    and can_view_workflow(self.authorizer, principal, linked_wf)
                ):
                    raw_ver = meta.get("eyvan.workflow_version")
                    ver_num = int(raw_ver) if raw_ver and raw_ver.isdigit() else linked_wf.latest_version
                    rev = await tx.get_workflow_revision(linked_wf.id, ver_num)
                    if rev is not None:
                        benchmarks = extract_eval_benchmarks_from_config(rev.elarge_config)

                rows.append(
                    EvaluationRunRow(
                        workload_id=workload.id,
                        org_id=workload.org_id,
                        project_id=workload.project_id,
                        name=workload.spec.name,
                        state=state,
                        submitted_by=workload.created_by,
                        fleet=fleet,
                        shape=shape,
                        pods=pods,
                        created_at=workload.created_at,
                        spend_usd=spend_usd,
                        duration_seconds=duration_seconds,
                        inference_workflow_id=inf_wf_id,
                        inference_workflow_name=inf_wf_name,
                        workflow_id=meta.get("eyvan.workflow_id") or None,
                        benchmarks=benchmarks,
                    )
                )
            return rows, total


__all__ = (
    "WorkflowDetailView",
    "WorkflowsMixin",
)
