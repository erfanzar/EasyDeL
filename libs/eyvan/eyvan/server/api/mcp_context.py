# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read-only MCP orientation. Configuration is not a live health or admission check."""

from __future__ import annotations

import typing as tp

from eyvan._internal.build_identity import build_identity
from eyvan.records import Permission, Principal
from eyvan.server.api.mcp_routes import TOOLS, McpScope, _Obj, _opt_str
from eyvan.server.api.tracking_proxy import require_project_member
from eyvan.server.local.daemon import LocalDaemonError
from eyvan.server.local.tracker import LocalTrackerError, read_tracker_record
from eyvan.server.service._workflow_helpers import has_any_active_permission
from eyvan.server.service.errors import AuthorizationError, NotFoundError

if tp.TYPE_CHECKING:
    from eyvan.server.service import ControlPlaneService

_CHOOSE = "Pass org_id and project_id together to select one scope."
_SIGN_IN = "Sign in with the intended account or request a grant from an administrator."
_MAX_CANDIDATES = 20  # Two escaped 128-character IDs per entry must fit the MCP result budget.


def _identifier(value: str) -> str | None:
    # OIDC subjects and development headers need not be team identifiers.
    if len(value) > 256 or not value.isprintable() or "://" in value or value.startswith("//"):
        return None
    return value


def _scope(org: str | None, project: str | None) -> _Obj | None:
    if not org or not project:
        return None
    return {"org_id": _identifier(org), "project_id": _identifier(project)}


def _tracker_configured(sc: McpScope) -> bool:
    if sc.settings and sc.settings.tracker_url:
        return True
    # Same fallback as the tracking tools, but never read a credential or contact the tracker.
    try:
        return read_tracker_record() is not None
    except (OSError, ValueError, LocalDaemonError, LocalTrackerError):
        return False


def _service(configured: bool, *, enabled: bool = True) -> _Obj:
    return {"configured": configured, "available": None if configured and enabled else False}


async def get_context(svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> _Obj:
    """Report only the caller's grants, local configuration and enabled tool families."""
    build = build_identity()
    scope = _scope(sc.org_id, sc.project_id)
    permissions = svc.authorizer.permissions(p, org_id=sc.org_id, project_id=sc.project_id)
    roles = {
        grant.role.value
        for grant in p.grants
        if grant.org_id in (None, sc.org_id) and grant.project_id in (None, sc.project_id)
    }
    tracker = _tracker_configured(sc)
    controller = bool(sc.settings and sc.settings.controller_enabled)
    providers = await svc.list_assistant_providers(p)
    provider_enabled = any(item.enabled for item in providers)
    families = {
        "context": "get_context",
        "workloads": "list_workloads",
        "inbox": "watch_workload",
        "capacity": "list_capacity",
        "easydel": "list_easydel_trainers",
        "workflows": "preview_workflow",
        "evaluations": "list_benchmarks",
        "operators": "fleet_health",
        "research": "list_research_plans",
        "storage": "get_storage_status",
        "api": "eyvan_api_operations",
    }
    hints = []
    if scope is None:
        hints.append(_CHOOSE)
    if not p.grants or (scope and not permissions):
        hints.append(_SIGN_IN)
    if tracker:
        families["tracking"] = "list_runs"
    else:
        hints.append("Ask the operator to configure a tracker or start one with `eyvan track up --local`.")
    if sc.team_mode:
        families["requests"] = "file_request"
    if not controller:
        hints.append("This API process has its controller disabled. Verify that a controller runs elsewhere.")
    if not provider_enabled:
        hints.append("Ask an administrator to enable a provider for the built-in assistant; MCP does not require one.")
    return {
        "actor": {"subject": _identifier(p.subject)},
        "scope": scope,
        "scope_candidates": [_scope(o, pr) for o, pr in sc.candidates[:_MAX_CANDIDATES]],
        "scope_candidates_truncated": len(sc.candidates) > _MAX_CANDIDATES,
        "roles": sorted(roles),
        "permissions": [perm.value for perm in permissions],
        "build": {"version": build.version, "source_digest": build.source_digest},
        "team_mode": sc.team_mode,
        "services": {
            "tracker": _service(tracker),
            "controller": _service(controller),
            "provider": {"kind": "assistant", **_service(bool(providers), enabled=provider_enabled)},
        },
        "enabled_families": sorted(family for family, name in families.items() if name in TOOLS),
        "setup_hints": hints,
    }


# Map actions to their service gates, never to roles. Unsupported policies stay unknown.
_WORKLOAD_READS = {
    "get_workload",
    "get_workload_logs",
    "explain_workload",
    "diagnose_workload",
    "recovery_status",
    "device_metrics",
}
_RECOVERY_WRITES = {"checkpoint_workload", "retry_workload"}
_TRACKING_MEMBERSHIP = {
    "list_runs",
    "get_run_metrics",
    "compare_runs",
    "experiment_summary",
    "run_manifest",
    "profile_summary",
}
_PROJECT_READS = {
    "list_watches",
    "list_alerts",
    "list_workloads",
    "get_quota",
    "queue_status",
    "list_benchmarks",
    "get_evaluation",
    "preview_workflow",
    "precision_capabilities",
    "explain_spend",
    "incident_timeline",
}
_SUBMIT = {
    "list_fleets",
    "list_capacity",
    "submit_workload",
    "propose_research_plan",
    "launch_workflow",
    "start_evaluation",
}
_ACTIONS: dict[str, tuple[Permission, ...]] = {
    **{perm.value: (perm,) for perm in Permission},
    **dict.fromkeys(_WORKLOAD_READS | _PROJECT_READS, (Permission.READ,)),
    **dict.fromkeys(_SUBMIT, (Permission.SUBMIT,)),
    **dict.fromkeys(
        ("preflight_workload", "suggest_configurations", "preview_evaluation", "preview_capacity_options"),
        (Permission.SUBMIT, Permission.READ),
    ),
    **dict.fromkeys(
        ("watch_workload", "unwatch_workload", "acknowledge_alert", "set_watch_delivery"),
        (Permission.READ, Permission.SUBMIT),
    ),
    **dict.fromkeys(_RECOVERY_WRITES | {"cancel_workload"}, (Permission.OPERATE,)),
    "list_capacity_pools": (Permission.MANAGE_FLEET,),
    "fleet_health": (Permission.MANAGE_FLEET,),
    "configure_storage": (Permission.MANAGE_FLEET,),
    "federation_status": (Permission.MANAGE_FLEET, Permission.READ),
}
_UNVERIFIED = "Check the target and scope, or sign in again."
_NO_TARGET = "Omit target for a permission-only check."


def _denied(permission: str, **fields: object) -> _Obj:
    return {
        **fields,
        "decision": "denied",
        "missing_permission": permission,
        "guidance": f"Request {permission.replace('_', ' ')} from an administrator or sign in with the right account.",
    }


async def _deployment_access(
    svc: ControlPlaneService, p: Principal, sc: McpScope, action: str, target: str | None
) -> _Obj:
    # Owners can be visible without project READ. Only the service can prove management.
    if target is None:
        return {"decision": "unknown", "guidance": "Pass the deployment ID as target to check its access policy."}
    try:
        detail = await svc.get_inference_deployment_detail(p, target, decisions_limit=0)
    except (AuthorizationError, NotFoundError):
        detail = None
    if detail is None or (detail.deployment.org_id, detail.deployment.project_id) != (sc.org_id, sc.project_id):
        return {"decision": "unknown", "guidance": _UNVERIFIED}
    if action == "preview_scale" and not detail.can_manage:
        return _denied("deployment_management")
    return {"decision": "allowed", "guidance": "Access to this read-only operation only. No scaling was attempted."}


async def explain_access(svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> _Obj:
    """Evaluate access only; never attempt the action or reveal an inaccessible target."""
    action = (_opt_str(args, "action", req=True) or "").lower()
    target = _opt_str(args, "target")
    if action in {"get_context", "explain_access", "get_storage_status"}:
        if target is not None:
            return {"decision": "unknown", "guidance": _NO_TARGET}
        return {"decision": "allowed", "guidance": "Authenticated callers do not need a selected project for this tool."}
    if action == "check_storage_region":
        if target is not None:
            return {"decision": "unknown", "guidance": _NO_TARGET}
        if not has_any_active_permission(svc.authorizer, p):
            return _denied("any_active_permission")
        return {
            "decision": "allowed",
            "guidance": "Any active Eyvan permission allows read-only GCS bucket locality checks.",
        }
    if action in {"preview_reclaim", "request_reclaim"}:
        if not sc.team_mode or not svc.governance_enabled:
            return {"decision": "denied", "guidance": "Ask an administrator about enabling team governance."}
        return {"decision": "unknown", "guidance": "Use preview_reclaim to check your team guarantee and eligibility."}
    if action in {"deployment_health", "preview_scale"}:
        if not sc.org_id or not sc.project_id:
            return {"decision": "unknown", "guidance": _CHOOSE}
        return await _deployment_access(svc, p, sc, action, target)
    if action in _TRACKING_MEMBERSHIP:
        if not sc.org_id or not sc.project_id:
            return {"decision": "unknown", "guidance": _CHOOSE}
        try:
            require_project_member(svc, p, org_id=sc.org_id, project_id=sc.project_id)
        except AuthorizationError:
            return _denied("project_membership")
        return {
            "decision": "allowed" if target is None else "unknown",
            "guidance": "Project membership only. The tool checks each run or experiment's visibility separately.",
        }
    required = _ACTIONS.get(action)
    if required is None:
        return {"decision": "unknown", "guidance": "Use a supported action or a permission from get_context."}
    requires_project = any(permission != Permission.MANAGE_FLEET for permission in required)
    scope = _scope(sc.org_id, sc.project_id) if requires_project else None
    result = {"scope": scope, "required_permissions": [perm.value for perm in required]}
    if requires_project and scope is None:
        return {**result, "decision": "unknown", "guidance": _CHOOSE}
    for permission in required:
        org, project = (None, None) if permission == Permission.MANAGE_FLEET else (sc.org_id, sc.project_id)
        if not svc.authorizer.allows(p, permission, org_id=org, project_id=project):
            return _denied(permission.value, **result)
    if target is not None:
        if action not in _WORKLOAD_READS | _RECOVERY_WRITES | {"cancel_workload", "watch_workload"}:
            return {**result, "decision": "unknown", "guidance": _NO_TARGET}
        # The service authorizes the actual row, not the scope supplied by the caller.
        try:
            workload = await svc.get_workload(p, target)
        except (AuthorizationError, NotFoundError):
            workload = None
        if not workload or (workload.org_id, workload.project_id) != (sc.org_id, sc.project_id):
            return {**result, "decision": "unknown", "guidance": _UNVERIFIED}
        if action == "device_metrics":
            return {
                **result,
                "decision": "allowed",
                "guidance": "Workload read access only. This does not verify attempt or archive availability.",
            }
    return {
        **result,
        "decision": "allowed",
        "guidance": "Permission check only. No guarantee of object access, service availability or admission.",
    }
