# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Serving projections and one-use, dashboard-approved creation. Never return credentials."""

from __future__ import annotations

import typing as tp

from eyvan import records as rec
from eyvan.server.api.inference_schemas import InferenceDeploymentCreateRequest, InferenceDeploymentScaleRequest
from eyvan.server.api.mcp_routes import McpScope, McpToolError, _Obj, _opt_str
from eyvan.server.service import errors
from eyvan.server.service._inference_helpers import compute_deployment_scale
from eyvan.server.service._inference_preview import ScaleScenario, serving_health, simulate_scale
from eyvan.server.service.deployment_review import DeploymentChange, DeploymentReview

if tp.TYPE_CHECKING:
    from eyvan.server.service import ControlPlaneService
    from eyvan.server.service._control_plane.inference import InferenceDeploymentDetailView


async def _detail(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj) -> InferenceDeploymentDetailView:
    deployment_id = _opt_str(args, "deployment_id", 64, req=True) or ""
    try:
        detail = await svc.get_inference_deployment_detail(p, deployment_id, decisions_limit=50)
    except errors.AuthorizationError:
        raise McpToolError("Deployment access denied", status=403) from None
    except errors.NotFoundError:
        raise McpToolError("Deployment not found", status=404) from None
    dep = detail.deployment
    if (sc.org_id, sc.project_id) not in ((None, None), (dep.org_id, dep.project_id)):
        raise McpToolError("Deployment not found", status=404)
    return detail


async def deployment_health(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj) -> _Obj:
    detail = await _detail(svc, p, sc, args)
    return serving_health(detail, rec.utcnow())


async def preview_scale(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj) -> _Obj:
    detail = await _detail(svc, p, sc, args)
    dep = detail.deployment
    if not detail.can_manage:
        raise McpToolError("Managing this deployment is not permitted", status=403)
    if dep.state is rec.InferenceDeploymentState.DELETING:
        raise McpToolError("Deployment is deleting", status=409)
    try:
        scenario = ScaleScenario.model_validate(args.get("scenario", {}))
        req = InferenceDeploymentScaleRequest.model_validate(
            {k: v for k, v in args.items() if k not in {"deployment_id", "scenario"}}, strict=True
        )
        auto, state, kind = compute_deployment_scale(dep, req.desired_replicas, req.min_replicas, req.max_replicas)
        auto = auto.model_copy(
            update=scenario.model_dump(include={"scale_up_cooldown_s", "scale_down_cooldown_s"}, exclude_none=True)
        )
    except (ValueError, errors.InputError):
        raise McpToolError("Invalid replica count, bounds or scale scenario", status=422) from None
    return {
        **simulate_scale(detail, auto, state, scenario, rec.utcnow()),
        "submitted": False,
        "placement_guaranteed": False,
        "current_state": dep.state.value,
        "current_replicas": dep.desired_replicas,
        "desired_replicas": req.desired_replicas,
        "min_replicas": auto.min_replicas,
        "max_replicas": auto.max_replicas,
        "projected_state": state.value,
        "decision": kind.value,
    }


async def _reviewed(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj, *, execute: bool) -> _Obj:
    org, project = sc.require()
    spec = args.get("spec")
    if not isinstance(spec, dict) or spec.keys() & {"org_id", "project_id"}:
        raise McpToolError("Supply the unscoped reviewed deployment spec", status=400)
    try:
        intent = DeploymentReview.model_validate(dict(spec, org_id=org, project_id=project))
        if not execute:
            return await svc.preview_reviewed_deployment(p, intent)
        key = _opt_str(args, "idempotency_key", req=True) or ""
        approval_id = _opt_str(args, "approval_id", 64, req=True) or ""
        dep, replayed = await svc.create_reviewed_deployment(
            p, intent, approval_id=approval_id, idempotency_key=key, credential_grants=sc.credential_grants or ()
        )
    except (ValueError, TypeError, errors.InputError):
        raise McpToolError("Invalid reviewed deployment configuration", status=422) from None
    except errors.NotFoundError:
        raise McpToolError("Deployment dependency unavailable", status=404) from None
    except errors.ConflictError:
        raise McpToolError(
            "Review stale, consumed or mismatched. Check deployment state and preview again.", status=409
        ) from None
    return {
        "deployment_id": dep.id,
        "state": dep.state.value,
        "revision": dep.revision,
        "deployment_endpoint_path": f"/inference/{dep.slug}/v1",
        **intent.evaluation_receipt(),
        "idempotency_key": key,
        "replayed": replayed,
        "next_action": "Check deployment_health; retrieve credentials only in the dashboard.",
    }


async def create_deployment(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj) -> _Obj:
    return await _reviewed(svc, p, sc, args, execute=True)


async def apply_deployment_change(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj) -> _Obj:
    org, project = sc.require()
    raw = args.get("change")
    if not isinstance(raw, dict) or raw.keys() & {"org_id", "project_id"}:
        raise McpToolError("Supply the unscoped reviewed deployment change", status=400)
    key = _opt_str(args, "idempotency_key", 200, req=True) or ""
    approval = _opt_str(args, "approval_id", 64, req=True) or ""
    try:
        change = DeploymentChange.model_validate(dict(raw, org_id=org, project_id=project))
    except ValueError:
        raise McpToolError("Invalid deployment change", status=422) from None
    receipt, replayed = await svc.apply_deployment_change(
        p, change, approval_id=approval, idempotency_key=key, credential_grants=sc.credential_grants or ()
    )
    if sc.request and not replayed and change.action in {"drain", "retire", "pause"}:
        sc.request.app.state.inference_router.invalidate_deployment(change.deployment_id)
    rollback = {
        "pause": "Review a resume to restore the previous desired count.",
        "resume": "Review a pause to stop new requests and drain.",
        "drain": "Drains cannot be reversed. The controller reconciles replacement capacity.",
        "scale": f"Review a scale to {receipt.previous_replicas} replicas.",
        "retire": None,
    }
    return {
        "deployment_id": change.deployment_id,
        "revision": change.revision,
        "action": change.action,
        "replica_id": change.replica_id,
        "state": receipt.state.value,
        "desired_replicas": receipt.desired_replicas,
        "replayed": replayed,
        "idempotency_key": key,
        "rollback": rollback[change.action],
        "next_action": "Retired."
        if change.action == "retire"
        else "Inspect deployment_health; reconciliation is asynchronous.",
    }


async def preview_deployment(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj) -> _Obj:
    org, project = sc.require()
    spec = args.get("spec")
    if not isinstance(spec, dict) or spec.keys() & {"org_id", "project_id", "api_key", "idempotency_key"}:
        raise McpToolError("Supply an unscoped deployment spec without credentials or idempotency keys", status=400)
    if "max_hourly_cost" in spec:
        return await _reviewed(svc, p, sc, args, execute=False)
    try:
        svc._auth(p, rec.Permission.SUBMIT, org, project)
        req = InferenceDeploymentCreateRequest.model_validate(dict(spec, org_id=org, project_id=project))
        if req.router_policy:
            rec.InferenceRouterPolicy.model_validate(req.router_policy)
        slug = req.slug.strip().lower()
        if not req.name.strip() or not rec._INFERENCE_SLUG.fullmatch(slug):
            raise McpToolError("Invalid deployment name or slug", status=422)
        async with svc._read_session() as tx:
            await svc._require_registered_scope(tx, org, project)
            existing = await tx.get_inference_deployment_by_slug(org, project, slug)
            if existing is not None and existing.state is not rec.InferenceDeploymentState.DELETED:
                raise McpToolError("Deployment slug unavailable", status=409)
            engine = await svc._hydrate_and_validate_engine_spec(
                tx, p, org, project, req.engine_spec, req.capacity_policy
            )
    except errors.AuthorizationError:
        raise McpToolError("Deployment submission not permitted", status=403) from None
    except errors.NotFoundError:
        raise McpToolError("Deployment dependency unavailable", status=404) from None
    except errors.ConflictError:
        raise McpToolError("Scope unavailable for deployment", status=409) from None
    except (ValueError, TypeError, errors.InputError):
        raise McpToolError("Invalid deployment configuration or policy", status=422) from None
    auto = req.autoscale_policy or rec.InferenceAutoscalePolicy()
    return {
        "submitted": False,
        "placement_guaranteed": False,
        "engine": engine.engine.value,
        "workflow_version": engine.workflow_version,
        "note": "This preview is a snapshot, not a reservation. Unpinned workflows may change before deployment.",
        "pods_per_replica": req.capacity_policy.pods,
        "desired_replicas": auto.target_replicas,
        "min_replicas": auto.min_replicas,
        "max_replicas": auto.max_replicas,
        "unchecked": ["credentials_and_sealing", "idempotency", "workload_admission", "quota", "capacity", "placement"],
    }
