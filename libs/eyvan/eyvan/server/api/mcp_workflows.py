# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scoped MCP views of saved EasyDeL workflows and evaluation runs."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from eyvan.assistant_knowledge.security import scan_custom_setup_script_secrets, scan_elarge_config_secrets
from eyvan.domain.precision import PrecisionTarget
from eyvan.records import (
    TRAINING_EVALUATION_OPERATION,
    CrossRegionTransferPolicy,
    EasyDeLRuntimeSpec,
    EasyDeLWorkflowMode,
    Permission,
    Principal,
    strictest_cross_region_transfer_policy,
    validate_secret_mount_contract,
)
from eyvan.secrets import validate_secret_reference
from eyvan.server.api._http import finite_number, model_fields
from eyvan.server.api.mcp_benchmarks import validate_benchmarks
from eyvan.server.api.mcp_results import fits_result, workload_lookup
from eyvan.server.api.mcp_routes import _RUN_ID, McpScope, McpToolError, _Obj, _opt_str
from eyvan.server.api.mcp_tracking import _safe
from eyvan.server.api.workflow_routes import EvalKickoffRequest, WorkflowLaunchRequest, evaluation_detail
from eyvan.server.service import _workflow_helpers as workflows
from eyvan.server.service._control_plane.shared import storage_scope
from eyvan.track._format import FINISH_STATUSES

if TYPE_CHECKING:
    from eyvan.records import WorkflowRecord, WorkflowRevisionRecord
    from eyvan.server.service import ControlPlaneService

_INLINE_CREDENTIAL = re.compile(r"(?i)\bbearer\s+\S|(?:api[_-]?key|password|token|secret)\s*[:=]\s*\S")


def _scope(svc: ControlPlaneService, p: Principal, sc: McpScope, permission: Permission) -> dict[str, str]:
    org, project = sc.require()
    svc.authorizer.require(p, permission, org_id=org, project_id=project)
    return {"org_id": org, "project_id": project}


def _confirmed_key(args: _Obj) -> str:
    if args.get("confirm") is not True:
        raise McpToolError("Explicit confirm=true is required", status=400)
    key = _opt_str(args, "idempotency_key", req=True)
    if (
        not key
        or not key.isascii()
        or not key.isprintable()
        or _INLINE_CREDENTIAL.search(key)
        or scan_custom_setup_script_secrets(key)
    ):
        raise McpToolError("Use a non-secret printable ASCII idempotency_key", status=400)
    return key


def _body(args: _Obj, field: str, scope: dict[str, str]) -> _Obj:
    raw = args.get(field, {} if field == "overrides" else None)
    if not isinstance(raw, dict):
        raise McpToolError(f"{field} must be an object", status=400)
    if any(raw.get(k, v) != v for k, v in scope.items()):
        raise McpToolError(f"{field} must match the selected org_id and project_id", status=400)
    # Mount keys may be named HF_TOKEN etc.; validate their references separately.
    inputs = dict(raw)
    mounts = inputs.pop("secret_mounts_override", None)
    if mounts is not None:
        if not isinstance(mounts, dict) or not all(isinstance(v, str) for v in mounts.values()):
            raise McpToolError("secret_mounts_override must map names to secret references", status=400)
        try:
            validate_secret_mount_contract({}, mounts)
        except ValueError:
            raise McpToolError("Use valid secret mount references, never inline credentials", status=400) from None
    text = json.dumps(inputs, allow_nan=False)
    if scan_elarge_config_secrets(inputs) or scan_custom_setup_script_secrets(text) or _INLINE_CREDENTIAL.search(text):
        raise McpToolError("Inline credentials are not allowed; use secret references", status=400)
    return {**raw, **scope}


# Tracker keys are untrusted even when the value is numeric. Project the
# benchmark runners' scalar vocabulary, in a stable order across all tasks.
_EVAL_PROGRESS = ("score", "completed", "total", "progress_pct", "tok_per_s", "elapsed_s")
_EVAL_METRICS = _EVAL_PROGRESS + tuple(
    (
        "avg_at_k pass_at_k maj_at_k pass_given_stop pass_rate acc acc_norm exact_match inst_level_strict_acc "
        "acc_stderr acc_norm_stderr exact_match_stderr agg_tok_per_s trunc_pct error_pct stopped_samples "
        "truncated_samples error_samples total_samples total_output_tokens num_items k max_tokens temperature top_p "
        "total_trials passed failed errors pass_pct avg_partial"
    ).split()
)


def _evaluation_projection(result: _Obj) -> _Obj:
    # Legacy detail can infer task names from the tracker, not just the workload.
    tasks = [task for task in result["benchmarks"] if _safe(task, _RUN_ID)]
    live = result["live_metrics"]
    metrics = {}
    for task in tasks:
        if not isinstance(row := live.get(task), dict):
            continue
        values = {key: row[key] for key in _EVAL_METRICS if finite_number(row.get(key)) is not None}
        if values:
            metrics[task] = values
        if len(values) != len(row):
            result["truncated"] = True
    if len(tasks) != len(result["benchmarks"]):
        result["truncated"] = True
    result["benchmarks"] = tasks
    result["missing_benchmarks"] = [task for task in tasks if "score" not in metrics.get(task, {})]
    result["live_metrics"] = metrics
    if fits_result(result):
        return result

    # Budget complete task sets, never a prefix that hides later scores.
    result["truncated"] = True
    for keys in (_EVAL_PROGRESS, ("score",)):
        result["live_metrics"] = {
            task: values for task, row in metrics.items() if (values := {k: row[k] for k in keys if k in row})
        }
        if fits_result(result):
            return result

    for field in ("name", "submitted_by", "fleet", "shape", "pods", "created_at"):
        result.pop(field, None)
    if fits_result(result):
        return result

    # Max-length task IDs may not fit twice. Every ID is still represented
    # exactly once in either live_metrics or missing_benchmarks.
    del result["benchmarks"]
    result["omitted"] = ["benchmarks"]
    if not fits_result(result):
        raise McpToolError("Evaluation summary exceeds the MCP limit; use the REST API.", status=413)
    return result


async def get_evaluation(svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> _Obj:
    scope = _scope(svc, p, sc, Permission.READ)
    wid = _opt_str(args, "workload_id", 96, req=True)
    assert wid is not None
    if sc.app is None or sc.settings is None:
        raise McpToolError("Evaluation tracking requires the MCP HTTP endpoint", status=503)
    result = await evaluation_detail(
        sc.app,
        sc.settings,
        svc,
        getattr(sc.app.state, "collaboration_store", None),
        principal=p,
        workload_id=wid,
        **scope,
    )
    fields = (
        "workload_id name state submitted_by fleet shape pods spend_usd duration_seconds created_at "
        "inference_workflow_id inference_version generation workflow_id launch_id tracker benchmarks live_metrics"
    ).split()
    rid = _safe(result.get("tracker_run_id"), _RUN_ID)
    status = result.get("tracker_run_status")
    result = {key: result[key] for key in fields if key in result}
    result["tracker_run_id"] = rid
    result["tracker_run_status"] = status if status in (*FINISH_STATUSES, "running", "unknown") else None
    if rid:
        result["next_action"] = {"tool": "get_run_metrics", "arguments": {**scope, "run_id": rid}}
    else:
        result["next_action"] = {"tool": "diagnose_workload", "arguments": {**scope, "workload_id": wid}}
    return _evaluation_projection(result)


def _has_live_target(value: object) -> bool:
    if isinstance(value, dict):
        return bool(value.keys() & {"openai_url", "anthropic_url"}) or any(map(_has_live_target, value.values()))
    return isinstance(value, (tuple, list)) and any(map(_has_live_target, value))


async def _launch_plan(
    svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj, *, launch: bool
) -> tuple[WorkflowRecord, WorkflowRevisionRecord, workflows.LaunchPlan, _Obj]:
    scope = _scope(svc, p, sc, Permission.SUBMIT if launch else Permission.READ)
    wid = _opt_str(args, "workflow_id", 32, req=True)
    assert wid is not None
    raw = _body(args, "overrides", scope)
    if "version" in raw:
        raise McpToolError("Version cannot be overridden; use the top-level revision from preview_workflow", status=400)
    revision = args.get("revision")
    if launch and (type(revision) is not int or revision < 1):
        raise McpToolError("Use the positive integer revision returned by preview_workflow", status=400)
    body = WorkflowLaunchRequest.model_validate(raw)
    view = await svc.get_workflow_detail(p, wid, **scope, recent_launches_limit=0)
    wf, rev = view.workflow, view.latest_revision
    if launch and revision < rev.version:
        wf, rev = await svc.get_workflow_revision(p, wid, revision, **scope)
    if wf.archived or (launch and revision != rev.version):
        raise McpToolError("Workflow is archived or its revision is unavailable; preview again", status=409)
    kw = model_fields(body)
    kw["version"] = rev.version  # Never let the service re-select latest after the check.
    plan = workflows.prepare_launch_plan(wf, rev, p.subject, storage_scope(**scope), None, kw)
    # Check both the saved source (whose mounts are inherited) and the
    # effective configuration after dotted overrides, including mixed actions.
    if _has_live_target(rev.elarge_config) or _has_live_target(plan.config):
        raise McpToolError("Use preview_evaluation and start_evaluation for approved live destinations", status=400)
    for doc in (plan.config, workflows.unwrap_elarge_config(plan.config)):
        actions = {a.lower().replace("-", "_") for a in workflows.extract_action_names(doc)}
        if wf.mode == EasyDeLWorkflowMode.SERVE or actions & {"serve", "serve_replica", "server", "deploy"}:
            raise McpToolError("Deployment and serving workflows cannot be launched through this tool", status=400)
    return wf, rev, plan, kw


async def preview_workflow(svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> _Obj:
    wf, rev, plan, _ = await _launch_plan(svc, p, sc, args, launch=False)
    hardware = plan.hw.model_dump(mode="json", exclude_none=True)
    validation = await svc.validate_easydel_workflow(
        p,
        org_id=wf.org_id,
        project_id=wf.project_id,
        elarge_config=plan.config,
        hardware=hardware,
        runtime=plan.rt.model_dump(mode="json"),
        environment=plan.env,
        secret_mounts=plan.secrets,
    )
    if not validation["valid"]:
        raise McpToolError(workflows.format_validation_failure(validation), status=400)
    trainer, actions, model = workflows.extract_workflow_metadata(plan.config)
    return {
        "workflow_id": wf.id,
        "revision": rev.version,
        "name": plan.name,
        "mode": wf.mode.value,
        "model": model,
        "trainer": trainer,
        "actions": actions,
        "hardware": {k: hardware[k] for k in ("fleet", "shape", "pods", "zone", "tpu_chips") if k in hardware},
        "estimated_duration_seconds": plan.hw.estimated_duration_seconds,
        "priority_band": plan.hw.priority_band.value,
        "warnings": validation["warnings"],
        "next": "Pass this revision and the same overrides to launch_workflow.",
    }


async def launch_workflow(svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> _Obj:
    key = _confirmed_key(args)
    wf, _, _, kw = await _launch_plan(svc, p, sc, args, launch=True)
    launch, wl, replayed = await svc.launch_workflow(p, wf.id, **kw, idempotency_key=key, require_latest=True)
    return {
        "workflow_id": launch.workflow_id,
        "revision": launch.workflow_version,
        "launch_id": launch.id,
        "workload_id": wl.id,
        "state": wl.state.value,
        "idempotency_key": key,
        "replayed": replayed,
        "next_action": workload_lookup(wl.id),
    }


def _evaluation_request(scope: dict[str, str], args: _Obj) -> EvalKickoffRequest:
    raw = _body(args, "spec", scope)
    if "inference_version" in raw and type(raw["inference_version"]) is not int:
        raise McpToolError("inference_version must be an integer", status=400)
    body = EvalKickoffRequest.model_validate(raw)
    if bool(body.inference_workflow_id) == bool(body.live_endpoint):
        raise McpToolError("Choose one inference workflow or one live endpoint", status=400)
    if body.runtime and body.runtime.get("custom_setup_script"):
        raise McpToolError("Use a saved workflow rather than submitting inline setup scripts", status=400)
    if live := body.live_endpoint:
        ref = live.api_key_secret_mount
        if not ref:
            raise McpToolError("Live evaluation requires a secret reference", status=400)
        try:
            validate_secret_reference(ref)
        except ValueError:
            raise McpToolError("Use a secret reference URI", status=400) from None
        for url in (live.openai_url, live.anthropic_url):
            if url is None:
                continue
            normalized = workflows.validate_live_endpoint_url(url, "live_endpoint")
            if urlsplit(url).scheme != "https" or any(char in url for char in "?#\\") or normalized != url:
                raise McpToolError("Use an exact HTTPS endpoint without queries or fragments", status=400)
        runtime = EasyDeLRuntimeSpec(install_mode="preinstalled")
        if body.secret_mounts_override or (
            body.runtime is not None and EasyDeLRuntimeSpec.model_validate(body.runtime) != runtime
        ):
            raise McpToolError("Live evaluation uses the preinstalled runtime without additional mounts", status=400)
        body = body.model_copy(update={"runtime": runtime.model_dump(mode="json")})
    return body


async def preview_evaluation(svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> _Obj:
    scope = _scope(svc, p, sc, Permission.SUBMIT)
    svc.authorizer.require(p, Permission.READ, **scope)
    body = _evaluation_request(scope, args)
    validate_benchmarks(body.benchmarks)
    profile = PrecisionTarget.model_validate(args["precision"]) if "precision" in args else None
    return await evaluation_preflight(svc, p, body, require_approved_endpoint=True, profile=profile)


async def evaluation_preflight(
    svc: ControlPlaneService,
    p: Principal,
    body: EvalKickoffRequest,
    *,
    require_approved_endpoint: bool,
    profile: PrecisionTarget | None = None,
) -> _Obj:
    """Render locally and screen the effective pool request without admission, for both REST and MCP."""
    from eyvan.server.api.mcp_workloads import preflight_workload

    sc = McpScope(body.org_id, body.project_id)
    scope = _scope(svc, p, sc, Permission.SUBMIT)
    svc.authorizer.require(p, Permission.READ, **scope)
    prepared = await svc._prepare_evaluation(p, body.model_dump(), require_latest=True, preview=True)
    plan = prepared.launch
    handoff = await svc._validate_evaluation_dependencies(
        prepared, preview=True, require_approved_endpoint=require_approved_endpoint
    )
    hosts = svc._allowed_git_hosts()
    config, _ = workflows.validate_workflow_doc(plan.config, plan.rt, plan.hw, plan.env, plan.secrets, hosts)
    inputs = workflows.build_pool_submit_kwargs(plan, config, plan.rt, hosts, "evaluation preview")
    inputs.pop("idempotency_key")
    spec = await svc.preview_pool_workload(p, handoff=handoff, **inputs)
    operation = TRAINING_EVALUATION_OPERATION if handoff else "workload.submit_pool"
    screening: _Obj = {"spec": spec}
    if profile is not None:
        model = plan.config["model"]
        loader = plan.config.get("loader", {})
        if (
            body.live_endpoint is not None
            or profile.trainer != "inference"
            or profile.mode != "standard"
            or profile.model != model.get("name_or_path")
            or model.get("revision") not in (None, profile.model_revision)
            or plan.rt.resolved_commit not in (None, profile.runtime_revision)
            or loader.get("param_dtype") not in (None, profile.weight_dtype)
            or loader.get("dtype") not in (None, profile.activation_dtype)
        ):
            raise McpToolError("Precision profile does not match the saved inference target", status=400)
        screening["precision"] = profile
    report = await preflight_workload(svc, p, sc, screening, operation=operation)
    estimate = report["estimate"]
    quotes = estimate["candidates"]
    uncertainties = report["uncertainties"]
    cost = None
    if quotes and not estimate["truncated"] and all(row["price_source"] for row in quotes):
        cost = max(row["estimated_cost"] for row in quotes)
    else:
        uncertainties.append("unknown_price")
    if plan.rt.install_mode != "preinstalled" and not plan.rt.resolved_commit:
        uncertainties.append("runtime_revision_unresolved")
    if spec.setup is not None:
        uncertainties.append("setup_deadline_not_enforced")
    async with svc._read_session() as tx:
        policy = await tx.get_policy(*sc.require())
    transfer = strictest_cross_region_transfer_policy(
        policy.cross_region_transfer_policy if policy else CrossRegionTransferPolicy.ALLOW,
        spec.cross_region_transfer_policy,
    )
    if transfer is CrossRegionTransferPolicy.BAN:
        uncertainties.append("region_check_at_dispatch")
    # Ordinary jobs have independent retry counters. Verified handoffs share
    # one publisher-approved ceiling across loss causes and disallow failure retries.
    retries = spec.max_retries
    if handoff is None:
        retries += spec.max_failure_retries + spec.max_preemption_retries
    target = "training_output" if handoff else "live_endpoint" if body.live_endpoint else "workflow"
    return {
        "submitted": False,
        "target": target,
        "inference_workflow_id": body.inference_workflow_id,
        "inference_version": prepared.revision.version if prepared.revision else None,
        "benchmarks": list(plan.benchmarks),
        "hardware": plan.hw.model_dump(mode="json", include={"fleet", "shape", "pods", "zone"}),
        "eligibility": report["eligibility"],
        "locality": {**report["locality"], "cross_region_transfer_policy": transfer.value},
        "precision_status": "unverified",
        "profile_evidence": report.get("precision"),
        "estimated_duration_seconds": spec.estimated_duration_seconds,
        "configured_setup_timeout_seconds": plan.rt.setup_timeout_seconds if spec.setup is not None else None,
        "setup_timeout_seconds": None,
        "execution_timeout_seconds": None,
        "max_retries": retries,
        "retry_budget": "shared" if handoff else "independent",
        "estimated_cost": cost,
        "estimated_cost_with_retries": cost * (1 + retries) if cost is not None else None,
        "cost_basis": "Highest matching declared rate in USD; duration is an estimate, not a timeout or reservation.",
        "budget_blocked": any(row["budget_blocked"] for row in quotes) if cost is not None else None,
        "cleanup": "Release evaluation workers on settlement. Retain the source, external endpoints and results.",
        "uncertainties": uncertainties,
    }


async def start_evaluation(svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> _Obj:
    key = _confirmed_key(args)
    scope = _scope(svc, p, sc, Permission.SUBMIT)
    body = _evaluation_request(scope, args)
    kw = body.model_dump(exclude_none=True)
    wl, wf, launch, _, benchmarks, replayed = await svc.kickoff_evaluation(
        p,
        **kw,
        idempotency_key=key,
        require_latest=True,
        require_approved_endpoint=True,
        validate_admission=lambda: validate_benchmarks(body.benchmarks),
    )
    version = wl.spec.metadata.get("eyvan.inference_workflow_version")
    return {
        "workload_id": wl.id,
        "state": wl.state.value,
        "inference_workflow_id": wl.spec.metadata.get("eyvan.inference_workflow_id"),
        "inference_version": int(version) if version else None,
        "workflow_id": wf.id if wf else None,
        "launch_id": launch.id if launch else None,
        "benchmarks": benchmarks,
        "idempotency_key": key,
        "replayed": replayed,
        "next_action": {"tool": "get_evaluation", "arguments": {**scope, "workload_id": wl.id}},
    }
