# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""A completed training-output evaluation is evidence, never authority to deploy."""

import asyncio
import json

import pytest
from test_mcp_workflows import SCOPE, _tool
from test_train_eval_pipeline import _principal
from test_train_eval_pipeline import pipeline as pipeline

from eyvan import records as rec
from eyvan.identity.inference_keys import InferenceKeySealer
from eyvan.server.api.inference_schemas import DeploymentApprovalRequest


@pytest.fixture
def promotion(pipeline):
    client, svc, args, publish = pipeline
    svc.training_handoff_enabled = True
    svc.inference_sealer = InferenceKeySealer(b"test-only-evaluated-deployment-key")
    asyncio.run(publish())
    job = _tool(client, "start_evaluation", args)["workload_id"]
    spec = {
        "name": "Evaluated Spot deployment",
        "slug": "evaluated",
        "engine_spec": {"workflow_id": args["spec"]["inference_workflow_id"], "workflow_version": 1},
        "capacity_policy": {"fleet": "main", "shape": "v5p-16", "pods": 1},
        "autoscale_policy": {"min_replicas": 1, "target_replicas": 1, "max_replicas": 1},
        "max_hourly_cost": 20,
        "evaluation": {"workload_id": job, "generation": 1},
    }

    async def change(**updates):
        async with svc.repository.transaction() as tx:
            evaluation = await tx.get_workload(job)
            await tx.put_workload(evaluation.model_copy(update=updates))
            return evaluation

    return client, svc, spec, change


def _review(svc, spec):
    actor = _principal()
    body = DeploymentApprovalRequest.model_validate({**SCOPE, **spec, "expected_subject": actor.subject})
    decision = asyncio.run(svc.approve_inference_deployment(actor, body, credential_grants=actor.grants))
    return {"approval_id": decision["approval_id"], "spec": spec, "idempotency_key": "reviewed-promotion"}


def test_exact_evidence_is_separately_approved_consumed_and_replayed(promotion):
    client, svc, spec, change = promotion
    pin = spec["evaluation"]
    _tool(client, "preview_deployment", {"spec": spec}, error=409)  # admitted but incomplete
    asyncio.run(change(state=rec.WorkloadState.SUCCEEDED))
    detail = _tool(client, "get_evaluation", {"workload_id": pin["workload_id"]})
    assert detail["generation"] == pin["generation"] and detail["inference_version"] == 1
    preview = _tool(client, "preview_deployment", {"spec": spec})
    assert preview["evaluation"] == pin and preview["requires_dashboard_approval"] and not preview["submitted"]
    request = {"approval_id": "no-decision", "spec": spec, "idempotency_key": "no-decision"}
    _tool(client, "create_deployment", request, error=403)
    approved = _review(svc, spec)
    ordinary = {k: v for k, v in spec.items() if k != "evaluation"}
    _tool(client, "create_deployment", {**approved, "spec": ordinary}, error=409)
    original = asyncio.run(change(attempt=2))
    _tool(client, "create_deployment", approved, error=409)
    asyncio.run(change(attempt=original.attempt))
    result = _tool(client, "create_deployment", approved)
    assert result["evaluation"] == pin and not result["replayed"]
    assert "gs://" not in json.dumps([preview, result])
    svc.training_handoff_enabled = False
    assert _tool(client, "create_deployment", approved) == {**result, "replayed": True}

    async def audit():
        async with svc.repository.transaction() as tx:
            events = await tx.list_events(entity_id=result["deployment_id"], limit=50)
            (event,) = [row for row in events if row.action == "inference_deployment.approval_consumed"]
            assert event.payload["evaluation"] == pin

    asyncio.run(audit())


def test_only_scope_owned_sealed_training_evidence_can_be_reviewed(promotion):
    client, svc, spec, change = promotion
    asyncio.run(change(state=rec.WorkloadState.SUCCEEDED))
    original = asyncio.run(change())
    for key, wrong in (("org_id", "outside"), ("project_id", "another"), ("created_by", "alice")):
        asyncio.run(change(**{key: wrong}))
        _tool(client, "preview_deployment", {"spec": spec}, error=404)
        asyncio.run(change(**{key: getattr(original, key)}))
    for key, wrong in (("training_output", None), ("generation", 2), ("state", rec.WorkloadState.FAILED)):
        asyncio.run(change(**{key: wrong}))
        _tool(client, "preview_deployment", {"spec": spec}, error=409)
        asyncio.run(change(**{key: getattr(original, key)}))
    for field in ("eyvan.inference_workflow_id", "eyvan.inference_workflow_version"):
        metadata = {**original.spec.metadata, field: "different"}
        asyncio.run(change(spec=original.spec.model_copy(update={"metadata": metadata})))
        _tool(client, "preview_deployment", {"spec": spec}, error=409)
    asyncio.run(change(spec=original.spec, state=rec.WorkloadState.SUCCEEDED))
    svc.training_handoff_enabled = False
    _tool(client, "preview_deployment", {"spec": spec}, error=503)


def test_parent_change_after_approval_cannot_spend_the_decision(promotion):
    client, svc, spec, change = promotion
    row = asyncio.run(change(state=rec.WorkloadState.SUCCEEDED))
    approved = _review(svc, spec)

    async def replace_source():
        async with svc.repository.transaction() as tx:
            parent = await tx.get_workload(row.training_output.workload_id)
            await tx.put_workload(parent.model_copy(update={"checkpoint_uri": "gs://other/changed"}))

    asyncio.run(replace_source())
    _tool(client, "create_deployment", approved, error=409)
