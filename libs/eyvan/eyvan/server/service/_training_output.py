# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared checks for a successful training launch and its separately approved Spot evaluation.

Only a trusted publisher may seal a checkpoint tree and write the corresponding
``trained-<workload>-g<generation>`` result. Callable upload capabilities instead
name ``<workload>-g<generation>``. No worker progress field, tracker row, user
metadata or checkpoint location alone authorizes this transition. The service
keeps this path off until a deployment has qualified its publisher and storage.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from eyvan import records as rec
from eyvan.artifacts.managed import result_uri
from eyvan.server.service import _workflow_helpers as wh
from eyvan.server.service._control_plane import shared as s
from eyvan.server.service.authz import Authorizer

_Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_UNAVAILABLE = "Training output not found in this project"


def manifest_uri(approval: rec.TrainingOutputApproval) -> str:
    return result_uri(f"trained-{approval.workload_id}-g{approval.generation}")


class _EvaluationGrant(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)
    inference_workflow_id: str
    inference_version: int = Field(ge=1)
    benchmarks: tuple[str, ...] = Field(min_length=1, max_length=64)
    max_estimated_cost_usd: float = Field(gt=0)
    max_retries: int = Field(ge=0, le=10)
    expires_at_epoch_s: int = Field(gt=0, le=253402300799)


class _Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    version: Literal[2]
    org_id: str
    project_id: str
    owner: str
    workload_id: str
    launch_id: str
    generation: int
    attempt: int
    checkpoint_sha256: _Digest
    model_uri_sha256: _Digest
    evaluation: _EvaluationGrant


@dataclass(frozen=True, slots=True)
class TrainingHandoff:
    approval: rec.TrainingOutputApproval
    launch_id: str
    attempt: int
    model_uri: str
    artifact_generation: int
    object_version: str
    transport_key: str
    fingerprint: str

    @property
    def manifest_uri(self) -> str:
        return manifest_uri(self.approval)

    @property
    def verified_output(self) -> rec.VerifiedTrainingOutput:
        if not isinstance(self.approval, rec.VerifiedTrainingOutput):
            raise s.ConflictError("Training evaluation requires a verified publisher grant")
        return self.approval

    def verify_manifest(self, payload: bytes, plan: wh.LaunchPlan) -> TrainingHandoff:
        if hashlib.sha256(payload).hexdigest() != self.approval.manifest_sha256:
            raise s.ConflictError("Training output manifest changed")
        try:
            manifest = _Manifest.model_validate_json(payload)
        except ValidationError:
            raise s.ConflictError("Invalid training output manifest") from None
        if (manifest.org_id, manifest.project_id, manifest.owner) != (plan.org_id, plan.project_id, plan.subject):
            raise s.NotFoundError(_UNAVAILABLE)
        if (
            manifest.workload_id != self.approval.workload_id
            or manifest.launch_id != self.launch_id
            or manifest.generation != self.approval.generation
            or manifest.attempt != self.attempt
            or manifest.model_uri_sha256 != hashlib.sha256(self.model_uri.encode()).hexdigest()
            or not self.model_uri.endswith("/" + manifest.checkpoint_sha256)
        ):
            raise s.ConflictError("Training output does not match the reviewed attempt and inference model")
        grant = manifest.evaluation
        if (
            grant.inference_workflow_id != plan.wl_meta["eyvan.inference_workflow_id"]
            or str(grant.inference_version) != plan.wl_meta["eyvan.inference_workflow_version"]
            or grant.benchmarks != plan.benchmarks
            or grant.max_estimated_cost_usd != self.approval.max_estimated_cost_usd
            or grant.max_retries != self.approval.max_retries
        ):
            raise s.ConflictError("Evaluation does not match the publisher-approved revision, benchmarks or allowance")
        verified = rec.VerifiedTrainingOutput(**self.approval.model_dump(), expires_at_epoch_s=grant.expires_at_epoch_s)
        return replace(self, approval=verified)

    async def recheck(
        self, tx: s.RepositorySession, authorizer: Authorizer, actor: rec.Principal, org: str, project: str
    ) -> None:
        launch, artifact, attempt = await _source(tx, authorizer, actor, org, project, self.approval, self.model_uri)
        if (launch.id, attempt, artifact.record_generation, artifact.object_version) != (
            self.launch_id,
            self.attempt,
            self.artifact_generation,
            self.object_version,
        ):
            raise s.ConflictError("Training output changed during admission")

    async def record_launch(self, tx: s.RepositorySession, workload: rec.WorkloadRecord) -> None:
        await tx.append_event(
            s.build_audit_event(
                actor=workload.created_by,
                org_id=workload.org_id,
                project_id=workload.project_id,
                entity_type="workload",
                entity_id=workload.id,
                action="evaluation.launched",
                payload={
                    "workload_id": workload.id,
                    "training_launch_id": self.launch_id,
                    "training_workload_id": self.approval.workload_id,
                    "training_generation": self.approval.generation,
                    "training_attempt": self.attempt,
                    "manifest_sha256": self.approval.manifest_sha256,
                    "max_estimated_cost_usd": self.approval.max_estimated_cost_usd,
                    "max_retries": self.approval.max_retries,
                    "expires_at_epoch_s": self.verified_output.expires_at_epoch_s,
                    "inference_workflow_id": workload.spec.metadata["eyvan.inference_workflow_id"],
                    "benchmarks": workload.spec.metadata["eyvan.eval_benchmarks"].split(","),
                },
            )
        )

    def eligible_pools(
        self, pools: Sequence[rec.CapacityPoolRecord], budget: rec.BudgetRecord | None, pods: int, duration: int
    ) -> list[rec.CapacityPoolRecord]:
        cap = self.approval.max_estimated_cost_usd
        if budget is not None and budget.hard_limit:
            cap = min(cap, budget.limit - budget.spent)
        eligible = []
        for pool in pools:
            if pool.capacity_class is not rec.CapacityClass.SPOT:
                continue
            if s.accelerator_unit_price(pool.unit_prices, capacity=pool.capacity) is None:
                continue
            try:
                hourly = pool.make_cell(f"estimate-{pool.id}", worker_count=pods).hourly_cost()
            except ValueError:
                continue
            estimate = s.costing.cost_for_hours(hourly, (self.approval.max_retries + 1) * duration / 3600)
            if 0 < estimate <= cap:
                eligible.append(pool)
        if not eligible:
            raise s.ConflictError("No priced Spot pool fits the approved evaluation estimate and project budget")
        return eligible


async def _source(
    tx: s.RepositorySession,
    authorizer: Authorizer,
    actor: rec.Principal,
    org: str,
    project: str,
    approval: rec.TrainingOutputApproval,
    model_uri: str,
) -> tuple[rec.WorkflowLaunchRecord, rec.ManagedArtifactRecord, int]:
    authorizer.require(actor, rec.Permission.READ, org_id=org, project_id=project)
    parent = await tx.get_workload(approval.workload_id)
    if parent is None or (parent.org_id, parent.project_id, parent.created_by) != (org, project, actor.subject):
        raise s.NotFoundError(_UNAVAILABLE)
    if parent.state is not rec.WorkloadState.SUCCEEDED or parent.generation != approval.generation:
        raise s.ConflictError("Training must have succeeded in the approved generation")
    if parent.checkpoint_uri != model_uri:
        raise s.ConflictError("The inference model does not match the recorded training output")
    launch = await tx.get_workflow_launch_by_workload(parent.id)
    if launch is None or (launch.org_id, launch.project_id, launch.launched_by) != (org, project, actor.subject):
        raise s.NotFoundError(_UNAVAILABLE)
    wf = await tx.get_workflow(launch.workflow_id)
    if not wf or (wf.org_id, wf.project_id) != (org, project) or not wh.can_view_workflow(authorizer, actor, wf):
        raise s.NotFoundError(_UNAVAILABLE)
    rev = await tx.get_workflow_revision(launch.workflow_id, launch.workflow_version)
    if rev is None:
        raise s.NotFoundError(_UNAVAILABLE)
    overrides = launch.overrides_summary.get("config_overrides")
    recipe = wh.apply_dotted_config_overrides(rev.elarge_config, overrides if isinstance(overrides, Mapping) else None)
    model = wh.unwrap_elarge_config(recipe).get("model")
    if not any(a.lower() == "train" for a in wh.extract_action_names(recipe)) or not isinstance(model, Mapping):
        raise s.ConflictError("Source is not a training launch")
    if model.get("name_or_path") == model_uri:
        raise s.ConflictError("Training input and output must be distinct")
    artifact = await tx.get_managed_artifact(org, project, manifest_uri(approval))
    if artifact is None or artifact.state is not rec.ManagedArtifactState.ACTIVE:
        raise s.NotFoundError(_UNAVAILABLE)
    if artifact.size_bytes > 4096 or artifact.sha256 != approval.manifest_sha256 or not artifact.object_version:
        raise s.ConflictError("Training output manifest is not the approved version")
    return launch, artifact, parent.attempt


async def deployment_evidence(
    tx: s.RepositorySession,
    authorizer: Authorizer,
    actor: rec.Principal,
    org: str,
    project: str,
    workload_id: str,
    generation: int,
    engine: rec.InferenceEngineSpec,
) -> str:
    """Bind a separate deployment decision to a completed, server-admitted handoff.

    The evaluation grant limits evaluation starts, not the lifetime of the
    resulting evidence. It never authorizes serving. A tracker score or
    client-supplied workflow labels alone cannot establish provenance.
    """
    authorizer.require(actor, rec.Permission.READ, org_id=org, project_id=project)
    job = await tx.get_workload(workload_id)
    if job is None or (job.org_id, job.project_id, job.created_by) != (org, project, actor.subject):
        raise s.NotFoundError("Evaluation not found in this project")
    grant = job.training_output
    meta = job.spec.metadata
    if (
        grant is None
        or not grant.expires_at_epoch_s
        or job.state is not rec.WorkloadState.SUCCEEDED
        or job.generation != generation
        or meta.get("eyvan.inference_workflow_id") != engine.workflow_id
        or meta.get("eyvan.inference_workflow_version") != str(engine.workflow_version)
    ):
        raise s.ConflictError("Expected a successful training-output evaluation of this serving revision")
    launch, artifact, attempt = await _source(tx, authorizer, actor, org, project, grant, engine.model)
    return s._fingerprint(
        {
            "attempt": job.attempt,
            "training_launch": launch.id,
            "training_attempt": attempt,
            "output": s._fingerprint(grant),
            "record_generation": artifact.record_generation,
            "object_version": artifact.object_version,
            "benchmarks": meta.get("eyvan.eval_benchmarks"),
        }
    )


async def prepare_handoff(
    tx: s.RepositorySession,
    authorizer: Authorizer,
    principal: rec.Principal,
    plan: wh.LaunchPlan,
    approval: rec.TrainingOutputApproval,
    transport_key: str,
) -> tuple[wh.LaunchPlan, TrainingHandoff]:
    # Opt in to one known worker image contract. Reject new runtime options by
    # default, including user code, shell setup, workspace and interpreter changes.
    if plan.rt != rec.EasyDeLRuntimeSpec(install_mode="preinstalled") or plan.env or plan.secrets:
        raise s.ConflictError("Training evaluation requires the unmodified preinstalled runtime")
    model = plan.config.get("model")
    uri = model.get("name_or_path") if isinstance(model, Mapping) else None
    if model != {"name_or_path": uri}:
        raise s.ConflictError("Training evaluation requires a single sealed model source")
    if not isinstance(uri, str) or not re.fullmatch(r"gs://[a-z0-9][a-z0-9._-]+/(?:[A-Za-z0-9_-]+/)*[0-9a-f]{64}", uri):
        raise s.ConflictError("Select a reviewed, content-addressed checkpoint in the inference workflow")
    launch, artifact, attempt = await _source(tx, authorizer, principal, plan.org_id, plan.project_id, approval, uri)
    assert artifact.object_version is not None
    fp = s._fingerprint({"evaluation": plan.fp, "training_output": approval.model_dump(mode="json")})
    # Tracking labels, workflow aliases, placement and higher spending limits
    # cannot authorize a second evaluation of the same output. Changes to them
    # conflict via the full request fingerprint instead of resetting the budget.
    evaluation = plan.config["actions"][0]["eval"]
    if "agent" in evaluation or "output_dir" in evaluation:
        raise s.ConflictError("Training evaluation cannot override the agent or output directory")
    identity = s._fingerprint(
        {
            "workload_id": approval.workload_id,
            "generation": approval.generation,
            "checkpoint": uri,
            "inference": {k: v for k, v in plan.config.items() if k != "actions"},
            "evaluation": {k: v for k, v in evaluation.items() if not k.startswith("eyvan_track_")},
        }
    )
    gate = TrainingHandoff(
        approval, launch.id, attempt, uri, artifact.record_generation, artifact.object_version, transport_key, fp
    )
    hardware = plan.hw.model_copy(
        update={
            "max_retries": approval.max_retries,
            "max_failure_retries": 0,
            "max_preemption_retries": approval.max_retries,
            "checkpointable": False,
            "checkpoint_hook": None,
            "checkpoint_output_uri": None,
            "checkpoint_grace_seconds": 0,
        }
    )
    meta = {
        **plan.wl_meta,
        "eyvan.training_workload_id": approval.workload_id,
        "eyvan.training_generation": str(approval.generation),
        "eyvan.training_manifest_sha256": approval.manifest_sha256,
    }
    return replace(plan, hw=hardware, wl_meta=meta, fp=fp, pool_key=f"trained:{identity}"), gate
