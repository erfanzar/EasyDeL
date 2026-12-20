# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""One-use, scoped decisions for pinned Spot serving. No raw launch or credential fields."""

from __future__ import annotations

import math
import secrets
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from eyvan import records as rec
from eyvan.server.persistence.base import RepositorySession
from eyvan.server.service._control_plane import shared as sh
from eyvan.server.service.pricing_resolver import accelerator_unit_price
from eyvan.server.service.scheduling import automatic

LIFETIME = timedelta(minutes=10)
ISSUE = "inference.approval"
CONSUME = "inference.consume"
EXECUTE = "inference.reviewed.create"
CHANGE = "inference.reviewed.change"


class WorkflowPin(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    workflow_id: str = Field(min_length=1, max_length=32)
    workflow_version: int = Field(ge=1)


class EvaluationPin(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    workload_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$")
    generation: int = Field(ge=1, le=2**53 - 1)


class SpotPlacement(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    fleet: str = Field(min_length=1, max_length=96)
    shape: str = Field(min_length=1, max_length=128)
    pods: int = Field(ge=1, le=256)


class ReplicaBounds(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    min_replicas: int = Field(ge=0, le=256)
    target_replicas: int = Field(ge=0, le=256)
    max_replicas: int = Field(ge=1, le=256)


def receipt_scope(org_id: str, project_id: str, subject: str) -> str:
    # Never share a receipt namespace with direct creates or with another actor in the project.
    return sh.storage_scope(sh.storage_scope(org_id, project_id), subject)


class _Scope(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, str_strip_whitespace=True)
    org_id: str = Field(min_length=1, max_length=128)
    project_id: str = Field(min_length=1, max_length=128)

    def scope(self, subject: str) -> str:
        return receipt_scope(self.org_id, self.project_id, subject)


class DeploymentChange(_Scope):
    deployment_id: str = Field(min_length=1, max_length=64)
    revision: int = Field(ge=1)
    updated_at: str = Field(min_length=1, max_length=48)
    action: Literal["scale", "pause", "resume", "drain", "retire"]
    desired_replicas: int | None = Field(default=None, ge=0, le=256)
    replica_id: str | None = Field(default=None, min_length=1, max_length=96)

    def requires_submit(self, dep: rec.InferenceDeploymentRecord) -> bool:
        increasing = self.desired_replicas is not None and self.desired_replicas > dep.desired_replicas
        return increasing or self.action in {"resume", "drain"}

    @model_validator(mode="after")
    def _exact_target(self) -> Self:
        if (self.action == "scale") != (self.desired_replicas is not None):
            raise ValueError("Only scale requires a desired count")
        if (self.action == "drain") != (self.replica_id is not None):
            raise ValueError("Only drain requires a replica")
        if datetime.fromisoformat(self.updated_at).tzinfo is None:
            raise ValueError("Use the timestamp from the deployment snapshot")
        return self


class DeploymentReview(_Scope):
    slug: str = Field(min_length=1, max_length=63, pattern=rec._INFERENCE_SLUG.pattern)
    name: str = Field(min_length=1, max_length=160)
    engine_spec: WorkflowPin
    evaluation: EvaluationPin | None = None
    capacity_policy: SpotPlacement
    autoscale_policy: ReplicaBounds
    max_hourly_cost: float = Field(gt=0, allow_inf_nan=False)

    @property
    def max_pods(self) -> int:
        return self.capacity_policy.pods * self.autoscale_policy.max_replicas

    def evaluation_receipt(self) -> dict[str, dict[str, object]]:
        return {"evaluation": self.evaluation.model_dump(mode="json")} if self.evaluation else {}

    def capacity(self) -> rec.InferenceCapacityPolicy:
        # A reviewed replica is budgeted once. Parallel requests in other zones can
        # both succeed and temporarily exceed the human's pod and hourly ceilings.
        return rec.InferenceCapacityPolicy(**self.capacity_policy.model_dump(), multi_zone_race_width=1)

    def autoscale(self) -> rec.InferenceAutoscalePolicy:
        return rec.InferenceAutoscalePolicy.model_validate(self.autoscale_policy.model_dump())


def pool_fingerprint(pools: Sequence[rec.CapacityPoolRecord]) -> str:
    return sh._fingerprint(
        {"pools": [[p.id, p.generation, p.template_fingerprint, p.unit_prices, p.max_cells] for p in pools]}
    )


def cell_hourly_quote(cell: rec.CellRecord, replicas: int, limit: float) -> float:
    """One serving cell includes all pods. Bound its price at maximum replica count."""
    price = accelerator_unit_price(cell.unit_prices, capacity=cell.capacity)
    if (
        automatic(cell)
        or cell.capacity_class is not rec.CapacityClass.SPOT
        or price is None
        or not price[1].is_finite()
        or price[1] <= 0
    ):
        raise sh.ConflictError("Review requires matching, priced Spot capacity")
    rate = cell.hourly_cost()
    if not math.isfinite(rate) or rate <= 0:
        raise sh.ConflictError("Review requires finite Spot prices")
    cost = rate * replicas
    if cost > limit:
        raise sh.ConflictError("Reviewed hourly ceiling exceeded; refresh the deployment preview")
    return cost


def hourly_quote(pools: Sequence[rec.CapacityPoolRecord], pods: int, replicas: int, limit: float) -> float:
    """Use declared cell prices, not an assurance of provider cost or a lifetime budget."""
    if not pools:
        raise sh.ConflictError("Review requires matching, priced Spot capacity")
    cost = 0.0
    for pool in pools:
        if pool.max_cells < pods:
            raise sh.ConflictError("Review requires matching, priced Spot capacity")
        try:
            cell = pool.make_cell("serving-review", worker_count=pods)
        except ValueError as exc:
            raise sh.ConflictError("The serving topology is unavailable") from exc
        cost = max(cost, cell_hourly_quote(cell, replicas, limit))
    return cost


async def live_principal(
    tx: RepositorySession, principal: rec.Principal, credential_grants: Sequence[rec.RoleGrant]
) -> rec.Principal:
    # A sign-out between authentication and the decision must invalidate the
    # original credential even if another session and all grants remain live.
    token_id = principal._team_token_id
    token = await tx.get_api_token(token_id) if token_id is not None else None
    user = await tx.get_user(principal.subject)
    if user is not None and user.disabled:
        raise sh.AuthorizationError("Account disabled")
    records = await tx.list_role_grants(subject=principal.subject)
    now = sh.utcnow()
    if token_id is not None and (
        user is None or token is None or token.subject != principal.subject or not token.active_at(now)
    ):
        raise sh.AuthorizationError("Team credential is no longer active")
    current = set(credential_grants).union(item.grant for item in records if item.active_at(now))
    return principal.model_copy(update={"grants": tuple(g for g in principal.grants if g in current)})


async def issue(
    tx: RepositorySession, subject: str, review: DeploymentReview | DeploymentChange, fingerprint: str
) -> dict[str, object]:
    # The receipt is written only by the interactive action. User-supplied team request details
    # and generic approvals can never become evidence of this reviewed operation.
    approval_id = f"approve_{secrets.token_hex(16)}"
    now = sh.utcnow()
    expires_at = (now + LIFETIME).isoformat()
    response: dict[str, object] = {"approval_id": approval_id, "expires_at": expires_at}
    if isinstance(review, DeploymentReview):
        kind, target = "workflow", review.engine_spec.workflow_id
        response["max_pods"] = review.max_pods
        response.update(review.evaluation_receipt())
        details = {"version": review.engine_spec.workflow_version, "max_hourly_cost": review.max_hourly_cost}
    else:
        kind, target = "inference_deployment", review.deployment_id
        details = review.model_dump(mode="json", exclude={"org_id", "project_id", "deployment_id"}, exclude_none=True)
    await tx.put_idempotency(
        rec.IdempotencyRecord(
            scope=review.scope(subject),
            operation=ISSUE,
            key=approval_id,
            fingerprint=fingerprint,
            resource_type=kind,
            resource_id=target,
            created_at=now,
        )
    )
    await tx.append_event(
        sh.build_audit_event(
            actor=subject,
            org_id=review.org_id,
            project_id=review.project_id,
            entity_type=kind,
            entity_id=target,
            action="inference_deployment.approved",
            payload={**response, **details},
        )
    )
    return response


async def require_unused(tx: RepositorySession, scope: str, approval_id: str) -> rec.IdempotencyRecord:
    permit = await tx.get_idempotency(scope, ISSUE, approval_id)
    if permit is None:
        raise sh.AuthorizationError("Dashboard approval required")
    if await tx.get_idempotency(scope, CONSUME, approval_id) is not None:
        raise sh.ConflictError("Approval already used; replay with the original idempotency key")
    return permit


def verify(permit: rec.IdempotencyRecord, fingerprint: str) -> None:
    if permit.fingerprint != fingerprint or sh.utcnow() >= permit.created_at + LIFETIME:
        raise sh.ConflictError("Expired or changed deployment review; refresh the preview")


def same_snapshot(dep: rec.InferenceDeploymentRecord, expected: rec.InferenceDeploymentRecord | None) -> bool:
    if expected is None:
        return True
    return all(
        getattr(dep, k) == getattr(expected, k) for k in ("id", "revision", "updated_at", "state", "desired_replicas")
    )


def validate_change(dep: rec.InferenceDeploymentRecord, change: DeploymentChange) -> None:
    if dep.reviewed_hourly_limit is None:
        raise sh.ConflictError("Only reviewed deployments support this operation")
    if dep.revision != change.revision or dep.updated_at != datetime.fromisoformat(change.updated_at):
        raise sh.ConflictError("Deployment changed; refresh the preview")
    paused = dep.state is rec.InferenceDeploymentState.PAUSED
    if paused != (change.action in {"resume", "retire"}):
        raise sh.ConflictError("Pause before retirement; resume before scaling or draining")
    if change.desired_replicas is not None:
        policy = dep.autoscale_policy
        if not policy.min_replicas <= change.desired_replicas <= policy.max_replicas:
            raise sh.InputError("Scale must stay within the approved bounds")
