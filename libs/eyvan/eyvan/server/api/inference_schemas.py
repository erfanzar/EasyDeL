# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pydantic HTTP request and response schemas for Eyvan managed inference."""

from __future__ import annotations

from datetime import datetime

from pydantic import Field

from eyvan.records import (
    InferenceAutoscalePolicy,
    InferenceCapacityPolicy,
    InferenceDecisionRecord,
    InferenceDeploymentRecord,
    InferenceDeploymentState,
    InferenceDrainPolicy,
    InferenceEngineKind,
    InferenceEngineSpec,
    InferenceReplicaRecord,
    InferenceRouterPolicy,
    InterruptionKind,
    InterruptionSource,
)
from eyvan.server.api._http import StrictModel
from eyvan.server.service.deployment_review import DeploymentChange, DeploymentReview


class DeploymentApprovalRequest(DeploymentReview):
    # A browser precondition, not part of the spec an agent may subsequently replay.
    expected_subject: str = Field(min_length=1, max_length=256, exclude=True)


class LifecycleApprovalRequest(DeploymentChange):
    expected_subject: str = Field(min_length=1, max_length=256, exclude=True)


class InferenceDeploymentCreateRequest(StrictModel):
    org_id: str = Field(min_length=1, max_length=128)
    project_id: str = Field(min_length=1, max_length=128)
    slug: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=4000)
    engine_spec: InferenceEngineSpec
    capacity_policy: InferenceCapacityPolicy
    drain_policy: InferenceDrainPolicy | None = None
    autoscale_policy: InferenceAutoscalePolicy | None = None
    router_policy: dict[str, object] | None = None
    api_key: str | None = Field(default=None, min_length=8, max_length=4096)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=200)


class InferenceDeploymentUpdateRequest(StrictModel):
    name: str | None = Field(default=None, min_length=1, max_length=160)
    description: str | None = Field(default=None, max_length=4000)
    engine_spec: InferenceEngineSpec | None = None
    capacity_policy: InferenceCapacityPolicy | None = None
    drain_policy: InferenceDrainPolicy | None = None
    autoscale_policy: InferenceAutoscalePolicy | None = None
    router_policy: dict[str, object] | None = None


class InferenceDeploymentScaleRequest(StrictModel):
    desired_replicas: int = Field(ge=0, le=256)
    min_replicas: int | None = Field(default=None, ge=0, le=256)
    max_replicas: int | None = Field(default=None, ge=1, le=256)


class InferenceApiKeyRotateRequest(StrictModel):
    api_key: str | None = Field(default=None, min_length=8, max_length=4096)


class InferenceReplicaDrainRequest(StrictModel):
    reason: str = Field(default="operator requested graceful drain", min_length=1, max_length=512)


class InferenceReplicaInterruptionRequest(StrictModel):
    kind: InterruptionKind
    source: InterruptionSource = InterruptionSource.WORKER_METADATA
    detected_at: datetime | None = None
    deadline_at: datetime | None = None
    notice_window_s: int | None = Field(default=None, ge=0, le=7 * 86_400)
    detail: str = Field(default="", max_length=512)


class _FleetMetricsBase(StrictModel):
    ready_replicas: int = 0
    total_running_requests: int = 0
    total_waiting_requests: int = 0
    mean_kv_utilization: float | None = None
    total_tokens_per_second: float = 0.0
    mean_prefix_hit_rate: float | None = None
    mean_ttft_ms: float | None = None
    mean_tpot_ms: float | None = None


class InferenceFleetAggregate(_FleetMetricsBase):
    """Live aggregate fleet telemetry computed across one deployment's replicas."""

    warming_replicas: int = 0
    provisioning_replicas: int = 0
    preemption_warn_replicas: int = 0
    draining_replicas: int = 0


class InferenceTelemetryPoint(_FleetMetricsBase):
    """One timestamped fleet telemetry sample recorded for live TPS/latency/KV history charts."""

    observed_at: datetime
    desired_replicas: int = 0


class InferenceDeploymentResponse(StrictModel):
    """Dashboard fields only; stored key material never belongs in the HTTP response."""

    id: str
    org_id: str
    project_id: str
    name: str
    description: str
    owner: str
    slug: str
    coordinator_workload_id: str
    state: InferenceDeploymentState
    reviewed_hourly_limit: float | None = None
    desired_replicas: int
    revision: int
    engine_spec: InferenceEngineSpec
    capacity_policy: InferenceCapacityPolicy
    drain_policy: InferenceDrainPolicy
    autoscale_policy: InferenceAutoscalePolicy
    router_policy: InferenceRouterPolicy
    api_key_prefix: str
    api_key_rotated_at: datetime
    last_request_at: datetime | None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_record(cls, deployment: InferenceDeploymentRecord, *, can_manage: bool) -> InferenceDeploymentResponse:
        view = cls.model_validate(deployment, from_attributes=True)
        if not can_manage:
            view.api_key_prefix = "<redacted>"
            # Rebuild from display fields so new runtime inputs stay private by default.
            spec = deployment.engine_spec
            view.engine_spec = InferenceEngineSpec(
                engine=spec.engine,
                model=spec.effective_served_name or deployment.slug,
                served_model_name=spec.served_model_name,
                model_aliases=spec.model_aliases,
                port=spec.port,
                dtype=spec.dtype,
                max_model_len=spec.max_model_len,
                max_num_seqs=spec.max_num_seqs,
                max_num_batched_tokens=spec.max_num_batched_tokens,
                hbm_utilization=spec.hbm_utilization,
                tensor_parallel_size=spec.tensor_parallel_size,
                enable_prefix_caching=spec.enable_prefix_caching,
                reasoning_parser=spec.reasoning_parser,
                tool_parser=spec.tool_parser,
                command_override="<redacted>" if spec.engine is InferenceEngineKind.CUSTOM else None,
            )
        return view


class _DeploymentEnvelope(StrictModel):
    deployment: InferenceDeploymentResponse
    unified_endpoint_path: str = "/inference/v1"
    deployment_endpoint_path: str


class InferenceDeploymentListItem(_DeploymentEnvelope):
    """Deployment record paired with live fleet summary and copyable endpoint paths."""

    summary: InferenceFleetAggregate
    can_manage: bool = False


class InferenceDeploymentCreateResponse(_DeploymentEnvelope):
    api_key: str | None = None
    replayed: bool = False


class InferenceDeploymentDetailResponse(InferenceDeploymentListItem):
    replicas: list[InferenceReplicaRecord]
    decisions: list[InferenceDecisionRecord]
    telemetry_history: list[InferenceTelemetryPoint] = Field(default_factory=list)


class InferenceApiKeyResponse(StrictModel):
    deployment_id: str
    api_key: str
    api_key_prefix: str
    rotated_at: datetime
