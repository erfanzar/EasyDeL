# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pydantic HTTP request and response schemas for Eyvan managed inference."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from eyvan.records import (
    InferenceAutoscalePolicy,
    InferenceCapacityPolicy,
    InferenceDecisionRecord,
    InferenceDeploymentRecord,
    InferenceDrainPolicy,
    InferenceEngineSpec,
    InferenceReplicaRecord,
    InterruptionKind,
    InterruptionSource,
)


class InferenceDeploymentCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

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


class InferenceDeploymentUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=160)
    description: str | None = Field(default=None, max_length=4000)
    engine_spec: InferenceEngineSpec | None = None
    capacity_policy: InferenceCapacityPolicy | None = None
    drain_policy: InferenceDrainPolicy | None = None
    autoscale_policy: InferenceAutoscalePolicy | None = None
    router_policy: dict[str, object] | None = None


class InferenceDeploymentScaleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    desired_replicas: int = Field(ge=0, le=256)
    min_replicas: int | None = Field(default=None, ge=0, le=256)
    max_replicas: int | None = Field(default=None, ge=1, le=256)


class InferenceApiKeyRotateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_key: str | None = Field(default=None, min_length=8, max_length=4096)


class InferenceReplicaDrainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str = Field(default="operator requested graceful drain", min_length=1, max_length=512)


class InferenceReplicaInterruptionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: InterruptionKind
    source: InterruptionSource = InterruptionSource.WORKER_METADATA
    detected_at: datetime | None = None
    deadline_at: datetime | None = None
    notice_window_s: int | None = Field(default=None, ge=0, le=7 * 86_400)
    detail: str = Field(default="", max_length=512)


class InferenceFleetAggregate(BaseModel):
    """Live aggregate fleet telemetry computed across one deployment's replicas."""

    model_config = ConfigDict(extra="forbid")

    ready_replicas: int = 0
    warming_replicas: int = 0
    provisioning_replicas: int = 0
    preemption_warn_replicas: int = 0
    draining_replicas: int = 0
    total_running_requests: int = 0
    total_waiting_requests: int = 0
    mean_kv_utilization: float | None = None
    total_tokens_per_second: float = 0.0
    mean_prefix_hit_rate: float | None = None
    mean_ttft_ms: float | None = None
    mean_tpot_ms: float | None = None


class InferenceTelemetryPoint(BaseModel):
    """One timestamped fleet telemetry sample recorded for live TPS/latency/KV history charts."""

    model_config = ConfigDict(extra="forbid")

    observed_at: datetime
    ready_replicas: int = 0
    desired_replicas: int = 0
    total_tokens_per_second: float = 0.0
    total_running_requests: int = 0
    total_waiting_requests: int = 0
    mean_kv_utilization: float | None = None
    mean_prefix_hit_rate: float | None = None
    mean_ttft_ms: float | None = None
    mean_tpot_ms: float | None = None


class InferenceDeploymentListItem(BaseModel):
    """Deployment record paired with live fleet summary and copyable endpoint paths."""

    model_config = ConfigDict(extra="forbid")

    deployment: InferenceDeploymentRecord
    summary: InferenceFleetAggregate
    unified_endpoint_path: str = "/inference/v1"
    deployment_endpoint_path: str
    can_manage: bool = False


class InferenceDeploymentCreateResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deployment: InferenceDeploymentRecord
    api_key: str | None = None
    replayed: bool = False
    unified_endpoint_path: str = "/inference/v1"
    deployment_endpoint_path: str


class InferenceDeploymentDetailResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deployment: InferenceDeploymentRecord
    summary: InferenceFleetAggregate
    replicas: list[InferenceReplicaRecord]
    decisions: list[InferenceDecisionRecord]
    telemetry_history: list[InferenceTelemetryPoint] = Field(default_factory=list)
    unified_endpoint_path: str = "/inference/v1"
    deployment_endpoint_path: str
    can_manage: bool = False


class InferenceApiKeyResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deployment_id: str
    api_key: str
    api_key_prefix: str
    rotated_at: datetime
