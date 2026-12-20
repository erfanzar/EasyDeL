# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""SQLAlchemy ORM table definitions for Eyvan's persistent schema."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    Index,
    Integer,
    PrimaryKeyConstraint,
    String,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from eyvan._internal.json_types import JsonObject

_TZ_DT = DateTime(timezone=True)


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Declarative metadata used as the Alembic migration source."""


class _JsonRow(Base):
    __abstract__ = True
    data: Mapped[JsonObject] = mapped_column(JSON, sort_order=99)


class SchemaRevisionRow(Base):
    __tablename__ = "schema_revisions"
    revision: Mapped[str] = mapped_column(String(64), primary_key=True)
    applied_at: Mapped[datetime] = mapped_column(_TZ_DT, default=_utcnow)


class WorkloadWatchRow(_JsonRow):
    __tablename__ = "workload_watches"
    __table_args__ = (
        Index("ix_workload_watches_personal", "subject", "org_id", "project_id", "stopped_at", "id"),
        Index("ix_workload_watches_job", "subject", "org_id", "project_id", "workload_id", "stopped_at", "id"),
        Index(
            "ix_workload_watches_due",
            "delivery_due_at",
            "id",
            postgresql_where=text("stopped_at IS NULL AND delivery_due_at IS NOT NULL"),
            sqlite_where=text("stopped_at IS NULL AND delivery_due_at IS NOT NULL"),
        ),
    )
    id: Mapped[str] = mapped_column(String(96), primary_key=True)
    subject: Mapped[str] = mapped_column(String(256))
    org_id: Mapped[str] = mapped_column(String(128))
    project_id: Mapped[str] = mapped_column(String(128))
    workload_id: Mapped[str] = mapped_column(String(96))
    expires_at: Mapped[datetime] = mapped_column(_TZ_DT, index=True)
    stopped_at: Mapped[datetime | None] = mapped_column(_TZ_DT)
    delivery_due_at: Mapped[datetime | None] = mapped_column(_TZ_DT)


class AlertAcknowledgmentRow(_JsonRow):
    __tablename__ = "alert_acks"
    id: Mapped[str] = mapped_column(String(96), primary_key=True)
    watch_id: Mapped[str] = mapped_column(String(96), index=True)


class WorkloadRow(_JsonRow):
    __tablename__ = "workloads"
    id: Mapped[str] = mapped_column(String(96), primary_key=True)
    org_id: Mapped[str | None] = mapped_column(String(128), index=True)
    project_id: Mapped[str | None] = mapped_column(String(128), index=True)
    state: Mapped[str | None] = mapped_column(String(32), index=True)


class CellRow(_JsonRow):
    __tablename__ = "cells"
    id: Mapped[str] = mapped_column(String(96), primary_key=True)
    state: Mapped[str | None] = mapped_column(String(32), index=True)
    pool_id: Mapped[str | None] = mapped_column(String(192), index=True)


class CapacityPoolRow(_JsonRow):
    __tablename__ = "capacity_pools"
    id: Mapped[str] = mapped_column(String(192), primary_key=True)
    fleet_name: Mapped[str | None] = mapped_column(String(96), index=True)


class CellReservationRow(_JsonRow):
    __tablename__ = "cell_reservations"
    __table_args__ = (
        Index("ix_cell_reservations_pool", "pool_id", "starts_at", "id"),
        Index("ix_cell_reservations_workload", "workload_id", "starts_at", "id"),
    )
    id: Mapped[str] = mapped_column(String(96), primary_key=True)
    pool_id: Mapped[str] = mapped_column(String(192))
    workload_id: Mapped[str] = mapped_column(String(96))
    starts_at: Mapped[datetime] = mapped_column(_TZ_DT)


class LeaseRow(_JsonRow):
    __tablename__ = "leases"
    id: Mapped[str] = mapped_column(String(96), primary_key=True)
    org_id: Mapped[str | None] = mapped_column(String(128), index=True)
    project_id: Mapped[str | None] = mapped_column(String(128), index=True)
    workload_id: Mapped[str | None] = mapped_column(String(96), index=True)
    state: Mapped[str | None] = mapped_column(String(32), index=True)


class _OrgKeyedRow(_JsonRow):
    __abstract__ = True
    id: Mapped[str] = mapped_column(String(256), primary_key=True)
    org_id: Mapped[str | None] = mapped_column(String(128), index=True)


class PolicyRow(_OrgKeyedRow):
    __tablename__ = "policies"


class BudgetRow(_OrgKeyedRow):
    __tablename__ = "budgets"


class QuotaRow(_JsonRow):
    __tablename__ = "quotas"
    id: Mapped[str] = mapped_column(String(384), primary_key=True)
    org_id: Mapped[str | None] = mapped_column(String(128), index=True)
    project_id: Mapped[str | None] = mapped_column(String(128), index=True)
    principal_id: Mapped[str | None] = mapped_column(String(128), index=True)


class WebhookRow(_JsonRow):
    __tablename__ = "webhooks"
    id: Mapped[str] = mapped_column(String(96), primary_key=True)
    org_id: Mapped[str] = mapped_column(String(128), index=True)
    project_id: Mapped[str] = mapped_column(String(128), index=True)


class RoleGrantRow(_JsonRow):
    __tablename__ = "role_grants"
    subject: Mapped[str] = mapped_column(String(256), primary_key=True, index=True)
    role: Mapped[str] = mapped_column(String(32), primary_key=True)
    org_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    expires_at: Mapped[datetime | None] = mapped_column(_TZ_DT, index=True)


class LocalGrantRow(_JsonRow):
    __tablename__ = "local_grants"
    __table_args__ = (Index("ix_local_grants_scope", "subject", "org_id", "project_id", "created_at", "id"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    subject: Mapped[str] = mapped_column(String(64))
    org_id: Mapped[str] = mapped_column(String(128))
    project_id: Mapped[str] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(_TZ_DT)


class UserRow(_JsonRow):
    __tablename__ = "users"
    subject: Mapped[str] = mapped_column(String(64), primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)


class InviteRow(_JsonRow):
    __tablename__ = "invites"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)


class ApiTokenRow(_JsonRow):
    __tablename__ = "api_tokens"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    subject: Mapped[str] = mapped_column(String(64), index=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)


class _SubjectStateRow(_JsonRow):
    __abstract__ = True
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    subject: Mapped[str] = mapped_column(String(256), index=True)
    state: Mapped[str] = mapped_column(String(16), index=True)


class TeamRequestRow(_SubjectStateRow):
    __tablename__ = "team_requests"


class ResearchPlanRow(_SubjectStateRow):
    __tablename__ = "research_plans"


class AssistantProviderRow(_JsonRow):
    __tablename__ = "assistant_providers"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)


class AssistantConversationRow(_JsonRow):
    __tablename__ = "assistant_conversations"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    subject: Mapped[str] = mapped_column(String(256), index=True)


class WorkflowRow(_JsonRow):
    __tablename__ = "workflows"
    __table_args__ = (Index("ix_workflows_scope_vis", "org_id", "project_id", "visibility", "archived"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    org_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    project_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    owner: Mapped[str] = mapped_column(String(256), index=True, nullable=False)
    visibility: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    mode: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    trainer_type: Mapped[str | None] = mapped_column(String(96), index=True, nullable=True)
    forked_from_id: Mapped[str | None] = mapped_column(String(32), index=True, nullable=True)
    archived: Mapped[bool] = mapped_column(Boolean, default=False, index=True, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(_TZ_DT, index=True, nullable=False)


class WorkflowRevisionRow(_JsonRow):
    __tablename__ = "workflow_revisions"
    __table_args__ = (CheckConstraint("version >= 1", name="ck_workflow_revisions_version_positive"),)
    workflow_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    version: Mapped[int] = mapped_column(Integer, primary_key=True)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(_TZ_DT, nullable=False)


class WorkflowLaunchRow(_JsonRow):
    __tablename__ = "workflow_launches"
    __table_args__ = (Index("ix_workflow_launches_wf_created", "workflow_id", "created_at"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    workflow_id: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    workload_id: Mapped[str] = mapped_column(String(96), unique=True, index=True, nullable=False)
    org_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    project_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(_TZ_DT, index=True, nullable=False)


class InferenceDeploymentRow(_JsonRow):
    __tablename__ = "inference_deployments"
    __table_args__ = (
        UniqueConstraint("org_id", "project_id", "slug", name="uq_inference_deployments_scope_slug"),
        Index("ix_inference_deployments_scope_state", "org_id", "project_id", "state"),
    )
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    org_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    project_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    slug: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    coordinator_workload_id: Mapped[str] = mapped_column(String(96), index=True, unique=True, nullable=False)
    state: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    model_name: Mapped[str] = mapped_column(String(256), index=True, nullable=False)
    api_key_sha256: Mapped[str] = mapped_column(String(64), index=True, unique=True, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(_TZ_DT, index=True, nullable=False)


class InferenceReplicaRow(_JsonRow):
    __tablename__ = "inference_replicas"
    __table_args__ = (Index("ix_inference_replicas_dep_state", "deployment_id", "state"),)
    replica_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    deployment_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    state: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    cell_id: Mapped[str | None] = mapped_column(String(96), index=True, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(_TZ_DT, index=True, nullable=False)


class InferenceDecisionRow(_JsonRow):
    __tablename__ = "inference_decisions"
    __table_args__ = (CheckConstraint("sequence >= 1", name="ck_inference_decisions_sequence_positive"),)
    deployment_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    sequence: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    decided_at: Mapped[datetime] = mapped_column(_TZ_DT, index=True, nullable=False)


class OrganizationRow(_JsonRow):
    __tablename__ = "organizations"
    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)


class ProjectRow(_JsonRow):
    __tablename__ = "projects"
    org_id: Mapped[str] = mapped_column(String(128), primary_key=True, index=True)
    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)


class ProgressReportRow(_JsonRow):
    __tablename__ = "progress_reports"
    workload_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    rank: Mapped[int] = mapped_column(Integer, primary_key=True)


class WorkloadTopologyRow(_JsonRow):
    __tablename__ = "workload_topologies"
    __table_args__ = (
        CheckConstraint("attempt >= 1", name="ck_workload_topologies_attempt_positive"),
        CheckConstraint("total_rank_count >= 1", name="ck_workload_topologies_rank_count_positive"),
    )
    workload_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    attempt: Mapped[int] = mapped_column(Integer, primary_key=True)
    digest: Mapped[str] = mapped_column(String(71), nullable=False)
    total_rank_count: Mapped[int] = mapped_column(Integer, nullable=False)


class CredentialRotationRow(_JsonRow):
    __tablename__ = "credential_rotations"
    __table_args__ = (
        CheckConstraint("generation >= 2", name="ck_credential_rotations_generation_positive"),
        CheckConstraint("overlap_s >= 0", name="ck_credential_rotations_overlap_non_negative"),
    )
    credential: Mapped[str] = mapped_column(String(96), primary_key=True)
    generation: Mapped[int] = mapped_column(Integer, primary_key=True)
    state: Mapped[str] = mapped_column(String(16), nullable=False)
    fence: Mapped[str] = mapped_column(String(64), nullable=False)
    overlap_s: Mapped[float] = mapped_column(Float, nullable=False)


class CellStageRow(_JsonRow):
    __tablename__ = "cell_stages"
    __table_args__ = (
        CheckConstraint("cell_generation >= 1", name="ck_cell_stages_generation_positive"),
        CheckConstraint("reserved_bytes >= 0", name="ck_cell_stages_reserved_bytes_non_negative"),
        Index("ix_cell_stages_asset_state", "asset", "state"),
    )
    cell_id: Mapped[str] = mapped_column(String(96), primary_key=True, index=True)
    asset: Mapped[str] = mapped_column(String(512), primary_key=True)
    state: Mapped[str] = mapped_column(String(32), nullable=False)
    cell_generation: Mapped[int] = mapped_column(Integer, nullable=False)
    reserved_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)


class ExpansionAdmissionRow(_JsonRow):
    __tablename__ = "expansion_admissions"
    __table_args__ = (
        CheckConstraint("total_children >= 1", name="ck_expansion_admissions_total_positive"),
        CheckConstraint("wave_size >= 1", name="ck_expansion_admissions_wave_positive"),
    )
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    workload_id: Mapped[str] = mapped_column(String(96), unique=True, nullable=False)
    state: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    total_children: Mapped[int] = mapped_column(Integer, nullable=False)
    wave_size: Mapped[int] = mapped_column(Integer, nullable=False)


class ServiceReplicaHealthRow(_JsonRow):
    __tablename__ = "service_replica_health"
    service_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    replica_id: Mapped[str] = mapped_column(String(96), primary_key=True)


class ServiceDecisionRow(_JsonRow):
    __tablename__ = "service_decisions"
    __table_args__ = (CheckConstraint("sequence >= 1", name="ck_service_decisions_sequence_positive"),)
    service_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    sequence: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)


class PlanePeerRow(_JsonRow):
    __tablename__ = "plane_peers"
    plane_id: Mapped[str] = mapped_column(String(128), primary_key=True)


class _FederatedGrantRow(_JsonRow):
    __abstract__ = True
    id: Mapped[str] = mapped_column(String(96), primary_key=True)
    org_id: Mapped[str | None] = mapped_column(String(128), index=True)
    project_id: Mapped[str | None] = mapped_column(String(128), index=True)
    grantee_plane_id: Mapped[str | None] = mapped_column(String(128), index=True)
    state: Mapped[str | None] = mapped_column(String(32), index=True)
    expires_at: Mapped[datetime | None] = mapped_column(_TZ_DT, index=True)
    issued_at: Mapped[datetime | None] = mapped_column(_TZ_DT, index=True)


class BudgetGrantRow(_FederatedGrantRow):
    __tablename__ = "budget_grants"


class QuotaGrantRow(_FederatedGrantRow):
    __tablename__ = "quota_grants"


class ManagedArtifactRow(_JsonRow):
    __tablename__ = "managed_artifacts"
    __table_args__ = (
        PrimaryKeyConstraint("org_id", "project_id", "uri", name="pk_managed_artifacts_scoped"),
        CheckConstraint(
            "state IN ('pending_upload', 'active', 'deleting', 'deleted', 'quarantined')",
            name="ck_managed_artifacts_lifecycle_state",
        ),
        CheckConstraint("record_generation >= 1", name="ck_managed_artifacts_record_generation_positive"),
        Index("ix_managed_artifacts_scope_bytes", "org_id", "project_id", "size_bytes"),
        Index("ix_managed_artifacts_scope_created", "org_id", "project_id", "created_at", "uri"),
        Index("ix_managed_artifacts_scope_state_updated", "org_id", "project_id", "state", "updated_at"),
    )
    org_id: Mapped[str] = mapped_column(String(128), index=True)
    project_id: Mapped[str] = mapped_column(String(128), index=True)
    uri: Mapped[str] = mapped_column(String(512))
    kind: Mapped[str | None] = mapped_column(String(32), index=True)
    state: Mapped[str] = mapped_column(String(32), index=True)
    record_generation: Mapped[int] = mapped_column(BigInteger)
    object_version: Mapped[str | None] = mapped_column(String(256))
    size_bytes: Mapped[int] = mapped_column(BigInteger, default=0)
    created_at: Mapped[datetime | None] = mapped_column(_TZ_DT, index=True)
    updated_at: Mapped[datetime | None] = mapped_column(_TZ_DT, index=True)


class ArtifactReferenceRow(_JsonRow):
    __tablename__ = "artifact_references"
    __table_args__ = (
        PrimaryKeyConstraint("org_id", "project_id", "uri", "workload_id", name="pk_artifact_references_scoped"),
        Index("ix_artifact_references_scope_uri", "org_id", "project_id", "uri"),
        Index("ix_artifact_references_scope_workload", "org_id", "project_id", "workload_id"),
        Index(
            "ix_artifact_references_live",
            "org_id",
            "project_id",
            "uri",
            postgresql_where=text("released_at IS NULL"),
            sqlite_where=text("released_at IS NULL"),
        ),
    )
    org_id: Mapped[str] = mapped_column(String(128))
    project_id: Mapped[str] = mapped_column(String(128))
    uri: Mapped[str] = mapped_column(String(512))
    workload_id: Mapped[str] = mapped_column(String(96))
    id: Mapped[str] = mapped_column(String(200))
    released_at: Mapped[datetime | None] = mapped_column(_TZ_DT, index=True)
    created_at: Mapped[datetime | None] = mapped_column(_TZ_DT, index=True)


class IdempotencyRow(_JsonRow):
    __tablename__ = "idempotency_keys"
    __table_args__ = (UniqueConstraint("scope", "operation", "key", name="uq_idempotency_scope_operation_key"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    scope: Mapped[str] = mapped_column(String(256), index=True)
    operation: Mapped[str] = mapped_column(String(96))
    key: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime | None] = mapped_column(_TZ_DT, index=True)


class OutboxRow(_JsonRow):
    __tablename__ = "outbox"
    id: Mapped[str] = mapped_column(String(96), primary_key=True)
    state: Mapped[str] = mapped_column(String(32), index=True)
    available_at: Mapped[datetime] = mapped_column(_TZ_DT, index=True)
    claimed_until: Mapped[datetime | None] = mapped_column(_TZ_DT, index=True)
    updated_at: Mapped[datetime | None] = mapped_column(_TZ_DT, index=True)


class AuditEventRow(_JsonRow):
    __tablename__ = "audit_events"
    __table_args__ = (
        Index("ix_audit_events_scope_type_occurred_at", "org_id", "project_id", "entity_type", "occurred_at"),
    )
    sequence: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    id: Mapped[str] = mapped_column(String(96), unique=True, nullable=False)
    org_id: Mapped[str | None] = mapped_column(String(128), index=True)
    project_id: Mapped[str | None] = mapped_column(String(128), index=True)
    entity_type: Mapped[str] = mapped_column(String(64), index=True)
    entity_id: Mapped[str] = mapped_column(String(256), index=True)
    occurred_at: Mapped[datetime] = mapped_column(_TZ_DT, nullable=False)


__all__ = tuple(
    sorted(name for name in globals() if name == "Base" or (name.endswith("Row") and not name.startswith("_")))
)
