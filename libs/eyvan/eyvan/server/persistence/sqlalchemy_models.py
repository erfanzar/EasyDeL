# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""SQLAlchemy ORM table definitions for Eyvan's persistent schema.

All models and :class:`Base` are re-exported from
:mod:`eyvan.server.persistence.sqlalchemy` for backwards compatibility with
Alembic migrations and existing imports.
"""

from __future__ import annotations

from datetime import datetime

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


class Base(DeclarativeBase):
    """Declarative metadata used as the Alembic migration source."""


class SchemaRevisionRow(Base):
    __tablename__ = "schema_revisions"
    revision: Mapped[str] = mapped_column(String(64), primary_key=True)
    applied_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)


class WorkloadRow(Base):
    __tablename__ = "workloads"
    id: Mapped[str] = mapped_column(String(96), primary_key=True)
    org_id: Mapped[str | None] = mapped_column(String(128), index=True)
    project_id: Mapped[str | None] = mapped_column(String(128), index=True)
    state: Mapped[str | None] = mapped_column(String(32), index=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class CellRow(Base):
    __tablename__ = "cells"
    id: Mapped[str] = mapped_column(String(96), primary_key=True)
    state: Mapped[str | None] = mapped_column(String(32), index=True)
    pool_id: Mapped[str | None] = mapped_column(String(192), index=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class CapacityPoolRow(Base):
    __tablename__ = "capacity_pools"
    id: Mapped[str] = mapped_column(String(192), primary_key=True)
    fleet_name: Mapped[str | None] = mapped_column(String(96), index=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class LeaseRow(Base):
    __tablename__ = "leases"
    id: Mapped[str] = mapped_column(String(96), primary_key=True)
    org_id: Mapped[str | None] = mapped_column(String(128), index=True)
    project_id: Mapped[str | None] = mapped_column(String(128), index=True)
    workload_id: Mapped[str | None] = mapped_column(String(96), index=True)
    state: Mapped[str | None] = mapped_column(String(32), index=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class PolicyRow(Base):
    __tablename__ = "policies"
    id: Mapped[str] = mapped_column(String(256), primary_key=True)
    org_id: Mapped[str | None] = mapped_column(String(128), index=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class QuotaRow(Base):
    __tablename__ = "quotas"
    id: Mapped[str] = mapped_column(String(384), primary_key=True)
    org_id: Mapped[str | None] = mapped_column(String(128), index=True)
    project_id: Mapped[str | None] = mapped_column(String(128), index=True)
    principal_id: Mapped[str | None] = mapped_column(String(128), index=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class WebhookRow(Base):
    __tablename__ = "webhooks"
    id: Mapped[str] = mapped_column(String(96), primary_key=True)
    #: Real columns, because delivery lists every enabled subscription for a
    #: scope on every cycle and that read must not become a scan over JSON.
    org_id: Mapped[str] = mapped_column(String(128), index=True)
    project_id: Mapped[str] = mapped_column(String(128), index=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class BudgetRow(Base):
    __tablename__ = "budgets"
    id: Mapped[str] = mapped_column(String(256), primary_key=True)
    org_id: Mapped[str | None] = mapped_column(String(128), index=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class RoleGrantRow(Base):
    __tablename__ = "role_grants"
    subject: Mapped[str] = mapped_column(String(256), primary_key=True, index=True)
    role: Mapped[str] = mapped_column(String(32), primary_key=True)
    #: The empty string stands in for an absent scope. NULLs are not equal to
    #: each other in SQL, so a nullable key component would let the same
    #: fleet-admin grant be inserted an unbounded number of times.
    org_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class UserRow(Base):
    """A team-mode account. ``email`` is a real unique column: sign-in looks it up."""

    __tablename__ = "users"
    subject: Mapped[str] = mapped_column(String(64), primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class InviteRow(Base):
    """A single-use invite; only the SHA-256 of its token is stored, and indexed for acceptance."""

    __tablename__ = "invites"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class ApiTokenRow(Base):
    """A revocable bearer token; looked up by hash on every authenticated request."""

    __tablename__ = "api_tokens"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    subject: Mapped[str] = mapped_column(String(64), index=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class TeamRequestRow(Base):
    """A capacity/approval request for the fleet admins; ``subject`` and ``state`` are filtered on."""

    __tablename__ = "team_requests"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    subject: Mapped[str] = mapped_column(String(256), index=True)
    state: Mapped[str] = mapped_column(String(16), index=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class AssistantProviderRow(Base):
    """An assistant LLM endpoint; the key inside ``data`` is ciphertext only."""

    __tablename__ = "assistant_providers"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class AssistantConversationRow(Base):
    """A user's saved assistant chat; ``subject`` is filtered on so a list never scans other users'."""

    __tablename__ = "assistant_conversations"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    subject: Mapped[str] = mapped_column(String(256), index=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class ResearchPlanRow(Base):
    """A user's budgeted research plan; ``subject`` and ``state`` are filtered on (owner lists, runner ticks)."""

    __tablename__ = "research_plans"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    subject: Mapped[str] = mapped_column(String(256), index=True)
    state: Mapped[str] = mapped_column(String(16), index=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class WorkflowRow(Base):
    """A saved EasyDeL workflow header; scope, visibility, mode, and archive state are indexed real columns."""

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
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)
    data: Mapped[JsonObject] = mapped_column(JSON, nullable=False)


class WorkflowRevisionRow(Base):
    """One immutable versioned configuration snapshot of a workflow."""

    __tablename__ = "workflow_revisions"
    __table_args__ = (CheckConstraint("version >= 1", name="ck_workflow_revisions_version_positive"),)
    workflow_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    version: Mapped[int] = mapped_column(Integer, primary_key=True)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    data: Mapped[JsonObject] = mapped_column(JSON, nullable=False)


class WorkflowLaunchRow(Base):
    """One recorded launch linking a workflow version to a submitted Eyvan workload."""

    __tablename__ = "workflow_launches"
    __table_args__ = (Index("ix_workflow_launches_wf_created", "workflow_id", "created_at"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    workflow_id: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    workload_id: Mapped[str] = mapped_column(String(96), unique=True, index=True, nullable=False)
    org_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    project_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)
    data: Mapped[JsonObject] = mapped_column(JSON, nullable=False)


class InferenceDeploymentRow(Base):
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
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)
    data: Mapped[JsonObject] = mapped_column(JSON, nullable=False)


class InferenceReplicaRow(Base):
    __tablename__ = "inference_replicas"
    __table_args__ = (Index("ix_inference_replicas_dep_state", "deployment_id", "state"),)
    replica_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    deployment_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    state: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    cell_id: Mapped[str | None] = mapped_column(String(96), index=True, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)
    data: Mapped[JsonObject] = mapped_column(JSON, nullable=False)


class InferenceDecisionRow(Base):
    __tablename__ = "inference_decisions"
    __table_args__ = (CheckConstraint("sequence >= 1", name="ck_inference_decisions_sequence_positive"),)
    deployment_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    sequence: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    decided_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)
    data: Mapped[JsonObject] = mapped_column(JSON, nullable=False)


class OrganizationRow(Base):
    __tablename__ = "organizations"
    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    #: A real column, not a field inside ``data``: listing enabled tenants is an
    #: index scan and a JSON extraction cannot use one.
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class ProjectRow(Base):
    __tablename__ = "projects"
    org_id: Mapped[str] = mapped_column(String(128), primary_key=True, index=True)
    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class ProgressReportRow(Base):
    __tablename__ = "progress_reports"
    #: Composite key, so a new report for a rank overwrites rather than appends.
    #: Unbounded per-rank history is the growth this design refuses.
    workload_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    rank: Mapped[int] = mapped_column(Integer, primary_key=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class WorkloadTopologyRow(Base):
    __tablename__ = "workload_topologies"
    __table_args__ = (
        CheckConstraint("attempt >= 1", name="ck_workload_topologies_attempt_positive"),
        CheckConstraint("total_rank_count >= 1", name="ck_workload_topologies_rank_count_positive"),
    )
    #: Composite key on the attempt, not on the workload: a retry is a different
    #: rank space, and overwriting the previous attempt's row would destroy the
    #: only proof of which host was rank N while that attempt was running.
    workload_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    attempt: Mapped[int] = mapped_column(Integer, primary_key=True)
    #: A real column so the digest can be compared without extracting JSON, and
    #: so a mismatch is visible to an operator reading the table directly.
    digest: Mapped[str] = mapped_column(String(71), nullable=False)
    total_rank_count: Mapped[int] = mapped_column(Integer, nullable=False)
    data: Mapped[JsonObject] = mapped_column(JSON)


class CredentialRotationRow(Base):
    __tablename__ = "credential_rotations"
    __table_args__ = (
        CheckConstraint("generation >= 2", name="ck_credential_rotations_generation_positive"),
        CheckConstraint("overlap_s >= 0", name="ck_credential_rotations_overlap_non_negative"),
    )
    #: Composite key on the generation. A rotation is never overwritten by the
    #: next one: an inconclusive rotation an operator has not resolved is the
    #: single most important row in this table, and a key on the credential alone
    #: would let the next attempt erase it.
    credential: Mapped[str] = mapped_column(String(96), primary_key=True)
    generation: Mapped[int] = mapped_column(Integer, primary_key=True)
    #: Real columns rather than JSON extractions so the two questions an operator
    #: asks -- "is anything in flight" and "what does this row claim" -- are
    #: answerable in SQL from a replica that is not running this code.
    state: Mapped[str] = mapped_column(String(16), nullable=False)
    fence: Mapped[str] = mapped_column(String(64), nullable=False)
    overlap_s: Mapped[float] = mapped_column(Float, nullable=False)
    data: Mapped[JsonObject] = mapped_column(JSON)


class CellStageRow(Base):
    __tablename__ = "cell_stages"
    __table_args__ = (
        CheckConstraint("cell_generation >= 1", name="ck_cell_stages_generation_positive"),
        CheckConstraint("reserved_bytes >= 0", name="ck_cell_stages_reserved_bytes_non_negative"),
        Index("ix_cell_stages_asset_state", "asset", "state"),
    )
    #: Composite key on (cell, asset): one cell holds one copy of one named
    #: asset, and a second row for the same pair would let the byte budget count
    #: the same disk space twice.
    cell_id: Mapped[str] = mapped_column(String(96), primary_key=True, index=True)
    asset: Mapped[str] = mapped_column(String(512), primary_key=True)
    #: Real columns because both are *filtered* on rather than merely read: the
    #: staging phase selects unproven rows and the submission path selects
    #: staged ones by asset. Extracting either from JSON would scan the table.
    state: Mapped[str] = mapped_column(String(32), nullable=False)
    cell_generation: Mapped[int] = mapped_column(Integer, nullable=False)
    #: The budget number, exposed so an operator can sum a cell's charge in SQL
    #: without decoding every document.
    reserved_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    data: Mapped[JsonObject] = mapped_column(JSON)


class ExpansionAdmissionRow(Base):
    __tablename__ = "expansion_admissions"
    __table_args__ = (
        CheckConstraint("total_children >= 1", name="ck_expansion_admissions_total_positive"),
        CheckConstraint("wave_size >= 1", name="ck_expansion_admissions_wave_positive"),
    )
    #: Derived from the coordinator id and short by construction, so the ledger
    #: of one expansion is addressable in a 32-character key column.
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    #: Unique, not merely indexed: one coordinator has exactly one admission
    #: plan, and a second row for it would mean two leaders releasing waves from
    #: two different plans over the same children.
    workload_id: Mapped[str] = mapped_column(String(96), unique=True, nullable=False)
    #: A real column so the leader's wave phase scans the expansions still owing
    #: children instead of decoding every expansion the fleet has ever admitted.
    state: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    total_children: Mapped[int] = mapped_column(Integer, nullable=False)
    wave_size: Mapped[int] = mapped_column(Integer, nullable=False)
    data: Mapped[JsonObject] = mapped_column(JSON)


class ServiceReplicaHealthRow(Base):
    __tablename__ = "service_replica_health"
    #: Composite key on the replica, so one probe result upserts one row and a
    #: retired replica is forgotten by deleting exactly its own.
    service_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    replica_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class ServiceDecisionRow(Base):
    __tablename__ = "service_decisions"
    __table_args__ = (CheckConstraint("sequence >= 1", name="ck_service_decisions_sequence_positive"),)
    service_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    #: Per-service and monotonic. Not a global BIGSERIAL: the newest row for one
    #: service is the cooldown clock, and reading it must be a primary-key range
    #: scan rather than a sort over every service's history.
    sequence: Mapped[int] = mapped_column(Integer, primary_key=True)
    #: A real column so "when did this service last scale out" is answerable in
    #: SQL by an operator who is not going to extract JSON at 3am.
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    data: Mapped[JsonObject] = mapped_column(JSON)


class PlanePeerRow(Base):
    __tablename__ = "plane_peers"
    plane_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class BudgetGrantRow(Base):
    __tablename__ = "budget_grants"
    id: Mapped[str] = mapped_column(String(96), primary_key=True)
    org_id: Mapped[str | None] = mapped_column(String(128), index=True)
    project_id: Mapped[str | None] = mapped_column(String(128), index=True)
    grantee_plane_id: Mapped[str | None] = mapped_column(String(128), index=True)
    #: Indexed alongside ``state`` because the expiry sweep filters *and* pages on
    #: both -- exactly the lesson migration 0005 was written to record.
    state: Mapped[str | None] = mapped_column(String(32), index=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    issued_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class QuotaGrantRow(Base):
    __tablename__ = "quota_grants"
    id: Mapped[str] = mapped_column(String(96), primary_key=True)
    org_id: Mapped[str | None] = mapped_column(String(128), index=True)
    project_id: Mapped[str | None] = mapped_column(String(128), index=True)
    grantee_plane_id: Mapped[str | None] = mapped_column(String(128), index=True)
    #: ``state`` and ``expires_at`` indexed together for the same reason the
    #: budget grants are: the expiry sweep filters and pages on both.
    state: Mapped[str | None] = mapped_column(String(32), index=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    issued_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class ManagedArtifactRow(Base):
    __tablename__ = "managed_artifacts"
    __table_args__ = (
        PrimaryKeyConstraint("org_id", "project_id", "uri", name="pk_managed_artifacts_scoped"),
        CheckConstraint(
            "state IN ('pending_upload', 'active', 'deleting', 'deleted', 'quarantined')",
            name="ck_managed_artifacts_lifecycle_state",
        ),
        CheckConstraint(
            "record_generation >= 1",
            name="ck_managed_artifacts_record_generation_positive",
        ),
        Index("ix_managed_artifacts_scope_bytes", "org_id", "project_id", "size_bytes"),
        Index("ix_managed_artifacts_scope_created", "org_id", "project_id", "created_at", "uri"),
        Index("ix_managed_artifacts_scope_state_updated", "org_id", "project_id", "state", "updated_at"),
    )
    #: The physical and durable identity. A content-addressed URI can appear in
    #: every project without merging ownership or quota accounting. The explicit
    #: constraint name matches migration 0012, including create_schema databases
    #: that are later conditionally downgraded.
    org_id: Mapped[str] = mapped_column(String(128), index=True)
    project_id: Mapped[str] = mapped_column(String(128), index=True)
    uri: Mapped[str] = mapped_column(String(512))
    kind: Mapped[str | None] = mapped_column(String(32), index=True)
    state: Mapped[str] = mapped_column(String(32), index=True)
    record_generation: Mapped[int] = mapped_column(BigInteger)
    object_version: Mapped[str | None] = mapped_column(String(256))
    #: Typed accounting/state columns make quota and recovery bounded without
    #: trusting a JSON projection that could disagree with the locked row.
    size_bytes: Mapped[int] = mapped_column(BigInteger, default=0)
    created_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class ArtifactReferenceRow(Base):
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
    #: Durable identity is explicit rather than delegated to the display hash.
    org_id: Mapped[str] = mapped_column(String(128))
    project_id: Mapped[str] = mapped_column(String(128))
    uri: Mapped[str] = mapped_column(String(512))
    workload_id: Mapped[str] = mapped_column(String(96))
    id: Mapped[str] = mapped_column(String(200))
    released_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    created_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class IdempotencyRow(Base):
    __tablename__ = "idempotency_keys"
    __table_args__ = (UniqueConstraint("scope", "operation", "key", name="uq_idempotency_scope_operation_key"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    scope: Mapped[str] = mapped_column(String(256), index=True)
    operation: Mapped[str] = mapped_column(String(96))
    key: Mapped[str] = mapped_column(String(200))
    #: Indexed copy of the record's ``created_at`` so retention can both filter
    #: and page on the same column. Paging by ``id`` while filtering on a value
    #: inside ``data`` meant a prune could return 0 forever: the oldest rows sat
    #: past the LIMIT and every call re-scanned the same ineligible window.
    created_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class OutboxRow(Base):
    __tablename__ = "outbox"
    id: Mapped[str] = mapped_column(String(96), primary_key=True)
    state: Mapped[str] = mapped_column(String(32), index=True)
    available_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    claimed_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    #: Indexed copy of the record's ``updated_at``. ``available_at`` is set at
    #: enqueue and ``updated_at`` at settlement, so paging by the former while
    #: filtering on the latter let long-queued-but-recently-settled rows fill
    #: the LIMIT window and starve genuinely old rows behind them.
    updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    data: Mapped[JsonObject] = mapped_column(JSON)


class AuditEventRow(Base):
    __tablename__ = "audit_events"
    __table_args__ = (
        Index(
            "ix_audit_events_scope_type_occurred_at",
            "org_id",
            "project_id",
            "entity_type",
            "occurred_at",
        ),
    )
    sequence: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    id: Mapped[str] = mapped_column(String(96), unique=True, nullable=False)
    org_id: Mapped[str | None] = mapped_column(String(128), index=True)
    project_id: Mapped[str | None] = mapped_column(String(128), index=True)
    entity_type: Mapped[str] = mapped_column(String(64), index=True)
    entity_id: Mapped[str] = mapped_column(String(256), index=True)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    data: Mapped[JsonObject] = mapped_column(JSON)


__all__ = (
    "ApiTokenRow",
    "ArtifactReferenceRow",
    "AssistantConversationRow",
    "AssistantProviderRow",
    "AuditEventRow",
    "Base",
    "BudgetGrantRow",
    "BudgetRow",
    "CapacityPoolRow",
    "CellRow",
    "CellStageRow",
    "CredentialRotationRow",
    "ExpansionAdmissionRow",
    "IdempotencyRow",
    "InferenceDecisionRow",
    "InferenceDeploymentRow",
    "InferenceReplicaRow",
    "InviteRow",
    "LeaseRow",
    "ManagedArtifactRow",
    "OrganizationRow",
    "OutboxRow",
    "PlanePeerRow",
    "PolicyRow",
    "ProgressReportRow",
    "ProjectRow",
    "QuotaGrantRow",
    "QuotaRow",
    "ResearchPlanRow",
    "RoleGrantRow",
    "SchemaRevisionRow",
    "ServiceDecisionRow",
    "ServiceReplicaHealthRow",
    "TeamRequestRow",
    "UserRow",
    "WebhookRow",
    "WorkflowLaunchRow",
    "WorkflowRevisionRow",
    "WorkflowRow",
    "WorkloadRow",
    "WorkloadTopologyRow",
)
