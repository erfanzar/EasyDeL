# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Transactional persistence contracts and shared declarative session binders."""

from __future__ import annotations

import inspect
import os
import typing as tp
from dataclasses import dataclass
from datetime import datetime
from operator import attrgetter
from pathlib import Path

from eyvan import records as rec
from eyvan._internal.workspace import create_private_directory
from eyvan.server.service.federation import BudgetGrantRecord, PlanePeerRecord, QuotaGrantRecord


class TransientRepositoryError(RuntimeError):
    """A serializable transaction must be retried from a fresh snapshot."""


class LeaseAlreadyExists(RuntimeError):
    """A new lease would replace an existing lease identifier."""


class ReadOnlyQueryUnsupported(RuntimeError):
    """This repository cannot answer an ad-hoc read-only query."""


class ReadOnlyQueryResult(tp.NamedTuple):
    """One answered read-only query with explicit truncation flag."""

    columns: tuple[str, ...]
    rows: tuple[tuple[object, ...], ...]
    truncated: bool


class SchemaRevisionMismatch(RuntimeError):
    """The database schema revision does not match this build."""


class ArtifactProtectionCounts(tp.NamedTuple):
    """Unique ACTIVE artifacts protected in one scope: hold > reference > grace."""

    held: int
    referenced: int
    within_grace: int


class RepositorySession(tp.Protocol):
    """One atomic read/write view of Eyvan state."""

    async def get_workload(self, workload_id: str) -> rec.WorkloadRecord | None: ...
    async def list_workloads(
        self,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        state: rec.WorkloadState | None = None,
        states: frozenset[rec.WorkloadState] | None = None,
    ) -> list[rec.WorkloadRecord]: ...
    async def list_workloads_created_by(
        self, created_by: str, *, states: frozenset[rec.WorkloadState] | None = None
    ) -> list[rec.WorkloadRecord]: ...
    async def put_workload(self, workload: rec.WorkloadRecord) -> None: ...
    async def list_child_workloads(self, parent_workload_id: str) -> list[rec.WorkloadRecord]: ...
    async def get_cell(self, cell_id: str) -> rec.CellRecord | None: ...
    async def list_cells(
        self, *, state: rec.CellState | None = None, states: frozenset[rec.CellState] | None = None
    ) -> list[rec.CellRecord]: ...
    async def list_cells_for_autoscale_request(self, workload_id: str) -> list[rec.CellRecord]: ...
    async def put_cell(self, cell: rec.CellRecord) -> None: ...
    async def get_capacity_pool(self, pool_id: str) -> rec.CapacityPoolRecord | None: ...
    async def list_capacity_pools(self, *, fleet_name: str | None = None) -> list[rec.CapacityPoolRecord]: ...
    async def put_capacity_pool(self, pool: rec.CapacityPoolRecord) -> None: ...
    async def get_cell_reservation(self, reservation_id: str) -> rec.CellReservationRecord | None: ...
    async def put_cell_reservation(self, record: rec.CellReservationRecord) -> None: ...
    async def list_cell_reservations(
        self, *, pool_id: str | None = None, workload_id: str | None = None
    ) -> list[rec.CellReservationRecord]: ...
    async def get_lease(self, lease_id: str) -> rec.LeaseRecord | None: ...
    async def list_leases(
        self,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        workload_id: str | None = None,
        state: rec.LeaseState | None = None,
        states: frozenset[rec.LeaseState] | None = None,
    ) -> list[rec.LeaseRecord]: ...
    async def insert_lease(self, lease: rec.LeaseRecord) -> None:
        """Insert a new lease or raise LeaseAlreadyExists in the admitting transaction."""
        ...

    async def put_lease(self, lease: rec.LeaseRecord) -> None: ...
    async def get_policy(self, org_id: str, project_id: str) -> rec.PolicyRecord | None: ...
    async def list_policies(self, *, org_id: str | None = None) -> list[rec.PolicyRecord]: ...
    async def put_policy(self, policy: rec.PolicyRecord) -> None: ...
    async def get_quota(
        self, org_id: str, project_id: str | None, principal_id: str | None
    ) -> rec.QuotaRecord | None: ...
    async def list_quotas(
        self, *, org_id: str | None = None, project_id: str | None = None, principal_id: str | None = None
    ) -> list[rec.QuotaRecord]: ...
    async def put_quota(self, quota: rec.QuotaRecord) -> None: ...
    async def delete_quota(self, org_id: str, project_id: str | None, principal_id: str | None) -> bool: ...
    async def list_role_grants(self, *, subject: str | None = None) -> list[rec.RoleGrantRecord]: ...
    async def put_role_grant(self, grant: rec.RoleGrantRecord) -> None: ...
    async def delete_role_grant(self, key: tuple[str, str, str, str]) -> bool: ...
    async def get_local_grant(self, grant_id: str) -> rec.LocalGrantRecord | None: ...
    async def put_local_grant(self, grant: rec.LocalGrantRecord) -> None: ...
    async def list_local_grants(
        self, *, subject: str | None = None, org_id: str | None = None, project_id: str | None = None
    ) -> list[rec.LocalGrantRecord]: ...
    async def get_user(self, subject: str) -> rec.UserRecord | None: ...
    async def get_user_by_email(self, email: str) -> rec.UserRecord | None: ...
    async def list_users(self) -> list[rec.UserRecord]: ...
    async def put_user(self, user: rec.UserRecord) -> None: ...
    async def get_invite(self, invite_id: str) -> rec.InviteRecord | None: ...
    async def get_invite_by_token_hash(self, token_hash: str) -> rec.InviteRecord | None: ...
    async def list_invites(self) -> list[rec.InviteRecord]: ...
    async def put_invite(self, invite: rec.InviteRecord) -> None: ...
    async def get_api_token(self, token_id: str) -> rec.ApiTokenRecord | None: ...
    async def get_api_token_by_hash(self, token_hash: str) -> rec.ApiTokenRecord | None: ...
    async def list_api_tokens(self, *, subject: str | None = None) -> list[rec.ApiTokenRecord]: ...
    async def put_api_token(self, token: rec.ApiTokenRecord) -> None: ...
    async def get_team_request(self, request_id: str) -> rec.TeamRequestRecord | None: ...
    async def list_team_requests(
        self, *, subject: str | None = None, state: str | None = None
    ) -> list[rec.TeamRequestRecord]: ...
    async def put_team_request(self, request: rec.TeamRequestRecord) -> None: ...
    async def get_workload_watch(self, watch_id: str) -> rec.WorkloadWatchRecord | None: ...
    async def put_workload_watch(self, watch: rec.WorkloadWatchRecord) -> None: ...
    async def list_personal_watches(
        self,
        *,
        subject: str,
        org_id: str,
        project_id: str,
        now: datetime,
        workload_id: str | None = None,
        after_id: str | None = None,
        limit: int = 51,
    ) -> list[rec.WorkloadWatchRecord]: ...
    async def list_due_watch_deliveries(self, *, now: datetime, limit: int = 50) -> list[rec.WorkloadWatchRecord]: ...
    async def get_alert_ack(self, alert_id: str) -> rec.AlertAcknowledgmentRecord | None: ...
    async def put_alert_ack(self, ack: rec.AlertAcknowledgmentRecord) -> None: ...
    async def get_assistant_provider(self, provider_id: str) -> rec.AssistantProviderRecord | None: ...
    async def list_assistant_providers(self) -> list[rec.AssistantProviderRecord]: ...
    async def put_assistant_provider(self, provider: rec.AssistantProviderRecord) -> None: ...
    async def delete_assistant_provider(self, provider_id: str) -> bool: ...
    async def get_assistant_conversation(self, conversation_id: str) -> rec.AssistantConversationRecord | None: ...
    async def list_assistant_conversations(self, *, subject: str) -> list[rec.AssistantConversationRecord]: ...
    async def put_assistant_conversation(self, conversation: rec.AssistantConversationRecord) -> None: ...
    async def delete_assistant_conversation(self, conversation_id: str) -> bool: ...
    async def get_research_plan(self, plan_id: str) -> rec.ResearchPlanRecord | None: ...
    async def list_research_plans(
        self, *, subject: str | None = None, states: frozenset[str] | None = None
    ) -> list[rec.ResearchPlanRecord]: ...
    async def put_research_plan(self, plan: rec.ResearchPlanRecord) -> None: ...
    async def delete_research_plan(self, plan_id: str) -> bool: ...
    async def get_workflow(self, workflow_id: str) -> rec.WorkflowRecord | None: ...
    async def put_workflow(self, workflow: rec.WorkflowRecord) -> None: ...
    async def delete_workflow(self, workflow_id: str) -> None: ...
    async def list_workflows(
        self, *, org_id: str | None = None, project_id: str | None = None, include_archived: bool = False
    ) -> list[rec.WorkflowRecord]: ...
    async def get_workflow_revision(self, workflow_id: str, version: int) -> rec.WorkflowRevisionRecord | None: ...
    async def put_workflow_revision(self, revision: rec.WorkflowRevisionRecord) -> None: ...
    async def list_workflow_revisions(self, workflow_id: str) -> list[rec.WorkflowRevisionRecord]: ...
    async def put_workflow_launch(self, launch: rec.WorkflowLaunchRecord) -> None: ...
    async def list_workflow_launches(
        self, workflow_id: str, *, limit: int | None = None
    ) -> list[rec.WorkflowLaunchRecord]: ...
    async def get_workflow_launch_by_workload(self, workload_id: str) -> rec.WorkflowLaunchRecord | None: ...
    async def get_inference_deployment(self, deployment_id: str) -> rec.InferenceDeploymentRecord | None: ...
    async def get_inference_deployment_by_slug(
        self, org_id: str, project_id: str, slug: str
    ) -> rec.InferenceDeploymentRecord | None: ...
    async def get_inference_deployment_by_api_key_sha256(
        self, api_key_sha256: str
    ) -> rec.InferenceDeploymentRecord | None: ...
    async def get_inference_deployment_by_coordinator_workload(
        self, coordinator_workload_id: str
    ) -> rec.InferenceDeploymentRecord | None: ...
    async def list_inference_deployments(
        self,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        state: rec.InferenceDeploymentState | None = None,
        states: frozenset[rec.InferenceDeploymentState] | None = None,
    ) -> list[rec.InferenceDeploymentRecord]: ...
    async def put_inference_deployment(self, deployment: rec.InferenceDeploymentRecord) -> None: ...
    async def delete_inference_deployment(self, deployment_id: str) -> None: ...
    async def get_inference_replica(self, replica_id: str) -> rec.InferenceReplicaRecord | None: ...
    async def list_inference_replicas(
        self, deployment_id: str | None = None, *, states: frozenset[rec.InferenceReplicaState] | None = None
    ) -> list[rec.InferenceReplicaRecord]: ...
    async def put_inference_replica(self, replica: rec.InferenceReplicaRecord) -> None: ...
    async def delete_inference_replica(self, replica_id: str) -> bool: ...
    async def list_inference_decisions(
        self, deployment_id: str, *, limit: int = 50
    ) -> list[rec.InferenceDecisionRecord]: ...
    async def put_inference_decision(self, decision: rec.InferenceDecisionRecord) -> None: ...
    async def delete_inference_decisions_before(self, deployment_id: str, *, sequence: int) -> int: ...
    async def get_organization(self, org_id: str) -> rec.OrganizationRecord | None: ...
    async def list_organizations(self) -> list[rec.OrganizationRecord]: ...
    async def put_organization(self, organization: rec.OrganizationRecord) -> None: ...
    async def get_project(self, org_id: str, project_id: str) -> rec.ProjectRecord | None: ...
    async def list_projects(self, *, org_id: str | None = None) -> list[rec.ProjectRecord]: ...
    async def put_project(self, project: rec.ProjectRecord) -> None: ...
    async def get_budget(self, org_id: str, project_id: str) -> rec.BudgetRecord | None: ...
    async def list_budgets(self, *, org_id: str | None = None) -> list[rec.BudgetRecord]: ...
    async def put_budget(self, budget: rec.BudgetRecord) -> None: ...
    async def get_webhook(self, webhook_id: str) -> rec.WebhookRecord | None: ...
    async def list_webhooks(
        self, *, org_id: str | None = None, project_id: str | None = None
    ) -> list[rec.WebhookRecord]: ...
    async def put_webhook(self, webhook: rec.WebhookRecord) -> None: ...
    async def delete_webhook(self, webhook_id: str) -> None: ...
    async def get_managed_artifact(self, org_id: str, project_id: str, uri: str) -> rec.ManagedArtifactRecord | None: ...
    async def put_managed_artifact(self, record: rec.ManagedArtifactRecord) -> None: ...
    async def list_managed_artifacts(
        self, *, org_id: str, project_id: str, kind: str | None = None, limit: int = 1000
    ) -> list[rec.ManagedArtifactRecord]: ...
    async def list_managed_artifacts_page(
        self, *, org_id: str, project_id: str, after_uri: str | None, limit: int
    ) -> list[rec.ManagedArtifactRecord]: ...
    async def list_managed_artifact_projects(self, *, limit: int = 1000) -> list[tuple[str, str]]: ...
    async def list_managed_artifacts_by_state(
        self,
        *,
        state: rec.ManagedArtifactState,
        org_id: str | None = None,
        project_id: str | None = None,
        updated_before: datetime | None = None,
        limit: int = 100,
    ) -> list[rec.ManagedArtifactRecord]: ...
    async def list_collectable_managed_artifacts(
        self,
        *,
        org_id: str,
        project_id: str,
        now: datetime,
        grace_period_s: float,
        retention_by_kind: tp.Mapping[str, float | None],
        limit: int = 100,
    ) -> list[rec.ManagedArtifactRecord]: ...
    async def count_managed_artifact_protections(
        self,
        *,
        org_id: str,
        project_id: str,
        now: datetime,
        grace_period_s: float,
        retention_by_kind: tp.Mapping[str, float | None],
    ) -> ArtifactProtectionCounts: ...
    async def sum_managed_artifact_bytes(self, *, org_id: str, project_id: str | None = None) -> int: ...
    async def count_managed_artifacts(self, *, org_id: str, project_id: str | None = None) -> int: ...
    async def sum_all_managed_artifact_bytes(self) -> int: ...
    async def put_artifact_reference(self, record: rec.ArtifactReferenceRecord) -> None: ...
    async def list_artifact_references(
        self,
        *,
        org_id: str,
        project_id: str,
        uri: str | None = None,
        workload_id: str | None = None,
        active_only: bool = False,
    ) -> list[rec.ArtifactReferenceRecord]: ...
    async def put_progress_report(self, workload_id: str, report: rec.UserProgressReport) -> None: ...
    async def list_progress_reports(self, workload_id: str) -> list[rec.UserProgressReport]: ...
    async def get_cell_stage(self, cell_id: str, asset: str) -> rec.CellStageRecord | None: ...
    async def put_cell_stage(self, stage: rec.CellStageRecord) -> None: ...
    async def delete_cell_stage(self, cell_id: str, asset: str) -> None: ...
    async def list_cell_stages(
        self, *, cell_id: str | None = None, assets: tp.Sequence[str] | None = None
    ) -> list[rec.CellStageRecord]: ...
    async def get_workload_topology(self, workload_id: str, attempt: int) -> rec.WorkloadAttemptTopology | None: ...
    async def put_workload_topology(self, topology: rec.WorkloadAttemptTopology) -> None: ...
    async def list_workload_topologies(self, workload_id: str) -> list[rec.WorkloadAttemptTopology]: ...
    async def get_credential_rotation(self, credential: str, generation: int) -> rec.CredentialRotationRecord | None: ...
    async def put_credential_rotation(self, rotation: rec.CredentialRotationRecord) -> None: ...
    async def latest_credential_rotation(self, credential: str) -> rec.CredentialRotationRecord | None: ...
    async def get_expansion_admission(self, workload_id: str) -> rec.ExpansionAdmissionRecord | None: ...
    async def put_expansion_admission(self, record: rec.ExpansionAdmissionRecord) -> None: ...
    async def list_expansion_admissions(
        self, *, state: rec.ExpansionAdmissionState | None = None
    ) -> list[rec.ExpansionAdmissionRecord]: ...
    async def list_service_replica_health(self, service_id: str) -> list[rec.ServiceReplicaHealthRecord]: ...
    async def put_service_replica_health(self, record: rec.ServiceReplicaHealthRecord) -> None: ...
    async def delete_service_replica_health(self, service_id: str, replica_id: str) -> bool: ...
    async def list_service_decisions(self, service_id: str, *, limit: int = 50) -> list[rec.ServiceDecisionRecord]: ...
    async def put_service_decision(self, record: rec.ServiceDecisionRecord) -> None: ...
    async def delete_service_decisions_before(self, service_id: str, *, sequence: int) -> int: ...
    async def get_plane_peer(self, plane_id: str) -> PlanePeerRecord | None: ...
    async def put_plane_peer(self, peer: PlanePeerRecord) -> None: ...
    async def list_plane_peers(self) -> list[PlanePeerRecord]: ...
    async def get_budget_grant(self, grant_id: str) -> BudgetGrantRecord | None: ...
    async def put_budget_grant(self, grant: BudgetGrantRecord) -> None: ...
    async def list_budget_grants(
        self, *, org_id: str | None = None, project_id: str | None = None, grantee_plane_id: str | None = None
    ) -> list[BudgetGrantRecord]: ...
    async def get_quota_grant(self, grant_id: str) -> QuotaGrantRecord | None: ...
    async def put_quota_grant(self, grant: QuotaGrantRecord) -> None: ...
    async def list_quota_grants(
        self, *, org_id: str | None = None, project_id: str | None = None, grantee_plane_id: str | None = None
    ) -> list[QuotaGrantRecord]: ...
    async def get_idempotency(self, scope: str, operation: str, key: str) -> rec.IdempotencyRecord | None: ...
    async def put_idempotency(self, record: rec.IdempotencyRecord) -> None: ...
    async def get_outbox(self, record_id: str) -> rec.OutboxRecord | None: ...
    async def put_outbox(self, record: rec.OutboxRecord) -> None: ...
    async def list_outbox(
        self, *, state: rec.OutboxState | None = None, limit: int = 100, created_before: datetime | None = None
    ) -> list[rec.OutboxRecord]: ...
    async def list_outbox_for_aggregates(
        self, aggregate_type: str, aggregate_generations: tp.Mapping[str, int], topic: str | None = None
    ) -> list[rec.OutboxRecord]: ...
    async def prune_outbox(self, *, before: datetime, limit: int = 1000) -> int: ...
    async def prune_events(self, *, before: datetime, limit: int = 1000) -> int: ...
    async def prune_idempotency(self, *, before: datetime, limit: int = 1000) -> int: ...
    async def prune_workload_watches(self, *, before: datetime, limit: int = 1000) -> int: ...
    async def prune_deleted_cells(self, *, before: datetime, limit: int = 1000) -> int: ...
    async def append_event(self, event: rec.AuditEvent) -> rec.AuditEvent: ...
    async def list_events(
        self,
        *,
        after_sequence: int = 0,
        org_id: str | None = None,
        project_id: str | None = None,
        entity_type: str | None = None,
        entity_id: str | None = None,
        occurred_at_or_after: datetime | None = None,
        occurred_before: datetime | None = None,
        newest_first: bool = False,
        limit: int = 100,
    ) -> list[rec.AuditEvent]: ...


class Repository(tp.Protocol):
    """Repository capable of opening serializable application transactions."""

    async def open(self) -> None: ...
    async def close(self) -> None: ...
    def transaction(self) -> tp.AsyncContextManager[RepositorySession]: ...
    async def ping(self) -> None: ...
    async def wait_for_events(
        self,
        *,
        after_sequence: int,
        org_id: str | None = None,
        project_id: str | None = None,
        timeout: float | None = None,
    ) -> list[rec.AuditEvent]: ...
    async def snapshot_claimable_outbox_ids(self, *, limit: int = 10) -> tuple[str, ...]: ...
    async def claim_outbox_id(
        self, *, worker_id: str, command_id: str, lease_seconds: int = 60
    ) -> rec.OutboxRecord | None: ...
    async def claim_outbox(
        self, *, worker_id: str, limit: int = 10, lease_seconds: int = 60
    ) -> list[rec.OutboxRecord]: ...


def ensure_private_dir(path: Path) -> None:
    """Create ``path`` if absent and tighten permissions to owner-only ``0o700``."""

    create_private_directory(path)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


def high_water_pool_cell_ids(cell_pools: tp.Iterable[tuple[str, str | None]]) -> set[str]:
    """Return the highest-indexed cell id per ``(pool_id, prefix)`` so pruning never rewinds pool counters."""

    best: dict[tuple[str, str], tuple[int, str]] = {}
    for cell_id, pool_id in cell_pools:
        if not pool_id:
            continue
        prefix, sep, suffix = cell_id.rpartition("-")
        if not sep or not suffix.isdigit():
            continue
        key, index = (pool_id, prefix), int(suffix)
        current = best.get(key)
        if current is None or index > current[0]:
            best[key] = (index, cell_id)
    return {cell_id for _index, cell_id in best.values()}


# --- Shared declarative CRUD / get_by / list method specs ---

SORT_ID = attrgetter("id")
SORT_CREATED_ID = attrgetter("created_at", "id")
SORT_UPDATED_ID = attrgetter("updated_at", "id")
SORT_ORG_PROJ = attrgetter("org_id", "project_id")
SORT_ISSUED_ID = attrgetter("issued_at", "id")


def _quota_sort(i: tp.Any) -> tuple[str, str, str]:
    return (i.org_id, i.project_id or "", i.principal_id or "")


def _provider_sort(i: tp.Any) -> tuple[str, str]:
    return (i.name.lower(), i.id)


def bind_args(
    name: str, params: tuple[str, ...], args: tuple[tp.Any, ...], kwargs: dict[str, tp.Any]
) -> tuple[tp.Any, ...]:
    if len(args) > len(params):
        raise TypeError(f"{name}() takes {len(params)} positional argument(s) but {len(args)} were given")
    if not kwargs:
        if len(args) != len(params):
            raise TypeError(f"{name}() takes {len(params)} positional argument(s) but {len(args)} were given")
        return args
    values = list(args)
    for param in params[len(args) :]:
        if param not in kwargs:
            raise TypeError(f"{name}() missing required argument: {param!r}")
        values.append(kwargs.pop(param))
    if kwargs:
        raise TypeError(f"{name}() got an unexpected keyword argument {next(iter(kwargs))!r}")
    return tuple(values)


@dataclass(frozen=True, slots=True)
class CrudDef:
    entity: str
    table: str
    sql_ops: str
    state_ops: str
    params: tuple[str, ...]
    sql_key: str = ""
    state_gkey: str = ""
    state_pkey: tp.Callable[[tp.Any], tp.Any] = SORT_ID
    sql_lock: bool = True


def _cd(
    entity: str,
    table: str,
    ops: str = "gp",
    params: str | None = None,
    sql_key: str = "",
    state_gkey: str = "",
    state_pkey: tp.Callable[[tp.Any], tp.Any] = SORT_ID,
    *,
    sql_ops: str | None = None,
    state_ops: str | None = None,
    sql_lock: bool = True,
) -> CrudDef:
    p = (f"{entity}_id",) if params is None else tuple(params.split())
    return CrudDef(
        entity,
        table,
        ops if sql_ops is None else sql_ops,
        ops if state_ops is None else state_ops,
        p,
        sql_key,
        state_gkey,
        state_pkey,
        sql_lock,
    )


_G_KEY = attrgetter("key")
_G_SUBJ = attrgetter("subject")
_G_WL = attrgetter("workload_id")

CRUD_DEFS: tp.Final[tuple[CrudDef, ...]] = (
    _cd("workload", "workloads"),
    _cd("cell", "cells"),
    _cd("capacity_pool", "capacity_pools", params="pool_id"),
    _cd("cell_reservation", "cell_reservations", params="reservation_id"),
    _cd("lease", "leases"),
    _cd("policy", "policies", "gp", "org_id project_id", "hash:policy", "tuple", SORT_ORG_PROJ),
    _cd("quota", "quotas", "gpd", "org_id project_id principal_id", "quota", "quota", _quota_sort),
    _cd("budget", "budgets", "gp", "org_id project_id", "hash:budget", "tuple", SORT_ORG_PROJ),
    _cd("webhook", "webhooks", "gpD"),
    _cd("role_grant", "role_grants", "pd", "key", "role_grant", "", _G_KEY, sql_lock=False),
    _cd("local_grant", "local_grants", params="grant_id"),
    _cd("user", "users", "gp", "subject", "", "", _G_SUBJ),
    _cd("invite", "invites"),
    _cd("api_token", "api_tokens", params="token_id"),
    _cd("team_request", "team_requests", params="request_id"),
    _cd("workload_watch", "workload_watches", params="watch_id"),
    _cd("alert_ack", "alert_acks", params="alert_id"),
    _cd("assistant_provider", "assistant_providers", "gpd", "provider_id"),
    _cd("assistant_conversation", "assistant_conversations", "gpd", "conversation_id"),
    _cd("research_plan", "research_plans", "gpd", "plan_id"),
    _cd("workflow", "workflows"),
    _cd("workflow_revision", "workflow_revisions", "gp", "workflow_id version", "dict", "tuple", _G_KEY),
    _cd("workflow_launch", "workflow_launches", sql_ops="p", state_ops=""),
    _cd("inference_deployment", "inference_deployments", params="deployment_id", sql_ops="gp", state_ops="g"),
    _cd("inference_replica", "inference_replicas", "gpd", "replica_id", "", "", attrgetter("replica_id")),
    _cd("inference_decision", "inference_decisions", "p", state_pkey=_G_KEY),
    _cd("organization", "organizations", params="org_id"),
    _cd("project", "projects", "gp", "org_id project_id", "pair:org_id:id", "tuple", _G_KEY),
    _cd("cell_stage", "cell_stages", "gpD", "cell_id asset", "dict", "tuple", attrgetter("cell_id", "asset")),
    _cd(
        "workload_topology",
        "workload_topologies",
        "gp",
        "workload_id attempt",
        "dict",
        "tuple",
        attrgetter("workload_id", "attempt"),
    ),
    _cd(
        "credential_rotation",
        "credential_rotations",
        "gp",
        "credential generation",
        "dict",
        "tuple",
        attrgetter("credential", "generation"),
    ),
    _cd(
        "expansion_admission",
        "expansion_admissions",
        params="workload_id",
        sql_ops="p",
        state_ops="gp",
        state_pkey=_G_WL,
    ),
    _cd("service_replica_health", "service_replica_health", "pd", "service_id replica_id", "dict", "tuple", _G_KEY),
    _cd("service_decision", "service_decisions", "p", state_pkey=_G_KEY),
    _cd("plane_peer", "plane_peers", "gp", "plane_id", "", "", attrgetter("plane_id")),
    _cd("budget_grant", "budget_grants", params="grant_id"),
    _cd("quota_grant", "quota_grants", params="grant_id"),
    _cd(
        "managed_artifact",
        "managed_artifacts",
        params="org_id project_id uri",
        sql_ops="p",
        state_ops="gp",
        state_gkey="tuple",
        state_pkey=attrgetter("org_id", "project_id", "uri"),
    ),
    _cd(
        "artifact_reference",
        "artifact_references",
        "p",
        state_pkey=attrgetter("org_id", "project_id", "uri", "workload_id"),
    ),
    _cd("idempotency", "idempotency", params="scope operation key", sql_ops="", state_ops="g", state_gkey="tuple"),
    _cd("outbox", "outbox", params="record_id"),
)


@dataclass(frozen=True, slots=True)
class GetByDef:
    method: str
    table: str
    cols: tuple[str, ...]
    lower: bool = False
    sql_lock: bool = False
    sql_first: bool = False
    sql_only: bool = False


GET_BY_DEFS: tp.Final[tuple[GetByDef, ...]] = (
    GetByDef("get_user_by_email", "users", ("email",), lower=True, sql_first=True),
    GetByDef("get_invite_by_token_hash", "invites", ("token_hash",), sql_lock=True, sql_first=True),
    GetByDef("get_api_token_by_hash", "api_tokens", ("token_hash",), sql_first=True),
    GetByDef("get_workflow_launch_by_workload", "workflow_launches", ("workload_id",)),
    GetByDef(
        "get_inference_deployment_by_slug", "inference_deployments", ("org_id", "project_id", "slug"), sql_lock=True
    ),
    GetByDef("get_inference_deployment_by_api_key_sha256", "inference_deployments", ("api_key_sha256",)),
    GetByDef("get_inference_deployment_by_coordinator_workload", "inference_deployments", ("coordinator_workload_id",)),
    GetByDef("get_expansion_admission", "expansion_admissions", ("workload_id",), sql_only=True),
)


@dataclass(frozen=True, slots=True)
class ListDef:
    method: str
    table: str
    eq: tuple[str, ...] = ()
    states: bool = False
    pos: tuple[str, bool] | None = None
    req_kw: tuple[str, ...] = ()
    sort_key: tp.Callable[[tp.Any], tp.Any] | None = None
    reverse: bool = False
    sql_order: tuple[str, ...] = ()
    sql_sort: bool = True
    sql_lock: bool = False
    sql_post: bool = False


def _ld(
    method: str,
    table: str,
    eq: str = "",
    sort_key: tp.Callable[[tp.Any], tp.Any] | None = None,
    *,
    sql_order: str = "",
    **kw: tp.Any,
) -> ListDef:
    return ListDef(
        method=method, table=table, eq=tuple(eq.split()), sort_key=sort_key, sql_order=tuple(sql_order.split()), **kw
    )


LIST_DEFS: tp.Final[tuple[ListDef, ...]] = (
    _ld("list_workloads", "workloads", "org_id project_id state", SORT_CREATED_ID, states=True, sql_post=True),
    _ld("list_cells", "cells", "state", SORT_ID, states=True, sql_post=True),
    _ld(
        "list_capacity_pools", "capacity_pools", "fleet_name", attrgetter("fleet_name", "node_type", "id"), sql_post=True
    ),
    _ld(
        "list_cell_reservations",
        "cell_reservations",
        "pool_id workload_id",
        attrgetter("starts_at", "id"),
        sql_order="starts_at id",
        sql_sort=False,
        sql_post=True,
    ),
    _ld("list_leases", "leases", "org_id project_id workload_id state", SORT_CREATED_ID, states=True, sql_post=True),
    _ld("list_policies", "policies", "org_id", SORT_ORG_PROJ, sql_post=True),
    _ld("list_quotas", "quotas", "org_id project_id principal_id", _quota_sort, sql_post=True),
    _ld("list_role_grants", "role_grants", "subject", _G_KEY, sql_post=True),
    _ld(
        "list_local_grants",
        "local_grants",
        "subject org_id project_id",
        SORT_CREATED_ID,
        sql_order="created_at id",
        sql_sort=False,
        sql_post=True,
    ),
    _ld("list_users", "users", "", _G_SUBJ),
    _ld("list_invites", "invites", "", SORT_CREATED_ID),
    _ld("list_api_tokens", "api_tokens", "subject", SORT_CREATED_ID),
    _ld("list_team_requests", "team_requests", "subject state", SORT_CREATED_ID),
    _ld("list_assistant_providers", "assistant_providers", "", _provider_sort),
    _ld(
        "list_assistant_conversations",
        "assistant_conversations",
        "subject",
        SORT_UPDATED_ID,
        req_kw=("subject",),
        reverse=True,
    ),
    _ld("list_research_plans", "research_plans", "subject", SORT_CREATED_ID, states=True),
    _ld(
        "list_workflow_revisions",
        "workflow_revisions",
        "workflow_id",
        attrgetter("version"),
        pos=("workflow_id", True),
        sql_order="version",
    ),
    _ld(
        "list_inference_deployments",
        "inference_deployments",
        "org_id project_id state",
        SORT_UPDATED_ID,
        states=True,
        reverse=True,
        sql_post=True,
    ),
    _ld(
        "list_inference_replicas",
        "inference_replicas",
        "deployment_id",
        attrgetter("created_at", "replica_id"),
        states=True,
        pos=("deployment_id", False),
        sql_post=True,
    ),
    _ld("list_organizations", "organizations", "", SORT_ID),
    _ld("list_projects", "projects", "org_id", attrgetter("org_id", "id"), sql_post=True),
    _ld("list_budgets", "budgets", "org_id", SORT_ORG_PROJ, sql_post=True),
    _ld("list_webhooks", "webhooks", "org_id project_id", SORT_ID),
    _ld(
        "list_workload_topologies",
        "workload_topologies",
        "workload_id",
        attrgetter("attempt"),
        pos=("workload_id", True),
        sql_order="attempt",
        sql_sort=False,
    ),
    _ld("list_expansion_admissions", "expansion_admissions", "state", SORT_ID, sql_order="id", sql_sort=False),
    _ld(
        "list_service_replica_health",
        "service_replica_health",
        "service_id",
        attrgetter("replica_id"),
        pos=("service_id", True),
        sql_order="replica_id",
        sql_sort=False,
        sql_lock=True,
    ),
    _ld("list_plane_peers", "plane_peers", "", attrgetter("plane_id"), sql_order="plane_id", sql_sort=False),
    _ld(
        "list_budget_grants",
        "budget_grants",
        "org_id project_id grantee_plane_id",
        SORT_ISSUED_ID,
        sql_order="issued_at id",
        sql_sort=False,
    ),
    _ld(
        "list_quota_grants",
        "quota_grants",
        "org_id project_id grantee_plane_id",
        SORT_ISSUED_ID,
        sql_order="issued_at id",
        sql_sort=False,
    ),
)


def _proto_meta(name: str, fallback: tuple[str, ...]) -> tuple[tuple[str, ...], inspect.Signature | None]:
    proto = getattr(RepositorySession, name, None)
    if proto is None:
        return fallback, None
    sig = inspect.signature(proto)
    return tuple(p for p in sig.parameters if p != "self"), sig


def bind_crud_methods(
    cls: type[tp.Any],
    *,
    is_sql: bool,
    on_get: tp.Callable[[tp.Any, CrudDef, tuple[tp.Any, ...]], tp.Any],
    on_put: tp.Callable[[tp.Any, CrudDef, tp.Any], tp.Any],
    on_delete: tp.Callable[[tp.Any, CrudDef, tuple[tp.Any, ...]], tp.Any],
    on_get_by: tp.Callable[[tp.Any, GetByDef, tuple[tp.Any, ...]], tp.Any],
) -> None:
    """Bind all declarative ``CRUD_DEFS`` and ``GET_BY_DEFS`` methods onto a session class."""

    def _attach(nm: str, fn: tp.Any, sig: inspect.Signature | None) -> None:
        fn.__name__ = nm
        if sig is not None:
            fn.__signature__ = sig
        setattr(cls, nm, fn)

    def _make_get(spec: CrudDef, nm: str, params: tuple[str, ...]) -> tp.Any:
        async def _g(self: tp.Any, *args: tp.Any, **kw: tp.Any) -> tp.Any:
            return await on_get(self, spec, bind_args(nm, params, args, kw))

        return _g

    def _make_put(spec: CrudDef, nm: str, params: tuple[str, ...]) -> tp.Any:
        async def _p(self: tp.Any, *args: tp.Any, **kw: tp.Any) -> None:
            (record,) = bind_args(nm, params, args, kw)
            await on_put(self, spec, record)

        return _p

    def _make_del(spec: CrudDef, nm: str, params: tuple[str, ...], return_bool: bool) -> tp.Any:
        async def _d(self: tp.Any, *args: tp.Any, **kw: tp.Any) -> tp.Any:
            removed = await on_delete(self, spec, bind_args(nm, params, args, kw))
            return removed if return_bool else None

        return _d

    def _make_get_by(gb: GetByDef, params: tuple[str, ...]) -> tp.Any:
        async def _gb(self: tp.Any, *args: tp.Any, **kw: tp.Any) -> tp.Any:
            return await on_get_by(self, gb, bind_args(gb.method, params, args, kw))

        return _gb

    for spec in CRUD_DEFS:
        ops = spec.sql_ops if is_sql else spec.state_ops
        if "g" in ops:
            nm = f"get_{spec.entity}"
            params, sig = _proto_meta(nm, spec.params)
            _attach(nm, _make_get(spec, nm, params), sig)
        if "p" in ops:
            nm = f"put_{spec.entity}"
            params, sig = _proto_meta(nm, ("record",))
            _attach(nm, _make_put(spec, nm, params), sig)
        if "d" in ops or "D" in ops:
            nm = f"delete_{spec.entity}"
            params, sig = _proto_meta(nm, spec.params)
            _attach(nm, _make_del(spec, nm, params, "d" in ops), sig)

    for gb in GET_BY_DEFS:
        if not is_sql and gb.sql_only:
            continue
        params, sig = _proto_meta(gb.method, gb.cols)
        _attach(gb.method, _make_get_by(gb, params), sig)


def bind_list_methods(
    cls: type[tp.Any], dispatch: tp.Callable[[tp.Any, ListDef, dict[str, tp.Any] | None, tp.Any], tp.Any]
) -> None:
    """Bind all declarative ``LIST_DEFS`` methods onto a session class."""

    for spec in LIST_DEFS:
        allowed = frozenset(spec.eq) | ({"states"} if spec.states else set())

        def _make(s: ListDef, ak: frozenset[str]) -> tp.Any:
            async def _fn(self: tp.Any, *args: tp.Any, **kwargs: tp.Any) -> list[tp.Any]:
                eq: dict[str, tp.Any] = {}
                if args:
                    if s.pos is None or len(args) > 1:
                        raise TypeError(f"{s.method}() takes at most {0 if s.pos is None else 1} positional argument(s)")
                    if s.pos[0] in kwargs:
                        raise TypeError(f"{s.method}() got multiple values for argument {s.pos[0]!r}")
                    eq[s.pos[0]] = args[0]
                elif s.pos is not None and s.pos[1] and s.pos[0] not in kwargs:
                    raise TypeError(f"{s.method}() missing required argument: {s.pos[0]!r}")
                for k in s.req_kw:
                    if k not in kwargs:
                        raise TypeError(f"{s.method}() missing required keyword-only argument: {k!r}")
                states = kwargs.pop("states", None) if s.states else None
                for k, v in kwargs.items():
                    if k not in ak:
                        raise TypeError(f"{s.method}() got an unexpected keyword argument {k!r}")
                    eq[k] = v
                return await dispatch(self, s, eq or None, states)

            _fn.__name__ = s.method
            return _fn

        setattr(cls, spec.method, _make(spec, allowed))
