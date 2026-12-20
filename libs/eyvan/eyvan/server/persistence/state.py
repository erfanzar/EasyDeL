# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared typed state and transactional behavior for local repositories."""

from __future__ import annotations

import asyncio
import typing as tp
from collections.abc import Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, fields
from datetime import datetime, timedelta
from operator import attrgetter
from types import MappingProxyType

from pydantic import BaseModel

from eyvan import records as rec
from eyvan.server.persistence.base import (
    SORT_CREATED_ID,
    SORT_ID,
    SORT_UPDATED_ID,
    ArtifactProtectionCounts,
    CrudDef,
    GetByDef,
    LeaseAlreadyExists,
    ListDef,
    ReadOnlyQueryUnsupported,
    RepositorySession,
    bind_crud_methods,
    bind_list_methods,
    high_water_pool_cell_ids,
)
from eyvan.server.service.federation import BudgetGrantRecord, PlanePeerRecord, QuotaGrantRecord

_PRUNABLE_OUTBOX_STATES = frozenset({rec.OutboxState.SUCCEEDED, rec.OutboxState.DISCARDED})
_T = tp.TypeVar("_T")


@dataclass(slots=True)
class ControlPlaneState:
    """Complete typed state held by one single-process repository."""

    workloads: dict[str, rec.WorkloadRecord] = field(default_factory=dict)
    cells: dict[str, rec.CellRecord] = field(default_factory=dict)
    capacity_pools: dict[str, rec.CapacityPoolRecord] = field(default_factory=dict)
    cell_reservations: dict[str, rec.CellReservationRecord] = field(default_factory=dict)
    leases: dict[str, rec.LeaseRecord] = field(default_factory=dict)
    policies: dict[tuple[str, str], rec.PolicyRecord] = field(default_factory=dict)
    quotas: dict[tuple[str, str, str], rec.QuotaRecord] = field(default_factory=dict)
    budgets: dict[tuple[str, str], rec.BudgetRecord] = field(default_factory=dict)
    webhooks: dict[str, rec.WebhookRecord] = field(default_factory=dict)
    role_grants: dict[tuple[str, str, str, str], rec.RoleGrantRecord] = field(default_factory=dict)
    local_grants: dict[str, rec.LocalGrantRecord] = field(default_factory=dict)
    users: dict[str, rec.UserRecord] = field(default_factory=dict)
    invites: dict[str, rec.InviteRecord] = field(default_factory=dict)
    api_tokens: dict[str, rec.ApiTokenRecord] = field(default_factory=dict)
    team_requests: dict[str, rec.TeamRequestRecord] = field(default_factory=dict)
    workload_watches: dict[str, rec.WorkloadWatchRecord] = field(default_factory=dict)
    alert_acks: dict[str, rec.AlertAcknowledgmentRecord] = field(default_factory=dict)
    assistant_providers: dict[str, rec.AssistantProviderRecord] = field(default_factory=dict)
    assistant_conversations: dict[str, rec.AssistantConversationRecord] = field(default_factory=dict)
    research_plans: dict[str, rec.ResearchPlanRecord] = field(default_factory=dict)
    workflows: dict[str, rec.WorkflowRecord] = field(default_factory=dict)
    workflow_revisions: dict[tuple[str, int], rec.WorkflowRevisionRecord] = field(default_factory=dict)
    workflow_launches: dict[str, rec.WorkflowLaunchRecord] = field(default_factory=dict)
    inference_deployments: dict[str, rec.InferenceDeploymentRecord] = field(default_factory=dict)
    inference_replicas: dict[str, rec.InferenceReplicaRecord] = field(default_factory=dict)
    inference_decisions: dict[tuple[str, int], rec.InferenceDecisionRecord] = field(default_factory=dict)
    organizations: dict[str, rec.OrganizationRecord] = field(default_factory=dict)
    projects: dict[tuple[str, str], rec.ProjectRecord] = field(default_factory=dict)
    progress_reports: dict[str, dict[int, rec.UserProgressReport]] = field(default_factory=dict)
    workload_topologies: dict[tuple[str, int], rec.WorkloadAttemptTopology] = field(default_factory=dict)
    credential_rotations: dict[tuple[str, int], rec.CredentialRotationRecord] = field(default_factory=dict)
    cell_stages: dict[tuple[str, str], rec.CellStageRecord] = field(default_factory=dict)
    expansion_admissions: dict[str, rec.ExpansionAdmissionRecord] = field(default_factory=dict)
    service_replica_health: dict[tuple[str, str], rec.ServiceReplicaHealthRecord] = field(default_factory=dict)
    service_decisions: dict[tuple[str, int], rec.ServiceDecisionRecord] = field(default_factory=dict)
    plane_peers: dict[str, PlanePeerRecord] = field(default_factory=dict)
    budget_grants: dict[str, BudgetGrantRecord] = field(default_factory=dict)
    quota_grants: dict[str, QuotaGrantRecord] = field(default_factory=dict)
    managed_artifacts: dict[tuple[str, str, str], rec.ManagedArtifactRecord] = field(default_factory=dict)
    artifact_references: dict[tuple[str, str, str, str], rec.ArtifactReferenceRecord] = field(default_factory=dict)
    idempotency: dict[tuple[str, str, str], rec.IdempotencyRecord] = field(default_factory=dict)
    outbox: dict[str, rec.OutboxRecord] = field(default_factory=dict)
    events: list[rec.AuditEvent] = field(default_factory=list)
    next_event_sequence: int = 1
    revision: int = 0


def _list_items(
    values: tp.Iterable[_T],
    *,
    sort_key: tp.Callable[[_T], tp.Any],
    pred: tp.Callable[[_T], bool] | None = None,
    reverse: bool = False,
    limit: int | None = None,
) -> list[_T]:
    items = [item for item in values if pred(item)] if pred is not None else list(values)
    items.sort(key=sort_key, reverse=reverse)
    return items if limit is None else items[:limit]


def _artifact_effective_time(item: rec.ManagedArtifactRecord) -> datetime:
    return max(item.activated_at or item.created_at, item.upload_started_at or item.created_at)


def _prune_mapping(
    mapping: dict[tp.Any, tp.Any],
    keys: tp.Iterable[tp.Any],
    limit: int,
) -> int:
    victims = list(keys)[:limit]
    for key in victims:
        mapping.pop(key, None)
    return len(victims)


def _delete_keys(mapping: dict[tp.Any, tp.Any], pred: tp.Callable[[tp.Any, tp.Any], bool]) -> int:
    stale = [key for key, value in mapping.items() if pred(key, value)]
    for key in stale:
        del mapping[key]
    return len(stale)


class StateSession(RepositorySession):
    """Transaction-local operations over a mutable :class:`ControlPlaneState`."""

    def __init__(self, state: ControlPlaneState):
        self._state = state

    def _filter_collection(
        self,
        attr: str,
        *,
        eq: dict[str, tp.Any] | None = None,
        states: frozenset[tp.Any] | None = None,
        sort_key: tp.Callable[[tp.Any], tp.Any],
        reverse: bool = False,
        limit: int | None = None,
    ) -> list[tp.Any]:
        if states is not None and not states:
            return []
        active_eq = [(k, v) for k, v in (eq or {}).items() if v is not None]
        pred: tp.Callable[[tp.Any], bool] | None = (
            (lambda item: all(getattr(item, k) == v for k, v in active_eq) and (states is None or item.state in states))
            if active_eq or states is not None
            else None
        )
        return _list_items(
            getattr(self._state, attr).values(), sort_key=sort_key, pred=pred, reverse=reverse, limit=limit
        )

    async def _dispatch_list(
        self, spec: ListDef, eq: dict[str, tp.Any] | None, states: frozenset[tp.Any] | None
    ) -> list[tp.Any]:
        assert spec.sort_key is not None
        return self._filter_collection(spec.table, eq=eq, states=states, sort_key=spec.sort_key, reverse=spec.reverse)

    # --- Custom queries & cascading mutations ---

    async def insert_lease(self, lease: rec.LeaseRecord) -> None:
        if lease.id in self._state.leases:
            raise LeaseAlreadyExists
        self._state.leases[lease.id] = lease

    async def list_workloads_created_by(
        self, created_by: str, *, states: frozenset[rec.WorkloadState] | None = None
    ) -> list[rec.WorkloadRecord]:
        return self._filter_collection(
            "workloads", eq={"created_by": created_by}, states=states, sort_key=SORT_CREATED_ID
        )

    async def list_child_workloads(self, parent_workload_id: str) -> list[rec.WorkloadRecord]:
        return self._filter_collection("workloads", eq={"parent_workload_id": parent_workload_id}, sort_key=SORT_ID)

    async def list_cells_for_autoscale_request(self, workload_id: str) -> list[rec.CellRecord]:
        return self._filter_collection("cells", eq={"autoscale_request_workload_id": workload_id}, sort_key=SORT_ID)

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
    ) -> list[rec.WorkloadWatchRecord]:
        return _list_items(
            self._state.workload_watches.values(),
            sort_key=SORT_ID,
            pred=lambda watch: (
                watch.subject == subject
                and watch.org_id == org_id
                and watch.project_id == project_id
                and watch.stopped_at is None
                and watch.expires_at > now
                and (workload_id is None or watch.workload_id == workload_id)
                and (after_id is None or watch.id > after_id)
            ),
            limit=max(0, limit),
        )

    async def list_due_watch_deliveries(self, *, now: datetime, limit: int = 50) -> list[rec.WorkloadWatchRecord]:
        return _list_items(
            self._state.workload_watches.values(),
            sort_key=attrgetter("delivery_due_at", "id"),
            pred=lambda watch: (
                watch.stopped_at is None
                and watch.expires_at > now
                and watch.delivery_due_at is not None
                and watch.delivery_due_at <= now
            ),
            limit=max(0, limit),
        )

    async def delete_workflow(self, workflow_id: str) -> None:
        self._state.workflows.pop(workflow_id, None)
        _delete_keys(self._state.workflow_revisions, lambda key, _v: key[0] == workflow_id)
        _delete_keys(self._state.workflow_launches, lambda _k, launch: launch.workflow_id == workflow_id)

    async def list_workflows(
        self, *, org_id: str | None = None, project_id: str | None = None, include_archived: bool = False
    ) -> list[rec.WorkflowRecord]:
        return _list_items(
            self._state.workflows.values(),
            sort_key=SORT_UPDATED_ID,
            pred=lambda i: (
                (org_id is None or i.org_id == org_id)
                and (project_id is None or i.project_id == project_id)
                and (include_archived or not i.archived)
            ),
            reverse=True,
        )

    async def put_workflow_launch(self, launch: rec.WorkflowLaunchRecord) -> None:
        for existing in self._state.workflow_launches.values():
            if existing.workload_id == launch.workload_id and existing.id != launch.id:
                raise ValueError(
                    f"workflow launch workload_id {launch.workload_id!r} is already bound to {existing.id!r}"
                )
        self._state.workflow_launches[launch.id] = launch

    async def list_workflow_launches(
        self, workflow_id: str, *, limit: int | None = None
    ) -> list[rec.WorkflowLaunchRecord]:
        if limit is not None and limit <= 0:
            return []
        return self._filter_collection(
            "workflow_launches", eq={"workflow_id": workflow_id}, sort_key=SORT_CREATED_ID, reverse=True, limit=limit
        )

    async def put_inference_deployment(self, deployment: rec.InferenceDeploymentRecord) -> None:
        for existing in self._state.inference_deployments.values():
            if existing.id == deployment.id:
                continue
            if (existing.org_id, existing.project_id, existing.slug) == (
                deployment.org_id,
                deployment.project_id,
                deployment.slug,
            ):
                raise ValueError(
                    f"inference deployment slug {deployment.slug!r} already exists in "
                    f"{deployment.org_id}/{deployment.project_id}"
                )
            if existing.coordinator_workload_id == deployment.coordinator_workload_id:
                raise ValueError(
                    f"inference deployment coordinator_workload_id {deployment.coordinator_workload_id!r} "
                    f"is already bound to {existing.id!r}"
                )
            if existing.api_key_sha256 == deployment.api_key_sha256:
                raise ValueError("inference deployment api_key_sha256 must be unique across deployments")
        self._state.inference_deployments[deployment.id] = deployment

    async def delete_inference_deployment(self, deployment_id: str) -> None:
        self._state.inference_deployments.pop(deployment_id, None)
        _delete_keys(self._state.inference_replicas, lambda _k, rep: rep.deployment_id == deployment_id)
        _delete_keys(self._state.inference_decisions, lambda key, _v: key[0] == deployment_id)

    def _list_decisions(self, mapping: dict[tuple[str, int], tp.Any], owner_id: str, limit: int) -> list[tp.Any]:
        if limit <= 0:
            return []
        return _list_items(
            (r for key, r in mapping.items() if key[0] == owner_id),
            sort_key=attrgetter("sequence"),
            reverse=True,
            limit=limit,
        )

    async def list_inference_decisions(
        self, deployment_id: str, *, limit: int = 50
    ) -> list[rec.InferenceDecisionRecord]:
        return self._list_decisions(self._state.inference_decisions, deployment_id, limit)

    async def delete_inference_decisions_before(self, deployment_id: str, *, sequence: int) -> int:
        return _delete_keys(self._state.inference_decisions, lambda k, _v: k[0] == deployment_id and k[1] < sequence)

    async def list_service_decisions(self, service_id: str, *, limit: int = 50) -> list[rec.ServiceDecisionRecord]:
        return self._list_decisions(self._state.service_decisions, service_id, limit)

    async def delete_service_decisions_before(self, service_id: str, *, sequence: int) -> int:
        return _delete_keys(self._state.service_decisions, lambda k, _v: k[0] == service_id and k[1] < sequence)

    async def put_progress_report(self, workload_id: str, report: rec.UserProgressReport) -> None:
        self._state.progress_reports.setdefault(workload_id, {})[report.rank] = report

    async def list_progress_reports(self, workload_id: str) -> list[rec.UserProgressReport]:
        reports = self._state.progress_reports.get(workload_id, {})
        return [reports[rank] for rank in sorted(reports)]

    async def list_cell_stages(
        self, *, cell_id: str | None = None, assets: tp.Sequence[str] | None = None
    ) -> list[rec.CellStageRecord]:
        wanted = None if assets is None else set(assets)
        return _list_items(
            (
                s
                for key, s in self._state.cell_stages.items()
                if (cell_id is None or key[0] == cell_id) and (wanted is None or key[1] in wanted)
            ),
            sort_key=attrgetter("cell_id", "asset"),
        )

    async def latest_credential_rotation(self, credential: str) -> rec.CredentialRotationRecord | None:
        return max(
            (rot for key, rot in self._state.credential_rotations.items() if key[0] == credential),
            key=attrgetter("generation"),
            default=None,
        )

    # --- Managed artifacts & references ---

    def _live_artifact_uris(self, org_id: str, project_id: str) -> set[str]:
        return {
            ref.uri
            for ref in self._state.artifact_references.values()
            if ref.org_id == org_id and ref.project_id == project_id and ref.released_at is None
        }

    async def list_managed_artifacts(
        self, *, org_id: str, project_id: str, kind: str | None = None, limit: int = 1000
    ) -> list[rec.ManagedArtifactRecord]:
        return self._filter_collection(
            "managed_artifacts",
            eq={"org_id": org_id, "project_id": project_id, "kind": kind},
            sort_key=attrgetter("created_at", "uri"),
            limit=limit,
        )

    async def list_managed_artifacts_page(
        self, *, org_id: str, project_id: str, after_uri: str | None, limit: int
    ) -> list[rec.ManagedArtifactRecord]:
        return _list_items(
            self._state.managed_artifacts.values(),
            sort_key=attrgetter("uri"),
            pred=lambda i: (
                i.org_id == org_id
                and i.project_id == project_id
                and i.state is not rec.ManagedArtifactState.DELETED
                and (after_uri is None or i.uri > after_uri)
            ),
            limit=limit,
        )

    async def list_managed_artifact_projects(self, *, limit: int = 1000) -> list[tuple[str, str]]:
        return sorted({(item.org_id, item.project_id) for item in self._state.managed_artifacts.values()})[:limit]

    async def list_managed_artifacts_by_state(
        self,
        *,
        state: rec.ManagedArtifactState,
        org_id: str | None = None,
        project_id: str | None = None,
        updated_before: datetime | None = None,
        limit: int = 100,
    ) -> list[rec.ManagedArtifactRecord]:
        return _list_items(
            self._state.managed_artifacts.values(),
            sort_key=attrgetter("updated_at", "org_id", "project_id", "uri"),
            pred=lambda i: (
                i.state is state
                and (org_id is None or i.org_id == org_id)
                and (project_id is None or i.project_id == project_id)
                and (updated_before is None or i.updated_at <= updated_before)
            ),
            limit=limit,
        )

    async def list_collectable_managed_artifacts(
        self,
        *,
        org_id: str,
        project_id: str,
        now: datetime,
        grace_period_s: float,
        retention_by_kind: tp.Mapping[str, float | None],
        limit: int = 100,
    ) -> list[rec.ManagedArtifactRecord]:
        live_uris = self._live_artifact_uris(org_id, project_id)
        candidates = []
        for item in self._state.managed_artifacts.values():
            if (
                item.org_id != org_id
                or item.project_id != project_id
                or not item.collectable_at(now, has_live_reference=item.uri in live_uris)
            ):
                continue
            window = retention_by_kind.get(item.kind, grace_period_s)
            if window is not None and _artifact_effective_time(item) <= now - timedelta(seconds=window):
                candidates.append(item)
        candidates.sort(key=attrgetter("updated_at", "uri"))
        return candidates[:limit]

    async def count_managed_artifact_protections(
        self,
        *,
        org_id: str,
        project_id: str,
        now: datetime,
        grace_period_s: float,
        retention_by_kind: tp.Mapping[str, float | None],
    ) -> ArtifactProtectionCounts:
        live_uris = self._live_artifact_uris(org_id, project_id)
        held = referenced = within_grace = 0
        for item in self._state.managed_artifacts.values():
            if (
                item.org_id != org_id
                or item.project_id != project_id
                or item.state is not rec.ManagedArtifactState.ACTIVE
            ):
                continue
            if item.hold is not None and item.hold.active_at(now):
                held += 1
            elif item.uri in live_uris:
                referenced += 1
            else:
                window = retention_by_kind.get(item.kind, grace_period_s)
                if window is None or _artifact_effective_time(item) > now - timedelta(seconds=window):
                    within_grace += 1
        return ArtifactProtectionCounts(held, referenced, within_grace)

    async def sum_managed_artifact_bytes(self, *, org_id: str, project_id: str | None = None) -> int:
        return sum(
            i.charged_bytes
            for i in self._state.managed_artifacts.values()
            if i.org_id == org_id and (project_id is None or i.project_id == project_id)
        )

    async def count_managed_artifacts(self, *, org_id: str, project_id: str | None = None) -> int:
        return sum(
            1
            for i in self._state.managed_artifacts.values()
            if i.org_id == org_id
            and (project_id is None or i.project_id == project_id)
            and i.state is not rec.ManagedArtifactState.DELETED
        )

    async def sum_all_managed_artifact_bytes(self) -> int:
        return sum(item.charged_bytes for item in self._state.managed_artifacts.values())

    async def list_artifact_references(
        self,
        *,
        org_id: str,
        project_id: str,
        uri: str | None = None,
        workload_id: str | None = None,
        active_only: bool = False,
    ) -> list[rec.ArtifactReferenceRecord]:
        return _list_items(
            self._state.artifact_references.values(),
            sort_key=SORT_CREATED_ID,
            pred=lambda i: (
                i.org_id == org_id
                and i.project_id == project_id
                and (uri is None or i.uri == uri)
                and (workload_id is None or i.workload_id == workload_id)
                and (not active_only or i.released_at is None)
            ),
        )

    # --- Idempotency, outbox, events, retention ---

    async def put_idempotency(self, record: rec.IdempotencyRecord) -> None:
        self._state.idempotency.setdefault((record.scope, record.operation, record.key), record)

    async def list_outbox(
        self, *, state: rec.OutboxState | None = None, limit: int = 100, created_before: datetime | None = None
    ) -> list[rec.OutboxRecord]:
        return _list_items(
            self._state.outbox.values(),
            sort_key=SORT_CREATED_ID if created_before is not None else attrgetter("available_at", "created_at", "id"),
            pred=lambda r: (
                (state is None or r.state is state) and (created_before is None or r.created_at < created_before)
            ),
            limit=limit,
        )

    async def list_outbox_for_aggregates(
        self, aggregate_type: str, aggregate_generations: tp.Mapping[str, int], topic: str | None = None
    ) -> list[rec.OutboxRecord]:
        if not aggregate_generations:
            return []
        return _list_items(
            self._state.outbox.values(),
            sort_key=attrgetter("available_at", "created_at", "id"),
            pred=lambda r: (
                r.aggregate_type == aggregate_type
                and (topic is None or r.topic == topic)
                and r.aggregate_id in aggregate_generations
                and r.generation == aggregate_generations[r.aggregate_id]
            ),
        )

    async def append_event(self, event: rec.AuditEvent) -> rec.AuditEvent:
        stored = event.model_copy(update={"sequence": self._state.next_event_sequence})
        self._state.next_event_sequence += 1
        self._state.events.append(stored)
        return stored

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
    ) -> list[rec.AuditEvent]:
        return _list_items(
            self._state.events,
            sort_key=attrgetter("sequence"),
            pred=lambda e: (
                e.sequence > after_sequence
                and (org_id is None or e.org_id == org_id)
                and (project_id is None or e.project_id == project_id)
                and (entity_type is None or e.entity_type == entity_type)
                and (entity_id is None or e.entity_id == entity_id)
                and (occurred_at_or_after is None or e.timestamp >= occurred_at_or_after)
                and (occurred_before is None or e.timestamp < occurred_before)
            ),
            reverse=newest_first,
            limit=limit,
        )

    async def prune_outbox(self, *, before: datetime, limit: int = 1000) -> int:
        return _prune_mapping(
            self._state.outbox,
            (
                r.id
                for r in sorted(self._state.outbox.values(), key=SORT_UPDATED_ID)
                if r.state in _PRUNABLE_OUTBOX_STATES and r.updated_at < before
            ),
            limit,
        )

    async def prune_events(self, *, before: datetime, limit: int = 1000) -> int:
        # Without watches, recent rows must not consume the retention page.
        # Otherwise a surviving anchor must protect every later append.
        keep: list[rec.AuditEvent] = []
        removed = 0
        for event in self._state.events:
            if removed < limit and event.timestamp < before and not (keep and self._state.workload_watches):
                removed += 1
            else:
                keep.append(event)
        self._state.events = keep
        return removed

    async def prune_idempotency(self, *, before: datetime, limit: int = 1000) -> int:
        return _prune_mapping(
            self._state.idempotency,
            (
                k
                for k, r in sorted(self._state.idempotency.items(), key=lambda item: (item[1].created_at, item[0]))
                if r.operation != rec.TRAINING_EVALUATION_OPERATION and r.created_at < before
            ),
            limit,
        )

    async def prune_workload_watches(self, *, before: datetime, limit: int = 1000) -> int:
        expired = _list_items(
            self._state.workload_watches.values(),
            sort_key=attrgetter("expires_at", "id"),
            pred=lambda watch: watch.expires_at < before,
            limit=limit,
        )
        ids = {watch.id for watch in expired}
        if ids:
            for key, ack in list(self._state.alert_acks.items()):
                if ack.watch_id in ids:
                    del self._state.alert_acks[key]
            for key in ids:
                del self._state.workload_watches[key]
        return len(ids)

    async def prune_deleted_cells(self, *, before: datetime, limit: int = 1000) -> int:
        protected = {lease.cell_id for lease in self._state.leases.values()} | high_water_pool_cell_ids(
            (c.id, c.pool_id) for c in self._state.cells.values()
        )
        return _prune_mapping(
            self._state.cells,
            (
                c.id
                for c in sorted(self._state.cells.values(), key=SORT_UPDATED_ID)
                if c.state is rec.CellState.DELETED and c.updated_at < before and c.id not in protected
            ),
            limit,
        )

    @staticmethod
    def _is_outbox_claimable(record: rec.OutboxRecord, now: datetime) -> bool:
        return record.available_at <= now and (
            record.state in {rec.OutboxState.PENDING, rec.OutboxState.FAILED}
            or (
                record.state is rec.OutboxState.PROCESSING
                and record.claimed_until is not None
                and record.claimed_until <= now
            )
        )

    def _claimable_outbox_records(
        self, *, now: datetime, candidate_ids: frozenset[str] | None
    ) -> list[rec.OutboxRecord]:
        return _list_items(
            self._state.outbox.values(),
            sort_key=attrgetter("available_at", "created_at", "id"),
            pred=lambda r: self._is_outbox_claimable(r, now) and (candidate_ids is None or r.id in candidate_ids),
        )

    def claimable_outbox_ids(self, *, limit: int) -> tuple[str, ...]:
        return tuple(r.id for r in self._claimable_outbox_records(now=rec.utcnow(), candidate_ids=None)[:limit])

    def claim_ready_outbox(
        self, *, worker_id: str, limit: int, lease_seconds: int, candidate_ids: frozenset[str] | None = None
    ) -> list[rec.OutboxRecord]:
        now = rec.utcnow()
        claimed: list[rec.OutboxRecord] = []
        for record in self._claimable_outbox_records(now=now, candidate_ids=candidate_ids)[:limit]:
            updated = record.model_copy(
                update={
                    "state": rec.OutboxState.PROCESSING,
                    "attempts": record.attempts + 1,
                    "claimed_by": worker_id,
                    "claimed_until": now + timedelta(seconds=lease_seconds),
                    "updated_at": now,
                }
            )
            self._state.outbox[updated.id] = updated
            claimed.append(updated)
        return claimed


def _resolve_state_key(spec: CrudDef, vals: tuple[tp.Any, ...]) -> tp.Any:
    if spec.state_gkey == "quota":
        return (vals[0], vals[1] or "", vals[2] or "")
    return vals if spec.state_gkey == "tuple" else vals[0]


def _bind_state_session() -> None:
    async def _st_get(self: StateSession, spec: CrudDef, vals: tuple[tp.Any, ...]) -> tp.Any:
        return getattr(self._state, spec.table).get(_resolve_state_key(spec, vals))

    async def _st_put(self: StateSession, spec: CrudDef, record: tp.Any) -> None:
        getattr(self._state, spec.table)[spec.state_pkey(record)] = record

    async def _st_del(self: StateSession, spec: CrudDef, vals: tuple[tp.Any, ...]) -> bool:
        return getattr(self._state, spec.table).pop(_resolve_state_key(spec, vals), None) is not None

    async def _st_get_by(self: StateSession, gb: GetByDef, vals: tuple[tp.Any, ...]) -> tp.Any:
        expected = tuple(v.lower() if gb.lower else v for v in vals)
        return next(
            (
                item
                for item in getattr(self._state, gb.table).values()
                if all(getattr(item, c) == v for c, v in zip(gb.cols, expected, strict=True))
            ),
            None,
        )

    bind_crud_methods(
        StateSession, is_sql=False, on_get=_st_get, on_put=_st_put, on_delete=_st_del, on_get_by=_st_get_by
    )
    bind_list_methods(StateSession, lambda self, spec, eq, states: self._dispatch_list(spec, eq, states))


_bind_state_session()


def _copy_containers(value: tp.Any) -> tp.Any:
    if isinstance(value, dict):
        return {k: _copy_containers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy_containers(v) for v in value]
    return set(value) if isinstance(value, set) else value


def _structural_copy(state: ControlPlaneState) -> ControlPlaneState:
    return ControlPlaneState(**{item.name: _copy_containers(getattr(state, item.name)) for item in fields(state)})


def _containers_differ(left: tp.Any, right: tp.Any) -> bool:
    if left is right:
        return False
    if isinstance(left, dict) and isinstance(right, dict):
        return len(left) != len(right) or any(
            k not in right or (v is not right[k] and _containers_differ(v, right[k])) for k, v in left.items()
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) != len(right) or any(
            lv is not rv and _containers_differ(lv, rv) for lv, rv in zip(left, right, strict=True)
        )
    return bool(left != right)


def _states_differ(working: ControlPlaneState, committed: ControlPlaneState) -> bool:
    return any(
        (lv := getattr(working, f.name)) is not (rv := getattr(committed, f.name)) and _containers_differ(lv, rv)
        for f in fields(ControlPlaneState)
    )


class _ReadOnlyListView(Sequence[tp.Any]):
    __slots__ = ("_items",)

    def __init__(self, items: list[tp.Any]) -> None:
        self._items = items

    def __getitem__(self, index: tp.Any) -> tp.Any:
        return self._items[index]

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> tp.Iterator[tp.Any]:
        return iter(self._items)

    def __reversed__(self) -> tp.Iterator[tp.Any]:
        return reversed(self._items)


class _ReadOnlyStateView:
    __slots__ = ("_state",)

    def __init__(self, state: ControlPlaneState) -> None:
        object.__setattr__(self, "_state", state)

    def __setattr__(self, name: str, value: tp.Any) -> tp.NoReturn:
        raise TypeError(f"cannot mutate read-only snapshot attribute {name!r}")

    def __getattr__(self, name: str) -> tp.Any:
        value = getattr(self._state, name)
        return (
            MappingProxyType(value)
            if isinstance(value, dict)
            else (_ReadOnlyListView(value) if isinstance(value, list) else value)
        )


class RecordMutatedInPlaceError(RuntimeError):
    """A transaction changed a committed record instead of replacing it."""


_IN_PLACE_MUTATION = (
    "a transaction mutated a committed record in place; replace it with model_copy(update=...) and put_* instead"
)


def _record_fingerprint(value: tp.Any) -> tp.Any:
    if isinstance(value, BaseModel):
        return value.model_dump()
    if isinstance(value, dict):
        return {k: _record_fingerprint(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_record_fingerprint(v) for v in value]
    return set(value) if isinstance(value, set) else value


def _state_fingerprint(state: ControlPlaneState) -> dict[str, tp.Any]:
    return {item.name: _record_fingerprint(getattr(state, item.name)) for item in fields(state)}


class StateRepository:
    """Copy-on-write repository mechanics shared by memory and local JSON stores."""

    session_type: tp.Callable[[ControlPlaneState], StateSession] = StateSession
    verify_record_immutability: tp.ClassVar[bool] = False

    def __init__(self) -> None:
        self._state = ControlPlaneState()
        self._transaction_lock = asyncio.Lock()
        self._event_condition = asyncio.Condition()
        self._commit_condition = asyncio.Condition()

    @property
    def committed_revision(self) -> int:
        return self._state.revision

    async def wait_for_commit(self, after_revision: int, *, timeout: float) -> bool:
        if self._state.revision != after_revision:
            return True
        try:
            async with self._commit_condition:
                await asyncio.wait_for(
                    self._commit_condition.wait_for(lambda: self._state.revision != after_revision), timeout=timeout
                )
        except TimeoutError:
            return False
        return True

    async def open(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def readonly_query(self, statement: str, *, limit: int, timeout_ms: int) -> tp.NoReturn:
        del statement, limit, timeout_ms
        raise ReadOnlyQueryUnsupported("this control plane is not backed by a SQL database")

    async def ping(self) -> None:
        return None

    def _persist(self, state: ControlPlaneState) -> None:
        return None

    async def _persist_async(self, state: ControlPlaneState) -> None:
        self._persist(state)

    async def _commit_uncancellable(self, working: ControlPlaneState) -> None:
        task = asyncio.ensure_future(self._persist_async(working))
        interrupted = False
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                interrupted = True
            except BaseException:
                break
        task.result()
        self._state = working
        if interrupted:
            raise asyncio.CancelledError

    @asynccontextmanager
    async def transaction(self) -> tp.AsyncIterator[StateSession]:
        await self.open()
        committed_events = committed_any = False
        async with self._transaction_lock:
            committed = self._state
            fingerprint = _state_fingerprint(committed) if self.verify_record_immutability else None
            working = _structural_copy(committed)
            start_sequence = working.next_event_sequence
            try:
                yield self.session_type(working)
            except BaseException as exc:
                if fingerprint is not None and _state_fingerprint(committed) != fingerprint:
                    exc.add_note(_IN_PLACE_MUTATION)
                raise
            if fingerprint is not None and _state_fingerprint(committed) != fingerprint:
                raise RecordMutatedInPlaceError(_IN_PLACE_MUTATION)
            if _states_differ(working, self._state):
                working.revision += 1
                await self._commit_uncancellable(working)
                committed_any = True
                committed_events = working.next_event_sequence > start_sequence
        if committed_any:
            async with self._commit_condition:
                self._commit_condition.notify_all()
        if committed_events:
            async with self._event_condition:
                self._event_condition.notify_all()

    @asynccontextmanager
    async def snapshot(self) -> tp.AsyncIterator[StateSession]:
        await self.open()
        yield self.session_type(tp.cast(ControlPlaneState, _ReadOnlyStateView(self._state)))

    async def wait_for_events(
        self,
        *,
        after_sequence: int,
        org_id: str | None = None,
        project_id: str | None = None,
        timeout: float | None = None,
    ) -> list[rec.AuditEvent]:
        await self.open()
        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout
        while True:
            committed = self._state
            session = self.session_type(tp.cast(ControlPlaneState, _ReadOnlyStateView(committed)))
            events = await session.list_events(
                after_sequence=after_sequence, org_id=org_id, project_id=project_id, limit=100
            )
            observed = committed.revision
            if events:
                return events
            remaining = None if deadline is None else deadline - loop.time()
            if remaining is not None and remaining <= 0:
                return []

            def _changed(obs: int = observed) -> bool:
                return self._state.revision != obs

            try:
                async with self._event_condition:
                    await asyncio.wait_for(self._event_condition.wait_for(_changed), timeout=remaining)
            except TimeoutError:
                return []

    async def claim_outbox(self, *, worker_id: str, limit: int = 10, lease_seconds: int = 60) -> list[rec.OutboxRecord]:
        async with self.transaction() as tx:
            return tx.claim_ready_outbox(worker_id=worker_id, limit=limit, lease_seconds=lease_seconds)

    async def snapshot_claimable_outbox_ids(self, *, limit: int = 10) -> tuple[str, ...]:
        async with self.transaction() as tx:
            return tx.claimable_outbox_ids(limit=limit)

    async def claim_outbox_id(
        self, *, worker_id: str, command_id: str, lease_seconds: int = 60
    ) -> rec.OutboxRecord | None:
        async with self.transaction() as tx:
            claimed = tx.claim_ready_outbox(
                worker_id=worker_id, limit=1, lease_seconds=lease_seconds, candidate_ids=frozenset({command_id})
            )
        return claimed[0] if claimed else None


__all__ = ("ControlPlaneState", "RecordMutatedInPlaceError", "StateRepository", "StateSession")
