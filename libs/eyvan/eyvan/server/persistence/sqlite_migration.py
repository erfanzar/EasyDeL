# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Atomic one-time migration from legacy local JSON state to SQLite WAL."""

from __future__ import annotations

import asyncio
import errno
import logging
import os
import secrets
import stat
import typing as tp
from contextlib import asynccontextmanager
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import event, func, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

from eyvan._internal.json_types import model_json
from eyvan._internal.workspace import create_private_directory
from eyvan.server.persistence.local import LocalControlPlaneLease, LocalControlPlaneStore
from eyvan.server.persistence.sqlalchemy import (
    SCHEMA_REVISION,
    SqlAlchemyRepository,
    SqlAlchemySession,
    create_schema,
    create_sqlite_async_engine,
)
from eyvan.server.persistence.sqlalchemy_models import (
    ApiTokenRow,
    ArtifactReferenceRow,
    AssistantConversationRow,
    AssistantProviderRow,
    AuditEventRow,
    BudgetGrantRow,
    BudgetRow,
    CapacityPoolRow,
    CellRow,
    CellStageRow,
    CredentialRotationRow,
    ExpansionAdmissionRow,
    IdempotencyRow,
    InferenceDecisionRow,
    InferenceDeploymentRow,
    InferenceReplicaRow,
    InviteRow,
    LeaseRow,
    ManagedArtifactRow,
    OrganizationRow,
    OutboxRow,
    PlanePeerRow,
    PolicyRow,
    ProgressReportRow,
    ProjectRow,
    QuotaGrantRow,
    QuotaRow,
    ResearchPlanRow,
    RoleGrantRow,
    ServiceDecisionRow,
    ServiceReplicaHealthRow,
    TeamRequestRow,
    UserRow,
    WebhookRow,
    WorkflowLaunchRow,
    WorkflowRevisionRow,
    WorkflowRow,
    WorkloadRow,
    WorkloadTopologyRow,
)
from eyvan.server.persistence.state import ControlPlaneState

logger = logging.getLogger(__name__)

_SQLITE_SUFFIXES: tp.Final[frozenset[str]] = frozenset({".sqlite3", ".sqlite", ".db"})
MIGRATED_JSON_BACKUP_SUFFIX: tp.Final[str] = ".migrated.bak"

#: Every field of :class:`ControlPlaneState` accounted for by the migration.
#: Asserted at runtime so adding a new durable collection to ``ControlPlaneState``
#: fails loudly instead of silently dropping records during upgrade.
_MIGRATED_STATE_FIELDS: tp.Final[frozenset[str]] = frozenset(
    {
        "workloads",
        "cells",
        "capacity_pools",
        "leases",
        "policies",
        "quotas",
        "budgets",
        "webhooks",
        "role_grants",
        "users",
        "invites",
        "api_tokens",
        "team_requests",
        "assistant_providers",
        "assistant_conversations",
        "research_plans",
        "workflows",
        "workflow_revisions",
        "workflow_launches",
        "inference_deployments",
        "inference_replicas",
        "inference_decisions",
        "organizations",
        "projects",
        "progress_reports",
        "workload_topologies",
        "credential_rotations",
        "cell_stages",
        "expansion_admissions",
        "service_replica_health",
        "service_decisions",
        "plane_peers",
        "budget_grants",
        "quota_grants",
        "managed_artifacts",
        "artifact_references",
        "idempotency",
        "outbox",
        "events",
        "next_event_sequence",
        "revision",
    }
)

_COUNT_TABLES: tp.Final[tuple[tuple[str, tp.Any], ...]] = (
    ("workloads", WorkloadRow),
    ("cells", CellRow),
    ("capacity_pools", CapacityPoolRow),
    ("leases", LeaseRow),
    ("policies", PolicyRow),
    ("quotas", QuotaRow),
    ("budgets", BudgetRow),
    ("webhooks", WebhookRow),
    ("role_grants", RoleGrantRow),
    ("users", UserRow),
    ("invites", InviteRow),
    ("api_tokens", ApiTokenRow),
    ("team_requests", TeamRequestRow),
    ("assistant_providers", AssistantProviderRow),
    ("assistant_conversations", AssistantConversationRow),
    ("research_plans", ResearchPlanRow),
    ("workflows", WorkflowRow),
    ("workflow_revisions", WorkflowRevisionRow),
    ("workflow_launches", WorkflowLaunchRow),
    ("inference_deployments", InferenceDeploymentRow),
    ("inference_replicas", InferenceReplicaRow),
    ("inference_decisions", InferenceDecisionRow),
    ("organizations", OrganizationRow),
    ("projects", ProjectRow),
    ("progress_reports", ProgressReportRow),
    ("workload_topologies", WorkloadTopologyRow),
    ("credential_rotations", CredentialRotationRow),
    ("cell_stages", CellStageRow),
    ("expansion_admissions", ExpansionAdmissionRow),
    ("service_replica_health", ServiceReplicaHealthRow),
    ("service_decisions", ServiceDecisionRow),
    ("plane_peers", PlanePeerRow),
    ("budget_grants", BudgetGrantRow),
    ("quota_grants", QuotaGrantRow),
    ("managed_artifacts", ManagedArtifactRow),
    ("artifact_references", ArtifactReferenceRow),
    ("idempotency", IdempotencyRow),
    ("outbox", OutboxRow),
    ("events", AuditEventRow),
)


class SqliteMigrationError(RuntimeError):
    """Raised when migrating legacy local JSON state into SQLite WAL fails verification."""


@dataclass(frozen=True, slots=True)
class SqliteMigrationResult:
    """Outcome and verification receipt of one JSON-to-SQLite migration attempt."""

    migrated: bool
    sqlite_path: Path
    legacy_json_path: Path
    backup_path: Path | None
    source_revision: int
    schema_revision: str
    collection_counts: dict[str, int]


def resolve_local_sqlite_paths(local_state_path: Path | str) -> tuple[Path, Path]:
    """Map a configured ``local_state_path`` to ``(sqlite_path, legacy_json_path)``."""

    expanded = Path(local_state_path).expanduser()
    if expanded.suffix.lower() in _SQLITE_SUFFIXES:
        return expanded, expanded.with_suffix(".json")
    return expanded.with_suffix(".sqlite3"), expanded


def _expected_collection_counts(state: ControlPlaneState) -> dict[str, int]:
    declared = {item.name for item in fields(ControlPlaneState)}
    missing = declared - _MIGRATED_STATE_FIELDS
    if missing:
        raise SqliteMigrationError(f"ControlPlaneState defines unmigrated durable fields: {', '.join(sorted(missing))}")
    progress_count = sum(len(by_rank) for by_rank in state.progress_reports.values())
    return {
        "workloads": len(state.workloads),
        "cells": len(state.cells),
        "capacity_pools": len(state.capacity_pools),
        "leases": len(state.leases),
        "policies": len(state.policies),
        "quotas": len(state.quotas),
        "budgets": len(state.budgets),
        "webhooks": len(state.webhooks),
        "role_grants": len(state.role_grants),
        "users": len(state.users),
        "invites": len(state.invites),
        "api_tokens": len(state.api_tokens),
        "team_requests": len(state.team_requests),
        "assistant_providers": len(state.assistant_providers),
        "assistant_conversations": len(state.assistant_conversations),
        "research_plans": len(state.research_plans),
        "workflows": len(state.workflows),
        "workflow_revisions": len(state.workflow_revisions),
        "workflow_launches": len(state.workflow_launches),
        "inference_deployments": len(state.inference_deployments),
        "inference_replicas": len(state.inference_replicas),
        "inference_decisions": len(state.inference_decisions),
        "organizations": len(state.organizations),
        "projects": len(state.projects),
        "progress_reports": progress_count,
        "workload_topologies": len(state.workload_topologies),
        "credential_rotations": len(state.credential_rotations),
        "cell_stages": len(state.cell_stages),
        "expansion_admissions": len(state.expansion_admissions),
        "service_replica_health": len(state.service_replica_health),
        "service_decisions": len(state.service_decisions),
        "plane_peers": len(state.plane_peers),
        "budget_grants": len(state.budget_grants),
        "quota_grants": len(state.quota_grants),
        "managed_artifacts": len(state.managed_artifacts),
        "artifact_references": len(state.artifact_references),
        "idempotency": len(state.idempotency),
        "outbox": len(state.outbox),
        "events": len(state.events),
    }


def _migration_backup_path(json_path: Path) -> Path:
    """Return a non-clobbering ``.migrated.bak`` path alongside ``json_path``."""

    candidate = json_path.with_name(json_path.name + MIGRATED_JSON_BACKUP_SUFFIX)
    if not candidate.exists():
        return candidate
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    numbered = json_path.with_name(f"{json_path.name}.{stamp}{MIGRATED_JSON_BACKUP_SUFFIX}")
    if not numbered.exists():
        return numbered
    return json_path.with_name(f"{json_path.name}.{stamp}.{secrets.token_hex(4)}{MIGRATED_JSON_BACKUP_SUFFIX}")


def _fsync_file(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _fsync_directory(directory: Path) -> None:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    descriptor = os.open(directory, flags)
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISDIR(metadata.st_mode):
            raise OSError(errno.ENOTDIR, "migration target parent is not a directory", directory)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _enforce_owner_only_sqlite_files(sqlite_path: Path) -> None:
    """Keep the local SQLite database and its WAL/SHM sidecars owner-only (0600)."""

    for path in (
        sqlite_path,
        Path(f"{sqlite_path}-wal"),
        Path(f"{sqlite_path}-shm"),
    ):
        try:
            os.chmod(path, 0o600)
        except FileNotFoundError:
            continue
        except OSError:
            continue


def _cleanup_sqlite_artifacts(sqlite_path: Path) -> None:
    for suffix in ("", "-wal", "-shm", "-journal"):
        Path(f"{sqlite_path}{suffix}").unlink(missing_ok=True)


async def _populate_state_in_tx(tx: SqlAlchemySession, state: ControlPlaneState) -> None:
    for workload in state.workloads.values():
        await tx.put_workload(workload)
    for cell in state.cells.values():
        await tx.put_cell(cell)
    for pool in state.capacity_pools.values():
        await tx.put_capacity_pool(pool)
    for lease in state.leases.values():
        await tx.put_lease(lease)
    for policy in state.policies.values():
        await tx.put_policy(policy)
    for quota in state.quotas.values():
        await tx.put_quota(quota)
    for budget in state.budgets.values():
        await tx.put_budget(budget)
    for webhook in state.webhooks.values():
        await tx.put_webhook(webhook)
    for grant in state.role_grants.values():
        await tx.put_role_grant(grant)
    for user in state.users.values():
        await tx.put_user(user)
    for invite in state.invites.values():
        await tx.put_invite(invite)
    for token in state.api_tokens.values():
        await tx.put_api_token(token)
    for team_request in state.team_requests.values():
        await tx.put_team_request(team_request)
    for provider in state.assistant_providers.values():
        await tx.put_assistant_provider(provider)
    for conversation in state.assistant_conversations.values():
        await tx.put_assistant_conversation(conversation)
    for plan in state.research_plans.values():
        await tx.put_research_plan(plan)
    for workflow in state.workflows.values():
        await tx.put_workflow(workflow)
    for revision in state.workflow_revisions.values():
        await tx.put_workflow_revision(revision)
    for launch in state.workflow_launches.values():
        await tx.put_workflow_launch(launch)
    for deployment in state.inference_deployments.values():
        await tx.put_inference_deployment(deployment)
    for replica in state.inference_replicas.values():
        await tx.put_inference_replica(replica)
    for decision in state.inference_decisions.values():
        await tx.put_inference_decision(decision)
    for org in state.organizations.values():
        await tx.put_organization(org)
    for project in state.projects.values():
        await tx.put_project(project)
    for workload_id, by_rank in state.progress_reports.items():
        for report in by_rank.values():
            await tx.put_progress_report(workload_id, report)
    for topology in state.workload_topologies.values():
        await tx.put_workload_topology(topology)
    for rotation in state.credential_rotations.values():
        await tx.put_credential_rotation(rotation)
    for stage in state.cell_stages.values():
        await tx.put_cell_stage(stage)
    for admission in state.expansion_admissions.values():
        await tx.put_expansion_admission(admission)
    for health in state.service_replica_health.values():
        await tx.put_service_replica_health(health)
    for service_decision in state.service_decisions.values():
        await tx.put_service_decision(service_decision)
    for peer in state.plane_peers.values():
        await tx.put_plane_peer(peer)
    for budget_grant in state.budget_grants.values():
        await tx.put_budget_grant(budget_grant)
    for quota_grant in state.quota_grants.values():
        await tx.put_quota_grant(quota_grant)
    for artifact in state.managed_artifacts.values():
        await tx.put_managed_artifact(artifact)
    for reference in state.artifact_references.values():
        await tx.put_artifact_reference(reference)
    for idem in state.idempotency.values():
        tx.session.add(
            IdempotencyRow(
                scope=idem.scope,
                operation=idem.operation,
                key=idem.key,
                created_at=idem.created_at,
                data=model_json(idem),
            )
        )
    for outbox in state.outbox.values():
        await tx.put_outbox(outbox)
    # Preserve exact event sequences (including retention gaps) rather than
    # re-allocating via append_event(), so webhook and SSE cursors stay valid.
    for audit_event in sorted(state.events, key=lambda item: item.sequence):
        tx.session.add(
            AuditEventRow(
                sequence=audit_event.sequence,
                id=audit_event.id,
                org_id=audit_event.org_id,
                project_id=audit_event.project_id,
                entity_type=audit_event.entity_type,
                entity_id=audit_event.entity_id,
                occurred_at=audit_event.timestamp,
                data=model_json(audit_event),
            )
        )


async def _verify_migrated_database(
    engine: AsyncEngine,
    *,
    expected_counts: dict[str, int],
    state: ControlPlaneState,
) -> dict[str, int]:
    actual_counts: dict[str, int] = {}
    async with engine.connect() as conn:
        stamped = await SqlAlchemyRepository._stamped_revision(conn)
        if stamped != SCHEMA_REVISION:
            raise SqliteMigrationError(
                f"migrated SQLite schema revision {stamped!r} does not match expected {SCHEMA_REVISION!r}"
            )
        schema_rev = (await conn.execute(text("SELECT revision FROM schema_revisions LIMIT 1"))).scalar_one_or_none()
        if schema_rev != SCHEMA_REVISION:
            raise SqliteMigrationError(
                f"migrated SQLite schema_revisions stamp {schema_rev!r} does not match {SCHEMA_REVISION!r}"
            )
        for name, row_model in _COUNT_TABLES:
            count = int((await conn.execute(select(func.count()).select_from(row_model))).scalar_one())
            actual_counts[name] = count
            if count != expected_counts[name]:
                raise SqliteMigrationError(
                    f"migrated SQLite collection {name!r} count mismatch: expected {expected_counts[name]}, got {count}"
                )
        if state.events:
            expected_max_seq = max(item.sequence for item in state.events)
            actual_max_seq = int((await conn.execute(select(func.max(AuditEventRow.sequence)))).scalar_one() or 0)
            if actual_max_seq != expected_max_seq:
                raise SqliteMigrationError(
                    f"migrated SQLite audit max sequence mismatch: expected {expected_max_seq}, got {actual_max_seq}"
                )
    return actual_counts


async def migrate_local_json_to_sqlite(
    json_path: Path | str,
    sqlite_path: Path | str,
) -> SqliteMigrationResult:
    """Atomically migrate a legacy local JSON store into SQLite WAL if not already migrated.

    The legacy JSON file is read under :class:`LocalControlPlaneLease` so a
    live JSON-backed server cannot mutate it mid-import. All collections are
    written into a temporary SQLite database inside one atomic transaction,
    verified for exact collection counts and schema revision, checkpointed to a
    standalone single file before ``os.replace``, and the source ``.json`` is
    preserved at ``<name>.migrated.bak``.
    """

    source = Path(json_path).expanduser()
    target = Path(sqlite_path).expanduser()
    if target.exists() or not source.exists():
        return SqliteMigrationResult(
            migrated=False,
            sqlite_path=target,
            legacy_json_path=source,
            backup_path=None,
            source_revision=0,
            schema_revision=SCHEMA_REVISION,
            collection_counts={},
        )

    lease = LocalControlPlaneLease(source)
    lease.acquire()
    temp_path: Path | None = None
    temp_engine: AsyncEngine | None = None
    try:
        if target.exists() or not source.exists():
            return SqliteMigrationResult(
                migrated=False,
                sqlite_path=target,
                legacy_json_path=source,
                backup_path=None,
                source_revision=0,
                schema_revision=SCHEMA_REVISION,
                collection_counts={},
            )

        state = LocalControlPlaneStore(source).load()
        if state.revision < 0:
            raise SqliteMigrationError(f"legacy local JSON state has invalid negative revision {state.revision}")
        expected_counts = _expected_collection_counts(state)

        create_private_directory(target.parent)
        try:
            os.chmod(target.parent, 0o700)
        except OSError:
            pass

        temp_path = target.with_name(f".{target.name}.{secrets.token_hex(8)}.tmp")
        # Pre-create the temporary file with 0600 permissions before SQLite opens it.
        fd = os.open(temp_path, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        os.close(fd)

        temp_engine = create_sqlite_async_engine(temp_path, use_null_pool=True)
        await create_schema(temp_engine)
        sessions = async_sessionmaker(temp_engine, expire_on_commit=False)
        async with sessions.begin() as sa_session:
            await _populate_state_in_tx(SqlAlchemySession(sa_session), state)

        actual_counts = await _verify_migrated_database(
            temp_engine,
            expected_counts=expected_counts,
            state=state,
        )

        # Flush WAL frames into the main DB file and switch to DELETE mode before
        # os.replace so no data remains stranded in a ``.tmp-wal`` sidecar.
        async with temp_engine.connect() as conn:
            await conn.execute(text("PRAGMA wal_checkpoint(TRUNCATE)"))
            await conn.execute(text("PRAGMA journal_mode = DELETE"))
        await temp_engine.dispose()
        temp_engine = None
        for sidecar in ("-wal", "-shm", "-journal"):
            Path(f"{temp_path}{sidecar}").unlink(missing_ok=True)

        os.chmod(temp_path, 0o600)
        _fsync_file(temp_path)
        os.replace(temp_path, target)
        temp_path = None

        backup_path = _migration_backup_path(source)
        os.replace(source, backup_path)
        try:
            os.chmod(backup_path, 0o600)
        except OSError:
            pass
        _fsync_directory(target.parent)

        total_rows = sum(actual_counts.values())
        logger.info(
            "Migrated legacy local Eyvan control-plane JSON (%s, revision=%d, %d rows) to SQLite WAL (%s); "
            "backup preserved at %s",
            source,
            state.revision,
            total_rows,
            target,
            backup_path,
        )
        return SqliteMigrationResult(
            migrated=True,
            sqlite_path=target,
            legacy_json_path=source,
            backup_path=backup_path,
            source_revision=state.revision,
            schema_revision=SCHEMA_REVISION,
            collection_counts=actual_counts,
        )
    except BaseException:
        if temp_engine is not None:
            await temp_engine.dispose()
        if temp_path is not None:
            _cleanup_sqlite_artifacts(temp_path)
        raise
    finally:
        lease.release()


class LocalSqliteRepository(SqlAlchemyRepository):
    """Single-host SQLite WAL repository with one-time legacy JSON migration."""

    def __init__(
        self,
        local_state_path: Path | str,
        *,
        engine: AsyncEngine | None = None,
        owns_engine: bool | None = None,
    ) -> None:
        self.sqlite_path, self.legacy_json_path = resolve_local_sqlite_paths(local_state_path)
        resolved_engine = engine if engine is not None else create_sqlite_async_engine(self.sqlite_path)
        super().__init__(resolved_engine)
        self._owns_engine = (engine is None) if owns_engine is None else owns_engine
        self._initialized = False
        self._init_lock = asyncio.Lock()
        self._committed_revision = 0
        self._commit_condition = asyncio.Condition()
        self.last_migration: SqliteMigrationResult | None = None

    @property
    def committed_revision(self) -> int:
        """Monotonic in-process commit counter used by the controller idle backoff."""

        return self._committed_revision

    async def wait_for_commit(self, after_revision: int, *, timeout: float) -> bool:
        """Wait until an in-process write transaction advances ``committed_revision``."""

        if self._committed_revision != after_revision:
            return True
        try:
            async with self._commit_condition:
                await asyncio.wait_for(
                    self._commit_condition.wait_for(lambda: self._committed_revision != after_revision),
                    timeout=timeout,
                )
        except TimeoutError:
            return False
        return True

    async def open(self) -> None:
        """Migrate legacy JSON if present, bootstrap schema if fresh, and verify revision."""

        async with self._init_lock:
            if not self._initialized:
                if self.legacy_json_path.exists() and not self.sqlite_path.exists():
                    self.last_migration = await migrate_local_json_to_sqlite(
                        self.legacy_json_path,
                        self.sqlite_path,
                    )
                create_private_directory(self.sqlite_path.parent)
                try:
                    os.chmod(self.sqlite_path.parent, 0o700)
                except OSError:
                    pass
                async with self.engine.connect() as conn:
                    stamped = await self._stamped_revision(conn)
                if stamped is None:
                    await create_schema(self.engine)
                _enforce_owner_only_sqlite_files(self.sqlite_path)
                await super().open()
                self._initialized = True
                return
        await super().open()

    @asynccontextmanager
    async def snapshot(self) -> tp.AsyncIterator[SqlAlchemySession]:
        """Yield a lock-free concurrent SQLite WAL read snapshot."""

        if not self._initialized:
            await self.open()
        async with self._sessions() as session:
            try:
                yield SqlAlchemySession(session)
            finally:
                await session.rollback()

    @asynccontextmanager
    async def transaction(self) -> tp.AsyncIterator[SqlAlchemySession]:
        """Run one serialized SQLite WAL transaction and wake idle waiters on writes."""

        if not self._initialized:
            await self.open()
        wrote = False
        async with super().transaction() as tx:
            sync_session = tx.session.sync_session

            def _mark_dirty(sess: tp.Any, _flush_context: tp.Any, _instances: tp.Any) -> None:
                nonlocal wrote
                if sess.new or sess.dirty or sess.deleted:
                    wrote = True

            event.listen(sync_session, "before_flush", _mark_dirty)
            try:
                yield tx
                if sync_session.new or sync_session.dirty or sync_session.deleted:
                    wrote = True
            finally:
                event.remove(sync_session, "before_flush", _mark_dirty)
        if wrote:
            self._committed_revision += 1
            async with self._commit_condition:
                self._commit_condition.notify_all()

    async def close(self) -> None:
        """Checkpoint WAL cleanly and dispose owned engine if configured."""

        if self._owns_engine:
            await self.engine.dispose()
            self._initialized = False
        return None


__all__ = (
    "MIGRATED_JSON_BACKUP_SUFFIX",
    "LocalSqliteRepository",
    "SqliteMigrationError",
    "SqliteMigrationResult",
    "migrate_local_json_to_sqlite",
    "resolve_local_sqlite_paths",
)
