# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Terminal release, billing, retention, and capacity-failure attribution."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import typing as tp
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta

from eyvan import records as rec
from eyvan._internal.compat import StrEnum
from eyvan._internal.json_types import JsonObject, JsonValue
from eyvan.artifacts.managed import ManagedArtifactKind, log_manifest_uri, log_uri
from eyvan.capacity import CapacityStatus
from eyvan.capacity.drivers.base import CapacityProviderFailureCode, provision_outcome
from eyvan.domain import CapacityBelief, CapacityPoolKey, ProvisionOutcome
from eyvan.records import CellState, LeaseState, WorkloadState, candidate_pool_templates, utcnow
from eyvan.server.controller import _support as _sup
from eyvan.server.invariants import Invariant, check_fleet
from eyvan.server.persistence.base import RepositorySession
from eyvan.server.service import services as _svc
from eyvan.server.service.errors import AuthorizationError, ConflictError, InputError, NotFoundError
from eyvan.server.service.provider_diagnostics import redact_provider_diagnostic, safe_provider_diagnostic
from eyvan.server.service.state import TERMINAL_WORKLOAD_STATES
from eyvan.worker.runtime import log_records as log_rec

logger = _sup.logger

_LOG_ARCHIVE_LINE_LIMIT = 1000
LOG_ARCHIVE_MANIFEST_SCHEMA_V2 = 2
_LOG_ARCHIVE_MAX_RANK_OBJECTS = 1024
_LOG_ARCHIVE_MAX_MANIFEST_RANKS = 10_000
_LOG_ARCHIVE_MANIFEST_V2_SETTING = "log_archive_manifest_v2_enabled"
_LOG_ARCHIVE_MANIFEST_V2_ENV = "EYVAN_LOG_ARCHIVE_MANIFEST_V2_ENABLED"
_CS = CellState
_LS = LeaseState
_WS = WorkloadState
_WL: tp.TypeAlias = rec.WorkloadRecord
_Lease: tp.TypeAlias = rec.LeaseRecord
_Cell: tp.TypeAlias = rec.CellRecord
_Cmd: tp.TypeAlias = rec.OutboxRecord
_Tx: tp.TypeAlias = RepositorySession


def _is_rank(value: object) -> tp.TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _parse_ranks(raw: object) -> set[int]:
    return {r for r in raw if _is_rank(r)} if isinstance(raw, list) else set()


def _encode_jsonl(lines: tp.Sequence[JsonValue]) -> bytes:
    return "\n".join(json.dumps(line, sort_keys=True) for line in lines).encode()


def _decode_jsonl(payload: bytes) -> list[object]:
    decoded: list[object] = []
    for line in payload.decode(errors="replace").splitlines():
        if line.strip():
            try:
                decoded.append(json.loads(line))
            except ValueError:
                continue
    return decoded


def _split_jsonl(payload: bytes, header_key: str) -> tuple[JsonObject | None, list[JsonObject]]:
    header = None
    dicts = []
    for e in _decode_jsonl(payload):
        if isinstance(e, list) and len(e) == 2 and e[0] == header_key and isinstance(e[1], dict):
            header = e[1]
        elif isinstance(e, dict):
            dicts.append(e)
    return header, dicts


class LogArchiveRankStatus(StrEnum):
    """Terminal archive outcome for one expected global rank."""

    ARCHIVED = "archived"
    QUIET = "quiet"
    TRUNCATED = "truncated"
    UNREACHABLE = "unreachable"
    FAILED = "failed"


_RS = LogArchiveRankStatus
_COMPLETE_RANK_STATUSES = frozenset({_RS.ARCHIVED, _RS.QUIET})


@dataclass(frozen=True, slots=True)
class _ArchiveTopology:
    width: int
    digest: str
    cells: tuple[tuple[str, int, int], ...]

    def as_json(self) -> JsonObject:
        cells: list[JsonValue] = [{"cell": c, "generation": g, "width": w} for c, g, w in self.cells]
        return {"source": "leases", "width": self.width, "digest": self.digest, "cells": cells}


@dataclass(frozen=True, slots=True)
class _ArchivedRank:
    rank: int
    status: LogArchiveRankStatus
    uri: str | None = None
    sha256: str | None = None
    size_bytes: int | None = None
    detail: str = ""
    retryable: bool = False

    def as_json(self) -> JsonObject:
        return {
            "status": self.status.value,
            **{k: getattr(self, k) for k in ("rank", "uri", "sha256", "size_bytes", "detail")},
        }


class _ControllerSettlement:
    """Terminal release, billing, retention, and capacity-failure attribution."""

    async def _audit(self, tx: _Tx, entity_type: str, entity_id: str, action: str, **kw: tp.Any) -> None:
        ev = _sup.new_audit_event(
            actor=self._principal.subject, entity_type=entity_type, entity_id=entity_id, action=action, **kw
        )
        await tx.append_event(ev)

    async def _audit_workload(
        self, tx: _Tx, wl: _WL, action: str, new_state: str | None = None, *, payload: JsonObject | None = None
    ) -> None:
        await self.service._audit(
            tx,
            self._principal,
            wl,
            action,
            payload,
            previous_state=wl.state.value if new_state is not None else None,
            new_state=new_state,
        )

    async def _audit_lease(self, tx: _Tx, lease: _Lease, action: str, *, new_state: str) -> None:
        await self._audit(
            tx,
            "lease",
            lease.id,
            action,
            org_id=lease.org_id,
            project_id=lease.project_id,
            previous_state=lease.state.value,
            new_state=new_state,
        )

    async def _owned_outbox_command(
        self,
        tx: _Tx,
        cmd: _Cmd,
        *,
        topic: str,
        aggregate_type: str | None = None,
        check_attempts: bool = False,
        label: str,
        snapshot_started_at: datetime | None = None,
    ) -> _Cmd:
        cur = await tx.get_outbox(cmd.id)
        agg = aggregate_type or cmd.aggregate_type
        if (
            cur is None
            or (cur.topic, cur.aggregate_type, cur.aggregate_id, cur.generation, cur.state, cur.claimed_by)
            != (topic, agg, cmd.aggregate_id, cmd.generation, rec.OutboxState.PROCESSING, self.worker_id)
            or (check_attempts and cur.attempts != cmd.attempts)
            or cur.claimed_until is None
            or cur.claimed_until <= (snapshot_started_at or utcnow())
        ):
            raise _sup.StaleOutboxCommand(f"{label} command {cmd.id!r} claim expired or moved to another worker")
        return cur

    async def _hydrate_lease_cell_maps(
        self, workloads: tp.Sequence[_WL], *, undispatched: dict[str, int] | None = None
    ) -> tuple[dict[str, _Lease], dict[str, _Cell], list[_Cmd]]:
        leases = {lease.id: lease for lease in await self._cached_active_leases()}
        cells = {c.id: c for c in await self._cached_non_deleted_cells()}
        needed_lids = {lid for w in workloads for lid in self._workload_lease_ids(w)}
        missing_lids = needed_lids - leases.keys()
        cmds: list[_Cmd] = []
        if (
            missing_lids
            or undispatched
            or ({leases[lid].cell_id for lid in needed_lids if lid in leases} - cells.keys())
        ):
            async with self._read_session() as tx:
                if missing_lids:
                    await _sup.load_missing_records(leases, missing_lids, tx.get_lease)
                needed_cids = {leases[lid].cell_id for lid in needed_lids if lid in leases}
                if needed_cids - cells.keys():
                    await _sup.load_missing_records(cells, needed_cids, tx.get_cell)
                if undispatched:
                    cmds = list(await tx.list_outbox_for_aggregates("workload", undispatched, topic="workload.dispatch"))
        return leases, cells, cmds

    async def _upload_log_artifact(self, wl: _WL, uri: str, payload: bytes) -> rec.ManagedArtifactRecord:
        return await self.service.upload_managed_artifact(
            org_id=wl.org_id, project_id=wl.project_id, uri=uri, payload=payload, actor="system:log-archiver"
        )

    async def _release_terminal(
        self,
        wl: _WL,
        lease: _Lease,
        target: WorkloadState,
        action: str,
        *,
        failure_reason: str | None = None,
        retries_exhausted: bool = False,
        expected_dispatch_command: _Cmd | None = None,
        expected_reclaim_command: _Cmd | None = None,
    ) -> None:
        if wl.lease_id != lease.id:
            raise _sup.StaleOutboxCommand(f"lease {lease.id!r} no longer owns workload {wl.id!r}")
        await self._best_effort_archive_logs(wl, locked=True)
        await self.service.settle_terminal_workload(
            self._principal,
            wl.id,
            target,
            action=action,
            failure_reason=failure_reason,
            retries_exhausted=retries_exhausted,
            expected_generation=wl.generation,
            expected_lease_id=lease.id,
            expected_state=wl.state,
            expected_dispatch_command=expected_dispatch_command,
            expected_reclaim_command=expected_reclaim_command,
        )

    async def _archive_terminal_logs(self, wl: _WL) -> None:
        if self.artifact_access is None or wl.remote_id is None or wl.spec.secret_mounts:
            return
        chunk_cursor = await self._last_log_chunk_cursor(wl)
        try:
            page = await self.workload_log_page(
                wl.id, after=chunk_cursor, limit=_LOG_ARCHIVE_LINE_LIMIT + 1, live_only=True
            )
        except Exception:
            logger.warning("could not read logs for %s before release", wl.id, exc_info=True)
            return
        if not isinstance(records := page.get("records"), list):
            return
        by_rank: dict[int, list[JsonObject]] = {}
        for entry in records:
            if isinstance(entry, dict):
                by_rank.setdefault(r if _is_rank(r := entry.get("rank")) else 0, []).append(entry)
        unreachable = _parse_ranks(page.get("truncated_ranks"))
        truncated = set(unreachable)
        line_truncated = set()
        for rank, lines in by_rank.items():
            if len(lines) > _LOG_ARCHIVE_LINE_LIMIT:
                by_rank[rank] = lines[-_LOG_ARCHIVE_LINE_LIMIT:]
                truncated.add(rank)
                line_truncated.add(rank)
        page_unavail = bool(page.get("unavailable"))
        archived_ranks = sorted(set(by_rank) | truncated)
        manifest: JsonValue = [
            log_rec.LOG_ARCHIVE_MANIFEST_KEY,
            {
                "version": log_rec.LOG_ARCHIVE_MANIFEST_VERSION,
                "ranks": tp.cast(list[JsonValue], list(archived_ranks)),
                "truncated_ranks": tp.cast(list[JsonValue], sorted(truncated)),
                "unavailable": page_unavail,
                "line_limit_per_rank": _LOG_ARCHIVE_LINE_LIMIT,
            },
        ]
        legacy = [r for r in archived_ranks if r < log_rec.LOG_ARCHIVE_LEGACY_RANK_SCAN_LIMIT]
        write_ranks = {0, *archived_ranks, *(range(max(legacy) + 1) if legacy else (0,))}

        cfg = getattr(self.settings, _LOG_ARCHIVE_MANIFEST_V2_SETTING, None)
        raw_env = os.getenv(_LOG_ARCHIVE_MANIFEST_V2_ENV)
        manifest_v2 = bool(cfg) if cfg is not None else (raw_env or "").strip().lower() in {"1", "true", "yes", "on"}
        topology = None
        expected = set()
        if manifest_v2:
            if (topology := await self._archive_topology(wl)) is not None:
                expected = set(range(topology.width))
            cap = max(_LOG_ARCHIVE_MAX_RANK_OBJECTS - len(write_ranks), 0)
            write_ranks |= set(sorted(expected - write_ranks)[:cap])

        unreached = unreachable | (expected if page_unavail else set())

        def _status(r: int) -> LogArchiveRankStatus:
            if r in unreached:
                return _RS.UNREACHABLE
            return _RS.TRUNCATED if r in line_truncated else _RS.ARCHIVED if r in by_rank else _RS.QUIET

        intended = {r: _status(r) for r in sorted(write_ranks | expected)}
        gate = asyncio.Semaphore(max(int(self.settings.log_archive_concurrency), 1))

        async def archive_rank(rank: int) -> _ArchivedRank:
            lines: list[JsonValue] = ([manifest] if rank == 0 else []) + list(by_rank.get(rank, ()))
            async with gate:
                return await self._archive_rank_object(wl, rank, _encode_jsonl(lines), intended=intended[rank])

        ordered_ranks = sorted(write_ranks)
        results = await asyncio.gather(*(archive_rank(r) for r in ordered_ranks), return_exceptions=True)
        for res in results:
            if isinstance(res, BaseException):
                raise res
        outcomes = dict(zip(ordered_ranks, tp.cast(list[_ArchivedRank], results), strict=True))
        if not manifest_v2:
            return
        if unfinished := sorted(r for r, o in outcomes.items() if o.retryable):
            ranks_s = ", ".join(map(str, unfinished))
            logger.warning("log archive manifest for %s deferred; rank(s) %s may still be written", wl.id, ranks_s)
            return
        await self._commit_log_archive_manifest(
            wl, topology=topology, outcomes=outcomes, intended=intended, unavailable=page_unavail
        )

    async def _archive_topology(self, wl: _WL) -> _ArchiveTopology | None:
        try:
            ordered = self._ordered_members(await self._load_workload_members(wl))
        except Exception:
            logger.debug("could not resolve the archive topology for %s", wl.id, exc_info=True)
            return None
        if not ordered:
            return None
        cells = tuple((c.id, c.generation, c.runtime_process_count) for _, c in ordered)
        doc = {"attempt": wl.attempt, "cells": [{"cell": c, "generation": g, "width": w} for c, g, w in cells]}
        fp = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
        return _ArchiveTopology(sum(w for _, _, w in cells), f"sha256:{hashlib.sha256(fp).hexdigest()}", cells)

    async def _active_managed_artifact(self, wl: _WL, uri: str) -> rec.ManagedArtifactRecord | None:
        try:
            async with self.repository.transaction() as tx:
                record = await tx.get_managed_artifact(wl.org_id, wl.project_id, uri)
        except Exception:
            logger.debug("could not read the artifact ledger for %s", uri, exc_info=True)
            return None
        return record if record and record.state is rec.ManagedArtifactState.ACTIVE and record.sha256 else None

    async def _archive_rank_object(
        self, wl: _WL, rank: int, payload: bytes, *, intended: LogArchiveRankStatus
    ) -> _ArchivedRank:
        uri = log_uri(wl.id, wl.attempt, rank)
        digest = hashlib.sha256(payload).hexdigest()
        if (existing := await self._active_managed_artifact(wl, uri)) is not None:
            if existing.sha256 == digest:
                return _ArchivedRank(rank, intended, uri, existing.sha256, existing.size_bytes)
            st = _RS.ARCHIVED if existing.size_bytes > 0 else _RS.QUIET
            detail = "an earlier settlement of this attempt committed different bytes"
            return _ArchivedRank(rank, st, uri, existing.sha256, existing.size_bytes, detail=detail)
        try:
            record = await self._upload_log_artifact(wl, uri, payload)
        except Exception as exc:
            logger.warning("could not archive logs for %s rank %d", wl.id, rank, exc_info=True)
            return _ArchivedRank(
                rank, _RS.FAILED, uri, detail=type(exc).__name__, retryable=not isinstance(exc, ConflictError)
            )
        if record.state is not rec.ManagedArtifactState.ACTIVE or record.sha256 != digest:
            detail = "the upload did not activate the bytes it was given"
            return _ArchivedRank(rank, _RS.FAILED, uri, record.sha256, record.size_bytes, detail=detail)
        return _ArchivedRank(rank, intended, uri, record.sha256, record.size_bytes)

    async def _commit_log_archive_manifest(
        self,
        wl: _WL,
        *,
        topology: _ArchiveTopology | None,
        outcomes: dict[int, _ArchivedRank],
        intended: dict[int, LogArchiveRankStatus],
        unavailable: bool,
    ) -> None:
        uri = log_manifest_uri(wl.id, wl.attempt)
        if await self._active_managed_artifact(wl, uri) is not None:
            return
        enumerated = sorted(set(outcomes) | set(intended))
        named = enumerated[:_LOG_ARCHIVE_MAX_MANIFEST_RANKS]
        capped = len(named) != len(enumerated)
        entries = tp.cast(list[JsonValue], [])
        statuses = []
        omitted = 0
        omit_msg = "no object was written; this attempt reached its per-settlement object ceiling"
        for rank in named:
            if (o := outcomes.get(rank)) is None:
                omitted += 1
                o = _ArchivedRank(rank, intended.get(rank, _RS.QUIET), detail=omit_msg)
            entries.append(o.as_json())
            statuses.append(o.status)
        topo_json = topology.as_json() if topology else {"source": "unknown", "width": None, "digest": None, "cells": []}
        complete = bool(
            topology
            and not capped
            and not omitted
            and not unavailable
            and all(s in _COMPLETE_RANK_STATUSES for s in statuses)
        )
        body: JsonObject = {
            "schema": LOG_ARCHIVE_MANIFEST_SCHEMA_V2,
            "kind": "workload-log-archive",
            "workload": wl.id,
            "attempt": wl.attempt,
            "topology": topo_json,
            "line_limit_per_rank": _LOG_ARCHIVE_LINE_LIMIT,
            "object_limit": _LOG_ARCHIVE_MAX_RANK_OBJECTS,
            "objects_omitted": omitted,
            "enumeration_capped": capped,
            "unavailable": unavailable,
            "complete": complete,
            "ranks": entries,
        }
        try:
            await self._upload_log_artifact(wl, uri, json.dumps(body, sort_keys=True, separators=(",", ":")).encode())
        except Exception:
            logger.warning("could not commit the log archive manifest for %s", wl.id, exc_info=True)

    async def _record_capacity_stockout(self, cell: _Cell) -> None:
        availability = self._observe_capacity_belief(cell, ProvisionOutcome.STOCKOUT)
        async with self.repository.transaction() as tx:
            if (cur := await tx.get_cell(cell.id)) is not None and cur.generation == cell.generation:
                await tx.put_cell(cur.model_copy(update={"availability": availability, "updated_at": utcnow()}))

    @staticmethod
    def _observe_capacity_belief(
        cell: _Cell, outcome: ProvisionOutcome, *, latency_s: float | None = None
    ) -> rec.CapacityBeliefState:
        key = CapacityPoolKey(
            provider=cell.provider,
            project=cell.provider_project or "",
            zone=cell.zone or cell.region,
            accelerator_type=cell.accelerator_type or "unknown",
            capacity_class=cell.capacity_class.value,
        )
        belief = CapacityBelief(key=key, **cell.availability.model_dump()).observe(
            outcome, latency_s=latency_s, **cell.availability_policy.model_dump()
        )
        return rec.CapacityBeliefState(**{name: getattr(belief, name) for name in rec.CapacityBeliefState.model_fields})

    def _unavailable_cell_copy(
        self,
        cell: _Cell,
        *,
        phase: CapacityStatus,
        reason: str,
        detail: str | None,
        outcome: ProvisionOutcome,
        now: datetime,
        extra: dict[str, tp.Any] | None = None,
    ) -> _Cell:
        return cell.model_copy(
            update={
                "state": _CS.UNAVAILABLE,
                "provider_phase": phase,
                "unavailable_reason": reason,
                "unavailable_detail": detail,
                "provider_phase_started_at": _sup._provider_phase_start(cell, phase, now),
                "availability": self._observe_capacity_belief(cell, outcome),
                "updated_at": now,
                **(extra or {}),
            }
        )

    async def _record_capacity_failure(
        self, cmd: _Cmd, error: str, *, failure_code: CapacityProviderFailureCode | None
    ) -> None:
        error = redact_provider_diagnostic(error)
        async with self.repository.transaction() as tx:
            cell = await tx.get_cell(cmd.aggregate_id)
            if cell is None or cell.generation != cmd.generation or cell.state is not _CS.REGISTERING:
                return
            now = utcnow()
            extra = (
                {
                    "provider_failure_code": failure_code,
                    "provider_failure_occurred_at": now,
                    "provider_failure_event_id": cmd.id,
                    "provider_failure_generation": cell.generation,
                }
                if failure_code is not None
                else dict.fromkeys(
                    (
                        "provider_failure_code",
                        "provider_failure_occurred_at",
                        "provider_failure_event_id",
                        "provider_failure_generation",
                    ),
                    None,
                )
            )
            updated = self._unavailable_cell_copy(
                cell,
                phase=CapacityStatus.PROVIDER_ERROR,
                reason=failure_code.value if failure_code is not None else "provider_failure",
                detail=error[:2048] or None,
                outcome=provision_outcome(failure_code),
                now=now,
                extra=extra,
            )
            await tx.put_cell(updated)
            if failure_code is CapacityProviderFailureCode.QUEUE_ADMISSION_DENIED:
                await self._fail_autoscale_workload_for_queue_admission_denial(tx, updated, error)
        self._capacity_lifecycle.transition(cell, updated, reason=error)

    @staticmethod
    async def _has_alternative_pool(tx: _Tx, wl: _WL, *, denied_cell: _Cell) -> bool:
        spec = wl.spec
        pools = await tx.list_capacity_pools()
        if candidates := candidate_pool_templates(spec.required_labels):
            denied = {denied_cell.pool_id} | {
                c.pool_id
                for c in await tx.list_cells_for_autoscale_request(wl.id)
                if c.provider_failure_code is CapacityProviderFailureCode.QUEUE_ADMISSION_DENIED
            }
            enabled = {p.id for p in pools if p.enabled}
            return any(pid in enabled and pid not in denied for pid in candidates)
        classes = {e.value for e in spec.capacity_class_portfolio}
        accels = set(spec.allowed_accelerator_types) | ({spec.accelerator_type} if spec.accelerator_type else set())
        regions = set(spec.allowed_regions) | ({spec.region} if spec.region else set())
        return any(
            p.enabled
            and p.id != denied_cell.pool_id
            and str(p.capacity_class) in classes
            and (not accels or p.accelerator_type in accels)
            and (not regions or p.region in regions)
            for p in pools
        )

    async def _fail_autoscale_workload_for_queue_admission_denial(self, tx: _Tx, cell: _Cell, diagnostic: str) -> None:
        if cell.autoscale_request_workload_id is None:
            return
        wl = await tx.get_workload(cell.autoscale_request_workload_id)
        if wl is None or wl.state is not _WS.PENDING:
            return
        reason = safe_provider_diagnostic(diagnostic)
        block = rec.AutoscaleBlockReason.QUEUE_ADMISSION_DENIED
        if await self._has_alternative_pool(tx, wl, denied_cell=cell):
            sched = f"{reason}; other admissible pools remain, waiting to retry"
            await tx.put_workload(
                wl.model_copy(
                    update={"autoscale_block_reason": block, "scheduling_reason": sched, "updated_at": utcnow()}
                )
            )
            return
        occ = cell.provider_failure_occurred_at if cell.provider_failure_generation == cell.generation else None
        target = (
            rec.GcpQueueAdmissionDenialTarget(
                provider_project=cell.provider_project,
                zone=cell.zone,
                accelerator_type=cell.accelerator_type,
                capacity_class=cell.capacity_class,
                event_id=cell.provider_failure_event_id,
                occurred_at=occ,
            )
            if cell.provider == "gcp" and cell.provider_project and cell.zone and cell.accelerator_type
            else None
        )
        upd = {
            "failure_reason": reason,
            "autoscale_block_reason": block,
            "queue_admission_denial": target,
            "scheduling_reason": None,
        }
        await self.service._transition_workload(
            tx, self._principal, wl, _WS.FAILED, "workload.queue_admission_denied", updates=upd
        )

    async def _recreate_fence_conflicted_cell(
        self, cell: _Cell, *, reason: str, log_fn: tp.Callable[..., None], log_msg: str
    ) -> bool:
        try:
            recreated, replayed = await self.service.recreate_cell(
                self._principal,
                cell.id,
                expected_generation=cell.generation,
                idempotency_key=f"agent-fence-recreate:{cell.id}:g{cell.generation}",
            )
        except (ConflictError, NotFoundError) as exc:
            log_fn(log_msg, cell.id, redact_provider_diagnostic(str(exc)))
            return False
        if not replayed:
            self._capacity_lifecycle.transition(cell, recreated, reason=reason)
        return not replayed

    async def _record_cell_agent_fence_conflict(self, *, cell_id: str, generation: int, diagnostic: str) -> None:
        diagnostic = redact_provider_diagnostic(diagnostic)
        async with self.repository.transaction() as tx:
            cur = await tx.get_cell(cell_id)
            if (
                cur is None
                or cur.generation != generation
                or cur.state not in {_CS.REGISTERING, _CS.READY, _CS.UNAVAILABLE}
            ):
                return
            updated = self._unavailable_cell_copy(
                cur,
                phase=CapacityStatus.NEEDS_RECREATE,
                reason="agent_fence_conflict",
                detail=diagnostic[:2048],
                outcome=ProvisionOutcome.INTERRUPTED,
                now=utcnow(),
            )
            await tx.put_cell(updated)
        self._capacity_lifecycle.transition(cur, updated, reason=diagnostic)
        if updated.pool_id is None:
            await self._recreate_fence_conflicted_cell(
                updated,
                reason="cell-agent fence conflict requested a fresh capacity generation",
                log_fn=logger.info,
                log_msg="cell %s will wait for lease-safe recreation after an agent fence conflict: %s",
            )

    async def accrue_cell_billing_once(self) -> int:
        a = await self.service.accrue_cell_billing()
        if a.idle_seconds > 0:
            msg = "Accrued %.0fs across %d cells, %.0fs idle (%.4f idle cost)"
            logger.debug(msg, a.accrued_seconds, a.cells, a.idle_seconds, a.idle_cost)
        return a.cells

    async def settle_orphaned_workloads_once(self) -> int:
        grace = timedelta(seconds=max(self.settings.lease_ttl_s, 1))
        now = utcnow()
        if not (live := [w for w in await self._cached_live_workloads() if now - w.updated_at > grace]):
            return 0
        leases, cells, _ = await self._hydrate_lease_cell_maps(live)
        settled = 0
        for wl in live:
            if not (members := self._workload_lease_ids(wl)):
                continue
            if missing_l := sorted(set(members) - leases.keys()):
                reason = f"lease {missing_l[0]!r} no longer exists"
            elif missing_c := sorted({leases[lid].cell_id for lid in members} - cells.keys()):
                reason = f"cell {missing_c[0]!r} no longer exists"
            else:
                continue
            failure = (
                f"workload is unobservable: {reason}; if the host is truly gone, settle it "
                "with `eyvan workload-force-finalize <id> --reason '<what you checked>'`"
            )
            try:
                await self.service.settle_terminal_workload(
                    self._principal,
                    wl.id,
                    _WS.FAILED,
                    action="workload.orphaned",
                    failure_reason=failure,
                    expected_generation=wl.generation,
                    expected_state=wl.state,
                    settle_without_leases=True,
                )
                settled += 1
            except (ConflictError, NotFoundError) as exc:
                logger.warning("orphan sweep could not settle workload %s: %s", wl.id, exc)
        return settled

    async def settle_orphaned_leases_once(self) -> int:
        grace = timedelta(seconds=max(self.settings.lease_ttl_s, 1))
        now = utcnow()
        if not (leases := [lease for lease in await self._cached_active_leases() if now - lease.updated_at > grace]):
            return 0
        workloads = {w.id: w for w in await self._cached_live_workloads()}
        if (needed := {lease.workload_id for lease in leases}) - workloads.keys():
            async with self._read_session() as tx:
                await _sup.load_missing_records(workloads, needed, tx.get_workload)
        settled = 0
        for lease in leases:
            owner = workloads.get(lease.workload_id)
            if not self.service._lease_is_orphaned(lease, owner):
                continue
            reason = "orphaned: workload no longer exists" if owner is None else "orphaned: workload released it"
            try:
                if await self.service.settle_orphaned_lease(
                    self._principal, lease.id, reason=reason, expected_generation=lease.generation
                ):
                    settled += 1
            except (ConflictError, NotFoundError) as exc:
                logger.warning("orphan sweep could not settle lease %s: %s", lease.id, exc)
        return settled

    async def quarantine_expired_leases_once(self) -> int:
        now = utcnow()
        changed = 0
        expired = [
            lease.id
            for lease in await self._cached_active_leases()
            if lease.state in _sup._QUARANTINABLE_LEASE_STATES and lease.expires_at <= now
        ]
        for lease_id in expired:
            async with self.repository.transaction() as tx:
                lease = await tx.get_lease(lease_id)
                if lease is None or lease.state not in _sup._QUARANTINABLE_LEASE_STATES or lease.expires_at > now:
                    continue
                await tx.put_lease(lease.model_copy(update={"state": _LS.QUARANTINED, "updated_at": now}))
                await self._audit_lease(tx, lease, "lease.quarantined", new_state=_LS.QUARANTINED.value)
                changed += 1
        return changed

    async def expire_training_evaluations_once(self) -> int:
        """Retire queued evaluations without touching a running or possibly dispatched attempt."""
        now = utcnow()
        expired = 0
        for wl in await self._cached_pending_workloads():
            if wl.training_output is None or not wl.training_output.expired(now):
                continue
            try:
                await self.service.settle_terminal_workload(
                    self._principal,
                    wl.id,
                    _WS.FAILED,
                    action="workload.failed",
                    failure_reason="Training evaluation approval expired before placement",
                    expected_generation=wl.generation,
                    expected_state=_WS.PENDING,
                )
            except (ConflictError, NotFoundError):
                # Another controller, a cancellation or placement won this generation.
                continue
            expired += 1
        return expired

    async def settle_coordinator_workloads_once(self) -> int:
        settled = 0
        non_svc = {None, rec.CoordinationKind.SERVICE}
        pending = [w.id for w in await self._cached_pending_workloads() if w.coordination_kind not in non_svc]
        for wid in pending:
            async with self.repository.transaction() as tx:
                parent = await tx.get_workload(wid)
                if parent is None or parent.coordination_kind in non_svc or parent.state is not _WS.PENDING:
                    continue
                children = await tx.list_child_workloads(wid)
                if not children or any(c.state not in TERMINAL_WORKLOAD_STATES for c in children):
                    continue
                states = {c.state for c in children}
                target = (
                    _WS.FAILED if _WS.FAILED in states else _WS.CANCELLED if _WS.CANCELLED in states else _WS.SUCCEEDED
                )
                reason = f"{parent.coordination_kind.value} of {len(children)} members settled"
                await tx.put_workload(
                    parent.model_copy(update={"state": target, "scheduling_reason": reason, "updated_at": utcnow()})
                )
                await self._audit_workload(tx, parent, "workload.batch_settled", target.value)
                settled += 1
        return settled

    async def export_metrics_once(self) -> int:
        if (m := self.metrics) is None:
            return 0
        async with self._read_session() as tx:
            workloads = await tx.list_workloads()
            cells = await tx.list_cells(states=_sup._NON_DELETED_CELL_STATES)
            budgets = await tx.list_budgets()
        by_state = Counter(w.state.value for w in workloads)
        m.workloads.clear()
        for state, count in by_state.items():
            m.workloads.labels(state=state).set(count)
        accels: Counter[tuple[str, str, str]] = Counter()
        for c in cells:
            if c.state is not _CS.DELETED:
                accels[(c.state.value, str(c.capacity_class), c.accelerator_type or "none")] += int(
                    c.capacity.gpu
                ) + int(c.capacity.tpu)
        m.capacity.clear()
        for (state, cap_cls, accel), total in accels.items():
            m.capacity.labels(state=state, capacity_class=cap_cls, accelerator_type=accel).set(total)
        m.project_spend.clear()
        for b in budgets:
            m.project_spend.labels(org=b.org_id, project=b.project_id or "", kind="spent").set(float(b.spent))
        live = {w.id for w in workloads if w.state not in TERMINAL_WORKLOAD_STATES}
        for values in list(m.workload_progress._metrics):
            if len(values) == 2 and values[0] not in live:
                m.workload_progress.remove(values[0], values[1])
        try:
            violations = await check_fleet(self.repository, audit_retention_s=self.settings.audit_retention_s)
        except Exception:
            logger.exception("invariant check failed; its gauges keep their previous values")
        else:
            counts = Counter(v.invariant.value for v in violations)
            for inv in Invariant:
                m.invariant_violations.labels(invariant=inv.value).set(counts.get(inv.value, 0))
            if violations:
                logger.warning(
                    "fleet invariant violations: %s", "; ".join(f"{k} x{v}" for k, v in sorted(counts.items()))
                )
        return len(by_state)

    async def reconcile_services_once(self) -> int:
        reconciled = 0
        svcs = [w for w in await self._cached_pending_workloads() if w.coordination_kind is rec.CoordinationKind.SERVICE]
        for svc in svcs:
            async with self.repository.transaction() as tx:
                cur = await tx.get_workload(svc.id)
                if cur is None or cur.coordination_kind is not rec.CoordinationKind.SERVICE:
                    continue
                children = await tx.list_child_workloads(cur.id)
            try:
                policy = _svc.service_policy(cur.spec.metadata)
            except InputError:
                logger.warning("service %s has a malformed policy; skipping", cur.id, exc_info=True)
                continue
            if policy is None:
                continue
            plan = _svc.plan_service(policy, children, now=utcnow())
            if plan.cancel:
                try:
                    await self.service.cancel_workload(
                        self._principal, plan.cancel[0], idempotency_key=f"retire:{plan.cancel[0]}"
                    )
                except (ConflictError, NotFoundError):
                    logger.debug("replica %s of service %s was already terminal", plan.cancel[0], cur.id)
                reconciled += 1
            elif plan.submit > 0:
                slot = sum(1 for c in children if _svc.child_revision(c) == policy.revision)
                await self._start_service_replica(cur, policy, slot=slot)
                reconciled += 1
        return reconciled

    async def _start_service_replica(self, service: _WL, policy: _svc.ServicePolicy, *, slot: int) -> None:
        meta = {k: v for k, v in service.spec.metadata.items() if not k.startswith("eyvan.service/")}
        meta[_svc.CHILD_REVISION] = policy.revision
        spec = service.spec.model_copy(update={"metadata": meta, "max_retries": 0, "max_failure_retries": 0})
        suffix = hashlib.sha256(f"{service.id}:{policy.revision}:{slot}".encode()).hexdigest()[:12]
        try:
            await self.service._submit_service_replica(
                parent=service, spec=spec, idempotency_key=f"replica:{policy.revision}:{suffix}"
            )
        except (ConflictError, AuthorizationError):
            logger.warning("could not start a replica for service %s", service.id, exc_info=True)

    async def collect_artifacts_once(self) -> int:
        retention_s = self.settings.artifact_retention_s
        log_retention_s = self.settings.log_retention_s
        retention_by_kind = {ManagedArtifactKind.LOGS.value: float(log_retention_s) if log_retention_s > 0 else None}
        async with self.repository.transaction() as tx:
            projects = await tx.list_projects()
            artifact_scopes = await tx.list_managed_artifact_projects(limit=1001)
        if len(artifact_scopes) > 1000:
            raise RuntimeError("artifact lifecycle scope discovery exceeded 1000 entries; the sweep is inconclusive")
        scope_set = set(artifact_scopes)
        deleted = 0
        reclaimed = 0
        for org_id, project_id in sorted({(p.org_id, p.id) for p in projects} | scope_set):
            if (org_id, project_id) in scope_set:
                recov = await self.service.reconcile_artifact_lifecycle_once(
                    org_id=org_id, project_id=project_id, recovery_grace_s=self.settings.artifact_recovery_grace_s
                )
                if recov["capped"] or recov["inconclusive"]:
                    msg = "artifact lifecycle recovery was incomplete for %s/%s (capped=%d, inconclusive=%d)"
                    logger.warning(msg, org_id, project_id, recov["capped"], recov["inconclusive"])
            if retention_s <= 0:
                continue
            col = await self.service.collect_artifacts_once(
                org_id=org_id,
                project_id=project_id,
                principal=self._principal,
                grace_period_s=float(retention_s),
                retention_by_kind=retention_by_kind,
                dry_run=not self.settings.artifact_destructive_collection_enabled,
            )
            if getattr(col, "capped", False):
                logger.warning("artifact collection scan was capped for %s/%s", org_id, project_id)
            if not col.dry_run:
                deleted = deleted + len(col.collected_uris)
                reclaimed = reclaimed + col.reclaimed_bytes
            elif col.collected_uris:
                msg = "artifact collection dry-run found %d candidate(s) in %s/%s"
                logger.info(msg, len(col.collected_uris), org_id, project_id)
        if deleted:
            logger.info("collected %d unreferenced managed artifact(s), reclaiming %d bytes", deleted, reclaimed)
        return deleted

    async def mark_superseded_results_once(self) -> int:
        return await self.service.mark_superseded_results_once()

    async def expire_budget_grants_once(self) -> int:
        if expired := await self.service.expire_budget_grants_once():
            logger.info("expired %d federated budget grant(s)", expired)
        return expired

    async def prune_retained_state_once(self) -> dict[str, int]:
        now = utcnow()
        removed = {}
        failures = []
        s = self.settings
        for name, retention_s, method in (
            ("outbox", s.outbox_retention_s, "prune_outbox"),
            ("audit_events", s.audit_retention_s, "prune_events"),
            ("idempotency_keys", s.idempotency_retention_s, "prune_idempotency"),
            ("workload_watches", s.idempotency_retention_s, "prune_workload_watches"),
            ("deleted_cells", s.cell_retention_s, "prune_deleted_cells"),
        ):
            if retention_s <= 0:
                continue
            try:
                async with self.repository.transaction() as tx:
                    count = await getattr(tx, method)(
                        before=now - timedelta(seconds=retention_s), limit=s.retention_batch_limit
                    )
            except Exception as exc:
                failures.append(f"{name}: {exc}")
                logger.exception("retention pruning failed for %s", name)
                continue
            if count:
                removed[name] = count
        if removed:
            logger.info("retention pruned %s", ", ".join(f"{k}={v}" for k, v in sorted(removed.items())))
        if failures:
            raise RuntimeError("retention pruning incomplete: " + "; ".join(failures))
        return removed
