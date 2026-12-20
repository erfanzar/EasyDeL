# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Reading live cell and workload state back into durable records."""

from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import re
import typing as tp
import uuid
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from urllib.parse import urlsplit

from eyvan import capacity as _cap
from eyvan import records as rec
from eyvan._internal.json_types import JsonObject, JsonValue
from eyvan.artifacts.managed import log_manifest_uri, log_uri
from eyvan.capacity.audit import redact_provider_diagnostic
from eyvan.capacity.drivers.base import CapacityProviderFailureCode, ExecutionWorkloadStatus, provision_outcome
from eyvan.capacity.planning import cell_execution_runtime_is_pending
from eyvan.domain import ProvisionOutcome
from eyvan.records import CellState, LeaseState, WorkloadState, utcnow
from eyvan.server.controller import _support as _sup
from eyvan.server.controller.settlement import _decode_jsonl, _is_rank, _parse_ranks, _split_jsonl
from eyvan.server.controller.workload_commands import _ban_audit_payload
from eyvan.server.persistence.base import RepositorySession
from eyvan.server.service.errors import ConflictError, LogCursorRejectedError, NotFoundError
from eyvan.server.service.expansion import bounded_release
from eyvan.server.service.state import ACTIVE_LEASE_STATES, TERMINAL_WORKLOAD_STATES
from eyvan.storage._region_guard import CROSS_REGION_TRANSFER_BANNED_MARKER, CROSS_REGION_TRANSFER_BANNED_REASON
from eyvan.worker.agent import client as _agent_err
from eyvan.worker.agent.models import MutationModel, WorkloadMutationRequest
from eyvan.worker.runtime import log_records as log_rec
from eyvan.worker.runtime import node_health

logger = _sup.logger
_CapStatus = _cap.CapacityStatus

_CS = CellState
_LS = LeaseState
_WS = WorkloadState
_ES = ExecutionWorkloadStatus
_WL: tp.TypeAlias = rec.WorkloadRecord
_Lease: tp.TypeAlias = rec.LeaseRecord
_Cell: tp.TypeAlias = rec.CellRecord
_Topo: tp.TypeAlias = rec.WorkloadAttemptTopology
_Member: tp.TypeAlias = tuple[rec.LeaseRecord, rec.CellRecord]
_Tx: tp.TypeAlias = RepositorySession
_LOG_ARCHIVE_MANIFEST_SCHEMA_V2 = 2
_ARCHIVE_STATUS_QUIET = "quiet"
_ARCHIVE_STATUS_TRUNCATED = "truncated"
_ARCHIVE_STATUS_READABLE = frozenset({"archived", _ARCHIVE_STATUS_TRUNCATED})
_ARCHIVE_STATUS_UNREACHED = frozenset({"unreachable", "failed"})
_ARCHIVED_RANK_SCAN_LIMIT = log_rec.LOG_ARCHIVE_LEGACY_RANK_SCAN_LIMIT
_SETTLING_WORKLOAD_STATUSES = frozenset({_ES.SUCCEEDED, _ES.FAILED, _ES.STOPPED})
_LIVE_READ_HAS_NO_CELL = "no cell holds this attempt's journal any more"
_HOST_FAULT_EVENT_SCAN_LIMIT = 512
_MAX_TRACKED_CELL_HINTS = 4096
_TOPOLOGY_FROZEN = "frozen"
_TOPOLOGY_UNKNOWN = "unknown"
_TOPOLOGY_CHANGED = "changed"
_PROTECTED_UNAVAILABLE_REASONS = frozenset({"agent_fence_conflict", node_health.HOST_FAULT_REASON})
_BAN_AUDIT_KEYS = ("host_region", "bucket", "bucket_location", "operation", "uri")
_CLEAR_FAILURE_FIELDS: dict[str, None] = dict.fromkeys(
    ("provider_failure_occurred_at", "provider_failure_event_id", "provider_failure_generation"), None
)


@dataclass(frozen=True, slots=True)
class _ProbeTarget:
    workload: _WL
    lease: _Lease
    cell: _Cell
    pairs: tuple[_Member, ...]
    is_group: bool


@dataclass(frozen=True, slots=True)
class _ArchiveReplay:
    ranks: dict[int, tuple[log_rec.LogRecord, ...]] = field(default_factory=dict)
    truncated: frozenset[int] = frozenset()
    detail: str = ""
    unavailable: bool = False


def _is_capacity_lost_cell(cell: _Cell) -> bool:
    return cell.state in {_CS.DELETING, _CS.DELETED} or (
        cell.state is _CS.UNAVAILABLE and cell.provider_phase in _cap.DEFINITIVE_CAPACITY_LOSS_STATUSES
    )


def _is_preemption_owned(lease: _Lease) -> bool:
    return lease.revocation_reason == "preemption" and lease.state in {_LS.REVOKING, _LS.QUARANTINED}


def _cell_expected_kwargs(cell: _Cell | None) -> dict[str, tp.Any]:
    return {
        "expected_cell_generation": None if cell is None else cell.generation,
        "expected_cell_state": None if cell is None else cell.state,
        "expected_unavailable_reason": None if cell is None else cell.unavailable_reason,
        "expected_cell_id": None if cell is None else cell.id,
    }


def _is_cross_region_ban(message: str | None) -> bool:
    if not message:
        return False
    low = message.strip().lower()
    r = CROSS_REGION_TRANSFER_BANNED_REASON
    return low.startswith(r) or f"{r}:" in low or CROSS_REGION_TRANSFER_BANNED_MARKER in low


def _canonical_ban_reason(message: str) -> str:
    s = message.strip()
    if s.lower().startswith(CROSS_REGION_TRANSFER_BANNED_REASON):
        return s
    idx = s.find(CROSS_REGION_TRANSFER_BANNED_MARKER)
    detail = s[idx + len(CROSS_REGION_TRANSFER_BANNED_MARKER) :].strip() if idx != -1 else ""
    return f"{CROSS_REGION_TRANSFER_BANNED_REASON}: {detail or s}"


def _cursor_ctx(
    wl: _WL, mode: str, topo: _Topo | None = None, ranks: tuple[int, ...] | None = None
) -> log_rec.CursorContext:
    return log_rec.CursorContext(
        kind=log_rec.CURSOR_KIND_WORKLOAD_LOG,
        mode=mode,
        attempt=wl.attempt,
        workload=wl.id,
        topology="" if topo is None else topo.digest,
        ranks=ranks,
    )


def _cell_leaf_positions(next_cursor: str, *, width: int) -> tuple[dict[int, str], bool]:
    if not next_cursor:
        return {}, True
    if width == 1:
        return {0: next_cursor}, True
    ctx = log_rec.CursorContext(
        kind=log_rec.CURSOR_KIND_WORKLOAD_LOG, mode=log_rec.CURSOR_MODE_LIVE, ranks=tuple(range(width))
    )
    out = log_rec.decode_log_cursor(next_cursor, expected=ctx)
    return (out.cursors, True) if isinstance(out, log_rec.CursorResume) and out.positions else ({}, False)


def _unpack_cell_cursors(cursors: tp.Mapping[int, str], topo: _Topo | None) -> tuple[dict[int, str], list[int]]:
    positions = {}
    unplaced = []
    for index, value in sorted(cursors.items()):
        if not value:
            continue
        frozen = topo.cells[index] if topo is not None and 0 <= index < len(topo.cells) else None
        if frozen is None and index != 0:
            unplaced.append(index)
            continue
        if frozen is None:
            out = log_rec.decode_log_cursor(value, expected=None)
            leaves, ok = (
                (out.cursors, True)
                if isinstance(out, log_rec.CursorResume) and out.version != 1 and out.positions
                else ({0: value}, True)
            )
        else:
            leaves, ok = _cell_leaf_positions(value, width=frozen.runtime_process_count)
        if not ok:
            unplaced.append(index)
            continue
        offset = 0 if frozen is None else frozen.global_rank_offset
        positions.update({offset + loc: leaf for loc, leaf in leaves.items()})
    return positions, unplaced


def _log_page_from_document(payload: JsonObject, *, rank: int, runtime_process_count: int = 1) -> log_rec.LogPage:
    if runtime_process_count < 1:
        raise ValueError("structured log runtime process count must be positive")
    page = log_rec.log_page_from_json(payload)
    valid_recs = [
        replace(r, rank=rank + r.rank) for r in page.records if _is_rank(r.rank) and r.rank < runtime_process_count
    ]
    valid_trunc = {rank + lr_r for lr_r in page.truncated_ranks if _is_rank(lr_r) and lr_r < runtime_process_count}
    malformed = len(valid_recs) != len(page.records) or len(valid_trunc) != len(set(page.truncated_ranks))
    expected = range(rank, rank + runtime_process_count)
    if (page.unavailable and not valid_trunc) or malformed:
        valid_trunc.update(expected)
    detail = page.detail
    if malformed:
        invalid = "cell returned a log rank outside its durable runtime process width"
        detail = f"{detail}; {invalid}" if detail else invalid
    return log_rec.LogPage(
        records=tuple(valid_recs),
        next_cursor="" if malformed or page.unavailable else page.next_cursor,
        unavailable=page.unavailable,
        detail=detail,
        truncated_ranks=tuple(sorted(valid_trunc)),
    )


def _log_page_document(
    page: log_rec.LogPage,
    *,
    attempt: int,
    attempt_changed: bool = False,
    cursors: tp.Mapping[int, str] | None = None,
    next_cursor: str | None = None,
    topology_state: str = _TOPOLOGY_UNKNOWN,
    topology_digest: str | None = None,
    expected_ranks: int | None = None,
    missing_ranks: tp.Sequence[int] = (),
) -> JsonObject:
    return {
        "attempt": attempt,
        "attempt_changed": attempt_changed,
        "records": tp.cast(list[JsonValue], [dict(r.as_json()) for r in page.records]),
        "next_cursor": log_rec.join_log_cursor(attempt, cursors or {}) if next_cursor is None else next_cursor,
        "unavailable": page.unavailable,
        "detail": page.detail,
        "truncated_ranks": tp.cast(list[JsonValue], list(page.truncated_ranks)),
        "topology_state": topology_state,
        "topology": topology_digest,
        "expected_ranks": expected_ranks,
        "missing_ranks": tp.cast(list[JsonValue], list(missing_ranks)),
        "completeness_unknown": topology_state == _TOPOLOGY_UNKNOWN,
    }


def _is_archive_cursor(after: str) -> bool:
    if not after or not isinstance(out := log_rec.decode_log_cursor(after, expected=None), log_rec.CursorResume):
        return False
    if out.mode == log_rec.CURSOR_MODE_ARCHIVE:
        return True
    vals = [p.cursor for p in out.positions if p.cursor]
    return bool(vals) and all(log_rec.is_archive_position(v) for v in vals)


def _archived_rank_records(entries: tp.Sequence[object], *, rank: int) -> tuple[log_rec.LogRecord, ...]:
    page = log_rec.log_page_from_json({"records": [e for e in entries if isinstance(e, dict)]})
    return tuple(replace(r, rank=rank) for r in page.records)


def _joined_archive_replays(earlier: _ArchiveReplay, later: _ArchiveReplay) -> _ArchiveReplay:
    ranks = {r: tuple(lines) for r, lines in earlier.ranks.items()}
    for rank, lines in later.ranks.items():
        prev = ranks.get(rank, ())
        c_early = Counter(r.cursor for r in prev)
        c_late = Counter(r.cursor for r in lines)
        identified = {r for r in prev if r.cursor and c_early[r.cursor] == 1 and c_late.get(r.cursor) == 1}
        ranks[rank] = prev + tuple(r for r in lines if r not in identified)
    return _ArchiveReplay(
        ranks=ranks,
        truncated=earlier.truncated | later.truncated,
        detail="; ".join(d for d in (earlier.detail, later.detail) if d),
        unavailable=earlier.unavailable and later.unavailable and not any(ranks.values()),
    )


def _topology_mismatch(frozen: rec.WorkloadTopologyCell, cur: _Cell, endpoints: tuple[str, ...]) -> str:
    if cur.generation != frozen.generation:
        return (
            f"cell {frozen.cell_id} is at generation {cur.generation}, "
            f"not the generation {frozen.generation} this attempt was dispatched against"
        )
    if cur.runtime_process_count != frozen.runtime_process_count:
        return (
            f"cell {frozen.cell_id} now reports {cur.runtime_process_count} runtime processes, "
            f"not the {frozen.runtime_process_count} frozen for this attempt"
        )
    if frozen.worker_endpoints and endpoints != frozen.worker_endpoints:
        return (
            f"cell {frozen.cell_id} reports {len(endpoints)} worker endpoints in a different order "
            f"or count than the {len(frozen.worker_endpoints)} frozen for this attempt"
        )
    return ""


def _heartbeat_only(cur: _Cell, upd: _Cell, now: datetime, *, interval_s: float) -> bool:
    if (
        interval_s <= 0
        or cur.last_heartbeat_at is None
        or upd.last_heartbeat_at is None
        or now - cur.last_heartbeat_at >= timedelta(seconds=interval_s)
    ):
        return False
    return cur.model_copy(update={"last_heartbeat_at": upd.last_heartbeat_at, "updated_at": upd.updated_at}) == upd


def _reject_cursor(reason: str, detail: str, incompatible: bool, wl: _WL, topo: _Topo | None) -> tp.NoReturn:
    raise LogCursorRejectedError(
        reason=reason,
        detail=detail,
        incompatible=incompatible,
        workload_id=wl.id,
        attempt=wl.attempt,
        topology=None if topo is None else topo.digest,
        expected_ranks=None if topo is None else topo.total_rank_count,
    )


class _ControllerObservation:
    """Reading live cell and workload state back into durable records."""

    async def _requeue_unstarted(self, wl: _WL, lease: _Lease, cell: _Cell, *, reason: str, label: str) -> bool:
        try:
            await self.service.requeue_unstarted_workload(
                self._principal,
                wl.id,
                scheduling_reason=reason,
                expected_generation=wl.generation,
                expected_lease_id=lease.id,
                **_cell_expected_kwargs(cell),
            )
            return True
        except Exception as exc:
            logger.info("workload %s %s became stale: %s", wl.id, label, exc)
            return False

    _progress_cursor: str = ""

    async def observe_progress_stalls_once(self, *, now: datetime | None = None) -> int:
        """Rotate through a bounded batch so large fleets cannot monopolize reconciliation."""
        threshold = self.settings.progress_stall_threshold_s
        if not threshold:
            return 0
        remaining = sorted(
            (w.id, w.attempt)
            for w in await self._cached_live_workloads()
            if w.state is _WS.RUNNING and w.id > self._progress_cursor
        )
        moment = now or utcnow()
        count = 0
        for wid, attempt in remaining[:128]:
            self._progress_cursor = wid
            count += await self.service.audit_progress_stall(
                self._principal, wid, attempt=attempt, threshold_s=threshold, now=moment
            )
        if len(remaining) <= 128:
            self._progress_cursor = ""
        return count

    async def observe_workloads_once(self) -> int:
        """Poll active workloads concurrently and reconcile loss, recovery, or terminal outcomes."""

        workloads = [w for w in await self._cached_live_workloads() if w.remote_id or w.state is _WS.LEASED]
        if not workloads:
            return 0
        undispatched = {w.id: w.generation for w in workloads if w.remote_id is None}
        leases, cells, dispatch_cmds = await self._hydrate_lease_cell_maps(workloads, undispatched=undispatched or None)
        observed = 0
        mutated = False
        started = []
        probe_targets = []

        for wl in workloads:
            if (wl.id, wl.generation) in self._settling_workloads or not (lease_ids := self._workload_lease_ids(wl)):
                continue
            pairs = tuple(
                (leases[lid], cells[leases[lid].cell_id])
                for lid in lease_ids
                if lid in leases and leases[lid].cell_id in cells
            )
            if len(pairs) != len(lease_ids):
                continue
            lease, cell = pairs[0]
            is_group = len(pairs) > 1
            lost = next(
                (
                    c
                    for _, c in pairs
                    if _is_capacity_lost_cell(c)
                    or (c.state is _CS.REGISTERING and not cell_execution_runtime_is_pending(c))
                ),
                None,
            )
            if lost is not None:
                reason = (
                    f"execution cell capacity is {lost.unavailable_reason}"
                    if lost.state is _CS.UNAVAILABLE
                    else f"execution cell is {lost.state.value}"
                    if _is_capacity_lost_cell(lost)
                    else "execution cell capacity was recreated"
                )
                if wl.state is _WS.LEASED and wl.remote_id is None:
                    mutated |= await self._requeue_unstarted(wl, lease, lost, reason=reason, label="loss reconciliation")
                else:
                    try:
                        if is_group:
                            await self._stop_terminal_workload_peers(wl, lease, cell, _ES.LOST)
                        await self._recover_lost_workload(wl, lease, reason, lost_cell=lost)
                        mutated = True
                    except Exception as exc:
                        logger.info("workload %s loss reconciliation became stale: %s", wl.id, exc)
                observed += 1
                continue

            if wl.remote_id is None:
                if (changed := next((c for m, c in pairs if m.cell_generation != c.generation), None)) is not None:
                    requeue: tuple[_Cell, str, str] | None = (
                        changed,
                        "cell generation changed before dispatch",
                        "undispatched recovery",
                    )
                elif (
                    all(m.state in {_LS.PENDING, _LS.QUARANTINED} for m, _ in pairs)
                    and any(m.state is _LS.QUARANTINED for m, _ in pairs)
                    and not self._has_live_dispatch_command(wl, lease_ids, dispatch_cmds)
                ):
                    msg = "undispatched lease expired after its dispatch command retired"
                    requeue = (cell, msg, "expired undispatched recovery")
                else:
                    requeue = None
                if requeue is not None:
                    mutated |= await self._requeue_unstarted(wl, lease, requeue[0], reason=requeue[1], label=requeue[2])
                    observed += 1
                continue

            probe_targets.append(_ProbeTarget(wl, lease, cell, pairs, is_group))

        if probe_targets:
            conc = max(32, self.settings.cell_reconcile_concurrency * 4, self.settings.outbox_dispatch_concurrency)

            async def _probe_one(t: _ProbeTarget) -> tuple[_ProbeTarget, tp.Any | None]:
                try:
                    if t.is_group:
                        c_lease, c_cell = self._ordered_gang_member_pairs(t.pairs)[0]
                        fn = self._agent_factory(c_cell).gang_workload
                        remote = await self._run_blocking(fn, c_lease.cell_id, t.workload.id, t.workload.remote_id)
                    else:
                        remote = await self._run_blocking(
                            self._agent_factory(t.cell).workload, t.cell.id, t.workload.remote_id
                        )
                except Exception as exc:
                    msg = _sup.redact_for_workload(t.workload, str(exc))
                    logger.warning("workload %s observation failed: %s", t.workload.id, msg)
                    return t, None
                return t, remote

            for t, remote in await _sup.run_bounded(probe_targets, _probe_one, concurrency=conc):
                if remote is None:
                    continue
                wl = t.workload
                lease = t.lease
                if (
                    remote.status is _ES.RUNNING
                    and wl.state is _WS.RUNNING
                    and lease.state is _LS.ACTIVE
                    and (wl.id, wl.generation) not in self._indeterminate_since
                ):
                    observed += 1
                    continue
                mutated = True
                apply = self._apply_workload_observation(
                    wl, lease, t.cell, remote.status, remote.message, observed_members=t.pairs
                )
                if remote.status in _SETTLING_WORKLOAD_STATUSES:
                    key = (wl.id, wl.generation)
                    task = self._settling_workloads[key] = asyncio.ensure_future(apply)
                    task.add_done_callback(functools.partial(self._clear_settling_workload, key))
                    started.append(task)
                else:
                    await apply
                observed += 1

        if started:
            interval = self.settings.scheduler_interval_s
            await asyncio.wait(started, timeout=interval if interval > 0 else None)
        if mutated:
            self._invalidate_cycle_cache("workloads", "leases", "cells")
        return observed

    def _clear_settling_workload(self, key: tuple[str, int], _task: asyncio.Task[None]) -> None:
        self._settling_workloads.pop(key, None)

    async def _verify_observed_ownership(
        self,
        tx: _Tx,
        wl: _WL,
        lease: _Lease,
        cell_id: str,
        wl_states: frozenset[WorkloadState],
        lease_states: frozenset[LeaseState],
        *,
        strict_preemption: bool = False,
    ) -> _Member | None:
        cur_wl = await tx.get_workload(wl.id)
        if (
            cur_wl is None
            or cur_wl.state not in wl_states
            or (cur_wl.state, cur_wl.generation, cur_wl.attempt, cur_wl.remote_id)
            != (wl.state, wl.generation, wl.attempt, wl.remote_id)
            or (strict_preemption and cur_wl.preemption_id != wl.preemption_id)
            or self._workload_lease_ids(cur_wl) != self._workload_lease_ids(wl)
        ):
            return None
        cur_lease = await tx.get_lease(lease.id)
        lease_key = (wl.id, cell_id, lease.generation, lease.fencing_token, lease.cell_generation)
        if (
            cur_lease is None
            or cur_lease.id not in self._workload_lease_ids(cur_wl)
            or (
                cur_lease.workload_id,
                cur_lease.cell_id,
                cur_lease.generation,
                cur_lease.fencing_token,
                cur_lease.cell_generation,
            )
            != lease_key
            or cur_lease.state not in lease_states
            or cur_lease.revocation_reason == "preemption"
            or (strict_preemption and cur_lease.revocation_reason != lease.revocation_reason)
        ):
            return None
        cur_cell = await tx.get_cell(cell_id)
        return (
            (cur_lease, cur_cell) if cur_cell is not None and cur_cell.generation == cur_lease.cell_generation else None
        )

    async def _recover_observed_lease(self, wl: _WL, lease: _Lease, cell: _Cell) -> bool:
        async with self.repository.transaction() as tx:
            verified = await self._verify_observed_ownership(
                tx,
                wl,
                lease,
                cell.id,
                frozenset({_WS.LEASED, _WS.DISPATCHING, _WS.RUNNING}),
                frozenset({_LS.QUARANTINED}),
                strict_preemption=True,
            )
            if verified is None:
                return False
            cur, cur_cell = verified
            if cur_cell.generation != cell.generation or cur_cell.state not in {_CS.READY, _CS.DRAINING}:
                return False
            now = utcnow()
            upd = {
                "state": _LS.ACTIVE,
                "run_started_at": cur.run_started_at or now,
                "expires_at": now + timedelta(seconds=self.settings.lease_ttl_s),
                "updated_at": now,
            }
            await tx.put_lease(cur.model_copy(update=upd))
            await self._audit_lease(tx, cur, "lease.recovered", new_state=_LS.ACTIVE.value)
            return True

    async def _audit_runtime_ban(self, wl: _WL, cell: _Cell, raw_message: str | None, failure_reason: str) -> None:
        p = {
            k: m.group(1).rstrip(".")
            for k in _BAN_AUDIT_KEYS
            if (m := re.search(rf"{k}=([^\s),;]+)", raw_message or "")) and m.group(1).rstrip(".")
        }
        audit = _ban_audit_payload(
            wl,
            stage="runtime",
            attempt=wl.attempt,
            host_region=p.get("host_region") or cell.region,
            bucket=p.get("bucket", ""),
            bucket_location=p.get("bucket_location", ""),
            uri=p.get("uri", ""),
            reason=failure_reason,
        )
        async with self.repository.transaction() as tx:
            await self._audit_workload(tx, wl, "workload.cross_region_transfer_banned", _WS.FAILED.value, payload=audit)

    async def _apply_workload_observation(
        self,
        wl: _WL,
        lease: _Lease,
        cell: _Cell,
        status: ExecutionWorkloadStatus,
        message: str | None,
        *,
        observed_members: tuple[_Member, ...] | None = None,
    ) -> None:
        try:
            pairs = observed_members or ((lease, cell),)
            if len(pairs) > 1 and status in _sup._RECOVERABLE_WORKLOAD_STATUSES:
                for m_lease, m_cell in pairs[1:]:
                    if m_lease.state is _LS.QUARANTINED and m_lease.revocation_reason != "preemption":
                        await self._recover_observed_lease(wl, m_lease, m_cell)
            raw_message = message
            is_ban = status is _ES.FAILED and _is_cross_region_ban(raw_message)
            if wl.spec.secret_mounts:
                sup = _sup._SECRET_OUTPUT_SUPPRESSED
                message = (
                    f"{CROSS_REGION_TRANSFER_BANNED_REASON}: runtime cross-region GCS transfer blocked ({sup})"
                    if is_ban
                    else sup
                )
            if status is _ES.INDETERMINATE:
                await self._escalate_unreadable_execution(wl, cell, message)
                return
            self._indeterminate_since.pop((wl.id, wl.generation), None)
            preempt_owned = _is_preemption_owned(lease)
            if preempt_owned and status in _sup._PREEMPTION_OWNED_TERMINAL_WORKLOAD_STATUSES:
                return
            if lease.state is _LS.QUARANTINED and not preempt_owned and status in _sup._RECOVERABLE_WORKLOAD_STATUSES:
                if not await self._recover_observed_lease(wl, lease, cell):
                    return

            expected = dict(expected_generation=wl.generation, expected_lease_id=lease.id, expected_state=wl.state)
            if status in {_ES.RUNNING, _ES.SUCCEEDED}:
                cur = (
                    await self.service.transition_workload(self._principal, wl.id, _WS.RUNNING, **expected)
                    if wl.state is _WS.DISPATCHING
                    else wl
                )
                if status is _ES.SUCCEEDED:
                    await self._release_terminal(cur, lease, _WS.SUCCEEDED, "workload.succeeded")
            elif status in {_ES.FAILED, _ES.STOPPED}:
                if status is _ES.FAILED:
                    await self._stop_terminal_workload_peers(wl, lease, cell, status)
                    if not preempt_owned and not is_ban and await self._quarantine_faulted_host(wl, message, pairs):
                        return
                if wl.state is _WS.CANCELLING and not preempt_owned:
                    await self._release_terminal(wl, lease, _WS.CANCELLED, "workload.cancelled")
                elif (
                    status is _ES.FAILED
                    and not preempt_owned
                    and not is_ban
                    and wl.failure_count < wl.spec.max_failure_retries
                ):
                    if wl.lease_id != lease.id:
                        raise _sup.StaleOutboxCommand(f"lease {lease.id!r} no longer owns workload {wl.id!r}")
                    reason = (
                        "execution failed; retrying user-code failure "
                        f"({wl.failure_count + 1} of {wl.spec.max_failure_retries})"
                    )
                    await self.service.settle_failed_workload(
                        self._principal, wl.id, checkpoint_uri=wl.checkpoint_uri, scheduling_reason=reason, **expected
                    )
                elif not preempt_owned:
                    failure_reason = (
                        _canonical_ban_reason(message or raw_message or "")
                        if is_ban
                        else (message or "execution backend reported failure without a diagnostic")
                    )
                    await self._release_terminal(
                        wl,
                        lease,
                        _WS.FAILED,
                        "workload.failed",
                        failure_reason=failure_reason,
                        retries_exhausted=status is _ES.FAILED and not is_ban,
                    )
                    if is_ban:
                        await self._audit_runtime_ban(wl, cell, raw_message, failure_reason)
            elif status in {_ES.LOST, _ES.NOT_FOUND}:
                await self._stop_terminal_workload_peers(wl, lease, cell, status)
                await self._recover_lost_workload(wl, lease, message or f"execution backend reported {status.value}")
        except Exception as exc:
            logger.info("workload %s observation became stale: %s", wl.id, exc)

    async def _stop_terminal_workload_peers(
        self, wl: _WL, lease: _Lease, cell: _Cell, status: ExecutionWorkloadStatus
    ) -> None:
        if wl.remote_id is None:
            return
        is_group = len(self._workload_lease_ids(wl)) > 1
        try:
            pairs = await self._load_workload_members(wl) if is_group else ((lease, cell),)
            await self._stop_remote_workload(
                wl,
                pairs,
                wl.remote_id,
                idempotency_key=f"terminal-stop:{wl.id}:g{wl.generation}",
                generation=wl.generation,
            )
        except Exception as exc:
            detail = _sup._SECRET_OUTPUT_SUPPRESSED if wl.spec.secret_mounts else exc
            msg = "workload %s reported %s and %speer stop was incomplete: %s"
            logger.warning(msg, wl.id, status.value, "group " if is_group else "", detail)

    async def _quarantine_faulted_host(self, wl: _WL, message: str | None, members: tuple[_Member, ...]) -> bool:
        budget = self._host_replacement_budget
        if not budget.enabled or not message:
            return False
        faults: dict[str, node_health.HostFault] = {}
        if len(members) == 1:
            if (fault := node_health.match_host_fault(message)) is not None:
                faults[members[0][1].id] = fault
        elif faults_by_rank := node_health.host_faults_by_rank(message):
            async with self.repository.transaction() as tx:
                topo = await tx.get_workload_topology(wl.id, wl.attempt)
            if topo is None:
                logger.warning("workload %s host fault: attempt %s has no frozen rank space", wl.id, wl.attempt)
            else:
                cell_ids = {c.id for _, c in members}
                for rank, fault in sorted(faults_by_rank.items()):
                    if (owner := topo.cell_for_rank(rank)) is None or owner.cell_id not in cell_ids:
                        logger.warning("workload %s host fault at rank %s: no leased cell owns it", wl.id, rank)
                    else:
                        faults.setdefault(owner.cell_id, fault)
        leases_by_cell = {c.id: lease for lease, c in members}
        quarantined = False
        for cell_id, fault in sorted(faults.items()):
            if await self._quarantine_faulted_cell(wl, cell_id, fault, budget, leases_by_cell[cell_id]):
                quarantined = True
        return quarantined

    async def _quarantine_faulted_cell(
        self,
        wl: _WL,
        cell_id: str,
        fault: node_health.HostFault,
        budget: node_health.HostReplacementBudget,
        observed_lease: _Lease,
    ) -> bool:
        now = utcnow()
        transition = None
        refusal = None
        async with self.repository.transaction() as tx:
            live_ls = frozenset({_LS.PENDING, _LS.ACTIVE, _LS.QUARANTINED})
            verified = await self._verify_observed_ownership(
                tx, wl, observed_lease, cell_id, _sup._LIVE_WORKLOAD_STATES, live_ls
            )
            if verified is None:
                return False
            _, cur = verified
            existing = node_health.parse_host_fault_marker(cur.unavailable_reason, cur.unavailable_detail)
            if existing is not None and (existing.workload_id, existing.generation) == (wl.id, wl.generation):
                return True
            if cur.state not in _sup._OBSERVABLE_CELL_STATES:
                return False
            scope = node_health.host_replacement_scope(cur.pool_id, cur.provider, cur.zone or cur.region)
            events = await tx.list_events(
                entity_type=node_health.HOST_FAULT_AUDIT_ENTITY,
                occurred_at_or_after=now - timedelta(seconds=budget.window_s),
                newest_first=True,
                limit=_HOST_FAULT_EVENT_SCAN_LIMIT,
            )
            spent = sum(
                1
                for e in events
                if e.action == node_health.HOST_FAULT_HOST_QUARANTINED and e.payload.get("scope") == scope
            )
            updated: _Cell | None = None
            if len(events) >= _HOST_FAULT_EVENT_SCAN_LIMIT:
                refusal = (
                    cur,
                    "unknown",
                    f"more than {_HOST_FAULT_EVENT_SCAN_LIMIT} node-health events in the last {budget.window_s:.0f}s, "
                    "so this scope's spend could not be established",
                )
            elif spent >= budget.max_replacements:
                refusal = (
                    cur,
                    "exhausted",
                    f"{scope} has already replaced {spent} host(s) in the last {budget.window_s:.0f}s, "
                    f"which is its budget of {budget.max_replacements}",
                )
            else:
                marker = node_health.format_host_fault_marker(
                    fault, workload_id=wl.id, generation=wl.generation, observed_at=now
                )
                updated = self._unavailable_cell_copy(
                    cur,
                    phase=_CapStatus.NEEDS_RECREATE,
                    reason=node_health.HOST_FAULT_REASON,
                    detail=marker,
                    outcome=ProvisionOutcome.HOST_FAULT,
                    now=now,
                )
                await tx.put_cell(updated)
                transition = cur, updated
            audit = dict(
                code=fault.code.value,
                diagnosis=fault.diagnosis,
                evidence=fault.evidence,
                workload_id=wl.id,
                generation=wl.generation,
                scope=scope,
                budget=budget.max_replacements,
                window_s=budget.window_s,
                spent=spent,
                **({"declined": refusal[1], "detail": refusal[2]} if refusal is not None else {}),
            )
            action = (
                node_health.HOST_FAULT_REPLACEMENT_DECLINED
                if refusal is not None
                else node_health.HOST_FAULT_HOST_QUARANTINED
            )
            await self._audit(
                tx,
                node_health.HOST_FAULT_AUDIT_ENTITY,
                cell_id,
                action,
                previous_state=cur.state.value,
                new_state=(updated or cur).state.value,
                payload=audit,
            )
        if refusal is not None:
            msg = "cell %s reported host fault %s (%s) and was not replaced: %s"
            logger.error(msg, refusal[0].id, fault.code.value, fault.evidence, refusal[2])
            return False
        if transition is not None:
            self._capacity_lifecycle.transition(*transition, reason=f"host fault {fault.code.value}: {fault.diagnosis}")
        return True

    async def _escalate_unreadable_execution(self, wl: _WL, cell: _Cell, message: str | None) -> None:
        grace = timedelta(seconds=self.settings.indeterminate_execution_grace_s)
        key = (wl.id, wl.generation)
        if utcnow() - self._indeterminate_since.setdefault(key, utcnow()) < grace or cell.state is not _CS.READY:
            return
        self._indeterminate_since.pop(key, None)
        msg = "draining cell %s: execution of workload %s has been unreadable for %ss (%s)"
        logger.warning(msg, cell.id, wl.id, self.settings.indeterminate_execution_grace_s, message or "no diagnostic")
        await self._try_drain_cell(
            cell.id,
            idempotency_key=f"unreadable-execution:{wl.id}:{wl.generation}",
            expected_workload=wl,
            expected_cell_generation=cell.generation,
        )

    async def _recover_lost_workload(
        self, wl: _WL, lease: _Lease, reason: str, *, lost_cell: _Cell | None = None
    ) -> None:
        if wl.lease_id != lease.id:
            return
        preempt_owned = _is_preemption_owned(lease)
        expected = dict(
            expected_generation=wl.generation,
            expected_lease_id=lease.id,
            expected_state=wl.state,
            **_cell_expected_kwargs(lost_cell),
        )
        if wl.state is _WS.CANCELLING and not preempt_owned:
            await self.service.settle_terminal_workload(
                self._principal, wl.id, _WS.CANCELLED, action="workload.cancelled_after_loss", **expected
            )
            return
        provider_preempted = (
            lost_cell is not None and lost_cell.provider_failure_code is CapacityProviderFailureCode.PREEMPTED
        )
        spent, budget = wl.loss_retry_budget(provider_preempted=provider_preempted)
        if spent < budget and (wl.checkpoint_uri or preempt_owned or lost_cell is not None):
            if wl.checkpoint_uri or preempt_owned:
                sched = (
                    f"cell lost; retrying with a checkpoint hint ({spent + 1} of {budget})"
                    if wl.checkpoint_uri
                    else f"cell lost during preemption; restarting without a checkpoint ({spent + 1} of {budget})"
                )
                extra: dict[str, tp.Any] = dict(
                    checkpoint_uri=wl.checkpoint_uri,
                    action="workload.recovery_queued",
                    require_preemption_owner=preempt_owned,
                )
            else:
                kind = "provider preemption" if provider_preempted else "capacity loss"
                sched = f"{reason}; retrying {kind} ({spent + 1} of {budget})"
                extra = {"action": "workload.capacity_recovery_queued"}
            await self.service.settle_preempted_workload(
                self._principal,
                wl.id,
                scheduling_reason=sched,
                provider_preempted=provider_preempted,
                **extra,
                **expected,
            )
            return
        await self.service.settle_terminal_workload(
            self._principal,
            wl.id,
            _WS.FAILED,
            action="workload.lost",
            failure_reason=reason,
            retries_exhausted=spent >= budget,
            provider_preempted=provider_preempted,
            **expected,
        )

    async def observe_cells_once(self) -> int:
        return await self._observe_cells_once()

    async def _observe_cells_once(self) -> int:
        now = utcnow()
        disabled_pool_ids = {p.id for p in await self._cached_capacity_pools() if not p.enabled}
        non_deleted = await self._cached_non_deleted_cells()
        self._retain_cell_ephemeral_hints({c.id for c in non_deleted})
        candidates = [
            c
            for c in non_deleted
            if c.state in _sup._OBSERVABLE_CELL_STATES
            and c.pool_id not in disabled_pool_ids
            and (c.availability.cooldown_until is None or c.availability.cooldown_until <= now)
        ]
        registering = {c.id: c.generation for c in candidates if c.state is _CS.REGISTERING}
        active_applies: set[tuple[str, int]] = set()
        if registering:
            async with self._read_session() as tx:
                active_applies = {
                    (cmd.aggregate_id, cmd.generation)
                    for cmd in await tx.list_outbox_for_aggregates("cell", registering, topic="capacity.apply")
                    if self._is_active_capacity_apply(cmd)
                }
        cells = [
            c
            for c in candidates
            if not (c.state is _CS.REGISTERING and (c.provider_phase is None or (c.id, c.generation) in active_applies))
        ]
        self._observe_snapshot_rev = self._repo_revision()
        self._agent_backoff.retain({(c.id, c.generation) for c in cells})
        cells = [c for c in cells if self._agent_backoff.ready(c, now)]
        semaphore = asyncio.Semaphore(max(1, self.settings.cell_reconcile_concurrency))

        async def reconcile(cell: _Cell) -> bool:
            async with semaphore:
                return await self._observe_cell_once(cell, now)

        def finished(key: tuple[str, int], task: asyncio.Task[bool]) -> None:
            self._observing_cells.pop(key, None)
            if not task.cancelled() and (exc := task.exception()) is not None:
                # The exception chain can contain an unredacted provider response.
                logger.warning(
                    "cell %s observation failed (%s): %s",
                    key[0],
                    type(exc).__name__,
                    redact_provider_diagnostic(str(exc)),
                )

        started: list[asyncio.Task[bool]] = []
        for cell in cells:
            if (key := (cell.id, cell.generation)) not in self._observing_cells:
                task = self._observing_cells[key] = asyncio.ensure_future(reconcile(cell))
                task.add_done_callback(functools.partial(finished, key))
                started.append(task)
        if not started:
            return 0
        interval = self.settings.scheduler_interval_s
        done, _ = await asyncio.wait(started, timeout=interval if interval > 0 else None)
        if errors := [t.exception() for t in done if not t.cancelled() and t.exception() is not None]:
            raise tp.cast(BaseException, errors[0])
        return sum(1 for t in done if not t.cancelled() and t.result())

    def _note_agent_answered(self, cell: _Cell) -> None:
        if self._agent_backoff.succeeded(cell):
            logger.info("cell %s agent is reachable again", cell.id)

    async def _observe_cell_once(self, cell: _Cell, now: datetime) -> bool:
        """Fence one agent observation against its fleet and cell lifecycle changes."""

        snapshot_rev: int | None = getattr(self, "_observe_snapshot_rev", None)
        async with self._capacity_operation(cell):
            if snapshot_rev is not None and self._repo_revision() == snapshot_rev:
                cur: _Cell | None = None if cell.unavailable_reason == node_health.HOST_FAULT_REASON else cell
            else:
                cur = await self._current_observable_cell(cell, now)
            return (
                False
                if cur is None
                else await self._observe_cell_once_locked(cur, now, pre_rpc_rev=self._repo_revision())
            )

    async def _current_observable_cell(self, cell: _Cell, now: datetime) -> _Cell | None:
        async with self._read_session() as tx:
            cur = await tx.get_cell(cell.id)
            if (
                cur is None
                or (cur.generation, cur.state) != (cell.generation, cell.state)
                or cur.state not in _sup._OBSERVABLE_CELL_STATES
                or cur.unavailable_reason == node_health.HOST_FAULT_REASON
                or (cur.availability.cooldown_until is not None and cur.availability.cooldown_until > now)
            ):
                return None
            if cur.state is _CS.REGISTERING and (
                cur.provider_phase is None
                or any(
                    self._is_active_capacity_apply(cmd)
                    for cmd in await tx.list_outbox_for_aggregates(
                        "cell", {cur.id: cur.generation}, topic="capacity.apply"
                    )
                )
            ):
                return None
            if (
                cur.pool_id is not None
                and (pool := await tx.get_capacity_pool(cur.pool_id)) is not None
                and not pool.enabled
            ):
                return None
            return cur

    def _update_cell_ephemeral_hints(
        self, cell: _Cell, remote_state: _CapStatus, meta: dict[str, tp.Any], endpoint: str | None
    ) -> None:
        observed_cells: set[str] | None = getattr(self, "_agent_observed_cells", None)
        if observed_cells is not None:
            if cell.id not in observed_cells and len(observed_cells) >= _MAX_TRACKED_CELL_HINTS:
                observed_cells.pop()
            observed_cells.add(cell.id)
        if isinstance(raw_int := meta.get("interruption_notice"), dict):
            if (
                cell.id not in self._cell_interruption_notices
                and len(self._cell_interruption_notices) >= _MAX_TRACKED_CELL_HINTS
            ):
                self._cell_interruption_notices.pop(next(iter(self._cell_interruption_notices)))
            self._cell_interruption_notices[cell.id] = dict(raw_int)
        elif (
            remote_state
            in _cap.READY_CAPACITY_STATUSES | _cap.PENDING_CAPACITY_STATUSES | _cap.DEFINITIVE_CAPACITY_LOSS_STATUSES
        ):
            self._cell_interruption_notices.pop(cell.id, None)

        raw_ip = meta.get("head_ip")
        if not isinstance(raw_ip, str) or not raw_ip.strip():
            raw_ip = urlsplit(endpoint).hostname if isinstance(endpoint, str) and endpoint.strip() else None
        if isinstance(raw_ip, str) and (cleaned := raw_ip.strip()):
            if cell.id not in self._cell_head_ips and len(self._cell_head_ips) >= _MAX_TRACKED_CELL_HINTS:
                self._cell_head_ips.pop(next(iter(self._cell_head_ips)))
            self._cell_head_ips[cell.id] = cleaned
            if callable(rec_ip := getattr(self.service, "record_cell_head_ip", None)):
                rec_ip(cell.id, cleaned)
        elif remote_state in _cap.DEFINITIVE_CAPACITY_LOSS_STATUSES | _cap.PENDING_CAPACITY_STATUSES:
            self._cell_head_ips.pop(cell.id, None)
            if callable(clr_ip := getattr(self.service, "clear_cell_head_ip", None)):
                clr_ip(cell.id)
            if remote_state in _cap.DEFINITIVE_CAPACITY_LOSS_STATUSES:
                if observed_cells is not None:
                    observed_cells.discard(cell.id)
                if synced := getattr(self, "_cell_ingress_ports_synced", None):
                    for k in [k for k in synced if k[0] == cell.id]:
                        synced.pop(k, None)

    async def _observe_cell_once_locked(self, cell: _Cell, now: datetime, *, pre_rpc_rev: int | None = None) -> bool:
        """Reconcile and persist one cell (with zero-write-tx heartbeat fast-path)."""

        agent_responded = False
        mat_assets = cell.materialized_assets
        proc_count = cell.runtime_process_count
        obs_vms = None
        fail_code = cell.provider_failure_code
        unavail_reason: str | None = cell.unavailable_reason if fail_code is not None else "agent_unreachable"
        try:
            mut = MutationModel(
                idempotency_key=f"reconcile:{cell.id}:{cell.generation}",
                generation=cell.generation,
                fencing_token=f"cell:{cell.id}:{cell.generation}",
            )
            obs = await self._run_blocking(
                self._agent_factory(cell).reconcile, cell.id, WorkloadMutationRequest(mutation=mut)
            )
        except _agent_err.CellAgentBusyError:
            logger.debug("cell %s capacity reconciliation is already active", cell.id)
            return False
        except _agent_err.CellAgentStaleMutationError as exc:
            logger.debug("cell %s reconciliation was superseded by a newer agent fence", cell.id)
            diag = "cell-agent reconciliation rejected the current fence"
            if detail := redact_provider_diagnostic(str(exc)):
                diag += f": {detail}"
            await self._record_cell_agent_fence_conflict(cell_id=cell.id, generation=cell.generation, diagnostic=diag)
            return False
        except _agent_err.CellAgentUnavailableError as exc:
            (logger.warning if self._agent_backoff.failed(cell, now) else logger.debug)(
                "cell %s could not be observed: %s", cell.id, redact_provider_diagnostic(str(exc))
            )
            return False
        except Exception as exc:
            if isinstance(exc, _agent_err.CellAgentCapacityProviderError):
                self._note_agent_answered(cell)
                raw_detail = str(exc)
                fail_code = exc.code
                unavail_reason = exc.code.value
            else:
                raw_detail = str(exc) or type(exc).__name__
            state = _CS.UNAVAILABLE
            remote_state = _CapStatus.PROVIDER_ERROR
            avail = self._observe_capacity_belief(cell, ProvisionOutcome.PROVIDER_ERROR)
        else:
            agent_responded = True
            self._note_agent_answered(cell)
            raw_detail = obs.detail
            remote_state = obs.state
            if obs.generation != cell.generation and remote_state not in _cap.DEFINITIVE_CAPACITY_LOSS_STATUSES:
                msg = "cell %s reported generation %s while generation %s is desired"
                logger.warning(msg, cell.id, obs.generation, cell.generation)
                return False
            obs_vms = obs.observed_tpu_vms
            if (reported_procs := obs.runtime_process_count or obs.observed_tpu_vms) is not None:
                proc_count = reported_procs
            meta = obs.metadata if isinstance(obs.metadata, dict) else {}
            mat_assets = _reported_assets(meta)
            self._update_cell_ephemeral_hints(cell, remote_state, meta, obs.execution_endpoint)

            if remote_state in _cap.READY_CAPACITY_STATUSES:
                state = _CS.READY
                unavail_reason = None
                fail_code = None
                first_ready = cell.billing_started_at is None and not cell.availability.provision_latencies_s
                lat = max(0.0, (now - cell.created_at).total_seconds()) if first_ready else None
                avail = (
                    cell.availability
                    if cell.state is _CS.READY
                    else self._observe_capacity_belief(cell, ProvisionOutcome.SUCCESS, latency_s=lat)
                )
            elif remote_state in _cap.PENDING_CAPACITY_STATUSES:
                state = _CS.REGISTERING
                unavail_reason = None
                fail_code = None
                avail = (
                    self._observe_capacity_belief(cell, ProvisionOutcome.INTERRUPTED)
                    if cell.state is _CS.READY
                    else cell.availability
                )
            else:
                state = _CS.UNAVAILABLE
                reported_code = obs.failure_code
                fail_code = reported_code or fail_code
                unavail_reason = (
                    reported_code.value
                    if reported_code is not None
                    else (cell.unavailable_reason if fail_code is not None else remote_state.value)
                )
                avail = (
                    cell.availability
                    if reported_code is None and remote_state is _CapStatus.DRAINING
                    else self._observe_capacity_belief(cell, provision_outcome(reported_code, remote_state))
                )

        # Both successful RPCs and exceptions can echo credentials. Sanitize
        # once before the cell, queue denial, and lifecycle paths diverge.
        provider_detail = redact_provider_diagnostic(raw_detail) if raw_detail else None

        def _build_updated(base: _Cell) -> _Cell:
            upd: dict[str, tp.Any] = {
                "state": state,
                "provider_phase": remote_state,
                "provider_failure_code": fail_code,
                "observed_tpu_vms": obs_vms,
                "runtime_process_count": proc_count,
                "materialized_assets": mat_assets,
                "provider_phase_started_at": _sup._provider_phase_start(base, remote_state, now),
                "unavailable_reason": unavail_reason,
                "unavailable_detail": provider_detail[:2048] if unavail_reason and provider_detail else None,
                "availability": avail,
                "updated_at": now,
            }
            if state is _CS.READY and base.billing_started_at is None:
                upd["billing_started_at"] = upd["billing_ticked_at"] = now
            if agent_responded:
                upd["last_heartbeat_at"] = now
            if fail_code is None:
                upd.update(_CLEAR_FAILURE_FIELDS)
            elif base.provider_failure_code is not fail_code or (
                base.provider_failure_generation is not None and base.provider_failure_generation != base.generation
            ):
                upd.update(
                    provider_failure_occurred_at=now,
                    provider_failure_event_id=uuid.uuid4().hex,
                    provider_failure_generation=base.generation,
                )
            return base.model_copy(update=upd)

        hb_interval = self.settings.cell_heartbeat_persist_interval_s
        is_queue_denied = fail_code is CapacityProviderFailureCode.QUEUE_ADMISSION_DENIED

        def _still_current(c: _Cell | None) -> bool:
            return (
                c is not None
                and (c.generation, c.state) == (cell.generation, cell.state)
                and c.unavailable_reason not in _PROTECTED_UNAVAILABLE_REASONS
            )

        def _skip_hb(c: _Cell, u: _Cell) -> bool:
            return not is_queue_denied and _heartbeat_only(c, u, now, interval_s=hb_interval)

        # Zero-write-tx fast-path when only heartbeat moved inside persist interval.
        if cell.unavailable_reason not in _PROTECTED_UNAVAILABLE_REASONS and _skip_hb(cell, _build_updated(cell)):
            if pre_rpc_rev is not None and self._repo_revision() == pre_rpc_rev:
                return True
            async with self._read_session() as tx:
                cur = await tx.get_cell(cell.id)
                if not _still_current(cur):
                    return False
                assert cur is not None
                if _skip_hb(cur, _build_updated(cur)):
                    return True

        async with self.repository.transaction() as tx:
            cur = await tx.get_cell(cell.id)
            if not _still_current(cur):
                return False
            assert cur is not None
            updated = _build_updated(cur)
            if _skip_hb(cur, updated):
                return True
            await tx.put_cell(updated)
            if is_queue_denied:
                await self._fail_autoscale_workload_for_queue_admission_denial(tx, updated, provider_detail or "")
        if is_queue_denied:
            self._invalidate_cycle_cache("cells", "workloads")
        else:
            self._invalidate_cycle_cache("cells")
        self._capacity_lifecycle.transition(cur, updated, reason=provider_detail)
        return True

    async def _release_schedulable_workloads(
        self, tx: _Tx, workloads: tp.Sequence[_WL], *, reason: str, action: str, payload: JsonObject | None = None
    ) -> int:
        now = utcnow()
        for child in workloads:
            await tx.put_workload(
                child.model_copy(update={"schedulable": True, "scheduling_reason": reason, "updated_at": now})
            )
            await self._audit_workload(tx, child, action, payload=payload)
        return len(workloads)

    async def release_ready_dag_nodes_once(self) -> int:
        """Enable DAG nodes whose predecessors all succeeded; abandon nodes with failed/cancelled predecessors."""

        if not (gated := [w for w in await self._cached_pending_workloads() if w.depends_on and not w.schedulable]):
            return 0
        pred_states: dict[str, WorkloadState] = {}
        async with self._read_session() as tx:
            for pid in sorted({p for node in gated for p in node.depends_on}):
                if (pred := await tx.get_workload(pid)) is not None:
                    pred_states[pred.id] = pred.state

        released = 0
        ready = []
        for node in gated:
            states = [pred_states.get(p) for p in node.depends_on]
            if any(s in {_WS.FAILED, _WS.CANCELLED} or s is None for s in states):
                try:
                    await self.service.cancel_workload(
                        self._principal, node.id, idempotency_key=f"dag:abandon:{node.id}:g{node.generation}"
                    )
                    released += 1
                except (ConflictError, NotFoundError) as exc:
                    logger.warning("could not abandon DAG node %s: %s", node.id, exc)
            elif all(s is _WS.SUCCEEDED for s in states):
                ready.append(node)

        for coord_id in sorted({n.parent_workload_id or "" for n in ready}):
            group = [n for n in ready if (n.parent_workload_id or "") == coord_id]
            async with self.repository.transaction() as tx:
                wave_size = None
                competing = 0
                if coord_id and (ledger := await tx.get_expansion_admission(coord_id)):
                    if ledger.state is rec.ExpansionAdmissionState.ADMITTING:
                        wave_size = ledger.wave_size
                        children = await tx.list_child_workloads(coord_id)
                        competing = sum(1 for c in children if c.schedulable and c.state not in TERMINAL_WORKLOAD_STATES)
                cur = [
                    stored
                    for node in sorted(group, key=lambda n: (n.spec.name, n.id))
                    if (stored := await tx.get_workload(node.id))
                    and not stored.schedulable
                    and stored.state is _WS.PENDING
                ]
                released += await self._release_schedulable_workloads(
                    tx,
                    bounded_release(cur, competing=competing, wave_size=wave_size),
                    reason="dependencies satisfied; waiting for scheduling",
                    action="workload.dag_released",
                )
        return released

    async def release_admitted_groups_once(self) -> int:
        """Release a heterogeneous group atomically once every member is simultaneously feasible."""

        coordinators = [
            w for w in await self._cached_pending_workloads() if w.coordination_kind is rec.CoordinationKind.GROUP
        ]
        if not coordinators:
            return 0
        async with self._read_session() as tx:
            members_by_parent = {c.id: await tx.list_child_workloads(c.id) for c in coordinators}
        released = 0
        for coord in coordinators:
            gated = [m for m in members_by_parent.get(coord.id, []) if not m.schedulable]
            if not gated or any(m.state is not _WS.PENDING for m in gated):
                continue
            if not await self.service.group_is_placeable(self._principal, member_ids=tuple(m.id for m in gated)):
                continue
            async with self.repository.transaction() as tx:
                cur = [await tx.get_workload(m.id) for m in gated]
                if any(i is None or i.schedulable or i.state is not _WS.PENDING for i in cur):
                    continue
                released += await self._release_schedulable_workloads(
                    tx,
                    tp.cast(list[_WL], cur),
                    reason="group admitted; waiting for scheduling",
                    action="workload.group_released",
                    payload={"group_id": coord.id, "members": len(cur)},
                )
        return released

    async def _load_workload_and_topology(
        self, workload_id: str, *, include_topology: bool = True
    ) -> tuple[_WL, _Topo | None]:
        async with self._read_session() as tx:
            wl = await tx.get_workload(workload_id)
            topo = await tx.get_workload_topology(workload_id, wl.attempt) if include_topology and wl else None
        if wl is None:
            raise LookupError(f"workload {workload_id!r} does not exist")
        return wl, topo

    async def workload_logs(self, workload_id: str) -> str:
        """Read driver logs for an active or terminal workload attempt."""

        wl, _ = await self._load_workload_and_topology(workload_id, include_topology=False)
        if wl.spec.secret_mounts:
            return (
                "[eyvan] logs are suppressed for this workload because it mounts secrets; "
                "its output may contain their values."
            )
        if wl.remote_id is None:
            return f"[eyvan] this workload has not been dispatched to a cell yet (state: {wl.state.value})."
        try:
            members = await self._load_workload_members(wl, read_only=True)
        except _sup.StaleOutboxCommand:
            members = ()
        if not members or all(c.state is _CS.DELETED for _, c in members):
            reason = (
                "the capacity this workload ran on has been released, so its logs are no longer readable from the cell"
            )
            return await self._archived_driver_logs(wl, reason=reason)
        try:
            lease, cell = self._ordered_members(members)[0]
            if len(members) > 1:
                return await asyncio.to_thread(self._agent_factory(cell).gang_logs, lease.cell_id, wl.id, wl.remote_id)
            return await asyncio.to_thread(self._agent_factory(cell).logs, cell.id, wl.remote_id)
        except _agent_err.CellAgentInvalidConfigurationError as exc:
            reason = (
                f"this workload's execution is no longer readable from its cell ({exc}) "
                "because the run ended and its container was reaped"
            )
            return await self._archived_driver_logs(wl, reason=reason)

    async def _archived_driver_logs(self, wl: _WL, *, reason: str) -> str:
        page = await self._archived_log_page(wl)
        by_rank: dict[int, list[log_rec.LogRecord]] = {}
        for r in page.records:
            by_rank.setdefault(r.rank, []).append(r)
        if not by_rank:
            detail = page.detail or "this attempt has no archived logs"
            return f"[eyvan] {reason}, and no archived output was recoverable ({detail})."
        sections = [f"[eyvan] {reason}. Replaying archived output ({page.detail})."]
        for rank in sorted(set(by_rank) | set(page.truncated_ranks)):
            marker = " (incomplete)" if rank in page.truncated_ranks else ""
            body = "\n".join(r.message for r in by_rank.get(rank, ())) or "[eyvan] no archived lines for this rank"
            sections.append(f"===== rank {rank} archived{marker} =====\n{body}")
        return "\n".join(sections)

    async def workload_log_page(
        self, workload_id: str, *, after: str = "", limit: int = 200, live_only: bool = False
    ) -> JsonObject:
        """Return one resumable page of structured logs for a workload attempt."""

        wl, topo = await self._load_workload_and_topology(workload_id)
        doc_kw: dict[str, tp.Any] = {
            "attempt": wl.attempt,
            "topology_state": _TOPOLOGY_UNKNOWN if topo is None else _TOPOLOGY_FROZEN,
            "topology_digest": None if topo is None else topo.digest,
            "expected_ranks": None if topo is None else topo.total_rank_count,
        }
        if wl.spec.secret_mounts:
            return _log_page_document(log_rec.LogPage(unavailable=True, detail=_sup._SECRET_OUTPUT_SUPPRESSED), **doc_kw)
        if wl.remote_id is None:
            return _log_page_document(log_rec.LogPage(), **doc_kw)

        def _no_cell(changed: bool = False) -> JsonObject:
            return _log_page_document(
                log_rec.LogPage(unavailable=True, detail=_LIVE_READ_HAS_NO_CELL), attempt_changed=changed, **doc_kw
            )

        archive_attempt_changed = False
        if _is_archive_cursor(after):
            archive_attempt_changed, archive_positions = self._decoded_archive_cursor(after, wl)
            if not archive_attempt_changed:
                if live_only:
                    return _no_cell()
                archived = await self._archived_log_page(wl, positions=archive_positions, limit=limit)
                return _log_page_document(archived, next_cursor=archived.next_cursor, **doc_kw)
            after = ""

        attempt_changed, cursors, cursor_is_flat = self._decoded_cursor(after, wl, topo)
        attempt_changed |= archive_attempt_changed
        try:
            members = await self._load_workload_members(wl)
        except _sup.StaleOutboxCommand:
            members = ()
        if members and not any(lease.state in ACTIVE_LEASE_STATES for lease, _ in members):
            members = ()
        if not members:
            if live_only:
                return _no_cell(attempt_changed)
            src = {} if attempt_changed else cursors
            if not src:
                positions = {}
                gap = ""
            elif cursor_is_flat:
                positions = {r: v for r, v in src.items() if v}
                gap = ""
            else:
                positions, unplaced = _unpack_cell_cursors(src, topo)
                joined = ", ".join(str(i) for i in unplaced)
                gap = (
                    f"the presented cursor names cell(s) whose ranks this attempt never froze ({joined}), "
                    "so those ranks are served from the start of the archive"
                    if unplaced
                    else ""
                )
            archived = await self._archived_log_page(wl, positions=positions, position_gap=gap, limit=limit)
            return _log_page_document(
                archived, attempt_changed=attempt_changed, next_cursor=archived.next_cursor, **doc_kw
            )

        if topo is None:
            return await self._unproven_log_page(
                wl, members, cursors={} if cursor_is_flat else cursors, attempt_changed=attempt_changed, limit=limit
            )
        return await self._frozen_log_page(
            wl,
            topo,
            members,
            positions=cursors,
            cursor_is_flat=cursor_is_flat,
            attempt_changed=attempt_changed,
            limit=limit,
        )

    @staticmethod
    def _decode_checked_cursor(
        outcome: log_rec.CursorFresh | log_rec.CursorResume | log_rec.CursorInvalid | log_rec.CursorIncompatible,
        wl: _WL,
        topo: _Topo | None = None,
    ) -> tuple[bool, log_rec.CursorResume | None]:
        if isinstance(outcome, log_rec.CursorFresh):
            return False, None
        if isinstance(outcome, log_rec.CursorIncompatible) and outcome.reason == log_rec.CURSOR_ATTEMPT_CHANGED:
            return True, None
        if isinstance(outcome, (log_rec.CursorInvalid, log_rec.CursorIncompatible)):
            _reject_cursor(outcome.reason, outcome.detail, isinstance(outcome, log_rec.CursorIncompatible), wl, topo)
        return False, outcome

    def _decoded_cursor(self, after: str, wl: _WL, topo: _Topo | None) -> tuple[bool, dict[int, str], bool]:
        outcome = log_rec.decode_log_cursor(after, expected=_cursor_ctx(wl, log_rec.CURSOR_MODE_LIVE, topo))
        if isinstance(outcome, log_rec.CursorInvalid) and not after.startswith("eyvan-log-v"):
            if topo is not None:
                outcome = log_rec.decode_log_cursor(
                    after, expected=_cursor_ctx(wl, log_rec.CURSOR_MODE_LIVE, topo, tuple(range(len(topo.cells))))
                )
            elif outcome.reason == log_rec.CURSOR_RESET_REQUIRED:
                return False, {}, False
        changed, resume = self._decode_checked_cursor(outcome, wl, topo)
        if resume is None:
            return changed, {}, False
        positions = resume.cursors
        if resume.bound and topo is not None and (unknown := sorted(r for r in positions if not topo.contains_rank(r))):
            detail = "log cursor names rank(s) outside this attempt: " + ", ".join(str(r) for r in unknown)
            _reject_cursor(log_rec.CURSOR_UNKNOWN_RANK, detail, True, wl, topo)
        return False, positions, resume.bound

    def _decoded_archive_cursor(self, after: str, wl: _WL) -> tuple[bool, dict[int, str]]:
        changed, resume = self._decode_checked_cursor(
            log_rec.decode_log_cursor(after, expected=_cursor_ctx(wl, log_rec.CURSOR_MODE_ARCHIVE)), wl
        )
        return changed, {} if resume is None else resume.cursors

    async def _fetch_cell_log_page(
        self, cell: _Cell, remote_id: str | None, *, after: str, limit: int, rank: int, width: int
    ) -> log_rec.LogPage:
        try:
            payload = await asyncio.to_thread(
                self._agent_factory(cell).log_page, cell.id, remote_id, after=after, limit=limit
            )
        except Exception as exc:
            return log_rec.LogPage(unavailable=True, detail=str(exc), truncated_ranks=tuple(range(rank, rank + width)))
        return _log_page_from_document(payload, rank=rank, runtime_process_count=width)

    @staticmethod
    def _cell_after_cursor(positions: tp.Mapping[int, str], frozen: rec.WorkloadTopologyCell, *, attempt: int) -> str:
        leaves = {
            local: cur
            for local in range(frozen.runtime_process_count)
            if (cur := positions.get(frozen.global_rank_offset + local))
        }
        return leaves.get(0, "") if frozen.runtime_process_count == 1 else log_rec.join_log_cursor(attempt, leaves)

    async def _frozen_log_page(
        self,
        wl: _WL,
        topo: _Topo,
        members: tp.Sequence[_Member],
        *,
        positions: tp.Mapping[int, str],
        cursor_is_flat: bool,
        attempt_changed: bool,
        limit: int,
    ) -> JsonObject:
        self._ordered_members(members)
        current = {c.id: c for _, c in members}
        flat = positions if cursor_is_flat else _unpack_cell_cursors(positions, topo)[0]
        live = {r: v for r, v in flat.items() if topo.contains_rank(r) and v}
        pages = {}
        changed = False
        for frozen in topo.cells:
            offset = frozen.global_rank_offset
            width = frozen.runtime_process_count
            declared = tuple(range(offset, offset + width))
            cell = current.get(frozen.cell_id)
            if cell is None or (mismatch := _topology_mismatch(frozen, cell, self._cell_worker_endpoints(cell))):
                changed = True
                detail = f"cell {frozen.cell_id} no longer holds this attempt" if cell is None else mismatch
                pages[offset] = log_rec.LogPage(unavailable=True, detail=detail, truncated_ranks=declared)
                continue
            after_c = self._cell_after_cursor(live, frozen, attempt=wl.attempt)
            page = await self._fetch_cell_log_page(
                cell, wl.remote_id, after=after_c, limit=limit, rank=offset, width=width
            )
            leaves, understood = _cell_leaf_positions(page.next_cursor, width=width)
            if not understood:
                detail = f"cell {frozen.cell_id} returned a cursor its frozen worker order cannot explain"
                page = log_rec.LogPage(
                    records=page.records,
                    unavailable=page.unavailable,
                    detail=f"{page.detail}; {detail}" if page.detail else detail,
                    truncated_ranks=tuple(sorted(set(page.truncated_ranks) | set(declared))),
                )
            live.update({offset + loc: leaf for loc, leaf in leaves.items()})
            pages[offset] = page

        if not log_rec.log_cursor_v2_emission_enabled():
            cell_curs = {
                i: v for i, f in enumerate(topo.cells) if (v := self._cell_after_cursor(live, f, attempt=wl.attempt))
            }
            next_cursor = log_rec.join_log_cursor(wl.attempt, cell_curs)
        else:
            leaves_out = [
                log_rec.CursorPosition(rank=f.global_rank_offset + loc, cursor=cur, cell=f.cell_id, local=loc)
                for f in topo.cells
                for loc in range(f.runtime_process_count)
                if (cur := live.get(f.global_rank_offset + loc, ""))
            ]
            next_cursor = log_rec.encode_log_cursor(
                leaves_out, context=_cursor_ctx(wl, log_rec.CURSOR_MODE_LIVE, topo), bound=True
            )

        return _log_page_document(
            log_rec.merge_pages(pages) if pages else log_rec.LogPage(),
            attempt=wl.attempt,
            attempt_changed=attempt_changed,
            next_cursor=next_cursor,
            topology_state=_TOPOLOGY_CHANGED if changed else _TOPOLOGY_FROZEN,
            topology_digest=topo.digest,
            expected_ranks=topo.total_rank_count,
            missing_ranks=[r for r in range(topo.total_rank_count) if r not in live],
        )

    async def _unproven_log_page(
        self, wl: _WL, members: tp.Sequence[_Member], *, cursors: tp.Mapping[int, str], attempt_changed: bool, limit: int
    ) -> JsonObject:
        pages = {}
        advanced = {}
        global_rank = 0
        for idx, (_, cell) in enumerate(self._ordered_members(members)):
            page = await self._fetch_cell_log_page(
                cell,
                wl.remote_id,
                after=cursors.get(idx, ""),
                limit=limit,
                rank=global_rank,
                width=cell.runtime_process_count,
            )
            pages[global_rank] = page
            if pos := page.next_cursor or cursors.get(idx, ""):
                advanced[idx] = pos
            global_rank += cell.runtime_process_count
        return _log_page_document(
            log_rec.merge_pages(pages) if pages else log_rec.LogPage(),
            attempt=wl.attempt,
            attempt_changed=attempt_changed,
            cursors=advanced,
            topology_state=_TOPOLOGY_UNKNOWN,
        )

    async def validate_log_cursor(self, workload_id: str, after: str) -> None:
        wl, topo = await self._load_workload_and_topology(workload_id)
        if _is_archive_cursor(after):
            self._decoded_archive_cursor(after, wl)
        else:
            self._decoded_cursor(after, wl, topo)

    async def _read_managed_blob(self, wl: _WL, uri: str) -> bytes:
        try:
            return await self.service.read_managed_artifact(
                org_id=wl.org_id, project_id=wl.project_id, uri=uri, record_access=False
            )
        except TypeError as exc:
            if "record_access" not in str(exc):
                raise
            return await self.service.read_managed_artifact(org_id=wl.org_id, project_id=wl.project_id, uri=uri)

    async def _read_archive_objects(self, wl: _WL, uris: tp.Sequence[str]) -> dict[str, bytes | Exception]:
        async def _read(uri: str) -> tuple[str, bytes | Exception]:
            try:
                return uri, await self._read_managed_blob(wl, uri)
            except Exception as exc:
                return uri, exc

        conc = max(int(self.settings.log_archive_concurrency), 1)
        return dict(await _sup.run_bounded(list(dict.fromkeys(uris)), _read, concurrency=conc))

    @staticmethod
    def _validate_manifest_blob(
        item: dict[str, tp.Any], fetched: dict[str, bytes | Exception]
    ) -> tuple[bytes | None, str]:
        uri = item.get("uri")
        exp_size = item.get("size_bytes")
        exp_digest = item.get("sha256")
        if not isinstance(uri, str) or not uri:
            return None, "no object"
        if not isinstance(blob := fetched.get(uri), bytes):
            return None, "unreadable"
        if isinstance(exp_size, int) and not isinstance(exp_size, bool) and len(blob) != exp_size:
            return None, "size mismatch"
        if (
            isinstance(exp_digest, str)
            and exp_digest
            and hashlib.sha256(blob).hexdigest() != exp_digest.removeprefix("sha256:")
        ):
            return None, "digest mismatch"
        return blob, ""

    async def _manifest_archive_replay(self, wl: _WL) -> _ArchiveReplay | None:
        if self.artifact_access is None:
            return None
        try:
            payload = await self._read_managed_blob(wl, log_manifest_uri(wl.id, wl.attempt))
        except NotFoundError:
            return None
        except Exception:
            return _ArchiveReplay(detail="the archive manifest could not be read conclusively", unavailable=True)
        try:
            doc = json.loads(payload.decode())
        except (UnicodeDecodeError, ValueError):
            return _ArchiveReplay(detail="the archive manifest is unreadable", unavailable=True)
        if not isinstance(doc, dict) or doc.get("schema") != _LOG_ARCHIVE_MANIFEST_SCHEMA_V2:
            return _ArchiveReplay(detail="the archive manifest is not a schema-2 log manifest", unavailable=True)
        if not isinstance(raw_entries := doc.get("ranks"), list):
            return _ArchiveReplay(detail="the archive manifest declares no ranks", unavailable=True)

        uris = [
            it["uri"]
            for it in raw_entries
            if isinstance(it, dict)
            and it.get("status") in _ARCHIVE_STATUS_READABLE
            and isinstance(it.get("uri"), str)
            and it["uri"]
        ]
        fetched = await self._read_archive_objects(wl, uris)
        ranks = {}
        truncated = set()
        gaps = []
        for item in raw_entries:
            if not isinstance(item, dict) or not _is_rank(rank := item.get("rank")):
                continue
            status = item.get("status")
            if status == _ARCHIVE_STATUS_QUIET:
                continue
            if status in _ARCHIVE_STATUS_UNREACHED or status not in _ARCHIVE_STATUS_READABLE:
                truncated.add(rank)
                if status not in _ARCHIVE_STATUS_UNREACHED:
                    gaps.append(f"{rank} (unknown status)")
                continue
            blob, gap_reason = self._validate_manifest_blob(item, fetched)
            if gap_reason or blob is None:
                truncated.add(rank)
                gaps.append(f"{rank} ({gap_reason})")
            else:
                ranks[rank] = _archived_rank_records(_decode_jsonl(blob), rank=rank)
                if status == _ARCHIVE_STATUS_TRUNCATED:
                    truncated.add(rank)

        omitted = doc.get("objects_omitted")
        parts = [
            "archived",
            *(["the archive is incomplete"] if doc.get("complete") is not True else []),
            *(
                [f"{omitted} rank object(s) were not written"]
                if isinstance(omitted, int) and not isinstance(omitted, bool) and omitted > 0
                else []
            ),
            *(["the expected rank list was capped"] if doc.get("enumeration_capped") is True else []),
            *(["rank archives could not be replayed: " + ", ".join(gaps)] if gaps else []),
        ]
        return _ArchiveReplay(ranks, frozenset(truncated), "; ".join(parts), bool(doc.get("unavailable")))

    async def _chunked_archive_replay(self, wl: _WL) -> _ArchiveReplay | None:
        if not (chunks := await self._list_log_chunks(wl)):
            return None
        ranks: dict[int, list[log_rec.LogRecord]] = {}
        missing = []
        malformed = 0
        truncated = set()
        fetched = await self._read_archive_objects(wl, [uri for _, uri in chunks])
        for sequence, uri in chunks:
            if not isinstance(payload := fetched.get(uri), bytes):
                missing.append(sequence)
                continue
            header, dicts = _split_jsonl(payload, log_rec.LOG_CHUNK_HEADER_KEY)
            if header is not None:
                truncated.update(_parse_ranks(header.get("truncated_ranks")))
            for r in log_rec.log_page_from_json({"records": dicts}).records:
                if r.rank < 0:
                    malformed += 1
                else:
                    ranks.setdefault(r.rank, []).append(r)
        detail = f"replayed from {len(chunks)} archived chunk(s)"
        if missing:
            detail += "; chunk(s) could not be read: " + ", ".join(str(s) for s in sorted(missing))
            truncated.update(ranks)
        if malformed:
            detail += f"; {malformed} archived line(s) named no valid rank"
        return _ArchiveReplay(
            {r: tuple(lines) for r, lines in sorted(ranks.items())},
            frozenset(truncated),
            detail,
            bool(missing) and not any(ranks.values()),
        )

    async def _indexed_archive_replay(self, wl: _WL) -> _ArchiveReplay:
        try:
            first_payload = await self._read_managed_blob(wl, log_uri(wl.id, wl.attempt, 0))
        except NotFoundError:
            return _ArchiveReplay(detail="this attempt has no archived logs", unavailable=True)
        except Exception:
            return _ArchiveReplay(detail="archived logs could not be read conclusively", unavailable=True)

        raw_manifest, rank0_entries = _split_jsonl(first_payload, log_rec.LOG_ARCHIVE_MANIFEST_KEY)
        manifest = (
            raw_manifest
            if raw_manifest and raw_manifest.get("version") == log_rec.LOG_ARCHIVE_MANIFEST_VERSION
            else None
        )
        ranks: dict[int, tuple[log_rec.LogRecord, ...]] = {0: _archived_rank_records(rank0_entries, rank=0)}
        truncated = set()
        unavailable = False
        missing_archives = []
        if manifest is not None:
            truncated.update(_parse_ranks(manifest.get("truncated_ranks")))
            others = sorted((_parse_ranks(manifest.get("ranks")) | truncated) - {0})
            unavailable = bool(manifest.get("unavailable"))
            fetched = await self._read_archive_objects(wl, [log_uri(wl.id, wl.attempt, r) for r in others])
            for rank in others:
                if isinstance(blob := fetched.get(log_uri(wl.id, wl.attempt, rank)), bytes):
                    ranks[rank] = _archived_rank_records(_decode_jsonl(blob), rank=rank)
                else:
                    truncated.add(rank)
                    missing_archives.append(rank)
        else:
            for rank in range(1, _ARCHIVED_RANK_SCAN_LIMIT):
                try:
                    blob = await self._read_managed_blob(wl, log_uri(wl.id, wl.attempt, rank))
                    ranks[rank] = _archived_rank_records(_decode_jsonl(blob), rank=rank)
                except Exception:
                    break

        detail = "archived" + (
            "; rank archives could not be read: " + ", ".join(map(str, missing_archives)) if missing_archives else ""
        )
        return _ArchiveReplay(dict(sorted(ranks.items())), frozenset(truncated), detail, unavailable)

    async def _archived_log_page(
        self, wl: _WL, *, positions: tp.Mapping[int, str] | None = None, position_gap: str = "", limit: int | None = None
    ) -> log_rec.LogPage:
        if self.artifact_access is None:
            return log_rec.LogPage(unavailable=True, detail="managed artifacts are not configured on this replica")
        chunked = await self._chunked_archive_replay(wl)
        replay = await self._manifest_archive_replay(wl) or await self._indexed_archive_replay(wl)
        if chunked is not None:
            replay = _joined_archive_replays(chunked, replay)
        return self._archive_window(wl, replay, positions=positions or {}, position_gap=position_gap, limit=limit)

    def _archive_window(
        self, wl: _WL, replay: _ArchiveReplay, *, positions: tp.Mapping[int, str], position_gap: str, limit: int | None
    ) -> log_rec.LogPage:
        served = {}
        advanced = {}
        truncated = set(replay.truncated)
        gaps = []
        for rank in sorted(replay.ranks):
            lines = replay.ranks[rank]
            placement = log_rec.resolve_archive_position(positions.get(rank, ""), [r.cursor for r in lines], rank=rank)
            if isinstance(placement, log_rec.ArchiveGap):
                truncated.add(rank)
                gaps.append(f"{rank} ({placement.reason})")
                advanced[rank] = log_rec.encode_unplaced_archive_position(placement.position)
                continue
            taken = lines[placement.offset :] if limit is None else lines[placement.offset : placement.offset + limit]
            if taken:
                served[rank] = log_rec.LogPage(records=taken)
            if reached := placement.offset + len(taken):
                advanced[rank] = log_rec.encode_archive_offset(reached)
        for rank, presented in positions.items():
            if rank not in replay.ranks and presented:
                advanced[rank] = (
                    presented
                    if log_rec.is_archive_position(presented)
                    else log_rec.encode_unplaced_archive_position(presented)
                )

        detail = (
            replay.detail
            + ("; archived positions could not be placed: " + ", ".join(gaps) if gaps else "")
            + (f"; {position_gap}" if position_gap else "")
        )
        return log_rec.LogPage(
            records=log_rec.merge_pages(served).records if served else (),
            next_cursor=log_rec.encode_log_cursor(advanced, context=_cursor_ctx(wl, log_rec.CURSOR_MODE_ARCHIVE)),
            unavailable=(replay.unavailable or bool(truncated)) and not any(replay.ranks.values()),
            detail=detail,
            truncated_ranks=tuple(sorted(truncated)),
        )

    async def workload_exec(
        self, workload_id: str, command: tp.Sequence[str], *, timeout_s: float = 30.0, rank: int | None = None
    ) -> JsonObject:
        wl, topo = await self._load_workload_and_topology(workload_id, include_topology=rank is not None)
        if wl.spec.secret_mounts:
            return {"workload_id": wl.id, "attempt": wl.attempt, "results": [], "output_suppressed": True}
        if wl.remote_id is None:
            raise ConflictError(f"workload {workload_id!r} is not running on any cell")
        try:
            ordered = self._ordered_members(await self._load_workload_members(wl))
        except _sup.StaleOutboxCommand as exc:
            raise ConflictError(f"workload {workload_id!r} no longer holds a cell: {exc}") from exc
        if rank is not None:
            if topo is None or (frozen := topo.cell_for_rank(rank)) is None:
                raise ConflictError(f"workload {workload_id!r} has no frozen rank {rank}")
            cell = {c.id: c for _, c in ordered}.get(frozen.cell_id)
            if cell is None or _topology_mismatch(frozen, cell, self._cell_worker_endpoints(cell)):
                raise ConflictError("runtime topology changed before selected-rank exec")
            targets = [(rank, cell, rank - frozen.global_rank_offset if frozen.runtime_process_count > 1 else None)]
        else:
            targets = [(idx, cell, None) for idx, (_, cell) in enumerate(ordered)]
        results: list[JsonValue] = []
        for result_rank, cell, runtime_rank in targets:
            kw: dict[str, object] = {
                "timeout_s": timeout_s,
                **({"runtime_rank": runtime_rank} if runtime_rank is not None else {}),
            }
            try:
                payload = await asyncio.to_thread(
                    self._agent_factory(cell).exec_in_workload, cell.id, wl.remote_id, list(command), **kw
                )
            except Exception as exc:
                results.append({"rank": result_rank, "cell_id": cell.id, "error": str(exc)})
            else:
                results.append({**payload, "rank": result_rank, "cell_id": cell.id})
        return {"workload_id": workload_id, "attempt": wl.attempt, "results": results}

    async def workload_process_status(self, workload_id: str) -> JsonObject:
        wl, _ = await self._load_workload_and_topology(workload_id, include_topology=False)
        if wl.spec.secret_mounts:
            return {
                "workload_id": wl.id,
                "observed": False,
                "detail": _sup._SECRET_OUTPUT_SUPPRESSED,
                "output_suppressed": True,
            }
        if wl.remote_id is None:
            return {"workload_id": workload_id, "observed": False, "detail": "workload has no dispatched attempt"}
        try:
            lease, cell = self._ordered_members(await self._load_workload_members(wl))[0]
        except _sup.StaleOutboxCommand:
            return {"workload_id": workload_id, "observed": False, "detail": "workload no longer holds a cell"}
        return await asyncio.to_thread(self._agent_factory(cell).process_status, lease.cell_id, wl.remote_id)


def _reported_assets(metadata: tp.Mapping[str, object] | None) -> tuple[str, ...]:
    if not isinstance(metadata, dict) or not isinstance(reported := metadata.get("materialized_assets"), list):
        return ()
    return tuple(sorted(dict.fromkeys(v.strip() for v in reported if isinstance(v, str) and v.strip())))
