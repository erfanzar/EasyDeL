# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Operator-driven fleet, pool, and cell administration."""

from __future__ import annotations

import asyncio
import contextlib
import time
import typing as tp
from dataclasses import dataclass
from datetime import datetime

from eyvan import records as rec
from eyvan._internal import build_identity as _build_identity_mod
from eyvan._internal.json_types import JsonObject
from eyvan.capacity import CapacityStatus
from eyvan.capacity import acquisition_backoff as _ab
from eyvan.capacity import planning as _cp
from eyvan.capacity.audit import CapacityLifecycleEvent, CapacityReplacementReason
from eyvan.capacity.autoscale.pool_capacity import ClusterCapacityPass
from eyvan.domain import InfeasibilityCode, PlacementMode, SchedulingResult
from eyvan.records import CellState, WorkloadState, utcnow
from eyvan.server.controller import _support as _sup
from eyvan.server.controller.workload_commands import _call_if_attr, _format_build_skew
from eyvan.server.persistence.base import RepositorySession
from eyvan.server.service.errors import AcquisitionSupersededError, ConflictError, InputError
from eyvan.server.service.scheduling import automatic
from eyvan.server.service.state import ACTIVE_LEASE_STATES

logger = _sup.logger

_CS = CellState
_WS = WorkloadState
_Pool: tp.TypeAlias = rec.CapacityPoolRecord
_Cell: tp.TypeAlias = rec.CellRecord
_WL: tp.TypeAlias = rec.WorkloadRecord
_Principal: tp.TypeAlias = rec.Principal
_Tx: tp.TypeAlias = RepositorySession
_WAITING_FOR_CAPACITY = frozenset({_WS.PENDING, _WS.ADMITTED})
ACQUISITION_BACKOFF_ACTION = "capacity_pool.acquisition_backoff"
ACQUISITION_BACKOFF_CLEARED_ACTION = "capacity_pool.acquisition_backoff_cleared"
_BACKOFF_EVENT_SCAN_LIMIT = 50


@dataclass(frozen=True, slots=True)
class _PoolSyncCtx:
    cells: list[_Cell]
    cell_ids: set[str]
    occupied: set[str]
    superseded: set[str]
    wl_by_id: dict[str, _WL]
    elastic_max: int
    atomic_sizes: set[int]
    now: datetime


def _live_cells_by_endpoint(cells: tp.Sequence[_Cell]) -> dict[str, list[_Cell]]:
    endpoints: dict[str, list[_Cell]] = {}
    for cell in cells:
        if cell.endpoint and cell.state is not _CS.DELETED:
            endpoints.setdefault(cell.endpoint, []).append(cell)
    return endpoints


class _ControllerFleets:
    """Operator-driven fleet, pool, and cell administration."""

    async def reconcile_if_leader(self) -> SchedulingResult | None:
        """Run a manual reconciliation only while holding scheduler leadership."""

        if not await self.leader.acquire():
            return None
        async with self._leader_cycle_lock:
            for phase in (
                self.reconcile_unmanaged_capacity_recoveries_once,
                self.reconcile_capacity_pools_once,
                self._observe_cells_once,
                self.quarantine_expired_leases_once,
                self.observe_workloads_once,
            ):
                if not await self.leader.acquire():
                    return None
                await phase()
            return await self.reconcile_once() if await self.leader.acquire() else None

    async def disable_fleet(
        self, principal: _Principal, fleet_name: str, *, idempotency_key: str
    ) -> tuple[list[_Pool], bool]:
        async with self._fleet_capacity_gate(fleet_name).closing():
            return await self.service.disable_fleet(principal, fleet_name, idempotency_key=idempotency_key)

    async def apply_fleet(
        self, principal: _Principal, fleet_name: str, pools: tp.Sequence[_Pool], *, idempotency_key: str
    ) -> tuple[list[_Pool], bool]:
        async with self._fleet_capacity_gate(fleet_name).closing():
            return await self.service.apply_fleet(principal, fleet_name, pools, idempotency_key=idempotency_key)

    async def set_fleet_init_script(
        self, principal: _Principal, fleet_name: str, script: str, *, idempotency_key: str
    ) -> tuple[JsonObject, bool]:
        async with self._fleet_capacity_gate(fleet_name).closing():
            return await self.service.set_fleet_init_script(
                principal, fleet_name, script, idempotency_key=idempotency_key
            )

    async def upsert_capacity_pool(
        self, principal: _Principal, pool: _Pool, *, idempotency_key: str
    ) -> tuple[_Pool, bool]:
        async with self._fleet_capacity_gate(pool.fleet_name).closing():
            return await self.service.upsert_capacity_pool(principal, pool, idempotency_key=idempotency_key)

    async def disable_capacity_pool(
        self, principal: _Principal, pool_id: str, *, idempotency_key: str
    ) -> tuple[_Pool, bool]:
        async with self._read_session() as tx:
            pool = await tx.get_capacity_pool(pool_id)
        if pool is None:
            return await self.service.disable_capacity_pool(principal, pool_id, idempotency_key=idempotency_key)
        async with self._fleet_capacity_gate(pool.fleet_name).closing():
            return await self.service.disable_capacity_pool(principal, pool_id, idempotency_key=idempotency_key)

    async def drain_cell(
        self,
        principal: _Principal,
        cell_id: str,
        *,
        idempotency_key: str,
        expected_workload: _WL | None = None,
        expected_cell_generation: int | None = None,
        expected_pool_generation: int | None = None,
        require_empty: bool = False,
    ) -> tuple[_Cell, bool]:
        async with self._capacity_operation(await self.service.get_cell(principal, cell_id)):
            return await self.service.drain_cell(
                principal,
                cell_id,
                idempotency_key=idempotency_key,
                expected_workload=expected_workload,
                expected_cell_generation=expected_cell_generation,
                expected_pool_generation=expected_pool_generation,
                require_empty=require_empty,
            )

    async def delete_cell(
        self,
        principal: _Principal,
        cell_id: str,
        *,
        idempotency_key: str,
        force: bool = False,
        expected_cell_generation: int | None = None,
        expected_pool_generation: int | None = None,
    ) -> tuple[_Cell, bool]:
        # Force-delete fences in-flight RPCs without stalling on the per-cell lock.
        gate = (
            contextlib.nullcontext()
            if force
            else self._capacity_operation(await self.service.get_cell(principal, cell_id))
        )
        async with gate:
            result = await self.service.delete_cell(
                principal,
                cell_id,
                idempotency_key=idempotency_key,
                force=force,
                expected_cell_generation=expected_cell_generation,
                expected_pool_generation=expected_pool_generation,
            )
        self._forget_cell_ephemeral_hints(cell_id)
        return result

    async def _try_drain_cell(self, cell_id: str, *, idempotency_key: str, **kw: tp.Any) -> tuple[_Cell, bool] | None:
        try:
            return await self.drain_cell(self._principal, cell_id, idempotency_key=idempotency_key, **kw)
        except ConflictError:
            return None

    async def recycle_stale_build_cells_once(self) -> int:
        """Drain idle READY cells whose agent or workers run a different build digest."""

        if not (head := _build_identity_mod.build_identity().source_digest):
            return 0
        leased_ids = {lease.cell_id for lease in await self._cached_active_leases()}
        all_cells = await self._cached_non_deleted_cells()
        breaker = self._stale_build_breaker
        breaker.retain_scopes({breaker.scope_for(c) for c in all_cells if c.state is not _CS.DELETED})
        cells = [
            c
            for c in all_cells
            if c.state is _CS.READY and c.id not in leased_ids and not self._agent_backoff.backing_off(c)
        ]
        if not cells:
            return 0

        build_cache: dict[int, asyncio.Future[tuple[bool, str | None]]] = {}
        loop = asyncio.get_running_loop()
        gate = asyncio.Semaphore(
            max(32, self.settings.cell_reconcile_concurrency * 4, self.settings.outbox_dispatch_concurrency)
        )

        async def _agent_build(agent: tp.Any) -> tuple[bool, str | None]:
            if (fut := build_cache.get(id(agent))) is None:
                fut = build_cache[id(agent)] = loop.create_future()
                try:
                    async with gate:
                        ok, build = await self._run_blocking(_call_if_attr, agent, "build")
                    fut.set_result((ok, build.source_digest if ok and build is not None else None))
                except Exception as exc:
                    fut.set_exception(exc)
            return await fut

        async def _read(cell: _Cell) -> str | None:
            try:
                agent = self._agent_factory(cell)
                has_build, reported = await _agent_build(agent)
                if not has_build:
                    return ""
                async with gate:
                    _, workers = await self._run_blocking(_call_if_attr, agent, "worker_builds", cell.id)
                return _format_build_skew(reported, workers, head)
            except Exception as exc:
                logger.info("cell %s build could not be read; left for the next pass: %s", cell.id, exc)
                return None

        reports = await asyncio.gather(*(_read(c) for c in cells))
        now = utcnow()
        healthy_scopes: set[str] = set()
        stale_scopes: set[str] = set()
        for c, skew in zip(cells, reports, strict=True):
            (healthy_scopes if skew == "" else stale_scopes).add(breaker.scope_for(c))
        breaker.record_healthy_scopes(healthy_scopes - stale_scopes)

        drained = 0
        for c, skew in zip(cells, reports, strict=True):
            if not skew:
                continue
            sig = (head, skew)
            allowed, retry_s, warn = breaker.should_drain(c, signature=sig, now=now)
            if not allowed:
                if warn:
                    msg = (
                        "pausing automatic stale-build recycling for %s: replacement cell %s still runs %s "
                        "while this plane stages %s; restart the cell agent or run 'eyvan runtime deploy --yes' "
                        "to align builds (next check in %.0fs)"
                    )
                    logger.warning(msg, breaker.scope_for(c), c.id, skew, head[:12], retry_s)
                continue
            if await self._try_drain_cell(c.id, idempotency_key=f"stale-build:{c.id}:g{c.generation}") is None:
                continue
            breaker.record_drained(c, signature=sig, now=now)
            drained += 1
            logger.info("cell %s runs %s but this plane stages %s; drained for replacement", c.id, skew, head[:12])
        return drained

    async def _autoscale_upsert_cell(
        self,
        pool: _Pool,
        cell_id: str,
        worker_count: int,
        *,
        autoscale_request_workload_id: str | None = None,
        idempotency_key: str,
    ) -> tuple[_Cell | None, bool]:
        async with self._fleet_capacity_gate(pool.fleet_name).mutation():
            async with self.repository.transaction() as tx:
                cur_pool = await tx.get_capacity_pool(pool.id)
            if cur_pool is None or not cur_pool.enabled or cur_pool.generation != pool.generation:
                return None, False
            cell = cur_pool.make_cell(
                cell_id, worker_count=worker_count, autoscale_request_workload_id=autoscale_request_workload_id
            )
            return await self.service.upsert_cell(self._principal, cell, idempotency_key=idempotency_key)

    async def _autoscale_requeue_unprovisioned_cell(self, pool: _Pool, cell: _Cell) -> tuple[_Cell | None, bool]:
        async with self._fleet_capacity_gate(pool.fleet_name).mutation():
            async with self.repository.transaction() as tx:
                cur_pool = await tx.get_capacity_pool(pool.id)
                cur_cell = await tx.get_cell(cell.id)
            if (
                cur_pool is None
                or not cur_pool.enabled
                or cur_pool.generation != pool.generation
                or cur_cell is None
                or cur_cell.generation != cell.generation
                or not _cp.cell_matches_pool(cur_cell, cur_pool)
                or cur_cell.state is not _CS.REGISTERING
                or cur_cell.provider_phase is not None
            ):
                return None, False
            return await self.service.requeue_unprovisioned_cell(
                self._principal, cur_cell.id, expected_generation=cur_cell.generation
            )

    async def reconcile_once(self) -> SchedulingResult:
        """Schedule one durable snapshot and commit its plans."""

        preloaded = None
        if self._cycle_cache is not None and (rev := self._repo_revision()) is not None:
            wls = await self._cached_non_terminal_workloads()
            cells = await self._cached_non_deleted_cells()
            leases = await self._cached_active_leases()
            if self._repo_revision() == rev:
                preloaded = (wls, cells, leases)
        started = time.perf_counter()
        result = await (
            self.service.schedule_once(self._principal, preloaded=preloaded)
            if preloaded is not None
            else self.service.schedule_once(self._principal)
        )
        if self.metrics is not None:
            self.metrics.scheduler_duration.observe(time.perf_counter() - started)
            dec = self.metrics.scheduler_decisions
            for _ in result.placements:
                dec.labels(outcome="placed", reason="ready_capacity").inc()
            for _ in result.preemptions:
                dec.labels(outcome="preempt", reason="priority").inc()
            for failure in result.infeasibilities:
                dec.labels(outcome="pending", reason=failure.code.value).inc()
        for items, commit in (
            (result.placements, self._commit_placement),
            (result.preemptions, self._commit_preemption),
        ):
            for item in items:
                if not await self.leader.acquire():
                    return result
                await commit(item)
        if result.infeasibilities and await self.leader.acquire():
            await self._record_infeasibilities(result)
        return result

    async def _release_inactive_autoscale_request_ownership(self, cells: list[_Cell]) -> tuple[list[_Cell], set[str]]:
        """Release usable supply and identify unstarted requests that must drain instead."""

        superseded: set[str] = set()
        if not (candidates := tuple(c for c in cells if c.autoscale_request_workload_id is not None)):
            return cells, superseded
        released_by_id: dict[str, _Cell] = {}
        async with self.repository.transaction() as tx:
            refused_owners = set()
            leased_ids = set()
            if self.service.governance_enabled or any(automatic(c) for c in candidates):
                snapshot = await self.service._load_scheduling_snapshot(tx)
                refused_owners.update(snapshot["local_blocks"])
                leased_ids.update(ls.cell_id for ls in snapshot["leases"])
            if self.service.plane_id and self.service.scheduler is not None:
                grants = await tx.list_budget_grants()
                quota_grants = await tx.list_quota_grants()
                if grants or quota_grants:
                    snap = await self.service._load_scheduling_snapshot(tx)
                    snap["policy_context"].update(grants=grants, quota_grants=quota_grants)
                    leased_ids = {lease.cell_id for lease in snap["leases"]}
                    _, result = self.service._simulate_schedule(snap, snap["cells"], utcnow())
                    refused_owners |= {
                        f.workload_id
                        for f in result.infeasibilities
                        if f.code in {InfeasibilityCode.BUDGET_EXCEEDED, InfeasibilityCode.QUOTA_EXCEEDED}
                    }
            # Lock in booking order before deciding which ownerships remain
            # valid. A no-show releases the cell but still bars a late launch.
            owner_ids = {c.autoscale_request_workload_id for c in candidates if c.autoscale_request_workload_id}
            owners = {wid: await tx.get_workload(wid) for wid in sorted(owner_ids)}
            current = {c.id: await tx.get_cell(c.id) for c in sorted(candidates, key=lambda c: c.id)}
            calendar = await self.service._reservation_calendar(tx)
            for sc in candidates:
                cur = current[sc.id]
                owner_id = sc.autoscale_request_workload_id
                if cur is None or (cur.generation, cur.autoscale_request_workload_id) != (sc.generation, owner_id):
                    continue
                assert owner_id is not None
                owner = owners.get(owner_id)
                if calendar is not None:
                    if cur.id in calendar.held:
                        continue
                    if owner is not None and calendar.claim(owner) is not None:
                        if cur.state is _CS.REGISTERING and cur.provider_phase is None:
                            # Keep the owner fence until this unstarted request
                            # drains; releasing it would requeue it as warm supply.
                            continue
                        refused_owners.add(owner_id)
                still_valid = owner is not None and owner.state in _WAITING_FOR_CAPACITY
                if still_valid and (owner_id not in refused_owners or cur.id in leased_ids):
                    continue
                if cur.state is _CS.REGISTERING and cur.provider_phase in (None, CapacityStatus.REQUESTING):
                    # Preserve ownership until drain fences the apply. A request
                    # between RPC checks is still owned by the dispatcher.
                    if cur.provider_phase is None:
                        superseded.add(cur.id)
                    continue
                released = cur.model_copy(update={"autoscale_request_workload_id": None, "updated_at": utcnow()})
                await tx.put_cell(released)
                released_by_id[released.id] = released
                logger.info(
                    "releasing autoscale reservation on cell %s because workload %s is no longer waiting or admissible",
                    released.id,
                    owner_id,
                )
        return [released_by_id.get(c.id, c) for c in cells], superseded

    def _cluster_capacity(self) -> ClusterCapacityPass:
        if (existing := getattr(self, "_cluster_capacity_pass", None)) is None:
            existing = self._cluster_capacity_pass = ClusterCapacityPass.from_env()
        return existing

    async def _sync_pool_cells(
        self, raw_cells: list[_Cell], pools_by_id: dict[str, _Pool], held: set[str], superseded: set[str]
    ) -> list[_Cell]:
        cells: list[_Cell] = []
        skip = held | superseded
        for cell in raw_cells:
            if cell.id not in skip and (pool := pools_by_id.get(cell.pool_id or "")) is not None and pool.enabled:
                if (
                    cell.state not in {_CS.DRAINING, _CS.DELETING, _CS.DELETED}
                    and not _cp.cell_requires_replacement(cell, pool)
                    and not _cp.cell_matches_pool(cell, pool)
                ):
                    try:
                        updated, _ = await self._autoscale_upsert_cell(
                            pool,
                            cell.id,
                            cell.worker_count,
                            autoscale_request_workload_id=cell.autoscale_request_workload_id,
                            idempotency_key=f"autoscale:update:{cell.id}:g{pool.generation}",
                        )
                        cell = updated or cell
                    except ConflictError as exc:
                        logger.info("cell %s metadata update is waiting for active leases: %s", cell.id, exc)
                if cell.state is _CS.REGISTERING and cell.provider_phase is None and _cp.cell_matches_pool(cell, pool):
                    try:
                        cell = (await self._autoscale_requeue_unprovisioned_cell(pool, cell))[0] or cell
                    except AcquisitionSupersededError:
                        # The owner may still be pending but have lost the slot to
                        # higher priority work. A rejected request isn't supply.
                        superseded.add(cell.id)
                    except ConflictError as exc:
                        logger.info("cell %s provisioning recovery became stale: %s", cell.id, exc)
            cells.append(cell)
        return cells

    async def reconcile_capacity_pools_once(self) -> dict[str, int]:
        """Reconcile declarative pools against global submitted workload demand."""

        if self.service.scheduler is None or not await self._cached_capacity_pools():
            return {"launched": 0, "drained": 0, "deleted": 0}
        async with self._read_session() as tx:
            snap = await self.service._load_scheduling_snapshot(tx)
        pools: list[_Pool] = snap["pools"]
        if not pools:
            return {"launched": 0, "drained": 0, "deleted": 0}
        leases = snap["leases"]
        workloads = snap["demand_workloads"]
        calendar = snap["policy_context"].get("calendar")
        held = set(calendar.held) if calendar is not None else set()
        cells, superseded = await self._release_inactive_autoscale_request_ownership(snap["cells"])
        # An unstarted automatic request cannot acquire without its original owner.
        # Drain it even if the planner counts it toward a replacement job's demand.
        superseded |= {
            c.id
            for c in cells
            if c.state is _CS.REGISTERING
            and c.provider_phase is None
            and (
                c.autoscale_request_workload_id in snap["claimants"]
                or (automatic(c) and c.autoscale_request_workload_id is None)
            )
        } - held
        now = utcnow()
        cells = await self._sync_pool_cells(cells, {p.id: p for p in pools}, held, superseded)
        pool_records = tuple(pools)
        race = max(int(self.settings.capacity_race_width), 1)
        simulation, planner, plans = self.service._plan_capacity(snap, cells, now, race_width=race)
        await self._persist_shrink_clocks(pool_records, plans, now)
        await self._record_autoscale_quota_blocks(tuple(workloads), planner.quota_blocked_workload_ids)
        await self._record_acquisition_exhausted(tuple(workloads), simulation.acquisition_exhausted_workload_ids)
        await self._announce_acquisition_backoffs(pool_records, planner.acquisition_backoffs, plans, now)
        await self._record_acquisition_backoff_reasons(tuple(workloads), planner.acquisition_backoffs, now)
        cluster_cap = await asyncio.to_thread(
            self._cluster_capacity().advise_launches, [(p, plans[p.id].launch_worker_counts) for p in pool_records]
        )

        pending = [w.spec for w in workloads if w.state is _WS.PENDING]
        ctx = _PoolSyncCtx(
            cells=cells,
            cell_ids={c.id for c in cells},
            occupied=held | {lease.cell_id for lease in leases if lease.state in ACTIVE_LEASE_STATES},
            superseded=superseded,
            wl_by_id={w.id: w for w in workloads},
            elastic_max=max((s.worker_count for s in pending if s.placement is PlacementMode.ELASTIC), default=0),
            atomic_sizes={s.worker_count for s in pending if s.placement is not PlacementMode.ELASTIC},
            now=now,
        )
        launched = drained = deleted = 0
        for pool in sorted(pools, key=lambda item: item.id):
            try:
                dl, dd, dx = await self._reconcile_pool(pool, plans[pool.id], cluster_cap.get(pool.id), ctx)
                launched += dl
                drained += dd
                deleted += dx
            except Exception:
                logger.exception("autoscaler failed reconciling pool %s; continuing remaining pools", pool.id)
        return {"launched": launched, "drained": drained, "deleted": deleted}

    async def _reconcile_pool(
        self, pool: _Pool, plan: _cp.PoolScalePlan, advice: tp.Any, ctx: _PoolSyncCtx
    ) -> tuple[int, int, int]:
        launched = drained = deleted = 0
        live = list(plan.live)
        matching_supply = list(plan.matching_supply)
        target = plan.target_worker_units
        next_index = _cp.next_pool_cell_index(pool, ctx.cells)
        allowed = len(plan.launch_worker_counts) if advice is None else advice.allowed_cells
        if advice is not None and advice.withheld_cells:
            logger.info(
                "pool %s is holding back %s of %s planned cell(s): %s",
                pool.id,
                advice.withheld_cells,
                advice.requested_cells,
                advice.reason,
            )
        succeeded: list[tuple[int, str | None]] = []
        for wc, owner_id in zip(plan.launch_worker_counts[:allowed], plan.launch_workload_ids[:allowed], strict=True):
            created, replayed, cell_id, next_index = await self._launch_planned_cell(
                pool, wc, owner_id, next_index, ctx.cell_ids
            )
            if cell_id is None:
                break
            if created is None:
                continue
            if not replayed:
                self._capacity_lifecycle.event(
                    CapacityLifecycleEvent.PLANNED,
                    created,
                    reason=f"autoscaler launch for {wc} worker(s), target {target}",
                )
            launched += 1
            succeeded.append((wc, owner_id))

        # Drain smaller idle cells superseded by an atomic launch when nothing else demands them.
        for wc, owner_id in succeeded:
            owner = ctx.wl_by_id.get(owner_id) if owner_id is not None else None
            if owner is None or owner.spec.placement is PlacementMode.ELASTIC:
                continue
            for c in matching_supply:
                if (
                    c.state is _CS.READY
                    and c.worker_count < wc
                    and c.id not in ctx.occupied
                    and c.autoscale_request_workload_id is None
                    and c.id not in plan.protected_cell_ids
                    and c.worker_count > ctx.elastic_max
                    and c.worker_count not in ctx.atomic_sizes
                    and await self._try_drain_cell(c.id, idempotency_key=f"superseded-shape:{c.id}:g{c.generation}")
                ):
                    drained += 1
                    logger.info(
                        "cell %s (%d workers) drained: superseded by an atomic %d-worker launch in pool %s",
                        c.id,
                        c.worker_count,
                        wc,
                        pool.id,
                    )

        if pool.enabled and pool.initialized_at is None:
            async with self.repository.transaction() as tx:
                cur = await tx.get_capacity_pool(pool.id)
                if cur and cur.enabled and cur.generation == pool.generation and cur.initialized_at is None:
                    supply = sum(
                        c.worker_count
                        for c in await tx.list_cells(states=_sup._NON_DELETED_CELL_STATES)
                        if c.pool_id == cur.id and _cp.cell_provides_pool_supply(c, cur, ctx.now)
                    )
                    if supply >= cur.initial_target:
                        await tx.put_capacity_pool(cur.model_copy(update={"initialized_at": ctx.now}))

        protected = set(plan.protected_cell_ids)
        matching_ids = {c.id for c in matching_supply}
        updates: list[tuple[str, int, datetime | None]] = []
        ready_drain_budget = max(sum(c.worker_count for c in live if c.state is _CS.READY) - target, 0)
        to_drain: list[_Cell] = []
        reasons: dict[str, CapacityReplacementReason] = {}
        for c in live:
            if c.id in ctx.occupied or c.state is _CS.DELETING:
                continue
            if c.state is _CS.DRAINING:
                try:
                    await self.delete_cell(
                        self._principal,
                        c.id,
                        idempotency_key=f"autoscale:delete:{c.id}:g{c.generation + 1}",
                        expected_cell_generation=c.generation,
                        expected_pool_generation=pool.generation,
                    )
                    deleted += 1
                except ConflictError:
                    pass
                continue
            if c.id in ctx.superseded:
                to_drain.append(c)
            elif c.id not in matching_ids:
                if pool.enabled and c.state is _CS.READY and c.id not in plan.forced_drain_cell_ids:
                    if ready_drain_budget <= 0:
                        continue
                    ready_drain_budget = max(ready_drain_budget - c.worker_count, 0)
                to_drain.append(c)
                reasons[c.id] = _sup._replacement_reason(c, pool)
            elif c.id in plan.forced_drain_cell_ids:
                to_drain.append(c)
                reasons[c.id] = CapacityReplacementReason.SHARED_QUOTA_REBALANCE
            elif c.id in protected:
                if not plan.shrink_held and c.idle_since is not None:
                    updates.append((c.id, c.generation, None))
            else:
                idle_since = c.idle_since or ctx.now
                if c.idle_since is None:
                    updates.append((c.id, c.generation, idle_since))
                if (ctx.now - idle_since).total_seconds() >= (pool.idle_timeout_s if pool.enabled else 0):
                    to_drain.append(c)

        if updates:
            async with self.repository.transaction() as tx:
                current = {cid: await tx.get_cell(cid) for cid, _, _ in sorted(updates)}
                calendar = await self.service._reservation_calendar(tx)
                for cid, gen, new_idle in updates:
                    if calendar is not None and cid in calendar.held:
                        continue
                    if (cur := current[cid]) is not None and cur.generation == gen:
                        await tx.put_cell(cur.model_copy(update={"idle_since": new_idle, "updated_at": ctx.now}))
        for c in {c.id: c for c in to_drain}.values():
            res = await self._try_drain_cell(
                c.id,
                idempotency_key=f"autoscale:drain:{c.id}:g{c.generation}",
                expected_cell_generation=c.generation,
                expected_pool_generation=pool.generation,
                require_empty=True,
            )
            if res is None:
                continue
            draining_cell, replayed = res
            if (
                not replayed
                and c.id not in ctx.superseded
                and c.state is not _CS.READY
                and not c.availability.provision_latencies_s
            ):
                await self._record_capacity_stockout(c)
            if (repl_reason := reasons.get(c.id)) is not None and not replayed:
                self._capacity_lifecycle.event(
                    CapacityLifecycleEvent.REPLACEMENT, draining_cell, previous=c, reason=repl_reason.value
                )
            drained += 1
        return launched, drained, deleted

    async def _launch_planned_cell(
        self, pool: _Pool, worker_count: int, owner_id: str | None, next_index: int, cell_ids: set[str]
    ) -> tuple[_Cell | None, bool, str | None, int]:
        try:
            for _ in range(1024):
                cell_id = _cp.pool_cell_id(pool, next_index)
                while cell_id in cell_ids:
                    next_index += 1
                    cell_id = _cp.pool_cell_id(pool, next_index)
                try:
                    created, replayed = await self._autoscale_upsert_cell(
                        pool,
                        cell_id,
                        worker_count,
                        autoscale_request_workload_id=owner_id,
                        idempotency_key=f"autoscale:create:{cell_id}:g{pool.generation}",
                    )
                    if created is not None:
                        cell_ids.add(cell_id)
                        next_index += 1
                    return created, replayed, cell_id, next_index
                except ConflictError as exc:
                    detail = str(exc)
                    if "Idempotency-Key" not in detail and "missing cell" not in detail:
                        raise
                    logger.warning(
                        "pool %s skipped spent autoscale cell id %s (%s); advancing index", pool.id, cell_id, detail
                    )
                    cell_ids.add(cell_id)
                    next_index += 1
            raise ConflictError(f"pool {pool.id!r} exhausted autoscale cell index skip budget")
        except Exception:
            logger.exception("autoscaler failed launching cell for pool %s; continuing remaining pools", pool.id)
            return None, False, None, next_index

    async def _record_acquisition_backoff_reasons(
        self, workloads: tuple[_WL, ...], backoffs: dict[str, _ab.PoolAcquisitionBackoff], now: datetime
    ) -> None:
        updates: list[tuple[str, str | None]] = []
        for w in workloads:
            if w.state is not _WS.PENDING:
                continue
            streak = _ab.workload_acquisition_backoff(w, backoffs, now)
            if streak is not None and w.autoscale_block_reason is None:
                if (reason := _ab.acquisition_backoff_reason(streak, now)) != w.scheduling_reason:
                    updates.append((w.id, reason))
            elif _ab.is_acquisition_backoff_reason(w.scheduling_reason):
                updates.append((w.id, None))
        if not updates:
            return
        async with self.repository.transaction() as tx:
            for wid, new_reason in updates:
                cur = await tx.get_workload(wid)
                if (
                    cur is None
                    or cur.state is not _WS.PENDING
                    or (new_reason is None and not _ab.is_acquisition_backoff_reason(cur.scheduling_reason))
                    or (new_reason is not None and cur.autoscale_block_reason is not None)
                ):
                    continue
                await tx.put_workload(cur.model_copy(update={"scheduling_reason": new_reason, "updated_at": utcnow()}))

    async def _announce_acquisition_backoffs(
        self,
        pools: tuple[_Pool, ...],
        backoffs: dict[str, _ab.PoolAcquisitionBackoff],
        plans: dict[str, _cp.PoolScalePlan],
        now: datetime,
    ) -> None:
        live_pool_ids = {pool.id for pool in pools}
        for stale_id in list(self._acquisition_backoff_announcements):
            if stale_id not in live_pool_ids:
                self._acquisition_backoff_announcements.pop(stale_id, None)
        for pool in pools:
            b = backoffs.get(pool.id)
            streak = (
                f"{b.last_failed_cell_id}:{b.failed_attempts}"
                if b and b.failed_attempts >= 2 and b.recent(now)
                else None
            )
            if pool.id not in self._acquisition_backoff_announcements:
                async with self.repository.transaction() as tx:
                    events = await tx.list_events(
                        entity_type="capacity_pool",
                        entity_id=pool.id,
                        newest_first=True,
                        limit=_BACKOFF_EVENT_SCAN_LIMIT,
                    )
                backoff_actions = {ACQUISITION_BACKOFF_ACTION, ACQUISITION_BACKOFF_CLEARED_ACTION}
                latest = next((ev for ev in events if ev.action in backoff_actions), None)
                s = latest.payload.get("streak") if latest and latest.action == ACQUISITION_BACKOFF_ACTION else None
                self._acquisition_backoff_announcements[pool.id] = s if isinstance(s, str) else None
            announced = self._acquisition_backoff_announcements[pool.id]
            if streak == announced:
                continue
            if streak is not None and b is not None:
                next_at = b.next_attempt_at.isoformat()
                last_err = b.last_error or "no diagnostic recorded"
                payload: JsonObject = {
                    "streak": streak,
                    "failed_attempts": b.failed_attempts,
                    "backoff_s": b.backoff_s,
                    "next_attempt_at": next_at,
                    "last_failure_at": b.last_failure_at.isoformat(),
                    "last_failed_cell_id": b.last_failed_cell_id,
                    "failure_code": None if b.failure_code is None else b.failure_code.value,
                    "last_error": b.last_error,
                    "withheld_launches": len(plans[pool.id].withheld_worker_counts) if pool.id in plans else 0,
                }
                action = ACQUISITION_BACKOFF_ACTION
                msg = (
                    "capacity pool %s (fleet %s) failed %d capacity request(s) in a row; "
                    "next attempt after %s (backoff %.0fs): %s"
                )
                logger.warning(msg, pool.id, pool.fleet_name, b.failed_attempts, next_at, b.backoff_s, last_err)
            else:
                payload = {"previous_streak": announced}
                action = ACQUISITION_BACKOFF_CLEARED_ACTION
                logger.info("capacity pool %s (fleet %s) is no longer backing off", pool.id, pool.fleet_name)
            async with self.repository.transaction() as tx:
                await self._audit(tx, "capacity_pool", pool.id, action, payload=payload)
            self._acquisition_backoff_announcements[pool.id] = streak

    async def _persist_shrink_clocks(
        self, pools: tuple[_Pool, ...], plans: dict[str, _cp.PoolScalePlan], now: datetime
    ) -> None:
        if not (changed := [pool for pool in pools if plans[pool.id].shrink_since_changed]):
            return
        async with self.repository.transaction() as tx:
            for pool in changed:
                if (cur := await tx.get_capacity_pool(pool.id)) is not None and cur.generation == pool.generation:
                    await tx.put_capacity_pool(
                        cur.model_copy(update={"demand_below_supply_since": plans[pool.id].shrink_since_update})
                    )

    async def reconcile_unmanaged_capacity_recoveries_once(self) -> int:
        """Resume manual cells whose agent fence conflict survived a controller interruption."""

        candidates = [
            c
            for c in await self._cached_non_deleted_cells()
            if c.state is _CS.UNAVAILABLE and c.pool_id is None and c.provider_phase is CapacityStatus.NEEDS_RECREATE
        ]
        recovered = 0
        for cell in candidates:
            recovered += int(
                await self._recreate_fence_conflicted_cell(
                    cell,
                    reason="resuming manual cell after an agent fence conflict",
                    log_fn=logger.debug,
                    log_msg="manual cell %s cannot yet recover from an agent fence conflict: %s",
                )
            )
        return recovered

    async def _require_current_pool_template(self, tx: _Tx, cell: _Cell) -> None:
        if cell.pool_id is None:
            if automatic(cell):
                raise _sup.CapacityApplySuperseded("automatic cell has no pool")
            return
        # Already queued before the booking? Fence a speculative apply before
        # requesting capacity, but keep the exact best-effort cold hold valid.
        owner = None
        if cell.autoscale_request_workload_id:
            owner = await tx.get_workload(cell.autoscale_request_workload_id)
        if owner is not None and (cell.provider_phase is None or automatic(cell) or owner.resolved_pool_id is not None):
            calendar = await self.service._reservation_calendar(tx)
            if calendar is not None and (claim := calendar.claim(owner)) is not None:
                if calendar.held.get(cell.id) != claim:
                    raise _sup.CapacityApplySuperseded(f"cell {cell.id!r} cannot replace reserved capacity")
        pool = await tx.get_capacity_pool(cell.pool_id)
        if pool is None:
            raise _sup.CapacityApplySuperseded(f"cell {cell.id!r} belongs to a removed capacity pool")
        if not pool.enabled:
            raise _sup.CapacityApplySuperseded(f"cell {cell.id!r} belongs to disabled fleet {pool.fleet_name!r}")
        if not _cp.cell_matches_pool(cell, pool):
            raise _sup.CapacityApplySuperseded(f"cell {cell.id!r} no longer matches pool {pool.id!r}'s active template")
        if automatic(pool) or cell.autoscale_request_workload_id is not None:
            try:
                await self.service._require_reviewed_acquisition(tx, cell, owner)
            except (ConflictError, InputError) as exc:
                raise _sup.CapacityApplySuperseded(str(exc)) from exc

    async def _probe_agent_endpoints(
        self, endpoints: dict[str, list[_Cell]], method: str, warn_msg: str
    ) -> tuple[list[tuple[str, list[_Cell], tp.Any]], list[dict[str, str]]]:
        results = []
        unreachable = []
        for ep, ep_cells in sorted(endpoints.items()):
            try:
                res = await asyncio.to_thread(getattr(self._agent_factory(ep_cells[0]), method))
                results.append((ep, ep_cells, res))
            except Exception as exc:
                logger.warning(warn_msg, ep, exc)
                unreachable.append({"endpoint": ep, "detail": str(exc)})
        return results, unreachable

    async def capacity_orphans(self) -> dict[str, object]:
        """Return cells held by agents that no control-plane record claims (read-only)."""

        async with self.repository.transaction() as tx:
            cells = await tx.list_cells()
        known = {c.id for c in cells}
        endpoints = _live_cells_by_endpoint(cells)
        scanned, unreachable = await self._probe_agent_endpoints(
            endpoints, "inventory", "cell agent %s inventory is unavailable: %s"
        )
        orphans = [
            {**e, "endpoint": ep}
            for ep, _, inv in scanned
            for e in inv
            if isinstance(name := e.get("name"), str) and name not in known
        ]
        return {"orphans": orphans, "scanned_endpoints": sorted(endpoints), "unreachable": unreachable}

    async def fleet_builds(self) -> dict[str, object]:
        """Report each agent and cell worker build alongside this plane's own (read-only)."""

        async with self.repository.transaction() as tx:
            cells = await tx.list_cells(states=_sup._NON_DELETED_CELL_STATES)
            pools = await tx.list_capacity_pools()
        endpoints = _live_cells_by_endpoint(cells)
        scanned_pools = {c.pool_id for cs in endpoints.values() for c in cs}
        scanned, unreachable = await self._probe_agent_endpoints(
            endpoints, "build", "cell agent %s could not report its build: %s"
        )
        agents: list[dict[str, object]] = []
        for ep, ep_cells, reported in scanned:
            bdict = None if reported is None else reported.model_dump(mode="json")
            for cell in sorted(ep_cells, key=lambda item: item.id):
                try:
                    workers = await asyncio.to_thread(self._agent_factory(cell).worker_builds, cell.id)
                except Exception as exc:
                    logger.info("cell %s could not report its worker builds: %s", cell.id, exc)
                    workers = None
                agents.append(
                    {"endpoint": ep, "cell_id": cell.id, "pool_id": cell.pool_id, "build": bdict, "workers": workers}
                )

        plane = _build_identity_mod.build_identity()
        matches: list[bool | None] = [None] * len(unreachable)
        for entry in agents:
            b = entry["build"]
            workers = entry["workers"]
            matches.append(plane.matches(b if isinstance(b, dict) else {}))
            if workers is None:
                matches.append(None)
            elif isinstance(workers, list):
                matches.extend(plane.matches(w.get("build") or {}) if isinstance(w, dict) else None for w in workers)
        in_agreement = False if any(m is False for m in matches) else None if not matches or None in matches else True
        return {
            "plane": plane.as_dict(),
            "agents": agents,
            "unreachable": unreachable,
            "unscanned_pools": sorted(p.id for p in pools if p.id not in scanned_pools),
            "in_agreement": in_agreement,
        }
