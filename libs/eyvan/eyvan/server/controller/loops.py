# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The leader-elected phase schedule and the long-running loops."""

from __future__ import annotations

import asyncio
import time
import typing as tp

from eyvan._internal.observability import trace_span
from eyvan.records import CoordinationKind, WorkloadState
from eyvan.server.controller._support import _LIVE_WORKLOAD_STATES, LeaderPhase, _LeaderCycleCache, logger

_FRESH: tuple[str, ...] = ("observe-cells", "observe-workloads")
_WL: tuple[str, ...] = ("workloads",)
_INF: tuple[str, ...] = ("inference_deployments",)
_INF_WL: tuple[str, ...] = ("inference_deployments", "workloads")


def _p(
    name: str,
    method: str,
    interval: str | None = None,
    *,
    zdis: bool = False,
    req: tuple[str, ...] = (),
    bg: bool = False,
    inv: tuple[str, ...] = (),
) -> tuple[str, str, str | None, bool, tuple[str, ...], bool, tuple[str, ...]]:
    return (name, method, interval, zdis, req, bg, inv)


_PHASE_TABLE = (
    _p("unmanaged-capacity-recovery", "reconcile_unmanaged_capacity_recoveries_once", inv=("cells",)),
    _p("recycle-stale-builds", "recycle_stale_build_cells_once", "cell_reconcile_interval_s", inv=("cells",)),
    _p("expire-training-evaluations", "expire_training_evaluations_once", inv=_WL),
    _p("capacity-pools", "reconcile_capacity_pools_once", inv=("cells", "capacity_pools", "workloads")),
    _p("observe-cells", "_observe_cells_once", "cell_reconcile_interval_s"),
    _p("quarantine-leases", "quarantine_expired_leases_once", inv=("leases",)),
    _p("observe-workloads", "observe_workloads_once"),
    _p("settle-orphans", "settle_orphaned_workloads_once", inv=("workloads", "leases")),
    _p("settle-orphan-leases", "settle_orphaned_leases_once", inv=("leases",)),
    _p("settle-coordinators", "settle_coordinator_workloads_once", inv=_WL),
    _p(
        "progress-stalls",
        "observe_progress_stalls_once",
        "progress_stall_interval_s",
        zdis=True,
        req=("observe-workloads",),
    ),
    _p("release-dag-nodes", "release_ready_dag_nodes_once", req=_FRESH, inv=_WL),
    _p("place-groups", "place_admitted_groups_once", req=_FRESH, inv=("workloads", "leases")),
    _p("release-groups", "release_admitted_groups_once", req=_FRESH, inv=_WL),
    _p("release-expansion-waves", "release_expansion_waves_once", req=_FRESH, inv=("expansion_admissions", "workloads")),
    _p("probe-service-health", "probe_service_health_once", "service_health_interval_s", zdis=True),
    _p(
        "reconcile-service-replicas",
        "reconcile_service_replicas_once",
        "service_replica_lifecycle_interval_s",
        zdis=True,
        inv=_WL,
    ),
    _p("autoscale-services", "autoscale_services_once", "service_autoscale_interval_s", zdis=True, inv=_WL),
    _p("reconcile-services", "reconcile_services_once", "service_reconcile_interval_s", zdis=True, inv=_WL),
    _p(
        "inference-observe-interruptions",
        "observe_inference_interruptions_once",
        "inference_reconcile_interval_s",
        zdis=True,
        inv=_INF,
    ),
    _p(
        "inference-scrape-telemetry",
        "scrape_inference_telemetry_once",
        "inference_telemetry_interval_s",
        zdis=True,
        inv=_INF,
    ),
    _p(
        "inference-reconcile-lifecycle",
        "reconcile_inference_lifecycle_once",
        "inference_reconcile_interval_s",
        zdis=True,
        inv=_INF_WL,
    ),
    _p(
        "inference-autoscale",
        "autoscale_inference_deployments_once",
        "inference_autoscale_interval_s",
        zdis=True,
        inv=_INF,
    ),
    _p(
        "inference-reconcile-replicas",
        "reconcile_inference_replicas_once",
        "inference_reconcile_interval_s",
        zdis=True,
        inv=_INF_WL,
    ),
    _p("schedule", "reconcile_once", req=_FRESH, inv=("workloads", "leases", "cells")),
    _p("cell-billing", "accrue_cell_billing_once", "cell_billing_interval_s", zdis=True, inv=("cells",)),
    _p("archive-live-logs", "archive_running_logs_once", "log_archive_interval_s", zdis=True, bg=True),
    _p("device-metrics", "collect_device_metrics_once", "device_metrics_interval_s", zdis=True, bg=True),
    _p("retention", "prune_retained_state_once", "retention_interval_s", zdis=True, bg=True),
    _p("mark-superseded", "mark_superseded_results_once", "artifact_collection_interval_s", zdis=True, bg=True),
    _p("collect-artifacts", "collect_artifacts_once", "artifact_collection_interval_s", zdis=True, bg=True),
    _p("export-metrics", "export_metrics_once", "metrics_export_interval_s", zdis=True, bg=True),
    _p("expire-grants", "expire_budget_grants_once", "grant_expiry_interval_s", zdis=True),
    _p("stage-assets", "stage_cell_assets_once", "cell_stage_interval_s", zdis=True),
    _p("evict-stages", "_evict_cell_stages_phase", "cell_stage_interval_s", zdis=True),
    _p("deliver-webhooks", "deliver_webhooks_once", "webhook_delivery_interval_s", zdis=True, bg=True),
    _p("deliver-watch-alerts", "deliver_watch_alerts_once", "webhook_delivery_interval_s", zdis=True, bg=True),
)


def _result_indicates_mutation(result: object) -> bool:
    if result is None or isinstance(result, bool):
        return bool(result)
    if isinstance(result, int):
        return result > 0
    if isinstance(result, dict):
        return any(bool(v) for v in result.values())
    if isinstance(result, (tuple, list, set)):
        return bool(result)
    attrs = tuple(getattr(result, k, None) for k in ("placements", "preemptions", "infeasibilities"))
    return any(bool(a) for a in attrs) if any(a is not None for a in attrs) else True


class _ControllerLoops:
    """The leader-elected phase schedule and long-running loops."""

    async def run(self, stop: asyncio.Event) -> None:
        await asyncio.gather(self._run_scheduler_loop(stop), self._run_outbox_loop(stop))

    def _leader_phases(self) -> tuple[LeaderPhase, ...]:
        s = self.settings
        return tuple(
            LeaderPhase(name, getattr(self, method), None if iattr is None else getattr(s, iattr), zdis, req, bg, inv)
            for name, method, iattr, zdis, req, bg, inv in _PHASE_TABLE
        )

    async def _run_leader_phases(self, *, now: float, due: dict[str, float]) -> dict[str, float]:
        failed: set[str] = set()
        self._cycle_cache = _LeaderCycleCache() if self._repo_revision() is not None else None
        try:
            for phase in self._leader_phases():
                if phase.interval_s is not None:
                    if phase.zero_interval_disables and phase.interval_s <= 0:
                        continue
                    if now < due.get(phase.name, 0.0):
                        continue
                    due[phase.name] = now + phase.interval_s
                if blocked := sorted(name for name in phase.requires if name in failed):
                    logger.warning(
                        "skipping leader phase %s: it commits against %s, which failed this cycle",
                        phase.name,
                        ", ".join(blocked),
                    )
                    continue
                if not await self.leader.acquire():
                    return due
                if phase.background:
                    self._start_background_phase(phase)
                    continue
                succeeded, result = await self._run_phase_result(phase)
                if not succeeded:
                    failed.add(phase.name)
                    self._invalidate_cycle_cache(*phase.invalidates)
                elif phase.invalidates and _result_indicates_mutation(result):
                    self._invalidate_cycle_cache(*phase.invalidates)
            return due
        finally:
            self._cycle_cache = None

    def _start_background_phase(self, phase: LeaderPhase) -> None:
        running = self._background_phases.get(phase.name)
        if running is None or running.done():
            self._background_phases[phase.name] = asyncio.ensure_future(self._run_phase(phase))

    async def _run_phase_result(self, phase: LeaderPhase) -> tuple[bool, object]:
        succeeded = True
        result = None
        with trace_span("eyvan.leader_phase", phase=phase.name):
            started = time.monotonic()
            try:
                result = await phase.run()
            except Exception:
                succeeded = False
                logger.exception("leader phase %s failed; the rest of this cycle continues", phase.name)
            if (elapsed := time.monotonic() - started) > self.settings.scheduler_interval_s:
                logger.warning(
                    "leader phase %s took %.1fs, longer than the %.1fs scheduler interval",
                    phase.name,
                    elapsed,
                    self.settings.scheduler_interval_s,
                )
        return succeeded, result

    async def _run_phase(self, phase: LeaderPhase) -> bool:
        return (await self._run_phase_result(phase))[0]

    async def _run_scheduler_loop(self, stop: asyncio.Event) -> None:
        due: dict[str, float] = {}
        try:
            while not stop.is_set():
                revision = self._committed_revision()
                try:
                    if await self.leader.acquire():
                        async with self._leader_cycle_lock:
                            due = await self._run_leader_phases(now=asyncio.get_running_loop().time(), due=due)
                except Exception:
                    logger.exception("global scheduling reconciliation failed")
                await self._wait_for_next_cycle(stop)
                if revision is not None and not stop.is_set():
                    await self._wait_while_idle(stop, revision, due)
        finally:
            await self.leader.release()

    def _committed_revision(self) -> int | None:
        if self.settings.scheduler_idle_interval_s <= self.settings.scheduler_interval_s:
            return None
        return self._repo_revision()

    async def _is_quiet(self) -> bool:
        async with self._read_session() as tx:
            if await tx.list_workloads(states=_LIVE_WORKLOAD_STATES):
                return False
            pending = await tx.list_workloads(state=WorkloadState.PENDING)
        return not any(w.coordination_kind is CoordinationKind.SERVICE for w in pending)

    async def _wait_while_idle(self, stop: asyncio.Event, revision: int, due: dict[str, float]) -> None:
        repository = tp.cast(tp.Any, self.repository)
        if repository.committed_revision != revision:
            return
        try:
            if not await self._is_quiet():
                return
        except Exception:
            logger.debug("idle check failed; keeping the ordinary cadence", exc_info=True)
            return
        remaining = self.settings.scheduler_idle_interval_s - self.settings.scheduler_interval_s
        if next_due := [when for name, when in due.items() if name != "reconcile-services"]:
            remaining = min(remaining, min(next_due) - asyncio.get_running_loop().time())
        if remaining <= 0:
            return
        stopped = asyncio.ensure_future(stop.wait())
        committed = asyncio.ensure_future(repository.wait_for_commit(revision, timeout=remaining))
        try:
            await asyncio.wait({stopped, committed}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (stopped, committed):
                if not task.done():
                    task.cancel()
            await asyncio.gather(stopped, committed, return_exceptions=True)

    async def _run_outbox_loop(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await self.dispatch_outbox_once()
            except Exception:
                logger.exception("outbox reconciliation failed")
            await self._wait_for_next_cycle(stop)

    async def _wait_for_next_cycle(self, stop: asyncio.Event) -> None:
        try:
            await asyncio.wait_for(stop.wait(), timeout=self.settings.scheduler_interval_s)
        except TimeoutError:
            pass
