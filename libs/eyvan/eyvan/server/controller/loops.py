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

_FRESH_VIEW: tuple[str, ...] = ("observe-cells", "observe-workloads")


def _result_indicates_mutation(result: object) -> bool:
    """Return whether a leader phase's return value indicates state mutations."""

    if result is None or isinstance(result, bool):
        return bool(result)
    if isinstance(result, int):
        return result > 0
    if isinstance(result, dict):
        return any(bool(value) for value in result.values())
    if isinstance(result, (tuple, list, set)):
        return bool(result)
    placements = getattr(result, "placements", None)
    preemptions = getattr(result, "preemptions", None)
    infeasibilities = getattr(result, "infeasibilities", None)
    if placements is not None or preemptions is not None or infeasibilities is not None:
        return bool(placements or preemptions or infeasibilities)
    return True


class _ControllerLoops:
    """The leader-elected phase schedule and long-running loops."""

    async def run(self, stop: asyncio.Event) -> None:
        """Run independent leader-scheduling and replica-local outbox loops."""

        await asyncio.gather(self._run_scheduler_loop(stop), self._run_outbox_loop(stop))

    def _leader_phases(self) -> tuple[LeaderPhase, ...]:
        """Declare the ordered leader cycle and each phase's cadence/freshness policy."""

        s = self.settings
        p = LeaderPhase
        return (
            p("unmanaged-capacity-recovery", self.reconcile_unmanaged_capacity_recoveries_once, invalidates=("cells",)),
            p(
                "recycle-stale-builds",
                self.recycle_stale_build_cells_once,
                s.cell_reconcile_interval_s,
                invalidates=("cells",),
            ),
            p(
                "capacity-pools",
                self.reconcile_capacity_pools_once,
                invalidates=("cells", "capacity_pools", "pending_workloads"),
            ),
            p("observe-cells", self._observe_cells_once, s.cell_reconcile_interval_s),
            p("quarantine-leases", self.quarantine_expired_leases_once, invalidates=("leases",)),
            p("observe-workloads", self.observe_workloads_once),
            p(
                "settle-orphans",
                self.settle_orphaned_workloads_once,
                invalidates=("live_workloads", "leases", "pending_workloads"),
            ),
            p("settle-orphan-leases", self.settle_orphaned_leases_once, invalidates=("leases",)),
            p("settle-coordinators", self.settle_coordinator_workloads_once, invalidates=("pending_workloads",)),
            p(
                "release-dag-nodes",
                self.release_ready_dag_nodes_once,
                requires=_FRESH_VIEW,
                invalidates=("pending_workloads",),
            ),
            p(
                "place-groups",
                self.place_admitted_groups_once,
                requires=_FRESH_VIEW,
                invalidates=("pending_workloads", "live_workloads", "leases"),
            ),
            p(
                "release-groups",
                self.release_admitted_groups_once,
                requires=_FRESH_VIEW,
                invalidates=("pending_workloads",),
            ),
            p(
                "release-expansion-waves",
                self.release_expansion_waves_once,
                requires=_FRESH_VIEW,
                invalidates=("expansion_admissions", "pending_workloads"),
            ),
            p("probe-service-health", self.probe_service_health_once, s.service_health_interval_s, True),
            p(
                "reconcile-service-replicas",
                self.reconcile_service_replicas_once,
                s.service_replica_lifecycle_interval_s,
                True,
                invalidates=("pending_workloads", "live_workloads"),
            ),
            p(
                "autoscale-services",
                self.autoscale_services_once,
                s.service_autoscale_interval_s,
                True,
                invalidates=("pending_workloads",),
            ),
            p(
                "reconcile-services",
                self.reconcile_services_once,
                s.service_reconcile_interval_s,
                True,
                invalidates=("pending_workloads", "live_workloads"),
            ),
            p(
                "inference-observe-interruptions",
                self.observe_inference_interruptions_once,
                s.inference_reconcile_interval_s,
                True,
                invalidates=("inference_deployments",),
            ),
            p(
                "inference-scrape-telemetry",
                self.scrape_inference_telemetry_once,
                s.inference_telemetry_interval_s,
                True,
                invalidates=("inference_deployments",),
            ),
            p(
                "inference-reconcile-lifecycle",
                self.reconcile_inference_lifecycle_once,
                s.inference_reconcile_interval_s,
                True,
                invalidates=("inference_deployments", "pending_workloads", "live_workloads"),
            ),
            p(
                "inference-autoscale",
                self.autoscale_inference_deployments_once,
                s.inference_autoscale_interval_s,
                True,
                invalidates=("inference_deployments",),
            ),
            p(
                "inference-reconcile-replicas",
                self.reconcile_inference_replicas_once,
                s.inference_reconcile_interval_s,
                True,
                invalidates=("inference_deployments", "pending_workloads", "live_workloads"),
            ),
            p(
                "schedule",
                self.reconcile_once,
                requires=_FRESH_VIEW,
                invalidates=("pending_workloads", "live_workloads", "leases", "cells"),
            ),
            p("cell-billing", self.accrue_cell_billing_once, s.cell_billing_interval_s, True, invalidates=("cells",)),
            p("archive-live-logs", self.archive_running_logs_once, s.log_archive_interval_s, True, background=True),
            p("retention", self.prune_retained_state_once, s.retention_interval_s, True, background=True),
            p(
                "mark-superseded",
                self.mark_superseded_results_once,
                s.artifact_collection_interval_s,
                True,
                background=True,
            ),
            p("collect-artifacts", self.collect_artifacts_once, s.artifact_collection_interval_s, True, background=True),
            p("export-metrics", self.export_metrics_once, s.metrics_export_interval_s, True, background=True),
            p("expire-grants", self.expire_budget_grants_once, s.grant_expiry_interval_s, True),
            p("stage-assets", self.stage_cell_assets_once, s.cell_stage_interval_s, True),
            p("evict-stages", self._evict_cell_stages_phase, s.cell_stage_interval_s, True),
            p("deliver-webhooks", self.deliver_webhooks_once, s.webhook_delivery_interval_s, True, background=True),
        )

    async def _run_leader_phases(self, *, now: float, due: dict[str, float]) -> dict[str, float]:
        """Run one leader cycle, re-checking leadership before every phase."""

        failed: set[str] = set()
        self._cycle_cache = _LeaderCycleCache()
        try:
            for phase in self._leader_phases():
                if phase.interval_s is not None:
                    if phase.zero_interval_disables and phase.interval_s <= 0:
                        continue
                    if now < due.get(phase.name, 0.0):
                        continue
                    due[phase.name] = now + phase.interval_s
                blocked = sorted(name for name in phase.requires if name in failed)
                if blocked:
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
        succeeded, result = True, None
        with trace_span("eyvan.leader_phase", phase=phase.name):
            started = time.monotonic()
            try:
                result = await phase.run()
            except Exception:
                succeeded = False
                logger.exception("leader phase %s failed; the rest of this cycle continues", phase.name)
            elapsed = time.monotonic() - started
            if elapsed > self.settings.scheduler_interval_s:
                logger.warning(
                    "leader phase %s took %.1fs, longer than the %.1fs scheduler interval",
                    phase.name,
                    elapsed,
                    self.settings.scheduler_interval_s,
                )
        return succeeded, result

    async def _run_phase(self, phase: LeaderPhase) -> bool:
        succeeded, _ = await self._run_phase_result(phase)
        return succeeded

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
        next_due = [when for name, when in due.items() if name != "reconcile-services"]
        if next_due:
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
