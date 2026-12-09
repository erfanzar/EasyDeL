# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Leader-elected reconciliation loops for Eyvan managed inference deployments.

Five cohesive phases run before scheduling on every leader cycle:

1. ``observe_inference_interruptions_once`` — syncs replica workload/cell/endpoint
   state and ingests provider-polled cell ``interruption_notice`` metadata.
2. ``scrape_inference_telemetry_once`` — scrapes live load, KV utilization, cache
   hit rate, and latency from each replica's ``/metrics`` + ``/health`` endpoint
   between transactions using :class:`_PinnedHealthTransport`, promoting warming
   replicas to ``READY`` once healthy.
3. ``reconcile_inference_lifecycle_once`` — drives adaptive preemption replacement,
   soft-overlap, draining, and retirement via :func:`plan_replica_lifecycle_actions`.
4. ``autoscale_inference_deployments_once`` — adjusts ``desired_replicas`` from
   fresh fleet load, KV pressure, and idle timers via :func:`plan_inference_autoscale`.
5. ``reconcile_inference_replicas_once`` — converges steady-state replica count
   to ``desired_replicas + hot_standby_replicas`` (spawning shortages or
   gracefully draining least-loaded surplus replicas).
"""

from __future__ import annotations

import asyncio
import ipaddress
import statistics
import typing as tp
from datetime import UTC, datetime, timedelta

import httpx

from eyvan._internal.observability import trace_span
from eyvan.capacity import DEFINITIVE_CAPACITY_LOSS_STATUSES
from eyvan.domain.inference_autoscale import (
    AutoscaleActionKind,
    AutoscalePolicyConfig,
    AutoscaleReplicaLoad,
    plan_inference_autoscale,
)
from eyvan.domain.inference_policy import (
    DrainPolicyConfig,
    InterruptionActionKind,
    InterruptionSignal,
    ReplicaLifecycleSnapshot,
    ReplicaLifecycleState,
    plan_replica_lifecycle_actions,
)
from eyvan.domain.inference_telemetry import (
    ReplicaTelemetrySample,
    parse_replica_telemetry,
)
from eyvan.records import (
    CellState,
    HostInterruptionNotice,
    InferenceDecisionKind,
    InferenceDeploymentRecord,
    InferenceDeploymentState,
    InferenceEngineKind,
    InferenceReplicaRecord,
    InferenceReplicaState,
    InferenceReplicaTelemetry,
    InterruptionKind,
    InterruptionSource,
    WorkloadState,
    utcnow,
)
from eyvan.server.controller._support import logger
from eyvan.server.controller.services import _bounded_body, _checked_probe_address, _PinnedHealthTransport
from eyvan.server.service._inference_helpers import (
    LOCAL_CELL_PROVIDERS,
    is_loopback_endpoint,
    replica_endpoint_for_metrics,
    resolve_cell_head_ip,
)
from eyvan.server.service.state import TERMINAL_WORKLOAD_STATES

_MAX_RETAINED_TERMINATED_REPLICAS = 16


class InferenceTelemetryScrapeResult(tp.NamedTuple):
    """Normalized result of one out-of-transaction replica telemetry scrape."""

    ok: bool
    sample: ReplicaTelemetrySample | None = None
    detail: str = ""


class InferenceTelemetryScraper(tp.Protocol):
    """Protocol for scraping live engine metrics & health from one replica."""

    async def __call__(
        self,
        *,
        deployment: InferenceDeploymentRecord,
        replica: InferenceReplicaRecord,
        api_key: str | None,
        timeout_s: float,
    ) -> InferenceTelemetryScrapeResult: ...


class HttpInferenceTelemetryScraper:
    """Default pinned-IP HTTP scraper supporting eSurge JSON/Prometheus, vLLM, and SGLang."""

    def __init__(self, *, allow_loopback: bool = False) -> None:
        self._allow_loopback = allow_loopback

    async def _fetch_text(
        self,
        url: str,
        *,
        headers: dict[str, str],
        timeout_s: float,
    ) -> tuple[int, str, str]:
        target = httpx.URL(url)
        if not self._allow_loopback:
            try:
                ipaddress.ip_address(target.host)
            except ValueError:
                pass
            else:
                _checked_probe_address(target.host)
        transport = (
            httpx.AsyncHTTPTransport(trust_env=False)
            if self._allow_loopback
            else _PinnedHealthTransport(trust_env=False)
        )
        async with asyncio.timeout(timeout_s):
            async with httpx.AsyncClient(
                timeout=timeout_s,
                follow_redirects=False,
                trust_env=False,
                transport=transport,
            ) as client:
                async with client.stream("GET", target, headers=headers) as response:
                    body = await _bounded_body(response)
                    ctype = response.headers.get("content-type", "")
                    return response.status_code, ctype, body

    async def __call__(
        self,
        *,
        deployment: InferenceDeploymentRecord,
        replica: InferenceReplicaRecord,
        api_key: str | None,
        timeout_s: float,
    ) -> InferenceTelemetryScrapeResult:
        if not replica.endpoint_url:
            return InferenceTelemetryScrapeResult(ok=False, detail="replica has no registered endpoint")
        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        metrics_url = replica_endpoint_for_metrics(replica, deployment.engine_spec)
        health_url = f"{replica.endpoint_url.rstrip('/')}/{deployment.engine_spec.health_path.lstrip('/')}"
        metrics_body = ""
        metrics_ctype = ""
        health_body: str | None = None

        try:
            if metrics_url:
                status, ctype, body = await self._fetch_text(metrics_url, headers=headers, timeout_s=timeout_s)
                if 200 <= status < 300:
                    metrics_body = body
                    metrics_ctype = ctype
                elif status >= 500:
                    return InferenceTelemetryScrapeResult(ok=False, detail=f"metrics HTTP {status}")

            need_health = not metrics_body or deployment.engine_spec.engine is InferenceEngineKind.ESURGE
            if need_health:
                h_status, _, h_body = await self._fetch_text(health_url, headers=headers, timeout_s=timeout_s)
                if 200 <= h_status < 300:
                    health_body = h_body
                else:
                    return InferenceTelemetryScrapeResult(ok=False, detail=f"health HTTP {h_status}")
        except (TimeoutError, httpx.HTTPError, OSError, ValueError) as exc:
            return InferenceTelemetryScrapeResult(ok=False, detail=f"{type(exc).__name__}: {exc}")

        sample = parse_replica_telemetry(
            content_type=metrics_ctype,
            body=metrics_body,
            health_body=health_body,
        )
        return InferenceTelemetryScrapeResult(ok=sample.ready, sample=sample)


def _parse_cell_interruption_notice(raw: object, *, now: datetime) -> HostInterruptionNotice | None:
    if not isinstance(raw, dict):
        return None
    raw_kind = str(raw.get("kind") or "").strip().lower()
    try:
        kind = InterruptionKind(raw_kind)
    except ValueError:
        kind = InterruptionKind.SCHEDULED_MAINTENANCE
    raw_source = str(raw.get("source") or "provider_poll").strip().lower()
    try:
        source = InterruptionSource(raw_source)
    except ValueError:
        source = InterruptionSource.PROVIDER_POLL
    deadline_at: datetime | None = None
    raw_deadline = raw.get("deadline_at")
    if isinstance(raw_deadline, str) and raw_deadline.strip():
        ts = raw_deadline.strip()
        if ts.endswith("Z"):
            ts = ts[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(ts)
            deadline_at = parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
        except ValueError:
            deadline_at = None
    raw_window = raw.get("notice_window_s")
    notice_window_s: int | None = None
    if isinstance(raw_window, int) and not isinstance(raw_window, bool) and raw_window >= 0:
        notice_window_s = raw_window
    detail = str(raw.get("detail") or "")[:512]
    return HostInterruptionNotice(
        kind=kind,
        source=source,
        detected_at=now,
        deadline_at=deadline_at,
        notice_window_s=notice_window_s,
        detail=detail,
    )


def _to_lifecycle_state(state: InferenceReplicaState) -> ReplicaLifecycleState:
    return ReplicaLifecycleState(state.value)


def _to_record_state(state: ReplicaLifecycleState) -> InferenceReplicaState:
    return InferenceReplicaState(state.value)


class _ControllerInference:
    """Leader-elected managed inference reconciliation loops."""

    async def observe_inference_interruptions_once(self, *, now: datetime | None = None) -> int:
        """Sync replica workload/cell/endpoint state and ingest provider interruption notices."""

        current_time = now or utcnow()
        updates = 0
        with trace_span("eyvan.controller.inference_observe_interruptions"):
            deployments = await self.service.list_inference_deployments_for_controller()  # type: ignore[attr-defined]
            for deployment in deployments:
                async with self._read_session() as tx:  # type: ignore[attr-defined]
                    replicas = await tx.list_inference_replicas(deployment.id)
                    workloads = {}
                    cells = {}
                    for replica in replicas:
                        if replica.state is InferenceReplicaState.TERMINATED:
                            continue
                        wl = await tx.get_workload(replica.replica_id)
                        if wl is not None:
                            workloads[replica.replica_id] = wl
                            if wl.lease_id:
                                lease = await tx.get_lease(wl.lease_id)
                                if lease is not None:
                                    cell = await tx.get_cell(lease.cell_id)
                                    if cell is not None:
                                        cells[replica.replica_id] = cell
                            elif replica.cell_id:
                                cell = await tx.get_cell(replica.cell_id)
                                if cell is not None:
                                    cells[replica.replica_id] = cell

                for replica in replicas:
                    if replica.state is InferenceReplicaState.TERMINATED:
                        continue
                    wl = workloads.get(replica.replica_id)
                    cell = cells.get(replica.replica_id)

                    if wl is None or wl.state in TERMINAL_WORKLOAD_STATES:
                        await self.service.apply_inference_replica_update(  # type: ignore[attr-defined]
                            replica.replica_id,
                            state=InferenceReplicaState.TERMINATED,
                        )
                        updates += 1
                        continue

                    next_cell_id = cell.id if cell is not None else replica.cell_id
                    next_zone = (
                        (cell.zone or cell.region) if cell is not None and (cell.zone or cell.region) else replica.zone
                    )
                    next_endpoint = wl.service_endpoint or replica.endpoint_url
                    if cell is not None and wl.state is WorkloadState.RUNNING:
                        # Fallback for loopback/laptop control planes where remote cloud workers
                        # cannot call PUT /api/v1/workloads/{id}/endpoint directly, and self-heal
                        # any stale loopback endpoint on a non-local cell once the VM head IP is
                        # observed from the cell agent.
                        stale_loopback = (
                            wl.service_endpoint is None
                            and is_loopback_endpoint(next_endpoint)
                            and cell.provider.strip().lower() not in LOCAL_CELL_PROVIDERS
                        )
                        if next_endpoint is None or stale_loopback:
                            cell_head_ips: dict[str, str] = getattr(self, "_cell_head_ips", {})
                            get_service_head_ip = getattr(self.service, "get_cell_head_ip", None)
                            observed_ip = cell_head_ips.get(cell.id) or (
                                get_service_head_ip(cell.id) if callable(get_service_head_ip) else None
                            )
                            head_ip = resolve_cell_head_ip(cell, observed_head_ip=observed_ip)
                            if head_ip:
                                host_part = f"[{head_ip}]" if ":" in head_ip else head_ip
                                next_endpoint = f"http://{host_part}:{deployment.engine_spec.port}"
                            elif stale_loopback:
                                next_endpoint = None
                    next_state = replica.state
                    if next_endpoint and replica.state is InferenceReplicaState.PROVISIONING:
                        next_state = InferenceReplicaState.WARMING

                    if (
                        next_cell_id != replica.cell_id
                        or next_zone != replica.zone
                        or next_endpoint != replica.endpoint_url
                        or next_state is not replica.state
                    ):
                        await self.service.apply_inference_replica_update(  # type: ignore[attr-defined]
                            replica.replica_id,
                            state=next_state,
                            cell_id=next_cell_id,
                            zone=next_zone,
                            endpoint_url=next_endpoint,
                        )
                        updates += 1

                    if cell is not None:
                        cell_notices: dict[str, dict[str, tp.Any]] = getattr(self, "_cell_interruption_notices", {})
                        raw_notice = cell_notices.get(cell.id) or cell.provider_options.get("interruption_notice")
                        notice = _parse_cell_interruption_notice(raw_notice, now=current_time)
                        cell_lost = cell.state in {CellState.DRAINING, CellState.DELETING} or (
                            cell.state is CellState.UNAVAILABLE
                            and cell.provider_phase in DEFINITIVE_CAPACITY_LOSS_STATUSES
                        )
                        if notice is None and cell_lost:
                            notice = HostInterruptionNotice(
                                kind=(
                                    InterruptionKind.SPOT_PREEMPTION
                                    if (
                                        cell.state is CellState.DELETING
                                        or cell.provider_phase in DEFINITIVE_CAPACITY_LOSS_STATUSES
                                    )
                                    else InterruptionKind.HOST_UNHEALTHY
                                ),
                                source=InterruptionSource.PROVIDER_POLL,
                                detected_at=current_time,
                                notice_window_s=0,
                                detail=f"backing cell {cell.id!r} entered {cell.state.value}",
                            )
                        if notice is not None:
                            await self.service.record_replica_interruption(  # type: ignore[attr-defined]
                                replica_id=replica.replica_id,
                                notice=notice,
                            )
                            updates += 1
        return updates

    async def scrape_inference_telemetry_once(self, *, now: datetime | None = None) -> int:
        """Scrape live metrics and health from all active inference replicas with endpoints."""

        current_time = now or utcnow()
        scraper: InferenceTelemetryScraper = getattr(self, "_inference_scraper", None) or HttpInferenceTelemetryScraper()
        timeout_s = float(getattr(self.settings, "inference_telemetry_timeout_s", 4.0))  # type: ignore[attr-defined]
        scraped_count = 0

        with trace_span("eyvan.controller.inference_scrape_telemetry"):
            deployments = await self.service.list_inference_deployments_for_controller()  # type: ignore[attr-defined]
            active_deployments = [
                d for d in deployments if d.state in {InferenceDeploymentState.ACTIVE, InferenceDeploymentState.PAUSED}
            ]
            tasks: list[tuple[InferenceDeploymentRecord, InferenceReplicaRecord, str | None]] = []
            for deployment in active_deployments:
                async with self._read_session() as tx:  # type: ignore[attr-defined]
                    replicas = await tx.list_inference_replicas(deployment.id)
                api_key: str | None = None
                try:
                    api_key = await self.service.open_inference_deployment_key_internal(  # type: ignore[attr-defined]
                        deployment.id
                    )
                except Exception:
                    api_key = None
                for replica in replicas:
                    if replica.state in {InferenceReplicaState.TERMINATED, InferenceReplicaState.REPLACING}:
                        continue
                    if not replica.endpoint_url:
                        continue
                    tasks.append((deployment, replica, api_key))

            if tasks:
                semaphore = asyncio.Semaphore(max(1, int(getattr(self.settings, "service_health_concurrency", 8))))  # type: ignore[attr-defined]

                async def _scrape_one(
                    dep: InferenceDeploymentRecord, rep: InferenceReplicaRecord, key: str | None
                ) -> tuple[InferenceDeploymentRecord, InferenceReplicaRecord, InferenceTelemetryScrapeResult]:
                    async with semaphore:
                        result = await scraper(deployment=dep, replica=rep, api_key=key, timeout_s=timeout_s)
                        return dep, rep, result

                results = await asyncio.gather(*(_scrape_one(d, r, k) for d, r, k in tasks))

                for _deployment, replica, result in results:
                    prev = replica.telemetry
                    if result.ok and result.sample is not None:
                        sample = result.sample
                        new_telemetry = InferenceReplicaTelemetry(
                            running_requests=sample.running_requests,
                            waiting_requests=sample.waiting_requests,
                            kv_cache_utilization=(
                                sample.kv_cache_utilization
                                if sample.kv_cache_utilization is not None
                                else prev.kv_cache_utilization
                            ),
                            active_tokens=sample.active_tokens,
                            tokens_per_second=(
                                sample.tokens_per_second
                                if sample.tokens_per_second is not None
                                else prev.tokens_per_second
                            ),
                            engine_cache_hit_rate=(
                                sample.engine_cache_hit_rate
                                if sample.engine_cache_hit_rate is not None
                                else prev.engine_cache_hit_rate
                            ),
                            ttft_ms_ewma=(sample.ttft_ms_ewma if sample.ttft_ms_ewma is not None else prev.ttft_ms_ewma),
                            tpot_ms_ewma=(sample.tpot_ms_ewma if sample.tpot_ms_ewma is not None else prev.tpot_ms_ewma),
                            max_generation_slots=(
                                sample.max_generation_slots
                                if sample.max_generation_slots is not None
                                else prev.max_generation_slots
                            ),
                            consecutive_health_failures=0,
                            observed_at=current_time,
                        )
                        promote_ready = replica.state in {
                            InferenceReplicaState.PROVISIONING,
                            InferenceReplicaState.WARMING,
                        }
                        await self.service.apply_inference_replica_update(  # type: ignore[attr-defined]
                            replica.replica_id,
                            state=InferenceReplicaState.READY if promote_ready else replica.state,
                            telemetry=new_telemetry,
                            ready_at=current_time if promote_ready and replica.ready_at is None else replica.ready_at,
                        )
                        scraped_count += 1
                    else:
                        # Only count health failures once the replica has served (READY / PREEMPTION_WARN);
                        # WARMING replicas may still be loading weights or compiling XLA buckets.
                        if replica.state in {InferenceReplicaState.READY, InferenceReplicaState.PREEMPTION_WARN}:
                            failures = prev.consecutive_health_failures + 1
                            new_telemetry = prev.model_copy(
                                update={"consecutive_health_failures": failures, "observed_at": current_time}
                            )
                            await self.service.apply_inference_replica_update(  # type: ignore[attr-defined]
                                replica.replica_id,
                                telemetry=new_telemetry,
                            )
                            scraped_count += 1

            # Record one aggregate telemetry history sample per active/paused deployment
            # so the dashboard renders live TPS, TTFT, KV, prefix-hit, and replica curves.
            record_sample = getattr(self.service, "record_inference_telemetry_sample", None)
            if callable(record_sample):
                for deployment in active_deployments:
                    async with self._read_session() as tx:  # type: ignore[attr-defined]
                        latest_replicas = await tx.list_inference_replicas(deployment.id)
                    ready_count = 0
                    running_total = 0
                    waiting_total = 0
                    tps_total = 0.0
                    kv_vals: list[float] = []
                    hit_vals: list[float] = []
                    ttft_vals: list[float] = []
                    tpot_vals: list[float] = []
                    for r in latest_replicas:
                        if r.state in {InferenceReplicaState.READY, InferenceReplicaState.PREEMPTION_WARN}:
                            ready_count += 1
                        if r.state in {
                            InferenceReplicaState.READY,
                            InferenceReplicaState.PREEMPTION_WARN,
                            InferenceReplicaState.DRAINING,
                        }:
                            tel = r.telemetry
                            running_total += tel.running_requests
                            waiting_total += tel.waiting_requests
                            if tel.tokens_per_second is not None:
                                tps_total += tel.tokens_per_second
                            if tel.kv_cache_utilization is not None:
                                kv_vals.append(tel.kv_cache_utilization)
                            if tel.engine_cache_hit_rate is not None:
                                hit_vals.append(tel.engine_cache_hit_rate)
                            if tel.ttft_ms_ewma is not None:
                                ttft_vals.append(tel.ttft_ms_ewma)
                            if tel.tpot_ms_ewma is not None:
                                tpot_vals.append(tel.tpot_ms_ewma)
                    record_sample(
                        deployment.id,
                        {
                            "observed_at": current_time,
                            "ready_replicas": ready_count,
                            "desired_replicas": deployment.desired_replicas,
                            "total_tokens_per_second": round(tps_total, 2),
                            "total_running_requests": running_total,
                            "total_waiting_requests": waiting_total,
                            "mean_kv_utilization": statistics.fmean(kv_vals) if kv_vals else None,
                            "mean_prefix_hit_rate": statistics.fmean(hit_vals) if hit_vals else None,
                            "mean_ttft_ms": statistics.fmean(ttft_vals) if ttft_vals else None,
                            "mean_tpot_ms": statistics.fmean(tpot_vals) if tpot_vals else None,
                        },
                    )
        return scraped_count

    async def reconcile_inference_lifecycle_once(self, *, now: datetime | None = None) -> int:
        """Apply proactive replacement, soft-overlap, drain, and retirement state transitions."""

        current_time = now or utcnow()
        actions_taken = 0
        on_draining = getattr(self, "_on_inference_replica_draining", None)

        with trace_span("eyvan.controller.inference_reconcile_lifecycle"):
            deployments = await self.service.list_inference_deployments_for_controller()  # type: ignore[attr-defined]
            for deployment in deployments:
                if deployment.state is InferenceDeploymentState.DELETED:
                    continue
                async with self._read_session() as tx:  # type: ignore[attr-defined]
                    replicas = await tx.list_inference_replicas(deployment.id)
                    workloads = {}
                    for replica in replicas:
                        if replica.state is not InferenceReplicaState.TERMINATED:
                            workloads[replica.replica_id] = await tx.get_workload(replica.replica_id)

                by_id = {r.replica_id: r for r in replicas}
                # Promote any surge replacement whose predecessor is now REPLACING/TERMINATED.
                for replica in replicas:
                    if replica.is_surge and replica.replacing_replica_id:
                        pred = by_id.get(replica.replacing_replica_id)
                        if pred is None or pred.state in {
                            InferenceReplicaState.REPLACING,
                            InferenceReplicaState.TERMINATED,
                        }:
                            await self.service.apply_inference_replica_update(  # type: ignore[attr-defined]
                                replica.replica_id,
                                is_surge=False,
                                replacing_replica_id=None,
                            )
                            actions_taken += 1

                snapshots: list[ReplicaLifecycleSnapshot] = []
                for r in replicas:
                    wl = workloads.get(r.replica_id)
                    wl_terminal = r.state is not InferenceReplicaState.TERMINATED and (
                        wl is None or wl.state in TERMINAL_WORKLOAD_STATES
                    )
                    signal: InterruptionSignal | None = None
                    if r.interruption_notice is not None:
                        signal = InterruptionSignal(
                            kind=r.interruption_notice.kind.value,
                            detected_at=r.interruption_notice.detected_at,
                            deadline_at=r.interruption_notice.deadline_at,
                            notice_window_s=r.interruption_notice.notice_window_s,
                            detail=r.interruption_notice.detail,
                        )
                    snapshots.append(
                        ReplicaLifecycleSnapshot(
                            replica_id=r.replica_id,
                            state=_to_lifecycle_state(r.state),
                            is_surge=r.is_surge,
                            replaced_by_replica_id=r.replaced_by_replica_id,
                            replacing_replica_id=r.replacing_replica_id,
                            interruption=signal,
                            soft_overlap_until=r.soft_overlap_until,
                            drain_started_at=r.drain_started_at,
                            drain_deadline_at=r.drain_deadline_at,
                            inflight_requests=r.telemetry.running_requests,
                            consecutive_health_failures=r.telemetry.consecutive_health_failures,
                            workload_terminal=wl_terminal,
                        )
                    )

                dp = deployment.drain_policy
                policy_cfg = DrainPolicyConfig(
                    soft_overlap_fraction=dp.soft_overlap_fraction,
                    max_soft_overlap_s=dp.max_soft_overlap_s,
                    min_overlap_notice_s=dp.min_overlap_notice_s,
                    drain_timeout_s=dp.drain_timeout_s,
                    safety_margin_s=dp.safety_margin_s,
                    max_surge_replicas=dp.max_surge_replicas,
                    hot_standby_replicas=dp.hot_standby_replicas,
                    unhealthy_failure_threshold=dp.unhealthy_failure_threshold,
                )
                planned = plan_replica_lifecycle_actions(
                    snapshots,
                    policy=policy_cfg,
                    max_replicas=deployment.autoscale_policy.max_replicas,
                    now=current_time,
                )
                active_count = sum(
                    1
                    for r in replicas
                    if r.state
                    not in {
                        InferenceReplicaState.DRAINING,
                        InferenceReplicaState.REPLACING,
                        InferenceReplicaState.TERMINATED,
                    }
                )

                for action in planned:
                    replacement_id: str | None = None
                    if action.spawn_replacement and deployment.state is InferenceDeploymentState.ACTIVE:
                        spawned = await self.service.spawn_inference_replica(  # type: ignore[attr-defined]
                            deployment.id,
                            is_surge=True,
                            replacing_replica_id=action.replica_id,
                            reason=action.reason,
                        )
                        if spawned is not None:
                            replacement_id = spawned.replica_id
                            old_r = by_id.get(action.replica_id)
                            decision_kind = (
                                InferenceDecisionKind.HEALTH_REPLACE
                                if (
                                    old_r is not None
                                    and old_r.telemetry.consecutive_health_failures >= dp.unhealthy_failure_threshold
                                )
                                else InferenceDecisionKind.PROACTIVE_REPLACE
                            )
                            await self.service.commit_inference_decision(  # type: ignore[attr-defined]
                                deployment.id,
                                kind=decision_kind,
                                from_replicas=active_count,
                                to_replicas=active_count + 1,
                                replica_id=action.replica_id,
                                replacement_replica_id=replacement_id,
                                reason=action.reason,
                            )

                    next_rec_state = _to_record_state(action.next_state)
                    if action.kind is InterruptionActionKind.START_PREEMPTION_WARN:
                        await self.service.apply_inference_replica_update(  # type: ignore[attr-defined]
                            action.replica_id,
                            state=next_rec_state,
                            soft_overlap_until=action.soft_overlap_until,
                            drain_deadline_at=action.drain_deadline_at,
                        )
                        actions_taken += 1
                    elif action.kind is InterruptionActionKind.ENTER_DRAINING:
                        await self.service.apply_inference_replica_update(  # type: ignore[attr-defined]
                            action.replica_id,
                            state=InferenceReplicaState.DRAINING,
                            drain_started_at=current_time,
                            drain_deadline_at=action.drain_deadline_at,
                        )
                        if callable(on_draining):
                            try:
                                on_draining(deployment.id, action.replica_id)
                            except Exception:
                                logger.debug("on_inference_replica_draining callback failed", exc_info=True)
                        await self.service.commit_inference_decision(  # type: ignore[attr-defined]
                            deployment.id,
                            kind=InferenceDecisionKind.DRAIN_START,
                            from_replicas=active_count,
                            to_replicas=max(0, active_count - 1),
                            replica_id=action.replica_id,
                            replacement_replica_id=replacement_id,
                            reason=action.reason,
                        )
                        actions_taken += 1
                    elif action.kind is InterruptionActionKind.RETIRE_REPLICA:
                        await self.service.apply_inference_replica_update(  # type: ignore[attr-defined]
                            action.replica_id,
                            state=next_rec_state,
                            cancel_workload=True,
                        )
                        if callable(on_draining):
                            try:
                                on_draining(deployment.id, action.replica_id)
                            except Exception:
                                logger.debug("on_inference_replica_draining callback failed", exc_info=True)
                        await self.service.commit_inference_decision(  # type: ignore[attr-defined]
                            deployment.id,
                            kind=InferenceDecisionKind.RETIRE_REPLICA,
                            from_replicas=active_count,
                            to_replicas=active_count,
                            replica_id=action.replica_id,
                            reason=action.reason,
                        )
                        actions_taken += 1
        return actions_taken

    async def autoscale_inference_deployments_once(self, *, now: datetime | None = None) -> int:
        """Resize active inference deployments based on live load, KV utilization, and idle time."""

        current_time = now or utcnow()
        scaled_count = 0

        with trace_span("eyvan.controller.inference_autoscale"):
            deployments = await self.service.list_inference_deployments_for_controller()  # type: ignore[attr-defined]
            for deployment in deployments:
                if deployment.state is not InferenceDeploymentState.ACTIVE:
                    continue
                ap = deployment.autoscale_policy
                if not ap.enabled:
                    continue
                async with self._read_session() as tx:  # type: ignore[attr-defined]
                    replicas = await tx.list_inference_replicas(deployment.id)
                    decisions = await tx.list_inference_decisions(deployment.id, limit=50)

                last_scale_up_at: datetime | None = None
                last_scale_down_at: datetime | None = None
                for dec in decisions:
                    if last_scale_up_at is None and dec.kind in {
                        InferenceDecisionKind.SCALE_OUT,
                        InferenceDecisionKind.WAKE_FROM_ZERO,
                    }:
                        last_scale_up_at = dec.decided_at
                    if last_scale_down_at is None and dec.kind in {
                        InferenceDecisionKind.SCALE_IN,
                        InferenceDecisionKind.SCALE_TO_ZERO,
                    }:
                        last_scale_down_at = dec.decided_at

                loads = [
                    AutoscaleReplicaLoad(
                        replica_id=r.replica_id,
                        is_ready=r.state in {InferenceReplicaState.READY, InferenceReplicaState.PREEMPTION_WARN},
                        is_warming=r.state in {InferenceReplicaState.PROVISIONING, InferenceReplicaState.WARMING},
                        is_surge=r.is_surge,
                        running_requests=r.telemetry.running_requests,
                        waiting_requests=r.telemetry.waiting_requests,
                        kv_cache_utilization=r.telemetry.kv_cache_utilization,
                        observed_at=r.telemetry.observed_at,
                    )
                    for r in replicas
                    if r.state
                    not in {
                        InferenceReplicaState.DRAINING,
                        InferenceReplicaState.REPLACING,
                        InferenceReplicaState.TERMINATED,
                    }
                ]
                policy_cfg = AutoscalePolicyConfig(
                    enabled=ap.enabled,
                    min_replicas=ap.min_replicas,
                    max_replicas=ap.max_replicas,
                    hot_standby_replicas=deployment.drain_policy.hot_standby_replicas,
                    target_inflight_per_replica=ap.target_inflight_per_replica,
                    scale_up_queue_threshold=ap.scale_up_queue_threshold,
                    scale_up_kv_utilization=ap.scale_up_kv_utilization,
                    scale_down_kv_utilization=ap.scale_down_kv_utilization,
                    scale_up_cooldown_s=ap.scale_up_cooldown_s,
                    scale_down_cooldown_s=ap.scale_down_cooldown_s,
                    idle_scale_to_zero_s=ap.idle_scale_to_zero_s,
                    max_scale_up_step=ap.max_scale_up_step,
                    max_scale_down_step=ap.max_scale_down_step,
                    telemetry_staleness_s=ap.telemetry_staleness_s,
                )
                decision = plan_inference_autoscale(
                    desired_replicas=deployment.desired_replicas,
                    replicas=loads,
                    policy=policy_cfg,
                    now=current_time,
                    last_scale_up_at=last_scale_up_at,
                    last_scale_down_at=last_scale_down_at,
                    last_request_at=deployment.last_request_at,
                )
                if decision is None:
                    continue

                kind_map = {
                    AutoscaleActionKind.SCALE_OUT: InferenceDecisionKind.SCALE_OUT,
                    AutoscaleActionKind.SCALE_IN: InferenceDecisionKind.SCALE_IN,
                    AutoscaleActionKind.SCALE_TO_ZERO: InferenceDecisionKind.SCALE_TO_ZERO,
                }
                next_state = (
                    InferenceDeploymentState.SCALED_TO_ZERO
                    if decision.kind is AutoscaleActionKind.SCALE_TO_ZERO
                    else InferenceDeploymentState.ACTIVE
                )
                await self.service.commit_inference_decision(  # type: ignore[attr-defined]
                    deployment.id,
                    kind=kind_map[decision.kind],
                    from_replicas=decision.from_replicas,
                    to_replicas=decision.to_replicas,
                    reason=decision.reason,
                    metrics_snapshot={
                        "total_running": decision.total_running,
                        "total_waiting": decision.total_waiting,
                        "mean_kv_utilization": decision.mean_kv_utilization,
                    },
                    desired_replicas=decision.to_replicas,
                    deployment_state=next_state,
                )
                scaled_count += 1
        return scaled_count

    async def reconcile_inference_replicas_once(self, *, now: datetime | None = None) -> int:
        """Converge non-surge replica count to ``desired_replicas + hot_standby_replicas``."""

        current_time = now or utcnow()
        changes = 0
        on_draining = getattr(self, "_on_inference_replica_draining", None)

        with trace_span("eyvan.controller.inference_reconcile_replicas"):
            deployments = await self.service.list_inference_deployments_for_controller()  # type: ignore[attr-defined]
            for deployment in deployments:
                async with self._read_session() as tx:  # type: ignore[attr-defined]
                    replicas = await tx.list_inference_replicas(deployment.id)

                if deployment.state is InferenceDeploymentState.ACTIVE:
                    target = min(
                        deployment.autoscale_policy.max_replicas,
                        deployment.desired_replicas + deployment.drain_policy.hot_standby_replicas,
                    )
                else:
                    target = 0

                # Non-surge replicas currently serving or starting.
                steady = [
                    r
                    for r in replicas
                    if not r.is_surge
                    and r.state
                    in {
                        InferenceReplicaState.PROVISIONING,
                        InferenceReplicaState.WARMING,
                        InferenceReplicaState.READY,
                        InferenceReplicaState.PREEMPTION_WARN,
                    }
                ]

                # Also count surge replacements that are replacing a replica already in DRAINING/REPLACING.
                if len(steady) < target:
                    deficit = target - len(steady)
                    for _ in range(deficit):
                        spawned = await self.service.spawn_inference_replica(  # type: ignore[attr-defined]
                            deployment.id,
                            is_surge=False,
                            reason=f"converging replica count from {len(steady)} to {target}",
                        )
                        if spawned is None:
                            break
                        changes += 1
                elif len(steady) > target:
                    surplus = len(steady) - target
                    # Gracefully drain least-loaded replicas first (preferring PROVISIONING/WARMING,
                    # then lowest running_requests).
                    order_rank = {
                        InferenceReplicaState.PROVISIONING: 0,
                        InferenceReplicaState.WARMING: 1,
                        InferenceReplicaState.PREEMPTION_WARN: 2,
                        InferenceReplicaState.READY: 3,
                    }
                    candidates = sorted(
                        steady,
                        key=lambda r: (
                            order_rank.get(r.state, 9),
                            r.telemetry.running_requests,
                            r.created_at,
                            r.replica_id,
                        ),
                    )
                    drain_deadline = current_time + timedelta(seconds=deployment.drain_policy.drain_timeout_s)
                    for victim in candidates[:surplus]:
                        if victim.state in {InferenceReplicaState.PROVISIONING, InferenceReplicaState.WARMING}:
                            await self.service.apply_inference_replica_update(  # type: ignore[attr-defined]
                                victim.replica_id,
                                state=InferenceReplicaState.TERMINATED,
                                cancel_workload=True,
                            )
                        else:
                            await self.service.apply_inference_replica_update(  # type: ignore[attr-defined]
                                victim.replica_id,
                                state=InferenceReplicaState.DRAINING,
                                drain_started_at=current_time,
                                drain_deadline_at=drain_deadline,
                            )
                        if callable(on_draining):
                            try:
                                on_draining(deployment.id, victim.replica_id)
                            except Exception:
                                logger.debug("on_inference_replica_draining callback failed", exc_info=True)
                        changes += 1

                # Prune old terminated replica records beyond bounded history.
                terminated = [r for r in replicas if r.state is InferenceReplicaState.TERMINATED]
                if len(terminated) > _MAX_RETAINED_TERMINATED_REPLICAS:
                    terminated.sort(key=lambda r: (r.updated_at, r.replica_id))
                    stale = terminated[: len(terminated) - _MAX_RETAINED_TERMINATED_REPLICAS]
                    async with self.repository.transaction() as tx:  # type: ignore[attr-defined]
                        for old in stale:
                            await tx.delete_inference_replica(old.replica_id)
        return changes
