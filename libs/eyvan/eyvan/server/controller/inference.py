# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Leader-elected reconciliation loops for Eyvan managed inference deployments."""

from __future__ import annotations

import asyncio
import ipaddress
import statistics
import time
import typing as tp
from datetime import UTC, datetime, timedelta

import httpx

from eyvan import records as rec
from eyvan._internal.observability import trace_span
from eyvan.capacity import DEFINITIVE_CAPACITY_LOSS_STATUSES
from eyvan.domain import inference_autoscale as inf_autoscale
from eyvan.domain import inference_policy as inf_policy
from eyvan.domain.inference_telemetry import ReplicaTelemetrySample, parse_replica_telemetry
from eyvan.records import utcnow
from eyvan.server.controller._support import logger, run_bounded
from eyvan.server.controller.services import _bounded_body, _checked_probe_address, _PinnedHealthTransport
from eyvan.server.service._inference_helpers import (
    LOCAL_CELL_PROVIDERS,
    is_loopback_endpoint,
    replica_endpoint_for_metrics,
    resolve_cell_head_ip,
)
from eyvan.server.service._inference_preview import _load_exclusion, _status
from eyvan.server.service.errors import ConflictError
from eyvan.server.service.state import TERMINAL_WORKLOAD_STATES

_Dep: tp.TypeAlias = rec.InferenceDeploymentRecord
_Rep: tp.TypeAlias = rec.InferenceReplicaRecord
_Cell: tp.TypeAlias = rec.CellRecord

_MAX_RETAINED_TERMINATED_REPLICAS = 16
_INGRESS_SYNC_INTERVAL_S = 300.0
_INGRESS_SYNC_UNREACHABLE_COOLDOWN_S = 30.0
_PROBE_ERROR_LOG_INTERVAL_S = 60.0
_MAX_INFERENCE_TRACKED_KEYS = 4096

_RS = rec.InferenceReplicaState
_DK = rec.InferenceDecisionKind
_DS = rec.InferenceDeploymentState
_READY_STATES = frozenset({_RS.READY, _RS.PREEMPTION_WARN})
_SCRAPE_STATES = frozenset({_DS.ACTIVE, _DS.PAUSED})
_WARMING_STATES = frozenset({_RS.PROVISIONING, _RS.WARMING})
_RETIRING_STATES = frozenset({_RS.DRAINING, _RS.REPLACING})
_INACTIVE_STATES = _RETIRING_STATES | frozenset({_RS.TERMINATED})
_STEADY_STATES = _WARMING_STATES | _READY_STATES
_SAMPLE_STATES = _READY_STATES | frozenset({_RS.DRAINING})
_SCALE_UP_KINDS = frozenset({_DK.SCALE_OUT, _DK.WAKE_FROM_ZERO})
_SCALE_DOWN_KINDS = frozenset({_DK.SCALE_IN, _DK.SCALE_TO_ZERO})
_AUTOSCALE_KIND_MAP = {
    inf_autoscale.AutoscaleActionKind.SCALE_OUT: _DK.SCALE_OUT,
    inf_autoscale.AutoscaleActionKind.SCALE_IN: _DK.SCALE_IN,
    inf_autoscale.AutoscaleActionKind.SCALE_TO_ZERO: _DK.SCALE_TO_ZERO,
}
_DRAIN_RANK = {_RS.PROVISIONING: 0, _RS.WARMING: 1, _RS.PREEMPTION_WARN: 2, _RS.READY: 3}
_AUTOSCALE_POLICY_FIELDS = set(inf_autoscale.AutoscalePolicyConfig.__dataclass_fields__) - {"hot_standby_replicas"}
_OPTIONAL_TEL_FIELDS = tuple(
    "kv_cache_utilization tokens_per_second engine_cache_hit_rate ttft_ms_ewma tpot_ms_ewma max_generation_slots".split()
)
_SNAPSHOT_FIELDS = set(
    "replica_id is_surge replaced_by_replica_id replacing_replica_id "
    "soft_overlap_until drain_started_at drain_deadline_at".split()
)
_LOAD_TEL_FIELDS = {"running_requests", "waiting_requests", "kv_cache_utilization", "observed_at"}
_RESET_KWARGS: dict[str, tp.Any] = dict.fromkeys(
    "interruption_notice soft_overlap_until drain_started_at drain_deadline_at replaced_by_replica_id ready_at".split(),
    None,
)


class InferenceTelemetryScrapeResult(tp.NamedTuple):
    """Normalized result of one out-of-transaction replica telemetry scrape."""

    ok: bool
    sample: ReplicaTelemetrySample | None = None
    detail: str = ""
    unreachable: bool = False


class InferenceTelemetryScraper(tp.Protocol):
    """Protocol for scraping live engine metrics and health from one replica."""

    async def __call__(
        self, *, deployment: _Dep, replica: _Rep, api_key: str | None, timeout_s: float
    ) -> InferenceTelemetryScrapeResult: ...


class HttpInferenceTelemetryScraper:
    """Default pinned-IP HTTP scraper supporting eSurge JSON/Prometheus, vLLM, and SGLang."""

    def __init__(self, *, allow_loopback: bool = False) -> None:
        self._allow_loopback = allow_loopback

    def _validated_target(self, url: str) -> httpx.URL:
        target = httpx.URL(url)
        if not self._allow_loopback:
            try:
                ipaddress.ip_address(target.host)
            except ValueError:
                pass
            else:
                _checked_probe_address(target.host)
        return target

    @staticmethod
    async def _fetch(client: httpx.AsyncClient, target: httpx.URL, headers: dict[str, str]) -> tuple[int, str, str]:
        async with client.stream("GET", target, headers=headers) as resp:
            return resp.status_code, resp.headers.get("content-type", ""), await _bounded_body(resp)

    async def __call__(
        self, *, deployment: _Dep, replica: _Rep, api_key: str | None, timeout_s: float
    ) -> InferenceTelemetryScrapeResult:
        Res = InferenceTelemetryScrapeResult
        if not replica.endpoint_url:
            return Res(ok=False, detail="replica has no registered endpoint")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        metrics_url = replica_endpoint_for_metrics(replica, deployment.engine_spec)
        health_url = f"{replica.endpoint_url.rstrip('/')}/{deployment.engine_spec.health_path.lstrip('/')}"
        try:
            m_target = self._validated_target(metrics_url) if metrics_url else None
            h_target = self._validated_target(health_url)
        except ValueError as exc:
            return Res(ok=False, detail=f"{type(exc).__name__}: {exc}")

        m_body = ""
        m_ctype = ""
        h_body = None
        transport = (
            httpx.AsyncHTTPTransport(trust_env=False)
            if self._allow_loopback
            else _PinnedHealthTransport(trust_env=False)
        )
        try:
            async with (
                asyncio.timeout(timeout_s),
                httpx.AsyncClient(
                    timeout=timeout_s, follow_redirects=False, trust_env=False, transport=transport
                ) as client,
            ):
                m_resp: tuple[int, str, str] | None = None
                h_resp: tuple[int, str, str] | None = None
                if deployment.engine_spec.engine is rec.InferenceEngineKind.ESURGE and m_target is not None:
                    m_res, h_res = await asyncio.gather(
                        self._fetch(client, m_target, headers),
                        self._fetch(client, h_target, headers),
                        return_exceptions=True,
                    )
                    if isinstance(h_res, BaseException):
                        raise h_res
                    h_resp = h_res
                    if isinstance(m_res, Exception):
                        logger.debug("eSurge metrics fetch failed while health succeeded: %s", m_res)
                    elif isinstance(m_res, BaseException):
                        raise m_res
                    else:
                        m_resp = m_res
                else:
                    if m_target is not None:
                        m_resp = await self._fetch(client, m_target, headers)
                    if m_resp is None or (m_resp[0] < 500 and not (200 <= m_resp[0] < 300 and m_resp[2])):
                        h_resp = await self._fetch(client, h_target, headers)

                if h_resp is not None:
                    if not (200 <= h_resp[0] < 300):
                        return Res(ok=False, detail=f"health HTTP {h_resp[0]}")
                    h_body = h_resp[2]
                if m_resp is not None:
                    if 200 <= m_resp[0] < 300:
                        m_ctype = m_resp[1]
                        m_body = m_resp[2]
                    elif m_resp[0] >= 500:
                        return Res(ok=False, detail=f"metrics HTTP {m_resp[0]}")
        except (TimeoutError, httpx.TransportError, OSError) as exc:
            return Res(ok=False, detail=f"{type(exc).__name__}: {exc}", unreachable=True)
        except (httpx.HTTPError, ValueError) as exc:
            return Res(ok=False, detail=f"{type(exc).__name__}: {exc}")

        sample = parse_replica_telemetry(content_type=m_ctype, body=m_body, health_body=h_body)
        return Res(ok=sample.ready, sample=sample, detail="" if sample.ready else "replica reported not ready")


def _enum_or(enum_cls: type[tp.Any], raw: object, default: tp.Any) -> tp.Any:
    try:
        return enum_cls(str(raw or "").strip().lower())
    except ValueError:
        return default


def _parse_cell_interruption_notice(raw: object, *, now: datetime) -> rec.HostInterruptionNotice | None:
    if not isinstance(raw, dict):
        return None
    deadline_at: datetime | None = None
    if isinstance(raw_dl := raw.get("deadline_at"), str) and (ts := raw_dl.strip()):
        try:
            parsed = datetime.fromisoformat(ts[:-1] + "+00:00" if ts.endswith("Z") else ts)
            deadline_at = parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
        except ValueError:
            pass
    w = raw.get("notice_window_s")
    return rec.HostInterruptionNotice(
        kind=_enum_or(rec.InterruptionKind, raw.get("kind"), rec.InterruptionKind.SCHEDULED_MAINTENANCE),
        source=_enum_or(
            rec.InterruptionSource, raw.get("source") or "provider_poll", rec.InterruptionSource.PROVIDER_POLL
        ),
        detected_at=now,
        deadline_at=deadline_at,
        notice_window_s=w if isinstance(w, int) and not isinstance(w, bool) and w >= 0 else None,
        detail=str(raw.get("detail") or "")[:512],
    )


def _replica_fence(dep: _Dep, rep: _Rep) -> dict[str, object]:
    return dict(
        expected_deployment=dep,
        expected_revision=rep.deployment_revision,
        expected_cell_id=rep.cell_id,
        expected_endpoint_url=rep.endpoint_url,
        expected_workload_generation=rep.workload_generation,
        expected_states=frozenset({rep.state}),
    )


def _lifecycle_signal(dep: _Dep, rep: _Rep) -> inf_policy.InterruptionSignal | None:
    notice = rep.interruption_notice
    if notice is None:
        return None
    if dep.reviewed_hourly_limit is not None and notice.kind is rec.InterruptionKind.OPERATOR_DRAIN:
        # A zero notice window means stop admission now, not cancel calls now.
        return inf_policy.InterruptionSignal(notice.kind.value, notice.detected_at, detail=notice.detail)
    return inf_policy.InterruptionSignal(
        notice.kind.value, notice.detected_at, notice.deadline_at, notice.notice_window_s, notice.detail
    )


def _drain_load(dep: _Dep, rep: _Rep, now: datetime) -> int:
    t = rep.telemetry
    if rep.deployment_revision != dep.revision and rep.state is _RS.DRAINING:
        # Never probe retired endpoints with the new key. Wait for the bounded deadline instead.
        return 1
    if dep.reviewed_hourly_limit is None or rep.state is not _RS.DRAINING:
        return t.running_requests
    # The planner only distinguishes empty from nonempty. Unknown is busy until the deadline;
    # pre-drain readings cannot prove that the last admitted request has finished.
    if (
        rep.drain_started_at is None
        or t.observed_at is None
        or t.observed_at <= rep.drain_started_at
        or _status(t, now, dep.autoscale_policy.telemetry_staleness_s) != "fresh"
        or not {"running_requests", "waiting_requests"}.issubset(t.observed_metrics)
    ):
        return 1
    return t.running_requests + t.waiting_requests


class _ControllerInference:
    """Leader-elected managed inference reconciliation loops."""

    def _clear_probe_error(self, replica_id: str) -> None:
        getattr(self, "_replica_probe_error_logged", {}).pop(replica_id, None)

    def _notify_replica_draining(self, deployment_id: str, replica_id: str) -> None:
        if callable(cb := getattr(self, "_on_inference_replica_draining", None)):
            try:
                cb(deployment_id, replica_id)
            except Exception:
                logger.debug("on_inference_replica_draining callback failed", exc_info=True)

    async def _for_deployments(self, span: str, fn: tp.Callable[[_Dep], tp.Awaitable[int]]) -> int:
        total = 0
        with trace_span(span):
            for dep in await self._cached_inference_deployments():
                if dep.state is not _DS.DELETED:
                    total += await fn(dep)
        return total

    async def _sync_cell_ingress_ports_best_effort(self, cell: _Cell, dep: _Dep, *, force: bool = False) -> None:
        if not cell.endpoint or cell.provider.strip().lower() in LOCAL_CELL_PROVIDERS:
            return
        if not callable(factory := getattr(self, "_agent_factory", None)):
            return
        if bool(getattr(self, "_owns_agent_clients", True)) and cell.id not in getattr(
            self, "_agent_observed_cells", set()
        ):
            return
        mport = dep.engine_spec.metrics_port
        ports = tuple(sorted({dep.engine_spec.port, *([mport] if mport is not None else [])}))
        cache: dict[tuple[str, tuple[int, ...]], float] = getattr(self, "_cell_ingress_ports_synced", None) or {}
        self._cell_ingress_ports_synced = cache
        key = (cell.id, ports)
        now_mono = time.monotonic()
        if key in cache and (now_mono - cache[key]) < (
            _INGRESS_SYNC_UNREACHABLE_COOLDOWN_S if force else _INGRESS_SYNC_INTERVAL_S
        ):
            return
        cache[key] = now_mono
        if len(cache) > _MAX_INFERENCE_TRACKED_KEYS:
            cache.pop(next(iter(cache)))
        try:
            if callable(ensure := getattr(factory(cell), "ensure_cell_ingress_ports", None)):
                await asyncio.to_thread(ensure, cell.id, ports)
        except Exception as exc:
            logger.debug("public ingress port sync for cell %s ports %s failed: %s", cell.id, ports, exc)

    def _log_probe_failure_rate_limited(self, r: _Rep, detail: str) -> None:
        cache: dict[str, tuple[str, float]] = getattr(self, "_replica_probe_error_logged", None) or {}
        self._replica_probe_error_logged = cache
        now_mono = time.monotonic()
        prev = cache.get(r.replica_id)
        if prev is not None and prev[0] == detail and (now_mono - prev[1]) < _PROBE_ERROR_LOG_INTERVAL_S:
            return
        cache[r.replica_id] = (detail, now_mono)
        if len(cache) > _MAX_INFERENCE_TRACKED_KEYS:
            cache.pop(next(iter(cache)))
        msg = "inference replica %s (%s, cell=%s, endpoint=%s) probe failed: %s"
        logger.warning(msg, r.replica_id, r.state.value, r.cell_id, r.endpoint_url, detail)

    async def observe_inference_interruptions_once(self, *, now: datetime | None = None) -> int:
        ts = now or utcnow()
        return await self._for_deployments(
            "eyvan.controller.inference_observe_interruptions", lambda d: self._observe_dep_interruptions(d, ts)
        )

    async def _observe_dep_interruptions(self, dep: _Dep, now: datetime) -> int:
        apply = self.service.apply_inference_replica_update
        updates = 0
        async with self._read_session() as tx:
            replicas = await tx.list_inference_replicas(dep.id)
            workloads = {}
            cells = {}
            for r in replicas:
                if r.state is _RS.TERMINATED or (wl := await tx.get_workload(r.replica_id)) is None:
                    continue
                workloads[r.replica_id] = wl
                # Bind via current lease only so a requeued replica never inherits an old cell notice.
                if wl.lease_id and (lease := await tx.get_lease(wl.lease_id)) is not None:
                    if (cell := await tx.get_cell(lease.cell_id)) is not None:
                        cells[r.replica_id] = cell

        for r in replicas:
            if r.state is _RS.TERMINATED:
                continue
            wl = workloads.get(r.replica_id)
            cell = cells.get(r.replica_id)
            fence = _replica_fence(dep, r)
            if wl is None or wl.state in TERMINAL_WORKLOAD_STATES:
                if await apply(r.replica_id, state=_RS.TERMINATED, **fence) is not None:
                    self._clear_probe_error(r.replica_id)
                    updates += 1
                continue

            lost_lease = wl.lease_id is None or cell is None
            # Retirement belongs to one workload generation. Adopting a new generation
            # must clear the old drain and deadline in the same fenced write.
            generation_changed = wl.generation != r.workload_generation
            retiring = r.state in _RETIRING_STATES and not generation_changed
            dirty = (
                any(x is not None for x in (r.cell_id, r.endpoint_url, r.interruption_notice))
                or r.state is not _RS.PROVISIONING
            )
            moved = cell is not None and r.cell_id is not None and cell.id != r.cell_id
            reset = generation_changed or (not retiring and (moved or (lost_lease and dirty)))
            if lost_lease and not retiring:
                next_cid = next_zone = None
            else:
                next_cid = cell.id if cell is not None else r.cell_id
                next_zone = ((cell.zone or cell.region) if cell is not None else None) or (None if reset else r.zone)
            next_ep = (None if lost_lease else wl.service_endpoint) if reset else (wl.service_endpoint or r.endpoint_url)

            if cell is not None and wl.state is rec.WorkloadState.RUNNING:
                if wl.service_endpoint is None:
                    get_ip = getattr(self.service, "get_cell_head_ip", None)
                    obs_ip = getattr(self, "_cell_head_ips", {}).get(cell.id) or (
                        get_ip(cell.id) if callable(get_ip) else None
                    )
                    if head_ip := resolve_cell_head_ip(cell, observed_head_ip=obs_ip):
                        next_ep = f"http://{f'[{head_ip}]' if ':' in head_ip else head_ip}:{dep.engine_spec.port}"
                    elif is_loopback_endpoint(next_ep) and cell.provider.strip().lower() not in LOCAL_CELL_PROVIDERS:
                        next_ep = None
                await self._sync_cell_ingress_ports_best_effort(cell, dep, force=False)

            next_state = (
                (_RS.WARMING if next_ep else _RS.PROVISIONING)
                if reset
                else (_RS.WARMING if next_ep and r.state is _RS.PROVISIONING else r.state)
            )
            cur_state = (r.cell_id, r.zone, r.endpoint_url, r.state, r.workload_generation)
            if reset or (next_cid, next_zone, next_ep, next_state, wl.generation) != cur_state:
                extra = _RESET_KWARGS.copy() if reset else {}
                if reset or (
                    dep.reviewed_hourly_limit is not None
                    and (next_cid, next_ep, wl.generation) != (r.cell_id, r.endpoint_url, r.workload_generation)
                ):
                    extra["telemetry"] = rec.InferenceReplicaTelemetry()
                updated = await apply(
                    r.replica_id,
                    state=next_state,
                    workload_generation=wl.generation,
                    cell_id=next_cid,
                    zone=next_zone,
                    endpoint_url=next_ep,
                    **fence,
                    **extra,
                )
                if updated is None:
                    continue
                if reset:
                    self._notify_replica_draining(dep.id, r.replica_id)
                updates += 1

            if cell is not None and not retiring:
                raw = getattr(self, "_cell_interruption_notices", {}).get(cell.id) or cell.provider_options.get(
                    "interruption_notice"
                )
                notice = _parse_cell_interruption_notice(raw, now=now)
                spot_lost = cell.state is rec.CellState.DELETING or (
                    cell.state is rec.CellState.UNAVAILABLE and cell.provider_phase in DEFINITIVE_CAPACITY_LOSS_STATUSES
                )
                if notice is None and (spot_lost or cell.state is rec.CellState.DRAINING):
                    kind = rec.InterruptionKind.SPOT_PREEMPTION if spot_lost else rec.InterruptionKind.HOST_UNHEALTHY
                    notice = rec.HostInterruptionNotice(
                        kind=kind,
                        source=rec.InterruptionSource.PROVIDER_POLL,
                        detected_at=now,
                        notice_window_s=0,
                        detail=f"backing cell {cell.id!r} entered {cell.state.value}",
                    )
                if notice is not None and notice != r.interruption_notice:
                    recorded = await self.service.record_replica_interruption(
                        replica_id=r.replica_id,
                        notice=notice,
                        expected_cell_id=cell.id,
                        expected_workload_generation=wl.generation,
                    )
                    if recorded is not None and recorded.interruption_notice == notice:
                        updates += 1
        return updates

    async def scrape_inference_telemetry_once(self, *, now: datetime | None = None) -> int:
        ts = now or utcnow()
        scraper: InferenceTelemetryScraper = getattr(self, "_inference_scraper", None) or HttpInferenceTelemetryScraper()
        timeout_s = float(getattr(self.settings, "inference_telemetry_timeout_s", 4.0))
        scraped = 0
        with trace_span("eyvan.controller.inference_scrape_telemetry"):
            active = []
            tasks: list[tuple[_Dep, _Rep, str | None, _Cell | None]] = []
            for dep in await self._cached_inference_deployments():
                drain_only = dep.state not in _SCRAPE_STATES
                if drain_only and (dep.reviewed_hourly_limit is None or dep.state is _DS.DELETED):
                    continue
                async with self._read_session() as tx:
                    replicas = [
                        r for r in await tx.list_inference_replicas(dep.id) if r.deployment_revision == dep.revision
                    ]
                    if drain_only:
                        replicas = [r for r in replicas if r.state is _RS.DRAINING and r.endpoint_url]
                        if not replicas:
                            continue
                    cells = {
                        cid: c for r in replicas if (cid := r.cell_id) and (c := await tx.get_cell(cid)) is not None
                    }
                try:
                    api_key = await self.service.open_inference_telemetry_key_internal(dep.id, revision=dep.revision)
                except Exception as exc:
                    logger.warning("failed to unseal shared API key for inference deployment %s: %s", dep.id, exc)
                    continue
                if not api_key:
                    continue
                active.append(dep)
                tasks.extend(
                    (dep, r, api_key, cells.get(r.cell_id or ""))
                    for r in replicas
                    if r.endpoint_url and r.state not in {_RS.TERMINATED, _RS.REPLACING}
                )

            if tasks:
                conc = max(1, int(getattr(self.settings, "service_health_concurrency", 8)))

                async def _one(item: tp.Any) -> tp.Any:
                    dep, rep, key, cell = item
                    return dep, rep, cell, await scraper(deployment=dep, replica=rep, api_key=key, timeout_s=timeout_s)

                for dep, rep, cell, res in await run_bounded(tasks, _one, concurrency=conc):
                    scraped += int(await self._apply_scrape_result(dep, rep, cell, res, ts))

            if callable(record_sample := getattr(self.service, "record_inference_telemetry_sample", None)):
                for dep in active:
                    async with self._read_session() as tx:
                        latest = [
                            r for r in await tx.list_inference_replicas(dep.id) if r.deployment_revision == dep.revision
                        ]
                    tels = [r.telemetry for r in latest if r.state in _SAMPLE_STATES]
                    means = {
                        k: (
                            statistics.fmean(vs)
                            if (vs := [v for t in tels if (v := getattr(t, a)) is not None])
                            else None
                        )
                        for k, a in (
                            ("mean_kv_utilization", "kv_cache_utilization"),
                            ("mean_prefix_hit_rate", "engine_cache_hit_rate"),
                            ("mean_ttft_ms", "ttft_ms_ewma"),
                            ("mean_tpot_ms", "tpot_ms_ewma"),
                        )
                    }
                    record_sample(
                        dep.id,
                        {
                            "observed_at": ts,
                            "desired_replicas": dep.desired_replicas,
                            "ready_replicas": sum(1 for r in latest if r.state in _READY_STATES),
                            "total_tokens_per_second": round(sum(t.tokens_per_second or 0.0 for t in tels), 2),
                            "total_running_requests": sum(t.running_requests for t in tels),
                            "total_waiting_requests": sum(t.waiting_requests for t in tels),
                            **means,
                        },
                    )
        return scraped

    async def _apply_scrape_result(
        self, dep: _Dep, rep: _Rep, cell: _Cell | None, res: InferenceTelemetryScrapeResult, now: datetime
    ) -> bool:
        prev = rep.telemetry
        apply = self.service.apply_inference_replica_update
        cas = _replica_fence(dep, rep)
        if res.ok and res.sample is not None:
            s = res.sample
            observed_at = now
            if dep.reviewed_hourly_limit is not None and s.observed_at is not None:
                # A cached sample isn't a new observation merely because the scrape just completed.
                observed_at = s.observed_at
                if observed_at.utcoffset() is None or observed_at > now:
                    return False
            promote = rep.state in _WARMING_STATES
            fields = {
                "observed_metrics": tuple(sorted(s.observed_metrics)),
                "running_requests": s.running_requests,
                "waiting_requests": s.waiting_requests,
                "active_tokens": s.active_tokens,
                "consecutive_health_failures": 0,
                "last_probe_error": None,
                "observed_at": observed_at,
                **{k: v for k in _OPTIONAL_TEL_FIELDS if (v := getattr(s, k)) is not None},
            }
            ready_at = now if promote and rep.ready_at is None else rep.ready_at
            updated = await apply(
                rep.replica_id,
                state=_RS.READY if promote else rep.state,
                telemetry=prev.model_copy(update=fields),
                ready_at=ready_at,
                **cas,
            )
            if updated is not None:
                self._clear_probe_error(rep.replica_id)
            return updated is not None

        err = (res.detail or "replica probe reported not ready").strip()[:512]
        self._log_probe_failure_rate_limited(rep, err)
        # Unreachable transport errors never increment consecutive_health_failures.
        if res.unreachable and cell is not None:
            await self._sync_cell_ingress_ports_best_effort(cell, dep, force=True)
        if not res.unreachable and rep.state in _READY_STATES:
            upd: dict[str, tp.Any] | None = dict(
                consecutive_health_failures=prev.consecutive_health_failures + 1, last_probe_error=err, observed_at=now
            )
        else:
            upd = {"last_probe_error": err} if prev.last_probe_error != err else None
        if upd is not None:
            upd["observed_metrics"] = ()
        return upd is not None and await apply(rep.replica_id, telemetry=prev.model_copy(update=upd), **cas) is not None

    async def _try_spawn_replica(self, dep: _Dep, reason: str, *, predecessor: _Rep | None = None) -> _Rep | None:
        try:
            return await self.service.spawn_inference_replica(
                dep.id,
                expected_deployment=dep,
                is_surge=predecessor is not None,
                expected_predecessor=predecessor,
                reason=reason,
            )
        except ConflictError as exc:
            # Defer this spawn without losing an already claimed drain or blocking other deployments.
            logger.warning("inference deployment %s replica spawn deferred: %s", dep.id, exc)
            return None

    async def reconcile_inference_lifecycle_once(self, *, now: datetime | None = None) -> int:
        ts = now or utcnow()
        return await self._for_deployments(
            "eyvan.controller.inference_reconcile_lifecycle", lambda d: self._reconcile_dep_lifecycle(d, ts)
        )

    async def _reconcile_dep_lifecycle(self, dep: _Dep, now: datetime) -> int:
        if dep.state is _DS.DELETED:
            return 0
        apply = self.service.apply_inference_replica_update
        commit = self.service.commit_inference_decision
        async with self._read_session() as tx:
            replicas = await tx.list_inference_replicas(dep.id)
            workloads = {
                r.replica_id: await tx.get_workload(r.replica_id) for r in replicas if r.state is not _RS.TERMINATED
            }

        by_id = {r.replica_id: r for r in replicas}
        actions = 0
        for r in replicas:
            if r.deployment_revision != dep.revision or not (r.is_surge and r.replacing_replica_id):
                continue
            pred = by_id.get(r.replacing_replica_id)
            if (
                pred is None
                or pred.state in {_RS.REPLACING, _RS.TERMINATED}
                or (pred.replaced_by_replica_id != r.replica_id and pred.state in _WARMING_STATES | {_RS.READY})
            ):
                promoted = await apply(r.replica_id, is_surge=False, replacing_replica_id=None, **_replica_fence(dep, r))
                actions += int(promoted is not None)

        dp = dep.drain_policy
        max_replicas = dep.autoscale_policy.max_replicas
        if dep.reviewed_hourly_limit is not None:
            # The lifecycle planner spends *both* spare steady slots and the surge allowance.
            # Reviewed capacity is allocated only by ordinary count reconciliation.
            max_replicas = 0
            dp = dp.model_copy(update={"max_surge_replicas": 0})
        snapshots = [
            inf_policy.ReplicaLifecycleSnapshot(
                **r.model_dump(include=_SNAPSHOT_FIELDS),
                state=inf_policy.ReplicaLifecycleState(r.state.value),
                interruption=_lifecycle_signal(dep, r),
                inflight_requests=_drain_load(dep, r, now),
                consecutive_health_failures=r.telemetry.consecutive_health_failures,
                workload_terminal=r.state is not _RS.TERMINATED
                and ((wl := workloads.get(r.replica_id)) is None or wl.state in TERMINAL_WORKLOAD_STATES),
            )
            for r in replicas
        ]
        planned = inf_policy.plan_replica_lifecycle_actions(
            snapshots,
            policy=inf_policy.DrainPolicyConfig(**dp.model_dump()),
            max_replicas=max_replicas,
            now=now,
        )
        active_count = sum(1 for r in replicas if r.state not in _INACTIVE_STATES)

        async def _commit(
            action: inf_policy.ReplicaLifecycleAction,
            kind: rec.InferenceDecisionKind,
            to_rep: int,
            repl: str | None = None,
        ) -> None:
            await commit(
                dep.id,
                expected_deployment=dep,
                kind=kind,
                from_replicas=active_count,
                to_replicas=to_rep,
                replica_id=action.replica_id,
                replacement_replica_id=repl,
                reason=action.reason,
            )

        for action in planned:
            rid = action.replica_id
            old_r = by_id[rid]
            if (
                old_r.deployment_revision != dep.revision
                and action.kind is inf_policy.InterruptionActionKind.START_PREEMPTION_WARN
            ):
                # Count reconciliation drains obsolete workers without soft overlap.
                continue
            next_state = _RS(action.next_state.value)
            fence = _replica_fence(dep, old_r)
            # Claim the observed incarnation before spawning its replacement or notifying the router.
            if action.kind is inf_policy.InterruptionActionKind.START_PREEMPTION_WARN:
                if old_r.state is next_state:
                    # The planner is retrying just the spawn. Check the fence without rewriting the warning.
                    updated = await apply(rid, **fence)
                else:
                    updated = await apply(
                        rid,
                        state=next_state,
                        soft_overlap_until=action.soft_overlap_until,
                        drain_deadline_at=action.drain_deadline_at,
                        **fence,
                    )
            elif action.kind is inf_policy.InterruptionActionKind.ENTER_DRAINING:
                updated = await apply(
                    rid, state=next_state, drain_started_at=now, drain_deadline_at=action.drain_deadline_at, **fence
                )
            elif action.kind is inf_policy.InterruptionActionKind.RETIRE_REPLICA:
                updated = await apply(rid, state=next_state, cancel_workload=True, **fence)
            else:
                continue
            if updated is None:
                continue
            if action.kind is inf_policy.InterruptionActionKind.RETIRE_REPLICA:
                self._clear_probe_error(rid)
            if next_state in _INACTIVE_STATES:
                self._notify_replica_draining(dep.id, rid)

            repl_id = None
            if action.spawn_replacement and dep.state is _DS.ACTIVE and old_r.deployment_revision == dep.revision:
                spawned = await self._try_spawn_replica(dep, action.reason, predecessor=updated)
                if spawned is not None:
                    repl_id = spawned.replica_id
                    kind = (
                        _DK.HEALTH_REPLACE
                        if old_r.telemetry.consecutive_health_failures >= dp.unhealthy_failure_threshold
                        else _DK.PROACTIVE_REPLACE
                    )
                    await _commit(action, kind, active_count + 1, repl_id)

            if action.kind is inf_policy.InterruptionActionKind.ENTER_DRAINING:
                await _commit(action, _DK.DRAIN_START, max(0, active_count - 1), repl_id)
            elif action.kind is inf_policy.InterruptionActionKind.RETIRE_REPLICA:
                await _commit(action, _DK.RETIRE_REPLICA, active_count)
            actions += int(next_state is not old_r.state or repl_id is not None)
        return actions

    async def autoscale_inference_deployments_once(self, *, now: datetime | None = None) -> int:
        ts = now or utcnow()
        return await self._for_deployments("eyvan.controller.inference_autoscale", lambda d: self._autoscale_dep(d, ts))

    async def _autoscale_dep(self, dep: _Dep, now: datetime) -> int:
        ap = dep.autoscale_policy
        if dep.state is not _DS.ACTIVE or not ap.enabled:
            return 0
        async with self._read_session() as tx:
            replicas = [r for r in await tx.list_inference_replicas(dep.id) if r.deployment_revision == dep.revision]
            decisions = await tx.list_inference_decisions(dep.id, limit=50)
        # Match the reviewed preview: a failed/partial probe can retain old KV or report default zeros.
        if dep.reviewed_hourly_limit is not None and any(
            _load_exclusion(r.telemetry, now, ap.telemetry_staleness_s) is not None
            for r in replicas
            if r.state in _READY_STATES and not r.is_surge
        ):
            return 0
        loads = [
            inf_autoscale.AutoscaleReplicaLoad(
                replica_id=r.replica_id,
                is_ready=r.state in _READY_STATES,
                is_warming=r.state in _WARMING_STATES,
                is_surge=r.is_surge,
                **r.telemetry.model_dump(include=_LOAD_TEL_FIELDS),
            )
            for r in replicas
            if r.state not in _INACTIVE_STATES
        ]
        policy = inf_autoscale.AutoscalePolicyConfig(
            hot_standby_replicas=dep.drain_policy.hot_standby_replicas, **ap.model_dump(include=_AUTOSCALE_POLICY_FIELDS)
        )
        last_up = next((d.decided_at for d in decisions if d.kind in _SCALE_UP_KINDS), None)
        last_down = next((d.decided_at for d in decisions if d.kind in _SCALE_DOWN_KINDS), None)
        dec = inf_autoscale.plan_inference_autoscale(
            desired_replicas=dep.desired_replicas,
            replicas=loads,
            policy=policy,
            now=now,
            last_scale_up_at=last_up,
            last_scale_down_at=last_down,
            last_request_at=dep.last_request_at,
        )
        if dec is None:
            return 0
        snap = {
            "total_running": dec.total_running,
            "total_waiting": dec.total_waiting,
            "mean_kv_utilization": dec.mean_kv_utilization,
        }
        next_state = _DS.SCALED_TO_ZERO if dec.kind is inf_autoscale.AutoscaleActionKind.SCALE_TO_ZERO else _DS.ACTIVE
        decision = await self.service.commit_inference_decision(
            dep.id,
            expected_deployment=dep,
            kind=_AUTOSCALE_KIND_MAP[dec.kind],
            from_replicas=dec.from_replicas,
            to_replicas=dec.to_replicas,
            reason=dec.reason,
            metrics_snapshot=snap,
            desired_replicas=dec.to_replicas,
            deployment_state=next_state,
        )
        return int(decision is not None)

    async def reconcile_inference_replicas_once(self, *, now: datetime | None = None) -> int:
        ts = now or utcnow()
        return await self._for_deployments(
            "eyvan.controller.inference_reconcile_replicas", lambda d: self._reconcile_dep_replicas(d, ts)
        )

    async def _reconcile_dep_replicas(self, dep: _Dep, now: datetime) -> int:
        changes = 0
        apply = self.service.apply_inference_replica_update
        async with self._read_session() as tx:
            replicas = await tx.list_inference_replicas(dep.id)
        target = (
            min(dep.autoscale_policy.max_replicas, dep.desired_replicas + dep.drain_policy.hot_standby_replicas)
            if dep.state is _DS.ACTIVE and dep.desired_replicas > 0
            else 0
        )
        steady = []
        retire = []
        for r in replicas:
            if r.state not in _STEADY_STATES:
                continue
            if r.deployment_revision != dep.revision:
                retire.append(r)
            elif not r.is_surge:
                steady.append(r)
        if len(steady) < target and not retire:
            reason = f"converging replica count from {len(steady)} to {target}"
            allocated = len(steady)
            if dep.reviewed_hourly_limit is not None:
                allocated = sum(r.state is not _RS.TERMINATED for r in replicas)
            for _ in range(target - allocated):
                spawned = await self._try_spawn_replica(dep, reason)
                if spawned is None:
                    break
                changes += 1
        elif len(steady) > target:
            cands = sorted(
                steady,
                key=lambda r: (_DRAIN_RANK.get(r.state, 9), r.telemetry.running_requests, r.created_at, r.replica_id),
            )
            retire.extend(cands[: len(steady) - target])
        if retire:
            deadline = now + timedelta(seconds=dep.drain_policy.drain_timeout_s)
            for v in retire:
                fence = _replica_fence(dep, v)
                if v.state in _WARMING_STATES:
                    updated = await apply(v.replica_id, state=_RS.TERMINATED, cancel_workload=True, **fence)
                else:
                    updated = await apply(
                        v.replica_id,
                        state=_RS.DRAINING,
                        drain_started_at=now,
                        drain_deadline_at=min(deadline, v.drain_deadline_at or deadline),
                        **fence,
                    )
                if updated is not None:
                    self._notify_replica_draining(dep.id, v.replica_id)
                    changes += 1

        terminated = [r for r in replicas if r.state is _RS.TERMINATED]
        if len(terminated) > _MAX_RETAINED_TERMINATED_REPLICAS:
            terminated.sort(key=lambda r: (r.updated_at, r.replica_id))
            stale = terminated[: len(terminated) - _MAX_RETAINED_TERMINATED_REPLICAS]
            async with self.repository.transaction() as tx:
                for old in stale:
                    if await tx.get_inference_replica(old.replica_id) == old:
                        await tx.delete_inference_replica(old.replica_id)
                        self._clear_probe_error(old.replica_id)
        return changes
