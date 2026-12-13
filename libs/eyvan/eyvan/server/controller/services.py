# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Operating a service: proving it answers, replacing it, and resizing it."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
import typing as tp
from datetime import datetime

import httpx

from eyvan import records as rec
from eyvan._internal.observability import trace_span
from eyvan.server.controller._support import logger, run_bounded
from eyvan.server.persistence.base import RepositorySession
from eyvan.server.service import services as _sv
from eyvan.server.service.errors import ConflictError, InputError, NotFoundError
from eyvan.server.service.state import TERMINAL_WORKLOAD_STATES

MAX_HEALTH_BODY_BYTES = 64 * 1024
_UNIQUE_LOCAL_V6 = ipaddress.ip_network("fc00::/7")


def health_probe_url(endpoint: str, path: str) -> str:
    return f"{endpoint.rstrip('/')}/{path.lstrip('/')}"


def _checked_probe_address(value: str) -> str:
    addr = ipaddress.ip_address(value)
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    if addr.is_unspecified:
        raise ValueError("service endpoint must not resolve to an unspecified address")
    if addr.is_loopback or addr.is_link_local or (addr.version == 6 and addr in _UNIQUE_LOCAL_V6):
        raise ValueError("service endpoint must not resolve to a loopback, link-local, or unique-local address")
    return str(addr)


class _PinnedHealthTransport(httpx.AsyncHTTPTransport):
    """Resolve DNS once, validate every answer, and pin HTTPX to the numeric IP."""

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        async def pinned_request() -> httpx.Response:
            host = request.url.host
            try:
                ipaddress.ip_address(host)
                addrs = [_checked_probe_address(host)]
            except ValueError:
                resolved = await asyncio.get_running_loop().getaddrinfo(host, request.url.port, type=socket.SOCK_STREAM)
                addrs = [_checked_probe_address(entry[4][0]) for entry in resolved]
            addrs = list(dict.fromkeys(addrs))
            if not addrs:
                raise OSError("service endpoint DNS returned no addresses")
            for idx, address in enumerate(addrs):
                pinned = httpx.Request(
                    request.method,
                    request.url.copy_with(host=address),
                    headers=request.headers,
                    stream=request.stream,
                    extensions={**request.extensions, "sni_hostname": host},
                )
                try:
                    return await super(_PinnedHealthTransport, self).handle_async_request(pinned)
                except (httpx.ConnectError, httpx.ConnectTimeout):
                    if idx == len(addrs) - 1:
                        raise
            raise OSError("service endpoint DNS returned no addresses")  # pragma: no cover

        try:
            return await asyncio.wait_for(pinned_request(), timeout=request.extensions.get("timeout", {}).get("connect"))
        except TimeoutError as exc:
            raise httpx.ConnectTimeout("service endpoint resolution/connection timed out", request=request) from exc


class HttpServiceHealthProbe:
    """Probe one replica over HTTP, mapping every transport error to UNKNOWN."""

    async def __call__(self, *, endpoint: str, path: str, timeout_s: float) -> _sv.ServiceProbeResult:
        url = health_probe_url(endpoint, path)
        try:
            target = httpx.URL(url)
            try:
                ipaddress.ip_address(target.host)
            except ValueError:
                pass
            else:
                _checked_probe_address(target.host)
            async with asyncio.timeout(timeout_s):
                async with httpx.AsyncClient(
                    timeout=timeout_s,
                    follow_redirects=False,
                    trust_env=False,
                    transport=_PinnedHealthTransport(trust_env=False),
                ) as client:
                    async with client.stream("GET", target) as resp:
                        return _sv.probe_from_response(resp.status_code, await _bounded_body(resp))
        except TimeoutError:
            return _sv.probe_unreachable(f"TimeoutError: health probe exceeded total deadline of {timeout_s}s")
        except (httpx.HTTPError, OSError, ValueError) as exc:
            return _sv.probe_unreachable(f"{type(exc).__name__}: {exc}")


async def _bounded_body(response: httpx.Response) -> str:
    chunks = []
    total = 0
    async for chunk in response.aiter_bytes():
        chunks.append(chunk)
        total += len(chunk)
        if total >= MAX_HEALTH_BODY_BYTES:
            break
    return b"".join(chunks)[:MAX_HEALTH_BODY_BYTES].decode("utf-8", errors="replace")


class _PlannedProbe(tp.NamedTuple):
    replica_id: str
    generation: int
    endpoint: str
    authority_updated_at: datetime


class _ControllerServices:
    """Health, replica lifecycle, and bounded autoscaling for managed services."""

    service_health_probe: _sv.ServiceHealthProbe = HttpServiceHealthProbe()

    async def _live_service_policies(self) -> list[tuple[rec.WorkloadRecord, _sv.ServicePolicy]]:
        return [(svc, p) for svc in await self._live_services() if (p := self._policy_of(svc)) is not None]

    async def probe_service_health_once(self) -> int:
        targets = [(svc.id, policy) for svc, policy in await self._live_service_policies()]
        if not targets:
            return 0

        async def _probe_service(item: tuple[str, _sv.ServicePolicy]) -> int:
            with trace_span("eyvan.service_health", service=item[0]):
                return await self._probe_one_service(item[0], item[1])

        if len(targets) == 1:
            return await _probe_service(targets[0])
        return sum(
            await run_bounded(targets, _probe_service, concurrency=max(1, self.settings.service_health_concurrency))
        )

    async def reconcile_service_replicas_once(self) -> int:
        replaced = 0
        for svc, policy in await self._live_service_policies():
            obs = await self._observe_replicas(svc.id)
            observed = _sv.service_observation(policy, obs)
            for verdict in [v for v in _sv.plan_replica_lifecycle(policy, obs) if v.replace][
                : max(1, policy.max_unavailable)
            ]:
                if await self._replace_one_replica(svc.id, verdict, observed) is not None:
                    logger.info("replaced replica %s of service %s: %s", verdict.replica_id, svc.id, verdict.reason)
                    replaced += 1
        return replaced

    async def autoscale_services_once(self) -> int:
        scaled = 0
        for svc, policy in await self._live_service_policies():
            if not policy.autoscale:
                continue
            observed = _sv.service_observation(policy, await self._observe_replicas(svc.id, with_placement=False))
            async with self._read_session() as sess:
                newest = await sess.list_service_decisions(svc.id, limit=1)
            dec = _sv.plan_autoscale(policy, observed, now=rec.utcnow(), last_decision=newest[0] if newest else None)
            if not dec.changes:
                logger.debug("service %s holds at %d replicas: %s", svc.id, dec.to_replicas, dec.reason)
                continue
            if (
                await self._commit_scale(
                    svc,
                    from_replicas=dec.from_replicas,
                    to_replicas=dec.to_replicas,
                    reason=dec.reason,
                    observed=observed,
                )
                is not None
            ):
                scaled += 1
        return scaled

    async def _live_services(self) -> list[rec.WorkloadRecord]:
        return [w for w in await self._cached_pending_workloads() if w.coordination_kind is rec.CoordinationKind.SERVICE]

    def _policy_of(self, service: rec.WorkloadRecord) -> _sv.ServicePolicy | None:
        try:
            return _sv.service_policy(service.spec.metadata)
        except InputError:
            logger.warning("service %s has a malformed policy; skipping", service.id, exc_info=True)
            return None

    async def _observe_replicas(self, service_id: str, *, with_placement: bool = True) -> list[_sv.ReplicaObservation]:
        async with self._read_session() as sess:
            children = await sess.list_child_workloads(service_id)
            health = {r.replica_id: r for r in await sess.list_service_replica_health(service_id)}
            placement = {c.id: await self._placement_of(sess, c) for c in children} if with_placement else {}
        return [
            _sv.ReplicaObservation(
                c, placement.get(c.id, (None, None))[0], placement.get(c.id, (None, None))[1], health.get(c.id)
            )
            for c in sorted(children, key=lambda child: child.id)
        ]

    @staticmethod
    async def _placement_of(
        tx: RepositorySession, replica: rec.WorkloadRecord
    ) -> tuple[rec.LeaseRecord | None, rec.CellRecord | None]:
        if replica.lease_id is None or (lease := await tx.get_lease(replica.lease_id)) is None:
            return None, None
        return lease, await tx.get_cell(lease.cell_id)

    async def _probe_one_service(self, service_id: str, policy: _sv.ServicePolicy) -> int:
        async with self._read_session() as sess:
            children = await sess.list_child_workloads(service_id)
            stored = {r.replica_id: r for r in await sess.list_service_replica_health(service_id)}
        live = {c.id for c in children if c.state not in TERMINAL_WORKLOAD_STATES}
        await self._forget_retired_health(service_id, [k for k in stored if k not in live])
        if not policy.health_path:
            return 0
        planned = [
            _PlannedProbe(c.id, c.generation, c.service_endpoint, c.updated_at)
            for c in children
            if c.state not in TERMINAL_WORKLOAD_STATES and c.service_endpoint
        ]
        if not planned:
            return 0

        async def _probe(target: _PlannedProbe) -> tuple[_PlannedProbe, _sv.ServiceProbeResult]:
            return target, await self._probe_once(target, policy)

        results = await run_bounded(planned, _probe, concurrency=max(1, self.settings.service_health_concurrency))
        return await self._record_probes(service_id, results)

    async def _probe_once(self, target: _PlannedProbe, policy: _sv.ServicePolicy) -> _sv.ServiceProbeResult:
        try:
            async with asyncio.timeout(policy.health_timeout_s):
                return await self.service_health_probe(
                    endpoint=target.endpoint, path=policy.health_path, timeout_s=policy.health_timeout_s
                )
        except Exception as exc:
            logger.debug("health probe of replica %s raised", target.replica_id, exc_info=True)
            return _sv.probe_unreachable(f"the health probe raised {type(exc).__name__}: {exc}")

    async def _record_probes(
        self, service_id: str, results: tp.Sequence[tuple[_PlannedProbe, _sv.ServiceProbeResult]]
    ) -> int:
        recorded = 0
        async with self.repository.transaction() as tx:
            stored = {r.replica_id: r for r in await tx.list_service_replica_health(service_id)}
            for t, res in results:
                rep = await tx.get_workload(t.replica_id)
                if (
                    rep is None
                    or rep.parent_workload_id != service_id
                    or rep.generation != t.generation
                    or rep.state in TERMINAL_WORKLOAD_STATES
                    or rep.service_endpoint != t.endpoint
                    or rep.updated_at != t.authority_updated_at
                ):
                    continue
                await tx.put_service_replica_health(
                    _sv.apply_probe(
                        stored.get(t.replica_id),
                        res,
                        service_id=service_id,
                        replica_id=t.replica_id,
                        replica_generation=t.generation,
                        endpoint=t.endpoint,
                        now=rec.utcnow(),
                    )
                )
                recorded += 1
        return recorded

    async def _forget_retired_health(self, service_id: str, replica_ids: tp.Sequence[str]) -> None:
        if replica_ids:
            async with self.repository.transaction() as tx:
                for rid in sorted(replica_ids):
                    await tx.delete_service_replica_health(service_id, rid)

    async def _replace_one_replica(
        self, service_id: str, verdict: _sv.ReplicaVerdict, observed: rec.ServiceObservation
    ) -> rec.ServiceDecisionRecord | None:
        try:
            return await self.service.replace_service_replica(
                self._principal,
                service_id=service_id,
                replica_id=verdict.replica_id,
                expected_generation=verdict.generation,
                reason=verdict.reason,
                observed=observed,
                history_limit=self.settings.service_decision_history,
            )
        except (ConflictError, NotFoundError):
            logger.debug("replica %s of service %s could not be retired", verdict.replica_id, service_id, exc_info=True)
            return None

    async def _commit_scale(
        self,
        service: rec.WorkloadRecord,
        *,
        from_replicas: int,
        to_replicas: int,
        reason: str,
        observed: rec.ServiceObservation,
    ) -> rec.ServiceDecisionRecord | None:
        try:
            dec = await self.service.scale_service(
                self._principal,
                service_id=service.id,
                expected_generation=service.generation,
                from_replicas=from_replicas,
                to_replicas=to_replicas,
                reason=reason,
                observed=observed,
                history_limit=self.settings.service_decision_history,
            )
        except (ConflictError, NotFoundError):
            logger.debug("service %s could not be resized", service.id, exc_info=True)
            return None
        if dec is None:
            logger.info(
                "service %s was not resized from %d to %d: the observation was superseded",
                service.id,
                from_replicas,
                to_replicas,
            )
            return None
        logger.info("scaled service %s from %d to %d replicas: %s", service.id, from_replicas, to_replicas, reason)
        return dec


__all__ = ("MAX_HEALTH_BODY_BYTES", "HttpServiceHealthProbe", "_ControllerServices", "health_probe_url")
