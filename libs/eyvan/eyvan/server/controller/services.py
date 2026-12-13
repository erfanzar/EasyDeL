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

from eyvan._internal.observability import trace_span
from eyvan.records import (
    CellRecord,
    CoordinationKind,
    LeaseRecord,
    ServiceDecisionRecord,
    ServiceObservation,
    WorkloadRecord,
    utcnow,
)
from eyvan.server.controller._support import logger, run_bounded
from eyvan.server.persistence.base import RepositorySession
from eyvan.server.service.errors import ConflictError, InputError, NotFoundError
from eyvan.server.service.services import (
    ReplicaObservation,
    ReplicaVerdict,
    ServiceHealthProbe,
    ServicePolicy,
    ServiceProbeResult,
    apply_probe,
    plan_autoscale,
    plan_replica_lifecycle,
    probe_from_response,
    probe_unreachable,
    service_observation,
    service_policy,
)
from eyvan.server.service.state import TERMINAL_WORKLOAD_STATES

#: Largest health-response body this control plane will read (64 KiB).
MAX_HEALTH_BODY_BYTES = 64 * 1024
_UNIQUE_LOCAL_V6 = ipaddress.ip_network("fc00::/7")


def health_probe_url(endpoint: str, path: str) -> str:
    """Join a registered endpoint and an absolute health path."""

    return f"{endpoint.rstrip('/')}/{path.lstrip('/')}"


def _checked_probe_address(value: str) -> str:
    """Normalize mapped IPv4 and reject loopback, link-local, unspecified, or ULA addresses."""

    address = ipaddress.ip_address(value)
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    if address.is_unspecified:
        raise ValueError("service endpoint must not resolve to an unspecified address")
    if address.is_loopback or address.is_link_local or (address.version == 6 and address in _UNIQUE_LOCAL_V6):
        raise ValueError("service endpoint must not resolve to a loopback, link-local, or unique-local address")
    return str(address)


class _PinnedHealthTransport(httpx.AsyncHTTPTransport):
    """Resolve DNS once, validate every answer, and pin HTTPX to the numeric IP."""

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        async def pinned_request() -> httpx.Response:
            host = request.url.host
            try:
                ipaddress.ip_address(host)
            except ValueError:
                resolved = await asyncio.get_running_loop().getaddrinfo(host, request.url.port, type=socket.SOCK_STREAM)
                addresses = [_checked_probe_address(entry[4][0]) for entry in resolved]
            else:
                addresses = [_checked_probe_address(host)]
            addresses = list(dict.fromkeys(addresses))
            if not addresses:
                raise OSError("service endpoint DNS returned no addresses")
            for index, address in enumerate(addresses):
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
                    if index == len(addresses) - 1:
                        raise
            raise OSError("service endpoint DNS returned no addresses")  # pragma: no cover

        timeout = request.extensions.get("timeout", {}).get("connect")
        try:
            return await asyncio.wait_for(pinned_request(), timeout=timeout)
        except TimeoutError as exc:
            raise httpx.ConnectTimeout("service endpoint resolution/connection timed out", request=request) from exc


class HttpServiceHealthProbe:
    """Probe one replica over HTTP, mapping every transport error to UNKNOWN."""

    async def __call__(self, *, endpoint: str, path: str, timeout_s: float) -> ServiceProbeResult:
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
                    async with client.stream("GET", target) as response:
                        status = response.status_code
                        body = await _bounded_body(response)
        except TimeoutError:
            return probe_unreachable(f"TimeoutError: health probe exceeded total deadline of {timeout_s}s")
        except (httpx.HTTPError, OSError, ValueError) as exc:
            return probe_unreachable(f"{type(exc).__name__}: {exc}")
        return probe_from_response(status, body)


async def _bounded_body(response: httpx.Response) -> str:
    """Read at most :data:`MAX_HEALTH_BODY_BYTES` of one health response."""

    chunks: list[bytes] = []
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

    service_health_probe: ServiceHealthProbe = HttpServiceHealthProbe()

    async def probe_service_health_once(self) -> int:
        """Probe every registered replica of every service that declares a health path."""

        targets = [
            (service.id, policy)
            for service in await self._live_services()
            if (policy := self._policy_of(service)) is not None
        ]
        if not targets:
            return 0

        async def _probe_service(item: tuple[str, ServicePolicy]) -> int:
            service_id, policy = item
            with trace_span("eyvan.service_health", service=service_id):
                return await self._probe_one_service(service_id, policy)

        if len(targets) == 1:
            return await _probe_service(targets[0])
        return sum(
            await run_bounded(targets, _probe_service, concurrency=max(1, self.settings.service_health_concurrency))
        )

    async def reconcile_service_replicas_once(self) -> int:
        """Retire replicas whose host claim is provably gone, bounded by max_unavailable."""

        replaced = 0
        for service in await self._live_services():
            policy = self._policy_of(service)
            if policy is None:
                continue
            observations = await self._observe_replicas(service.id)
            observed = service_observation(policy, observations)
            verdicts = [v for v in plan_replica_lifecycle(policy, observations) if v.replace]
            if not verdicts:
                continue
            for verdict in verdicts[: max(1, policy.max_unavailable)]:
                if await self._replace_one_replica(service.id, verdict, observed) is None:
                    continue
                logger.info("replaced replica %s of service %s: %s", verdict.replica_id, service.id, verdict.reason)
                replaced += 1
        return replaced

    async def autoscale_services_once(self) -> int:
        """Resize every service with autoscaling enabled based on durable replica state."""

        scaled = 0
        for service in await self._live_services():
            policy = self._policy_of(service)
            if policy is None or not policy.autoscale:
                continue
            observations = await self._observe_replicas(service.id, with_placement=False)
            observed = service_observation(policy, observations)
            async with self._read_session() as session:
                newest = await session.list_service_decisions(service.id, limit=1)
            decision = plan_autoscale(policy, observed, now=utcnow(), last_decision=newest[0] if newest else None)
            if not decision.changes:
                logger.debug("service %s holds at %d replicas: %s", service.id, decision.to_replicas, decision.reason)
                continue
            committed = await self._commit_scale(
                service,
                from_replicas=decision.from_replicas,
                to_replicas=decision.to_replicas,
                reason=decision.reason,
                observed=observed,
            )
            if committed is not None:
                scaled += 1
        return scaled

    async def _live_services(self) -> list[WorkloadRecord]:
        workloads = await self._cached_pending_workloads()
        return [w for w in workloads if w.coordination_kind is CoordinationKind.SERVICE]

    def _policy_of(self, service: WorkloadRecord) -> ServicePolicy | None:
        try:
            return service_policy(service.spec.metadata)
        except InputError:
            logger.warning("service %s has a malformed policy; skipping", service.id, exc_info=True)
            return None

    async def _observe_replicas(self, service_id: str, *, with_placement: bool = True) -> list[ReplicaObservation]:
        async with self._read_session() as session:
            children = await session.list_child_workloads(service_id)
            health = {r.replica_id: r for r in await session.list_service_replica_health(service_id)}
            placement: dict[str, tuple[LeaseRecord | None, CellRecord | None]] = {}
            if with_placement:
                for child in children:
                    placement[child.id] = await self._placement_of(session, child)
        return [
            ReplicaObservation(
                replica=child,
                lease=placement.get(child.id, (None, None))[0],
                cell=placement.get(child.id, (None, None))[1],
                health=health.get(child.id),
            )
            for child in sorted(children, key=lambda child: child.id)
        ]

    @staticmethod
    async def _placement_of(
        transaction: RepositorySession,
        replica: WorkloadRecord,
    ) -> tuple[LeaseRecord | None, CellRecord | None]:
        if replica.lease_id is None:
            return None, None
        lease = await transaction.get_lease(replica.lease_id)
        if lease is None:
            return None, None
        return lease, await transaction.get_cell(lease.cell_id)

    async def _probe_one_service(self, service_id: str, policy: ServicePolicy) -> int:
        async with self._read_session() as session:
            children = await session.list_child_workloads(service_id)
            stored = {r.replica_id: r for r in await session.list_service_replica_health(service_id)}
        live = {child.id for child in children if child.state not in TERMINAL_WORKLOAD_STATES}
        await self._forget_retired_health(service_id, [key for key in stored if key not in live])
        if not policy.health_path:
            return 0
        planned = [
            _PlannedProbe(
                replica_id=child.id,
                generation=child.generation,
                endpoint=child.service_endpoint,
                authority_updated_at=child.updated_at,
            )
            for child in children
            if child.state not in TERMINAL_WORKLOAD_STATES and child.service_endpoint
        ]
        if not planned:
            return 0

        async def _probe(target: _PlannedProbe) -> tuple[_PlannedProbe, ServiceProbeResult]:
            return target, await self._probe_once(target, policy)

        results = await run_bounded(planned, _probe, concurrency=max(1, self.settings.service_health_concurrency))
        return await self._record_probes(service_id, results)

    async def _probe_once(self, target: _PlannedProbe, policy: ServicePolicy) -> ServiceProbeResult:
        try:
            async with asyncio.timeout(policy.health_timeout_s):
                return await self.service_health_probe(
                    endpoint=target.endpoint,
                    path=policy.health_path,
                    timeout_s=policy.health_timeout_s,
                )
        except Exception as exc:
            logger.debug("health probe of replica %s raised", target.replica_id, exc_info=True)
            return probe_unreachable(f"the health probe raised {type(exc).__name__}: {exc}")

    async def _record_probes(
        self,
        service_id: str,
        results: tp.Sequence[tuple[_PlannedProbe, ServiceProbeResult]],
    ) -> int:
        recorded = 0
        async with self.repository.transaction() as transaction:
            stored = {r.replica_id: r for r in await transaction.list_service_replica_health(service_id)}
            for target, result in results:
                replica = await transaction.get_workload(target.replica_id)
                if (
                    replica is None
                    or replica.parent_workload_id != service_id
                    or replica.generation != target.generation
                    or replica.state in TERMINAL_WORKLOAD_STATES
                    or replica.service_endpoint != target.endpoint
                    or replica.updated_at != target.authority_updated_at
                ):
                    continue
                await transaction.put_service_replica_health(
                    apply_probe(
                        stored.get(target.replica_id),
                        result,
                        service_id=service_id,
                        replica_id=target.replica_id,
                        replica_generation=target.generation,
                        endpoint=target.endpoint,
                        now=utcnow(),
                    )
                )
                recorded += 1
        return recorded

    async def _forget_retired_health(self, service_id: str, replica_ids: tp.Sequence[str]) -> None:
        if not replica_ids:
            return
        async with self.repository.transaction() as transaction:
            for replica_id in sorted(replica_ids):
                await transaction.delete_service_replica_health(service_id, replica_id)

    async def _replace_one_replica(
        self,
        service_id: str,
        verdict: ReplicaVerdict,
        observed: ServiceObservation,
    ) -> ServiceDecisionRecord | None:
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
        service: WorkloadRecord,
        *,
        from_replicas: int,
        to_replicas: int,
        reason: str,
        observed: ServiceObservation,
    ) -> ServiceDecisionRecord | None:
        try:
            decision = await self.service.scale_service(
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
        if decision is None:
            logger.info(
                "service %s was not resized from %d to %d: the observation was superseded",
                service.id,
                from_replicas,
                to_replicas,
            )
            return None
        logger.info("scaled service %s from %d to %d replicas: %s", service.id, from_replicas, to_replicas, reason)
        return decision


__all__ = (
    "MAX_HEALTH_BODY_BYTES",
    "HttpServiceHealthProbe",
    "_ControllerServices",
    "health_probe_url",
)
