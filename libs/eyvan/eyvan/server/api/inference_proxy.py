# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Prefix-cache, KV-pressure, and load-aware OpenAI/Anthropic reverse proxy.

Provides:
- :class:`_ConditionalGZipMiddleware`: wraps Starlette's ``GZipMiddleware`` so
  ``/inference/`` and ``text/event-stream`` responses stream unbuffered without
  gzip chunk coalescing.
- :class:`InferenceRouterRuntime`: per-deployment :class:`PrefixLocalityIndex`,
  real-time in-flight/TTFT tracking, pinned-IP anti-SSRF upstream proxy,
  pre-first-token automatic failover retry across ranked replicas, and
  scale-from-zero request hold + wake.
"""

from __future__ import annotations

import asyncio
import collections
import ipaddress
import itertools
import logging
import time
import typing as tp
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import urlsplit

import httpx
from fastapi import Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.middleware.gzip import GZipMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

from eyvan.domain.inference_router import (
    PrefixLocalityIndex,
    RankedReplica,
    ReplicaRoutingCandidate,
    RouterScoringWeights,
    compute_prefix_chunk_hashes,
    extract_canonical_prefix,
    rank_replicas,
)
from eyvan.records import (
    InferenceDeploymentRecord,
    InferenceDeploymentState,
    InferenceReplicaRecord,
    InferenceReplicaState,
    utcnow,
)
from eyvan.server.controller.services import _checked_probe_address, _PinnedHealthTransport

if tp.TYPE_CHECKING:
    from eyvan.server.service._control_plane.inference import InferenceRoutingSnapshot
    from eyvan.server.service.control_plane import ControlPlaneService

logger = logging.getLogger(__name__)

_RETRYABLE_UPSTREAM_STATUSES = frozenset({502, 503, 504})
_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "content-length",
        "content-encoding",
    }
)


class _ConditionalGZipMiddleware:
    """Bypass GZip compression for inference proxy and SSE streaming requests."""

    def __init__(self, app: ASGIApp, *, minimum_size: int = 1024, compresslevel: int = 9) -> None:
        self._raw_app = app
        self._gzip_app = GZipMiddleware(app, minimum_size=minimum_size, compresslevel=compresslevel)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            path = str(scope.get("path") or "")
            if path.startswith("/inference/"):
                await self._raw_app(scope, receive, send)
                return
            for key, value in scope.get("headers") or ():
                if key.lower() == b"accept" and b"text/event-stream" in value.lower():
                    await self._raw_app(scope, receive, send)
                    return
        await self._gzip_app(scope, receive, send)


def _format_error_response(
    *,
    status_code: int,
    message: str,
    api_format: str,
    error_type: str = "service_unavailable",
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    if api_format == "anthropic":
        body: dict[str, tp.Any] = {
            "type": "error",
            "error": {"type": error_type, "message": message},
        }
    else:
        body = {
            "error": {"message": message, "type": error_type, "code": error_type},
        }
    return JSONResponse(status_code=status_code, content=body, headers=headers)


def _endpoint_matches_pinned_cell(
    endpoint_url: str,
    *,
    cell_head_ip: str | None,
    allow_loopback: bool,
) -> bool:
    parsed = urlsplit(endpoint_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    host = parsed.hostname
    if allow_loopback:
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return cell_head_ip is not None and host == cell_head_ip
    try:
        normalized = _checked_probe_address(str(ip))
    except ValueError:
        return False
    if cell_head_ip:
        try:
            expected = _checked_probe_address(cell_head_ip)
        except ValueError:
            return False
        return normalized == expected
    return True


_KeyT = tp.TypeVar("_KeyT")
_ValT = tp.TypeVar("_ValT")


def _lru_put(
    mapping: collections.OrderedDict[_KeyT, _ValT],
    key: _KeyT,
    value: _ValT,
    max_entries: int,
) -> None:
    mapping[key] = value
    mapping.move_to_end(key)
    while len(mapping) > max_entries:
        mapping.popitem(last=False)


@dataclass(frozen=True, slots=True)
class _CachedRoutingSnapshot:
    snapshot: InferenceRoutingSnapshot
    expires_at: float
    deployment_updated_at: datetime
    deployment_state: InferenceDeploymentState
    deployment_revision: int
    deployment_desired_replicas: int
    deployment_api_key_sha256: str


@dataclass(frozen=True, slots=True)
class _CachedOpenedKey:
    api_key: str
    api_key_sha256: str
    expires_at: float


class InferenceRouterRuntime:
    """In-process smart router, prefix-locality tracker, and streaming reverse proxy."""

    def __init__(
        self,
        service: ControlPlaneService,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        allow_loopback_upstreams: bool = False,
        wake_poll_interval_s: float = 0.5,
        snapshot_cache_ttl_s: float = 1.5,
        snapshot_cache_max_entries: int = 256,
        key_cache_ttl_s: float = 30.0,
        key_cache_max_entries: int = 256,
        touch_debounce_s: float = 30.0,
        max_tracked_deployments: int = 256,
        max_tracked_replicas: int = 4096,
        clock: tp.Callable[[], float] = time.monotonic,
    ) -> None:
        if snapshot_cache_ttl_s < 0:
            raise ValueError("snapshot_cache_ttl_s must be non-negative")
        if key_cache_ttl_s < 0:
            raise ValueError("key_cache_ttl_s must be non-negative")
        if touch_debounce_s < 0:
            raise ValueError("touch_debounce_s must be non-negative")
        if snapshot_cache_max_entries < 1 or key_cache_max_entries < 1:
            raise ValueError("cache max entries must be positive")
        if max_tracked_deployments < 1 or max_tracked_replicas < 1:
            raise ValueError("max tracked deployment/replica limits must be positive")

        self._service = service
        self._custom_transport = transport
        self._allow_loopback_upstreams = allow_loopback_upstreams or (transport is not None)
        self._wake_poll_interval_s = max(0.01, wake_poll_interval_s)
        self._snapshot_cache_ttl_s = float(snapshot_cache_ttl_s)
        self._snapshot_cache_max_entries = int(snapshot_cache_max_entries)
        self._key_cache_ttl_s = float(key_cache_ttl_s)
        self._key_cache_max_entries = int(key_cache_max_entries)
        self._touch_debounce_s = float(touch_debounce_s)
        self._max_tracked_deployments = int(max_tracked_deployments)
        self._max_tracked_replicas = int(max_tracked_replicas)
        self._clock = clock

        self._prefix_indices: collections.OrderedDict[str, PrefixLocalityIndex] = collections.OrderedDict()
        self._snapshot_cache: collections.OrderedDict[str, _CachedRoutingSnapshot] = collections.OrderedDict()
        self._opened_key_cache: collections.OrderedDict[str, _CachedOpenedKey] = collections.OrderedDict()
        self._deployment_replicas: collections.OrderedDict[str, set[str]] = collections.OrderedDict()
        self._touch_last_flushed: collections.OrderedDict[str, float] = collections.OrderedDict()
        self._touch_pending: collections.OrderedDict[str, datetime] = collections.OrderedDict()
        self._router_inflight: dict[str, int] = {}
        self._router_ttft_ms: collections.OrderedDict[str, float] = collections.OrderedDict()
        self._invalidation_epoch = 0
        self._request_seq = itertools.count(1)
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            if self._custom_transport is not None:
                transport: httpx.AsyncBaseTransport = self._custom_transport
            elif self._allow_loopback_upstreams:
                transport = httpx.AsyncHTTPTransport(trust_env=False)
            else:
                transport = _PinnedHealthTransport(trust_env=False)
            self._client = httpx.AsyncClient(
                transport=transport,
                follow_redirects=False,
                trust_env=False,
                limits=httpx.Limits(max_connections=256, max_keepalive_connections=64),
            )
        return self._client

    async def flush_pending_touches(self) -> int:
        """Persist all debounced ``last_request_at`` timestamps accumulated in memory."""

        pending = list(self._touch_pending.items())
        self._touch_pending.clear()
        flushed = 0
        now_mono = self._clock()
        for deployment_id, timestamp in pending:
            epoch = self._invalidation_epoch
            try:
                await self._service.touch_inference_deployment_request(deployment_id, now=timestamp)
            except Exception:
                logger.debug("debounced touch_inference_deployment_request failed for %s", deployment_id, exc_info=True)
            else:
                if self._invalidation_epoch == epoch:
                    _lru_put(self._touch_last_flushed, deployment_id, now_mono, self._max_tracked_deployments)
                flushed += 1
        return flushed

    async def close(self) -> None:
        try:
            await self.flush_pending_touches()
        finally:
            self._invalidation_epoch += 1
            self._snapshot_cache.clear()
            self._opened_key_cache.clear()
            self._prefix_indices.clear()
            self._deployment_replicas.clear()
            self._touch_last_flushed.clear()
            self._touch_pending.clear()
            self._router_ttft_ms.clear()
            if self._client is not None:
                await self._client.aclose()
                self._client = None

    def _index_for(self, deployment: InferenceDeploymentRecord) -> PrefixLocalityIndex:
        idx = self._prefix_indices.get(deployment.id)
        rp = deployment.router_policy
        if idx is None or idx.ttl_s != float(rp.prefix_ttl_s) or idx.max_entries != rp.prefix_max_entries:
            idx = PrefixLocalityIndex(ttl_s=float(rp.prefix_ttl_s), max_entries=rp.prefix_max_entries)
        _lru_put(self._prefix_indices, deployment.id, idx, self._max_tracked_deployments)
        return idx

    def invalidate_replica(self, deployment_id: str, replica_id: str) -> None:
        """Evict prefix-tree entries, telemetry, and cached routing snapshot for a draining/retiring replica."""

        self._invalidation_epoch += 1
        idx = self._prefix_indices.get(deployment_id)
        if idx is not None:
            idx.invalidate_replica(replica_id)
        self._router_ttft_ms.pop(replica_id, None)
        self._snapshot_cache.pop(deployment_id, None)
        tracked = self._deployment_replicas.get(deployment_id)
        if tracked is not None:
            tracked.discard(replica_id)

    def invalidate_deployment(self, deployment_id: str) -> None:
        """Evict every cached snapshot, opened key, prefix index, and pending touch for a deployment."""

        self._invalidation_epoch += 1
        self._prefix_indices.pop(deployment_id, None)
        self._snapshot_cache.pop(deployment_id, None)
        self._opened_key_cache.pop(deployment_id, None)
        self._touch_last_flushed.pop(deployment_id, None)
        self._touch_pending.pop(deployment_id, None)
        tracked = self._deployment_replicas.pop(deployment_id, None)
        if tracked:
            for replica_id in tracked:
                self._router_ttft_ms.pop(replica_id, None)

    def _record_ttft(self, replica_id: str, ttft_ms: float) -> None:
        prev = self._router_ttft_ms.get(replica_id)
        updated = ttft_ms if prev is None else (0.3 * ttft_ms + 0.7 * prev)
        _lru_put(self._router_ttft_ms, replica_id, updated, self._max_tracked_replicas)

    def _record_completed_route(
        self,
        deployment: InferenceDeploymentRecord,
        replica_id: str,
        *,
        ttft_ms: float,
        chunk_hashes: tuple[bytes, ...],
    ) -> None:
        """Record TTFT and prefix locality only while deployment/replica remain tracked."""

        tracked = self._deployment_replicas.get(deployment.id)
        if tracked is None or replica_id not in tracked:
            return
        self._record_ttft(replica_id, ttft_ms)
        if chunk_hashes:
            self._index_for(deployment).record_route(chunk_hashes, replica_id, now=self._clock())

    @staticmethod
    def _has_routable_replica(replicas: tp.Sequence[InferenceReplicaRecord]) -> bool:
        return any(
            r.state in {InferenceReplicaState.READY, InferenceReplicaState.PREEMPTION_WARN} and r.endpoint_url
            for r in replicas
        )

    async def _get_routing_snapshot(
        self,
        deployment: InferenceDeploymentRecord,
        *,
        bypass_cache: bool = False,
    ) -> InferenceRoutingSnapshot | None:
        now_mono = self._clock()
        if not bypass_cache and self._snapshot_cache_ttl_s > 0:
            cached = self._snapshot_cache.get(deployment.id)
            if cached is not None:
                if (
                    now_mono < cached.expires_at
                    and cached.deployment_updated_at == deployment.updated_at
                    and cached.deployment_state is deployment.state
                    and cached.deployment_revision == deployment.revision
                    and cached.deployment_desired_replicas == deployment.desired_replicas
                    and cached.deployment_api_key_sha256 == deployment.api_key_sha256
                ):
                    self._snapshot_cache.move_to_end(deployment.id)
                    return cached.snapshot
                self._snapshot_cache.pop(deployment.id, None)

        epoch = self._invalidation_epoch
        snapshot = await self._service.get_inference_routing_snapshot(deployment.id)
        if snapshot is None:
            self.invalidate_deployment(deployment.id)
            return None
        if self._invalidation_epoch != epoch:
            # An invalidation ran while this DB read was suspended; return the
            # snapshot without populating caches or re-tracking evicted replicas.
            return snapshot

        replica_ids = {r.replica_id for r in snapshot.replicas}
        existing_tracked = self._deployment_replicas.get(deployment.id)
        if existing_tracked is not None:
            stale_replicas = existing_tracked - replica_ids
            for stale_id in stale_replicas:
                self._router_ttft_ms.pop(stale_id, None)
        self._deployment_replicas[deployment.id] = replica_ids
        self._deployment_replicas.move_to_end(deployment.id)
        while len(self._deployment_replicas) > self._max_tracked_deployments:
            _evicted_dep_id, evicted_replicas = self._deployment_replicas.popitem(last=False)
            for evicted_replica_id in evicted_replicas:
                self._router_ttft_ms.pop(evicted_replica_id, None)

        # Only cache snapshots with at least one routable replica so cold-start
        # and scale-from-zero transitions never serve a stale empty replica list.
        if self._snapshot_cache_ttl_s > 0 and self._has_routable_replica(snapshot.replicas):
            snap_dep = snapshot.deployment
            _lru_put(
                self._snapshot_cache,
                deployment.id,
                _CachedRoutingSnapshot(
                    snapshot=snapshot,
                    expires_at=now_mono + self._snapshot_cache_ttl_s,
                    deployment_updated_at=snap_dep.updated_at,
                    deployment_state=snap_dep.state,
                    deployment_revision=snap_dep.revision,
                    deployment_desired_replicas=snap_dep.desired_replicas,
                    deployment_api_key_sha256=snap_dep.api_key_sha256,
                ),
                self._snapshot_cache_max_entries,
            )
        return snapshot

    async def _get_upstream_api_key(self, deployment: InferenceDeploymentRecord) -> str:
        now_mono = self._clock()
        if self._key_cache_ttl_s > 0:
            cached = self._opened_key_cache.get(deployment.id)
            if cached is not None:
                if now_mono < cached.expires_at and cached.api_key_sha256 == deployment.api_key_sha256:
                    self._opened_key_cache.move_to_end(deployment.id)
                    return cached.api_key
                self._opened_key_cache.pop(deployment.id, None)

        epoch = self._invalidation_epoch
        api_key = await self._service.open_inference_deployment_key_internal(deployment.id)
        if self._key_cache_ttl_s > 0 and self._invalidation_epoch == epoch:
            _lru_put(
                self._opened_key_cache,
                deployment.id,
                _CachedOpenedKey(
                    api_key=api_key,
                    api_key_sha256=deployment.api_key_sha256,
                    expires_at=now_mono + self._key_cache_ttl_s,
                ),
                self._key_cache_max_entries,
            )
        return api_key

    async def _maybe_touch_deployment(self, deployment: InferenceDeploymentRecord) -> None:
        now_utc = utcnow()
        if self._touch_debounce_s <= 0:
            try:
                await self._service.touch_inference_deployment_request(deployment.id, now=now_utc)
            except Exception:
                logger.debug("touch_inference_deployment_request failed", exc_info=True)
            return

        now_mono = self._clock()
        last = self._touch_last_flushed.get(deployment.id)
        if last is None:
            if (
                deployment.last_request_at is not None
                and (now_utc - deployment.last_request_at).total_seconds() < self._touch_debounce_s
            ):
                _lru_put(self._touch_last_flushed, deployment.id, now_mono, self._max_tracked_deployments)
                _lru_put(self._touch_pending, deployment.id, now_utc, self._max_tracked_deployments)
                return
        elif now_mono - last < self._touch_debounce_s:
            _lru_put(self._touch_pending, deployment.id, now_utc, self._max_tracked_deployments)
            return

        self._touch_pending.pop(deployment.id, None)
        _lru_put(self._touch_last_flushed, deployment.id, now_mono, self._max_tracked_deployments)
        try:
            await self._service.touch_inference_deployment_request(deployment.id, now=now_utc)
        except Exception:
            logger.debug("touch_inference_deployment_request failed", exc_info=True)

    def _rank_candidates(
        self,
        *,
        deployment: InferenceDeploymentRecord,
        replicas: tp.Sequence[InferenceReplicaRecord],
        cell_head_ips: dict[str, str],
        chunk_hashes: tuple[bytes, ...],
        now_monotonic: float,
    ) -> list[RankedReplica]:
        candidates: list[ReplicaRoutingCandidate] = []
        default_cap = deployment.engine_spec.max_num_seqs or 32
        for replica in replicas:
            if replica.state not in {InferenceReplicaState.READY, InferenceReplicaState.PREEMPTION_WARN}:
                continue
            if not replica.endpoint_url:
                continue
            cell_ip = cell_head_ips.get(replica.cell_id) if replica.cell_id else None
            if not _endpoint_matches_pinned_cell(
                replica.endpoint_url,
                cell_head_ip=cell_ip,
                allow_loopback=self._allow_loopback_upstreams,
            ):
                logger.warning(
                    "skipping replica %s endpoint %s that does not match leased cell IP %s",
                    replica.replica_id,
                    replica.endpoint_url,
                    cell_ip,
                )
                continue
            tel = replica.telemetry
            ttft = self._router_ttft_ms.get(replica.replica_id)
            if ttft is None:
                ttft = tel.ttft_ms_ewma
            candidates.append(
                ReplicaRoutingCandidate(
                    replica_id=replica.replica_id,
                    endpoint_url=replica.endpoint_url,
                    is_preemption_warn=replica.state is InferenceReplicaState.PREEMPTION_WARN,
                    running_requests=tel.running_requests,
                    waiting_requests=tel.waiting_requests,
                    router_inflight=self._router_inflight.get(replica.replica_id, 0),
                    capacity_seqs=tel.max_generation_slots or default_cap,
                    kv_cache_utilization=tel.kv_cache_utilization,
                    ttft_ms_ewma=ttft,
                )
            )
        if not candidates:
            return []

        idx = self._index_for(deployment)
        prefix_hits = idx.match_fractions(
            chunk_hashes,
            [c.replica_id for c in candidates],
            now=now_monotonic,
        )
        rp = deployment.router_policy
        weights = RouterScoringWeights(
            weight_prefix_hit=rp.weight_prefix_hit,
            weight_load=rp.weight_load,
            weight_kv_pressure=rp.weight_kv_pressure,
            weight_ttft=rp.weight_ttft,
            kv_soft_limit=rp.kv_soft_limit,
            preemption_warn_penalty=rp.preemption_warn_penalty,
        )
        return rank_replicas(
            candidates,
            prefix_hits=prefix_hits,
            weights=weights,
            tie_break_seed=next(self._request_seq),
        )

    async def _ensure_awake_snapshot(
        self, deployment: InferenceDeploymentRecord
    ) -> tuple[InferenceDeploymentRecord, tuple[InferenceReplicaRecord, ...], dict[str, str]] | None:
        snapshot = await self._get_routing_snapshot(deployment)
        if snapshot is None:
            return None
        dep = snapshot.deployment
        if self._has_routable_replica(snapshot.replicas):
            return dep, snapshot.replicas, snapshot.cell_head_ips

        if dep.state is InferenceDeploymentState.SCALED_TO_ZERO or dep.desired_replicas == 0:
            self._snapshot_cache.pop(dep.id, None)
            dep = await self._service.wake_inference_deployment_from_zero(dep.id)
            deadline = self._clock() + float(dep.autoscale_policy.cold_start_hold_timeout_s)
            while self._clock() < deadline:
                await asyncio.sleep(self._wake_poll_interval_s)
                snap2 = await self._get_routing_snapshot(dep, bypass_cache=True)
                if snap2 is None:
                    return None
                if self._has_routable_replica(snap2.replicas):
                    return snap2.deployment, snap2.replicas, snap2.cell_head_ips
        return dep, snapshot.replicas, snapshot.cell_head_ips

    async def route_and_proxy(
        self,
        request: Request,
        *,
        deployment: InferenceDeploymentRecord,
        upstream_path: str,
        api_format: str,
        body_bytes: bytes,
        body_json: dict[str, tp.Any] | None,
    ) -> Response:
        """Select optimal replica, forward OpenAI/Anthropic request, and stream response."""

        awake = await self._ensure_awake_snapshot(deployment)
        if awake is None:
            return _format_error_response(
                status_code=404,
                message=f"inference deployment {deployment.slug!r} is no longer available",
                api_format=api_format,
                error_type="not_found_error",
            )
        dep, replicas, cell_head_ips = awake

        await self._maybe_touch_deployment(dep)

        canonical_prefix = extract_canonical_prefix(body_json) if body_json else ""
        chunk_hashes = compute_prefix_chunk_hashes(
            canonical_prefix,
            chunk_chars=dep.router_policy.prefix_chunk_chars,
        )
        now_mono = self._clock()
        ranked = self._rank_candidates(
            deployment=dep,
            replicas=replicas,
            cell_head_ips=cell_head_ips,
            chunk_hashes=chunk_hashes,
            now_monotonic=now_mono,
        )
        if not ranked:
            return _format_error_response(
                status_code=503,
                message=f"no ready replicas are currently serving deployment {dep.slug!r}; warming up or scaling",
                api_format=api_format,
                error_type="service_unavailable",
                headers={"Retry-After": "5"},
            )

        upstream_api_key = await self._get_upstream_api_key(dep)
        forward_headers = self._build_upstream_headers(
            request=request,
            upstream_api_key=upstream_api_key,
            api_format=api_format,
        )
        wants_stream = bool(body_json and body_json.get("stream") is True)
        max_attempts = min(len(ranked), 1 + dep.router_policy.max_connect_retries)
        client = self._get_client()
        timeout = httpx.Timeout(
            connect=10.0,
            read=float(dep.router_policy.request_timeout_s),
            write=30.0,
            pool=10.0,
        )

        last_error_detail = "upstream replica unavailable"
        for attempt_idx in range(max_attempts):
            chosen = ranked[attempt_idx]
            target_url = f"{chosen.endpoint_url.rstrip('/')}/{upstream_path.lstrip('/')}"
            self._router_inflight[chosen.replica_id] = self._router_inflight.get(chosen.replica_id, 0) + 1
            started = time.monotonic()
            stream_ctx: tp.Any = None
            upstream_resp: httpx.Response | None = None
            released = False

            def _release(rid: str = chosen.replica_id) -> None:
                nonlocal released
                if not released:
                    released = True
                    cur = self._router_inflight.get(rid, 0)
                    if cur <= 1:
                        self._router_inflight.pop(rid, None)
                    else:
                        self._router_inflight[rid] = cur - 1

            try:
                stream_ctx = client.stream(
                    request.method,
                    target_url,
                    headers=forward_headers,
                    content=body_bytes,
                    timeout=timeout,
                )
                upstream_resp = await stream_ctx.__aenter__()
                if upstream_resp.status_code in _RETRYABLE_UPSTREAM_STATUSES and attempt_idx + 1 < max_attempts:
                    last_error_detail = f"replica {chosen.replica_id} returned HTTP {upstream_resp.status_code}"
                    await stream_ctx.__aexit__(None, None, None)
                    _release()
                    continue

                resp_headers = self._build_client_headers(
                    upstream_resp=upstream_resp,
                    deployment=dep,
                    chosen=chosen,
                    streaming=wants_stream,
                )
                is_sse = wants_stream or "text/event-stream" in upstream_resp.headers.get("content-type", "").lower()

                if is_sse and 200 <= upstream_resp.status_code < 300:
                    # Pull the first chunk BEFORE returning StreamingResponse so pre-first-token
                    # transport errors can still fail over cleanly to the next-ranked replica!
                    byte_iter = upstream_resp.aiter_bytes()
                    try:
                        first_chunk = await byte_iter.__anext__()
                    except StopAsyncIteration:
                        first_chunk = b""
                    ttft_ms = (time.monotonic() - started) * 1000.0
                    self._record_completed_route(
                        dep,
                        chosen.replica_id,
                        ttft_ms=ttft_ms,
                        chunk_hashes=chunk_hashes,
                    )

                    async def _stream_generator(
                        first: bytes = first_chunk,
                        iterator: tp.AsyncIterator[bytes] = byte_iter,
                        ctx: tp.Any = stream_ctx,
                        release_fn: tp.Callable[[], None] = _release,
                    ) -> tp.AsyncIterator[bytes]:
                        try:
                            if first:
                                yield first
                            async for chunk in iterator:
                                if chunk:
                                    yield chunk
                        finally:
                            try:
                                await ctx.__aexit__(None, None, None)
                            finally:
                                release_fn()

                    return StreamingResponse(
                        _stream_generator(),
                        status_code=upstream_resp.status_code,
                        media_type=upstream_resp.headers.get("content-type", "text/event-stream"),
                        headers=resp_headers,
                    )

                # Non-streaming response (or non-2xx error body).
                payload = await upstream_resp.aread()
                status_code = upstream_resp.status_code
                media_type = upstream_resp.headers.get("content-type", "application/json")
                await stream_ctx.__aexit__(None, None, None)
                _release()

                if 200 <= status_code < 300:
                    ttft_ms = (time.monotonic() - started) * 1000.0
                    self._record_completed_route(
                        dep,
                        chosen.replica_id,
                        ttft_ms=ttft_ms,
                        chunk_hashes=chunk_hashes,
                    )

                return Response(
                    content=payload,
                    status_code=status_code,
                    media_type=media_type,
                    headers=resp_headers,
                )
            except (
                httpx.ConnectError,
                httpx.ConnectTimeout,
                httpx.ReadTimeout,
                httpx.RemoteProtocolError,
                OSError,
            ) as exc:
                last_error_detail = f"replica {chosen.replica_id} failed: {type(exc).__name__}: {exc}"
                if stream_ctx is not None:
                    try:
                        await stream_ctx.__aexit__(type(exc), exc, exc.__traceback__)
                    except Exception:
                        pass
                _release()
                if attempt_idx + 1 < max_attempts:
                    continue
                break
            except BaseException:
                if stream_ctx is not None:
                    try:
                        await stream_ctx.__aexit__(None, None, None)
                    except Exception:
                        pass
                _release()
                raise

        self._snapshot_cache.pop(dep.id, None)
        return _format_error_response(
            status_code=503,
            message=f"all candidate replicas failed for deployment {dep.slug!r}: {last_error_detail}",
            api_format=api_format,
            error_type="service_unavailable",
            headers={"Retry-After": "2"},
        )

    @staticmethod
    def _build_upstream_headers(
        *,
        request: Request,
        upstream_api_key: str,
        api_format: str,
    ) -> dict[str, str]:
        headers: dict[str, str] = {
            "Content-Type": request.headers.get("content-type", "application/json"),
            "Authorization": f"Bearer {upstream_api_key}",
        }
        if api_format == "anthropic":
            headers["x-api-key"] = upstream_api_key
            anthropic_ver = request.headers.get("anthropic-version")
            if anthropic_ver:
                headers["anthropic-version"] = anthropic_ver
            anthropic_beta = request.headers.get("anthropic-beta")
            if anthropic_beta:
                headers["anthropic-beta"] = anthropic_beta
        accept = request.headers.get("accept")
        if accept:
            headers["Accept"] = accept
        return headers

    @staticmethod
    def _build_client_headers(
        *,
        upstream_resp: httpx.Response,
        deployment: InferenceDeploymentRecord,
        chosen: RankedReplica,
        streaming: bool,
    ) -> dict[str, str]:
        headers: dict[str, str] = {}
        for k, v in upstream_resp.headers.items():
            if k.lower() not in _HOP_BY_HOP_HEADERS and k.lower() != "content-type":
                headers[k] = v
        headers["X-Eyvan-Deployment-Id"] = deployment.id
        headers["X-Eyvan-Deployment-Slug"] = deployment.slug
        headers["X-Eyvan-Replica-Id"] = chosen.replica_id
        headers["X-Eyvan-Prefix-Hit"] = f"{chosen.prefix_hit_fraction:.2f}"
        if streaming:
            headers["Cache-Control"] = "no-cache, no-transform"
            headers["X-Accel-Buffering"] = "no"
        return headers
