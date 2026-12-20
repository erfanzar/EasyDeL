# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Prefix-cache, KV-pressure, and load-aware OpenAI/Anthropic reverse proxy."""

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
from eyvan.identity.inference_keys import verify_inference_api_key_digest
from eyvan.records import (
    InferenceDeploymentRecord,
    InferenceReplicaState,
    utcnow,
)
from eyvan.server.service.errors import NotFoundError

if tp.TYPE_CHECKING:
    import httpx

    from eyvan.server.service._control_plane.inference import InferenceRoutingSnapshot
    from eyvan.server.service.control_plane import ControlPlaneService

logger = logging.getLogger(__name__)

_RETRYABLE_STATUSES = frozenset({502, 503, 504})
_HOP_BY_HOP = frozenset(
    "connection keep-alive proxy-authenticate proxy-authorization te trailers transfer-encoding upgrade "
    "content-length content-encoding content-type".split()
)


class _ConditionalGZipMiddleware:
    """Bypass GZip compression for inference proxy, SSE, and non-gzip-accepting requests."""

    def __init__(self, app: ASGIApp, *, minimum_size: int = 1024, compresslevel: int = 9) -> None:
        self._raw_app = app
        self._gzip_app = GZipMiddleware(app, minimum_size=minimum_size, compresslevel=compresslevel)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            path = scope.get("path") or ""
            if isinstance(path, str) and path.startswith("/inference/"):
                await self._raw_app(scope, receive, send)
                return
            wants_gzip = False
            for k, v in scope.get("headers") or ():
                lk = k.lower()
                if lk == b"accept" and b"text/event-stream" in v.lower():
                    await self._raw_app(scope, receive, send)
                    return
                if lk == b"accept-encoding" and b"gzip" in v.lower():
                    wants_gzip = True
            if not wants_gzip:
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
    body: dict[str, tp.Any] = (
        {"type": "error", "error": {"type": error_type, "message": message}}
        if api_format == "anthropic"
        else {"error": {"message": message, "type": error_type, "code": error_type}}
    )
    return JSONResponse(status_code=status_code, content=body, headers=headers)


def _endpoint_matches_pinned_cell(endpoint_url: str, *, cell_head_ip: str | None, allow_loopback: bool) -> bool:
    parsed = urlsplit(endpoint_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    if allow_loopback:
        return True
    try:
        ip = ipaddress.ip_address(parsed.hostname)
    except ValueError:
        return cell_head_ip is not None and parsed.hostname == cell_head_ip
    from eyvan.server.controller.services import _checked_probe_address

    try:
        normalized = _checked_probe_address(str(ip))
        return not cell_head_ip or normalized == _checked_probe_address(cell_head_ip)
    except ValueError:
        return False


_K = tp.TypeVar("_K")
_V = tp.TypeVar("_V")


def _lru_put(mapping: collections.OrderedDict[_K, _V], key: _K, value: _V, max_entries: int) -> None:
    mapping[key] = value
    mapping.move_to_end(key)
    while len(mapping) > max_entries:
        mapping.popitem(last=False)


def _dep_fingerprint(dep: InferenceDeploymentRecord) -> tuple[tp.Any, ...]:
    return (dep.updated_at, dep.state, dep.revision, dep.desired_replicas, dep.api_key_sha256)


@dataclass(frozen=True, slots=True)
class _CachedSnap:
    snapshot: InferenceRoutingSnapshot
    expires_at: float
    fingerprint: tuple[tp.Any, ...]


@dataclass(frozen=True, slots=True)
class _CachedKey:
    api_key: str
    sha256: str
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
        if min(snapshot_cache_ttl_s, key_cache_ttl_s, touch_debounce_s) < 0:
            raise ValueError("cache TTL and debounce settings must be non-negative")
        if min(snapshot_cache_max_entries, key_cache_max_entries, max_tracked_deployments, max_tracked_replicas) < 1:
            raise ValueError("cache and tracking limits must be positive")
        self._service, self._custom_transport = service, transport
        self._allow_loopback = allow_loopback_upstreams or (transport is not None)
        self._wake_poll_s = max(0.01, wake_poll_interval_s)
        self._snap_ttl, self._snap_max = float(snapshot_cache_ttl_s), int(snapshot_cache_max_entries)
        self._key_ttl, self._key_max = float(key_cache_ttl_s), int(key_cache_max_entries)
        self._touch_debounce_s = float(touch_debounce_s)
        self._max_deps, self._max_reps = int(max_tracked_deployments), int(max_tracked_replicas)
        self._clock = clock

        self._prefix_indices: collections.OrderedDict[str, PrefixLocalityIndex] = collections.OrderedDict()
        self._snapshot_cache: collections.OrderedDict[str, _CachedSnap] = collections.OrderedDict()
        self._opened_key_cache: collections.OrderedDict[str, _CachedKey] = collections.OrderedDict()
        self._deployment_replicas: collections.OrderedDict[str, set[str]] = collections.OrderedDict()
        self._touch_last_flushed: collections.OrderedDict[str, float] = collections.OrderedDict()
        self._touch_pending: collections.OrderedDict[str, datetime] = collections.OrderedDict()
        self._router_inflight: dict[str, int] = {}
        self._router_ttft_ms: collections.OrderedDict[str, float] = collections.OrderedDict()
        self._dep_caches: tuple[collections.OrderedDict[str, tp.Any], ...] = (
            self._prefix_indices,
            self._snapshot_cache,
            self._opened_key_cache,
            self._touch_last_flushed,
            self._touch_pending,
        )
        self._invalidation_epoch = 0
        self._request_seq = itertools.count(1)
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            import httpx as _httpx

            if self._custom_transport is not None:
                tr: _httpx.AsyncBaseTransport = self._custom_transport
            elif self._allow_loopback:
                tr = _httpx.AsyncHTTPTransport(trust_env=False)
            else:
                from eyvan.server.controller.services import _PinnedHealthTransport

                tr = _PinnedHealthTransport(trust_env=False)
            self._client = _httpx.AsyncClient(
                transport=tr,
                follow_redirects=False,
                trust_env=False,
                limits=_httpx.Limits(max_connections=256, max_keepalive_connections=64),
            )
        return self._client

    async def flush_pending_touches(self) -> int:
        """Persist all debounced ``last_request_at`` timestamps accumulated in memory."""
        pending = list(self._touch_pending.items())
        self._touch_pending.clear()
        flushed, now_mono = 0, self._clock()
        for dep_id, ts in pending:
            epoch = self._invalidation_epoch
            try:
                await self._service.touch_inference_deployment_request(dep_id, now=ts)
            except Exception:
                logger.debug("debounced touch_inference_deployment_request failed for %s", dep_id, exc_info=True)
            else:
                if self._invalidation_epoch == epoch:
                    _lru_put(self._touch_last_flushed, dep_id, now_mono, self._max_deps)
                flushed += 1
        return flushed

    async def close(self) -> None:
        try:
            await self.flush_pending_touches()
        finally:
            self._invalidation_epoch += 1
            for store in (*self._dep_caches, self._deployment_replicas, self._router_ttft_ms):
                store.clear()
            if self._client is not None:
                await self._client.aclose()
                self._client = None

    def _index_for(self, dep: InferenceDeploymentRecord) -> PrefixLocalityIndex:
        idx, rp = self._prefix_indices.get(dep.id), dep.router_policy
        if idx is None or idx.ttl_s != float(rp.prefix_ttl_s) or idx.max_entries != rp.prefix_max_entries:
            idx = PrefixLocalityIndex(ttl_s=float(rp.prefix_ttl_s), max_entries=rp.prefix_max_entries)
        _lru_put(self._prefix_indices, dep.id, idx, self._max_deps)
        return idx

    def invalidate_replica(self, deployment_id: str, replica_id: str) -> None:
        """Evict prefix-tree entries, telemetry, and cached routing snapshot for a draining/retiring replica."""
        self._invalidation_epoch += 1
        if (idx := self._prefix_indices.get(deployment_id)) is not None:
            idx.invalidate_replica(replica_id)
        self._router_ttft_ms.pop(replica_id, None)
        self._snapshot_cache.pop(deployment_id, None)
        if (tracked := self._deployment_replicas.get(deployment_id)) is not None:
            tracked.discard(replica_id)

    def invalidate_deployment(self, deployment_id: str) -> None:
        """Evict every cached snapshot, opened key, prefix index, and pending touch for a deployment."""
        self._invalidation_epoch += 1
        for store in self._dep_caches:
            store.pop(deployment_id, None)
        for rid in self._deployment_replicas.pop(deployment_id, ()):
            self._router_ttft_ms.pop(rid, None)

    def _record_ttft(self, replica_id: str, ttft_ms: float) -> None:
        prev = self._router_ttft_ms.get(replica_id)
        _lru_put(
            self._router_ttft_ms, replica_id, ttft_ms if prev is None else (0.3 * ttft_ms + 0.7 * prev), self._max_reps
        )

    def _record_completed_route(
        self, dep: InferenceDeploymentRecord, replica_id: str, *, ttft_ms: float, chunk_hashes: tuple[bytes, ...]
    ) -> None:
        tracked = self._deployment_replicas.get(dep.id)
        if tracked is None or replica_id not in tracked:
            return
        self._record_ttft(replica_id, ttft_ms)
        if chunk_hashes:
            self._index_for(dep).record_route(chunk_hashes, replica_id, now=self._clock())

    def _release_inflight(self, replica_id: str) -> None:
        cur = self._router_inflight.get(replica_id, 0)
        if cur <= 1:
            self._router_inflight.pop(replica_id, None)
        else:
            self._router_inflight[replica_id] = cur - 1

    def _ttl_get(
        self, cache: collections.OrderedDict[str, tp.Any], key: str, now: float, ok: tp.Callable[[tp.Any], bool]
    ) -> tp.Any:
        if (entry := cache.get(key)) is not None:
            if now < entry.expires_at and ok(entry):
                cache.move_to_end(key)
                return entry
            cache.pop(key, None)
        return None

    async def _get_routing_snapshot(
        self, dep: InferenceDeploymentRecord, *, bypass_cache: bool = False
    ) -> InferenceRoutingSnapshot | None:
        now = self._clock()
        if not bypass_cache and self._snap_ttl > 0:
            fp = _dep_fingerprint(dep)
            if (cached := self._ttl_get(self._snapshot_cache, dep.id, now, lambda c: c.fingerprint == fp)) is not None:
                if not cached.snapshot.routable_for(dep):
                    return None
                return cached.snapshot

        epoch = self._invalidation_epoch
        snap = await self._service.get_inference_routing_snapshot(dep.id)
        if snap is None or not snap.routable_for(dep):
            self.invalidate_deployment(dep.id)
            return None
        if self._invalidation_epoch != epoch:
            # A different deployment may have drained. Read once more, but never
            # repopulate caches from a fetch that raced invalidation.
            fresh = await self._service.get_inference_routing_snapshot(dep.id)
            return fresh if fresh is not None and fresh.routable_for(dep) else None

        rids = {r.replica_id for r in snap.replicas}
        for stale in (self._deployment_replicas.get(dep.id) or set()) - rids:
            self._router_ttft_ms.pop(stale, None)
        self._deployment_replicas[dep.id] = rids
        self._deployment_replicas.move_to_end(dep.id)
        while len(self._deployment_replicas) > self._max_deps:
            _, evicted = self._deployment_replicas.popitem(last=False)
            for rid in evicted:
                self._router_ttft_ms.pop(rid, None)

        if self._snap_ttl > 0 and snap.awake and any(map(snap.allows_replica, snap.replicas)):
            _lru_put(
                self._snapshot_cache,
                dep.id,
                _CachedSnap(snap, now + self._snap_ttl, _dep_fingerprint(snap.deployment)),
                self._snap_max,
            )
        return snap

    async def _get_upstream_api_key(self, dep: InferenceDeploymentRecord) -> str:
        now = self._clock()
        if (
            self._key_ttl > 0
            and (cached := self._ttl_get(self._opened_key_cache, dep.id, now, lambda c: c.sha256 == dep.api_key_sha256))
            is not None
        ):
            return cached.api_key
        epoch = self._invalidation_epoch
        api_key = await self._service.open_inference_deployment_key_internal(dep.id)
        if not verify_inference_api_key_digest(api_key, dep.api_key_sha256):
            raise NotFoundError("inference deployment key changed during routing")
        if self._key_ttl > 0 and self._invalidation_epoch == epoch:
            _lru_put(
                self._opened_key_cache,
                dep.id,
                _CachedKey(api_key, dep.api_key_sha256, now + self._key_ttl),
                self._key_max,
            )
        return api_key

    async def _maybe_touch_deployment(self, dep: InferenceDeploymentRecord) -> None:
        now_utc = utcnow()
        if self._touch_debounce_s > 0:
            now_mono, last = self._clock(), self._touch_last_flushed.get(dep.id)
            recently_seen = (
                (now_mono - last) < self._touch_debounce_s
                if last is not None
                else (
                    dep.last_request_at is not None
                    and (now_utc - dep.last_request_at).total_seconds() < self._touch_debounce_s
                )
            )
            if recently_seen:
                if last is None:
                    _lru_put(self._touch_last_flushed, dep.id, now_mono, self._max_deps)
                _lru_put(self._touch_pending, dep.id, now_utc, self._max_deps)
                return
            self._touch_pending.pop(dep.id, None)
            _lru_put(self._touch_last_flushed, dep.id, now_mono, self._max_deps)
        try:
            await self._service.touch_inference_deployment_request(dep.id, now=now_utc)
        except Exception:
            logger.debug("touch_inference_deployment_request failed", exc_info=True)

    def _rank_candidates(
        self,
        snap: InferenceRoutingSnapshot,
        chunk_hashes: tuple[bytes, ...],
        *,
        tried: set[str],
        generations: dict[str, int],
    ) -> list[RankedReplica]:
        candidates: list[ReplicaRoutingCandidate] = []
        deployment = snap.deployment
        default_cap = deployment.engine_spec.max_num_seqs or 32
        for r in snap.replicas:
            if r.replica_id in tried or not r.endpoint_url or not snap.allows_replica(r):
                continue
            if generations.get(r.replica_id, r.workload_generation) != r.workload_generation:
                continue
            cell_ip = snap.cell_head_ips.get(r.cell_id) if r.cell_id else None
            if not _endpoint_matches_pinned_cell(
                r.endpoint_url, cell_head_ip=cell_ip, allow_loopback=self._allow_loopback
            ):
                logger.warning(
                    "skipping replica %s endpoint %s not matching leased cell IP %s",
                    r.replica_id,
                    r.endpoint_url,
                    cell_ip,
                )
                continue
            tel, ttft = r.telemetry, self._router_ttft_ms.get(r.replica_id)
            candidates.append(
                ReplicaRoutingCandidate(
                    replica_id=r.replica_id,
                    endpoint_url=r.endpoint_url,
                    is_preemption_warn=r.state is InferenceReplicaState.PREEMPTION_WARN,
                    running_requests=tel.running_requests,
                    waiting_requests=tel.waiting_requests,
                    router_inflight=self._router_inflight.get(r.replica_id, 0),
                    capacity_seqs=tel.max_generation_slots or default_cap,
                    kv_cache_utilization=tel.kv_cache_utilization,
                    ttft_ms_ewma=tel.ttft_ms_ewma if ttft is None else ttft,
                )
            )
        if not candidates:
            return []
        hits = self._index_for(deployment).match_fractions(
            chunk_hashes, [c.replica_id for c in candidates], now=self._clock()
        )
        rp = deployment.router_policy
        _W_FIELDS = (
            "weight_prefix_hit",
            "weight_load",
            "weight_kv_pressure",
            "weight_ttft",
            "kv_soft_limit",
            "preemption_warn_penalty",
        )
        return rank_replicas(
            candidates,
            prefix_hits=hits,
            weights=RouterScoringWeights(**{k: getattr(rp, k) for k in _W_FIELDS}),
            tie_break_seed=next(self._request_seq),
        )

    async def _ensure_awake_snapshot(self, deployment: InferenceDeploymentRecord) -> InferenceRoutingSnapshot | None:
        if (snap := await self._get_routing_snapshot(deployment)) is None:
            return None
        if snap.awake:
            return snap

        # A READY worker may outlive scale-down. Commit the wake before using even that worker.
        self._snapshot_cache.pop(deployment.id, None)
        dep = await self._service.wake_inference_deployment_from_zero(deployment.id, expected_deployment=deployment)
        deadline = self._clock() + float(dep.autoscale_policy.cold_start_hold_timeout_s)
        while True:
            snap = await self._get_routing_snapshot(dep, bypass_cache=True)
            if snap is None or not snap.awake:
                return None
            if any(map(snap.allows_replica, snap.replicas)) or self._clock() >= deadline:
                return snap
            await asyncio.sleep(self._wake_poll_s)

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
        import httpx as _httpx

        def _err(sc: int, msg: str, et: str = "service_unavailable", hdrs: dict[str, str] | None = None) -> JSONResponse:
            return _format_error_response(
                status_code=sc, message=msg, api_format=api_format, error_type=et, headers=hdrs
            )

        def _unavailable() -> JSONResponse:
            return _err(404, f"inference deployment {deployment.slug!r} is no longer available", "not_found_error")

        try:
            awake = await self._ensure_awake_snapshot(deployment)
        except NotFoundError:
            return _unavailable()
        if awake is None:
            return _unavailable()
        dep = awake.deployment
        await self._maybe_touch_deployment(dep)
        chunks = compute_prefix_chunk_hashes(
            extract_canonical_prefix(body_json) if body_json else "", chunk_chars=dep.router_policy.prefix_chunk_chars
        )
        tried: set[str] = set()
        generations = {r.replica_id: r.workload_generation for r in awake.replicas}
        ranked = self._rank_candidates(awake, chunks, tried=tried, generations=generations)
        if not ranked:
            return _err(
                503,
                f"no ready replicas are currently serving deployment {dep.slug!r}; warming up or scaling",
                hdrs={"Retry-After": "5"},
            )

        try:
            up_key = await self._get_upstream_api_key(dep)
        except NotFoundError:
            self.invalidate_deployment(dep.id)
            return _unavailable()
        fwd_hdrs = self._build_upstream_headers(request=request, upstream_api_key=up_key, api_format=api_format)
        wants_stream = bool(body_json and body_json.get("stream") is True)
        max_attempts = min(len(ranked), 1 + dep.router_policy.max_connect_retries)
        client = self._get_client()
        timeout = _httpx.Timeout(connect=10.0, read=float(dep.router_policy.request_timeout_s), write=30.0, pool=10.0)
        retry_excs = (
            _httpx.ConnectError,
            _httpx.ConnectTimeout,
            _httpx.ReadTimeout,
            _httpx.RemoteProtocolError,
            OSError,
        )
        last_err = "upstream replica unavailable"

        snapshot = awake
        for idx in range(max_attempts):
            if idx:
                fresh = await self._get_routing_snapshot(dep, bypass_cache=True)
                if fresh is None or not fresh.awake:
                    break
                snapshot = fresh
                ranked = self._rank_candidates(fresh, chunks, tried=tried, generations=generations)
            # Touch/key fetch and the previous attempt may all yield to a drain or requeue.
            # Skipping stale candidates does not consume an upstream attempt.
            candidates = {r.replica_id: r for r in snapshot.replicas}
            try:
                for chosen in ranked:
                    tried.add(chosen.replica_id)
                    if await self._service.validate_inference_route(snapshot, candidates[chosen.replica_id]):
                        break
                    self.invalidate_replica(dep.id, chosen.replica_id)
                else:
                    break
            except NotFoundError:
                self.invalidate_deployment(dep.id)
                if not idx:
                    return _unavailable()
                break
            target = f"{chosen.endpoint_url.rstrip('/')}/{upstream_path.lstrip('/')}"
            self._router_inflight[chosen.replica_id] = self._router_inflight.get(chosen.replica_id, 0) + 1
            started, stream_ctx, released = time.monotonic(), None, False

            def _release(rid: str = chosen.replica_id) -> None:
                nonlocal released
                if not released:
                    released = True
                    self._release_inflight(rid)

            async def _abort(ctx: tp.Any, exc: BaseException | None = None) -> None:
                if ctx is not None:
                    try:
                        await ctx.__aexit__(type(exc) if exc else None, exc, exc.__traceback__ if exc else None)
                    except Exception:
                        pass
                _release()

            def _mark_ok(rid: str = chosen.replica_id, t0: float = started) -> None:
                self._record_completed_route(dep, rid, ttft_ms=(time.monotonic() - t0) * 1000.0, chunk_hashes=chunks)

            try:
                stream_ctx = client.stream(request.method, target, headers=fwd_hdrs, content=body_bytes, timeout=timeout)
                up_resp = await stream_ctx.__aenter__()
                if up_resp.status_code in _RETRYABLE_STATUSES and idx + 1 < max_attempts:
                    last_err = f"replica {chosen.replica_id} returned HTTP {up_resp.status_code}"
                    await _abort(stream_ctx)
                    continue
                resp_hdrs = self._build_client_headers(
                    upstream_resp=up_resp, deployment=dep, chosen=chosen, streaming=wants_stream
                )
                is_sse = wants_stream or "text/event-stream" in up_resp.headers.get("content-type", "").lower()

                if is_sse and 200 <= up_resp.status_code < 300:
                    byte_iter = up_resp.aiter_bytes()
                    try:
                        first_chunk = await byte_iter.__anext__()
                    except StopAsyncIteration:
                        first_chunk = b""
                    _mark_ok()

                    async def _gen(
                        first: bytes = first_chunk,
                        it: tp.AsyncIterator[bytes] = byte_iter,
                        ctx: tp.Any = stream_ctx,
                        rel: tp.Callable[[], None] = _release,
                    ) -> tp.AsyncIterator[bytes]:
                        try:
                            if first:
                                yield first
                            async for chunk in it:
                                if chunk:
                                    yield chunk
                        finally:
                            try:
                                await ctx.__aexit__(None, None, None)
                            finally:
                                rel()

                    return StreamingResponse(
                        _gen(),
                        status_code=up_resp.status_code,
                        media_type=up_resp.headers.get("content-type", "text/event-stream"),
                        headers=resp_hdrs,
                    )

                payload, sc = await up_resp.aread(), up_resp.status_code
                mtype = up_resp.headers.get("content-type", "application/json")
                await stream_ctx.__aexit__(None, None, None)
                _release()
                if 200 <= sc < 300:
                    _mark_ok()
                return Response(content=payload, status_code=sc, media_type=mtype, headers=resp_hdrs)
            except retry_excs as exc:
                last_err = f"replica {chosen.replica_id} failed: {type(exc).__name__}: {exc}"
                await _abort(stream_ctx, exc)
                if idx + 1 >= max_attempts:
                    break
            except BaseException:
                await _abort(stream_ctx)
                raise

        self._snapshot_cache.pop(dep.id, None)
        return _err(
            503, f"all candidate replicas failed for deployment {dep.slug!r}: {last_err}", hdrs={"Retry-After": "2"}
        )

    @staticmethod
    def _build_upstream_headers(*, request: Request, upstream_api_key: str, api_format: str) -> dict[str, str]:
        hdrs = {
            "Content-Type": request.headers.get("content-type", "application/json"),
            "Authorization": f"Bearer {upstream_api_key}",
        }
        if api_format == "anthropic":
            hdrs["x-api-key"] = upstream_api_key
            for h in ("anthropic-version", "anthropic-beta"):
                if val := request.headers.get(h):
                    hdrs[h] = val
        if acc := request.headers.get("accept"):
            hdrs["Accept"] = acc
        return hdrs

    @staticmethod
    def _build_client_headers(
        *, upstream_resp: httpx.Response, deployment: InferenceDeploymentRecord, chosen: RankedReplica, streaming: bool
    ) -> dict[str, str]:
        hdrs = {k: v for k, v in upstream_resp.headers.items() if k.lower() not in _HOP_BY_HOP}
        hdrs.update(
            {
                "X-Eyvan-Deployment-Id": deployment.id,
                "X-Eyvan-Deployment-Slug": deployment.slug,
                "X-Eyvan-Replica-Id": chosen.replica_id,
                "X-Eyvan-Prefix-Hit": f"{chosen.prefix_hit_fraction:.2f}",
            }
        )
        if streaming:
            hdrs.update({"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"})
        return hdrs
