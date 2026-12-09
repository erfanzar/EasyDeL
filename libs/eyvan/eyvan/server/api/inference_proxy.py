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
import ipaddress
import itertools
import logging
import time
import typing as tp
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
)
from eyvan.server.controller.services import _checked_probe_address, _PinnedHealthTransport

if tp.TYPE_CHECKING:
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


class InferenceRouterRuntime:
    """In-process smart router, prefix-locality tracker, and streaming reverse proxy."""

    def __init__(
        self,
        service: ControlPlaneService,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        allow_loopback_upstreams: bool = False,
        wake_poll_interval_s: float = 0.5,
    ) -> None:
        self._service = service
        self._custom_transport = transport
        self._allow_loopback_upstreams = allow_loopback_upstreams or (transport is not None)
        self._wake_poll_interval_s = max(0.01, wake_poll_interval_s)
        self._prefix_indices: dict[str, PrefixLocalityIndex] = {}
        self._router_inflight: dict[str, int] = {}
        self._router_ttft_ms: dict[str, float] = {}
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

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _index_for(self, deployment: InferenceDeploymentRecord) -> PrefixLocalityIndex:
        idx = self._prefix_indices.get(deployment.id)
        rp = deployment.router_policy
        if idx is None or idx.ttl_s != float(rp.prefix_ttl_s) or idx.max_entries != rp.prefix_max_entries:
            idx = PrefixLocalityIndex(ttl_s=float(rp.prefix_ttl_s), max_entries=rp.prefix_max_entries)
            self._prefix_indices[deployment.id] = idx
        return idx

    def invalidate_replica(self, deployment_id: str, replica_id: str) -> None:
        """Evict all prefix-tree entries pointing at a draining/retiring replica."""

        idx = self._prefix_indices.get(deployment_id)
        if idx is not None:
            idx.invalidate_replica(replica_id)
        self._router_ttft_ms.pop(replica_id, None)

    def invalidate_deployment(self, deployment_id: str) -> None:
        self._prefix_indices.pop(deployment_id, None)

    def _record_ttft(self, replica_id: str, ttft_ms: float) -> None:
        prev = self._router_ttft_ms.get(replica_id)
        self._router_ttft_ms[replica_id] = ttft_ms if prev is None else (0.3 * ttft_ms + 0.7 * prev)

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
        snapshot = await self._service.get_inference_routing_snapshot(deployment.id)
        if snapshot is None:
            return None
        dep = snapshot.deployment
        has_routable = any(
            r.state in {InferenceReplicaState.READY, InferenceReplicaState.PREEMPTION_WARN} and r.endpoint_url
            for r in snapshot.replicas
        )
        if has_routable:
            return dep, snapshot.replicas, snapshot.cell_head_ips

        if dep.state is InferenceDeploymentState.SCALED_TO_ZERO or dep.desired_replicas == 0:
            dep = await self._service.wake_inference_deployment_from_zero(dep.id)
            deadline = time.monotonic() + float(dep.autoscale_policy.cold_start_hold_timeout_s)
            while time.monotonic() < deadline:
                await asyncio.sleep(self._wake_poll_interval_s)
                snap2 = await self._service.get_inference_routing_snapshot(dep.id)
                if snap2 is None:
                    return None
                if any(
                    r.state in {InferenceReplicaState.READY, InferenceReplicaState.PREEMPTION_WARN} and r.endpoint_url
                    for r in snap2.replicas
                ):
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

        try:
            await self._service.touch_inference_deployment_request(dep.id)
        except Exception:
            logger.debug("touch_inference_deployment_request failed", exc_info=True)

        canonical_prefix = extract_canonical_prefix(body_json) if body_json else ""
        chunk_hashes = compute_prefix_chunk_hashes(
            canonical_prefix,
            chunk_chars=dep.router_policy.prefix_chunk_chars,
        )
        now_mono = time.monotonic()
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

        upstream_api_key = await self._service.open_inference_deployment_key_internal(dep.id)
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
                    self._record_ttft(chosen.replica_id, ttft_ms)
                    if chunk_hashes:
                        self._index_for(dep).record_route(chunk_hashes, chosen.replica_id, now=time.monotonic())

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
                    self._record_ttft(chosen.replica_id, ttft_ms)
                    if chunk_hashes:
                        self._index_for(dep).record_route(chunk_hashes, chosen.replica_id, now=time.monotonic())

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
