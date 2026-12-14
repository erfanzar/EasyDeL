# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read-only tracking HTTP API and periodic object-store indexing."""

from __future__ import annotations

import asyncio
import hmac
import logging
import math
import re
import typing as tp
from contextlib import asynccontextmanager, suppress
from urllib.parse import quote

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.gzip import GZipMiddleware

from eyvan.track._format import validate_run_id
from eyvan.track._store import TrackingStore, TrackingStoreError
from eyvan.track.tracker.index import TrackingIndex
from eyvan.track.tracker.phase3 import BlobIntegrityError

_LOG = logging.getLogger(__name__)
_BASE = "/api/v1/tracking"
_RUN_SUBPATH_RE = re.compile(rf"^{re.escape(_BASE)}/runs/([^/]+)(?:/.*)?$")
_BLOB_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'none'; sandbox",
    "Cache-Control": "private, max-age=31536000, immutable",
    "Content-Disposition": "inline",
}
Record = dict[str, tp.Any]
_OptStr = str | None
_ActorQuery = tp.Annotated[_OptStr, Query(max_length=64)]
_EnvQuery = tp.Annotated[_OptStr, Query(max_length=128)]
_RankQuery = tp.Annotated[int | None, Query(ge=0, le=9999)]
_OffsetQuery = tp.Annotated[int, Query(ge=0)]
_StepQuery = tp.Annotated[int | None, Query(ge=0)]
_PositiveInt = tp.Annotated[int, Query(ge=1)]
_Limit500 = tp.Annotated[int, Query(ge=1, le=500)]
_Limit1000 = tp.Annotated[int, Query(ge=1, le=1000)]
_Points2000 = tp.Annotated[int, Query(ge=1, le=2000)]
_Points5000 = tp.Annotated[int, Query(ge=1, le=5000)]
_BinsQuery = tp.Annotated[int, Query(ge=1, le=256)]
_MetricKeys = tp.Annotated[list[str], Query(min_length=1, max_length=32)]


def _validate_scope(org_id: str, project_id: str, run_id: _OptStr = None) -> None:
    try:
        for v in (org_id, project_id) if run_id is None else (org_id, project_id, run_id):
            validate_run_id(v)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid organization, project or run id") from None


def _run_scope(run_id: str, org_id: str, project_id: str) -> tuple[str, str, str]:
    _validate_scope(org_id, project_id, run_id)
    return org_id, project_id, run_id


def _page_500(limit: _Limit500 = 50, offset: _OffsetQuery = 0, include_replayed: bool = False) -> tuple[int, int, bool]:
    return limit, offset, include_replayed


def _page_1000(
    limit: _Limit1000 = 100, offset: _OffsetQuery = 0, include_replayed: bool = False
) -> tuple[int, int, bool]:
    return limit, offset, include_replayed


_RunScope = tp.Annotated[tuple[str, str, str], Depends(_run_scope)]
_Page500 = tp.Annotated[tuple[int, int, bool], Depends(_page_500)]
_Page1000 = tp.Annotated[tuple[int, int, bool], Depends(_page_1000)]


def create_tracker_app(
    store: TrackingStore, index: TrackingIndex, *, token: _OptStr = None, scan_interval_s: float = 5.0
) -> FastAPI:
    """Create the JSON query and raw-media tracker with optional bearer auth."""
    if not math.isfinite(scan_interval_s) or scan_interval_s <= 0:
        raise ValueError("scan interval must be finite and positive")

    async def _scan() -> None:
        try:
            await asyncio.to_thread(index.scan, store)
        except Exception:
            _LOG.warning("Tracking store scan failed; check store access and tracker configuration")

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> tp.AsyncIterator[None]:
        await _scan()
        stop = asyncio.Event()

        async def loop() -> None:
            while not stop.is_set():
                with suppress(TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=scan_interval_s)
                    return
                await _scan()

        task = asyncio.create_task(loop())
        try:
            yield
        finally:
            stop.set()
            with suppress(asyncio.CancelledError):
                await task

    app = FastAPI(title="Eyvan tracker", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    @app.middleware("http")
    async def attach_run_access_headers(request: Request, call_next: tp.Any) -> tp.Any:
        resp = await call_next(request)
        if resp.status_code != 200 or (m := _RUN_SUBPATH_RE.match(request.url.path)) is None:
            return resp
        org_id = request.query_params.get("org_id")
        project_id = request.query_params.get("project_id")
        if org_id and project_id:
            with suppress(ValueError):
                if (
                    meta := await asyncio.to_thread(index.run_access_metadata, org_id, project_id, m.group(1))
                ) is not None:
                    resp.headers["X-Eyvan-Run-Visibility"] = str(meta.get("visibility") or "team")
                    for hdr, key in (("X-Eyvan-Run-Owner", "owner"), ("X-Eyvan-Workload-Id", "workload_id")):
                        val = meta.get(key)
                        resp.headers[hdr] = quote(val, safe="@._-") if isinstance(val, str) and val else ""
        return resp

    @app.exception_handler(RequestValidationError)
    async def invalid_query(_req: Request, _err: RequestValidationError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": "Invalid tracking request parameters"})

    def auth(authorization: _OptStr = Header(default=None)) -> None:
        if not token:
            return
        scheme, _, supplied = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(supplied.encode("utf-8"), token.encode("utf-8")):
            raise HTTPException(status_code=401, detail="Bearer token required", headers={"WWW-Authenticate": "Bearer"})

    def _run_query(
        scope: tuple[str, str, str], fn: tp.Callable[..., Record | None], *args: tp.Any, bad: str = "", **kw: tp.Any
    ) -> Record:
        try:
            out = fn(*scope, *args, **kw)
        except ValueError:
            raise HTTPException(status_code=400, detail=bad or "Invalid tracking request parameters") from None
        if out is None:
            raise HTTPException(status_code=404, detail="Tracking run not found")
        return out

    @app.get(f"{_BASE}/health")
    def health() -> Record:
        return {"status": "ok", "service": "eyvan-tracker", "store": store.root, **index.scan_state()}

    router = APIRouter(prefix=_BASE, dependencies=[Depends(auth)])

    @router.get("/runs")
    def runs(org_id: str, project_id: str, status: _OptStr = None, limit: _PositiveInt = 200) -> Record:
        _validate_scope(org_id, project_id)
        return {"runs": index.list_runs(org_id, project_id, status, limit)}

    @router.get("/runs/{run_id}")
    def run(scope: _RunScope) -> Record:
        return _run_query(scope, index.run_detail)

    @router.get("/runs/{run_id}/series")
    def series(
        scope: _RunScope,
        key: _MetricKeys,
        x: str = "step",
        points: _Points5000 = 1000,
        rank: _RankQuery = None,
        include_replayed: bool = False,
    ) -> Record:
        bad = "Invalid metric keys, axis or series parameters"
        return _run_query(scope, index.series, key, x, points, rank, include_replayed, bad=bad)

    @router.get("/runs/{run_id}/histograms")
    def histograms(
        scope: _RunScope,
        key: str,
        x: str = "step",
        points: _Limit1000 = 200,
        bins: _BinsQuery = 64,
        rank: _RankQuery = None,
    ) -> Record:
        return _run_query(scope, index.histograms, key, x, points, bins, rank)

    @router.get("/runs/{run_id}/episodes")
    def episodes(
        scope: _RunScope,
        page: _Page1000,
        kind: _OptStr = None,
        actor: _ActorQuery = None,
        env: _EnvQuery = None,
    ) -> Record:
        return _run_query(scope, index.episodes, kind, actor, env, *page)

    @router.get("/runs/{run_id}/episodes/curve")
    def ep_curve(
        scope: _RunScope,
        metric: str = "return",
        kind: str = "train",
        x: str = "step",
        points: _Points2000 = 200,
        env: _EnvQuery = None,
        actor: _ActorQuery = None,
    ) -> Record:
        return _run_query(scope, index.episode_curve, metric, kind, x, points, env, actor)

    @router.get("/runs/{run_id}/episodes/breakdown")
    def ep_breakdown(scope: _RunScope, kind: str = "train", last: _Points5000 = 200) -> Record:
        return _run_query(scope, index.episode_breakdown, kind, last)

    @router.get("/runs/{run_id}/rollouts")
    def rollouts(scope: _RunScope, page: _Page500, kind: _OptStr = None, actor: _ActorQuery = None) -> Record:
        return _run_query(scope, index.rollouts, kind, actor, *page, store=store)

    @router.get("/runs/{run_id}/rollouts/{rollout_id}")
    def rollout_detail(scope: _RunScope, rollout_id: str) -> Record:
        return _run_query(scope, index.rollout_detail, rollout_id, store=store)

    @router.get("/runs/{run_id}/completions")
    def completions(scope: _RunScope, page: _Page500, step: _StepQuery = None, sort: str = "recent") -> Record:
        return _run_query(scope, index.completions, step, page[0], page[1], sort, page[2])

    @router.get("/runs/{run_id}/completions/stats")
    def completion_stats(scope: _RunScope, points: _Points2000 = 200) -> Record:
        return _run_query(scope, index.completion_stats, points)

    @router.get("/runs/{run_id}/completions/{completion_id}")
    def completion_detail(scope: _RunScope, completion_id: str) -> Record:
        return _run_query(scope, index.completion_detail, completion_id)

    @router.get("/runs/{run_id}/tables")
    def tables(scope: _RunScope, key: _OptStr = None, step: _StepQuery = None) -> Record:
        return _run_query(scope, index.tables, key, step, store=store)

    @router.get("/runs/{run_id}/media")
    def media(scope: _RunScope, key: _OptStr = None, limit: _Limit1000 = 100, offset: _OffsetQuery = 0) -> Record:
        return _run_query(scope, index.media, key, limit, offset, store=store)

    @router.get("/runs/{run_id}/blobs/{sha256}")
    def blob(scope: _RunScope, sha256: str) -> Response:
        try:
            verified = index.blob(*scope, sha256, store=store)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid tracking request parameters") from None
        except BlobIntegrityError:
            raise HTTPException(status_code=500, detail="blob integrity check failed") from None
        except TrackingStoreError:
            raise HTTPException(status_code=502, detail="Tracking blob store unavailable") from None
        if verified is None:
            raise HTTPException(status_code=404, detail="blob not available")
        return Response(content=verified[0], media_type=verified[1], headers=_BLOB_HEADERS)

    app.include_router(router)
    return app


__all__ = ("create_tracker_app",)
