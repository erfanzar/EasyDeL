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
import sqlite3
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


class _RunRequest(tp.NamedTuple):
    ids: tuple[str, str, str]
    response: Response


def _run_scope(run_id: str, org_id: str, project_id: str, response: Response) -> _RunRequest:
    _validate_scope(org_id, project_id, run_id)
    return _RunRequest((org_id, project_id, run_id), response)


def _page_500(limit: _Limit500 = 50, offset: _OffsetQuery = 0, include_replayed: bool = False) -> tuple[int, int, bool]:
    return limit, offset, include_replayed


def _page_1000(
    limit: _Limit1000 = 100, offset: _OffsetQuery = 0, include_replayed: bool = False
) -> tuple[int, int, bool]:
    return limit, offset, include_replayed


_RunScope = tp.Annotated[_RunRequest, Depends(_run_scope)]
_Page500 = tp.Annotated[tuple[int, int, bool], Depends(_page_500)]
_Page1000 = tp.Annotated[tuple[int, int, bool], Depends(_page_1000)]


def create_tracker_app(
    store: TrackingStore,
    index: TrackingIndex,
    *,
    token: _OptStr = None,
    scan_interval_s: float = 5.0,
    blocking_initial_scan: bool = True,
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
        if blocking_initial_scan:
            await _scan()
        stop = asyncio.Event()

        async def loop() -> None:
            if not blocking_initial_scan:
                await _scan()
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

    def _access_headers(scope: _RunRequest) -> dict[str, str]:
        meta = index.run_access_metadata(*scope.ids)
        if meta is None:
            raise HTTPException(status_code=404, detail="Tracking run not found")
        headers = {"X-Eyvan-Run-Visibility": meta.get("visibility") or "team"}
        for hdr, key in (("X-Eyvan-Run-Owner", "owner"), ("X-Eyvan-Workload-Id", "workload_id")):
            val = meta.get(key)
            headers[hdr] = quote(val, safe="@._-") if isinstance(val, str) and val else ""
        return headers

    @app.exception_handler(RequestValidationError)
    async def invalid_query(_req: Request, _err: RequestValidationError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": "Invalid tracking request parameters"})

    @app.exception_handler(sqlite3.DatabaseError)
    async def index_error(_req: Request, _err: sqlite3.DatabaseError) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": "Tracking index query failed"})

    def auth(authorization: _OptStr = Header(default=None)) -> None:
        if not token:
            return
        scheme, _, supplied = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(supplied.encode("utf-8"), token.encode("utf-8")):
            raise HTTPException(status_code=401, detail="Bearer token required", headers={"WWW-Authenticate": "Bearer"})

    def _run_query(
        scope: _RunRequest, fn: tp.Callable[..., Record | None], *args: tp.Any, bad: str = "", **kw: tp.Any
    ) -> Record:
        try:
            # A late writer start can change ownership. Never look up headers
            # in middleware after the payload's read transaction has ended.
            with index.read_snapshot():
                out = fn(*scope.ids, *args, **kw)
                if out is not None:
                    scope.response.headers.update(_access_headers(scope))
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
    def runs(
        org_id: str,
        project_id: str,
        status: _OptStr = None,
        limit: _PositiveInt = 200,
        workload_id: _OptStr = Query(default=None, min_length=1, max_length=128),
    ) -> Record:
        _validate_scope(org_id, project_id)
        return {"runs": index.list_runs(org_id, project_id, status, limit, workload_id=workload_id)}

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

    @router.get("/runs/{run_id}/samples")
    def samples(request: Request, scope: _RunScope, key: str, limit: int = 50, offset: int = 0) -> Record:
        params = request.query_params
        if (
            params.keys() - {"org_id", "project_id", "key", "limit", "offset"}
            or len(params.multi_items()) != len(params)
            or any(not params[name].isdecimal() for name in ("limit", "offset") if name in params)
        ):
            raise HTTPException(status_code=400, detail="Invalid tracking request parameters")
        return _run_query(scope, index.samples, key, limit, offset)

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
            with index.read_snapshot():
                verified = index.blob(*scope.ids, sha256, store=store)
                if verified is None:
                    raise HTTPException(status_code=404, detail="blob not available")
                headers = {**_BLOB_HEADERS, **_access_headers(scope)}
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid tracking request parameters") from None
        except BlobIntegrityError:
            raise HTTPException(status_code=500, detail="blob integrity check failed") from None
        except TrackingStoreError:
            raise HTTPException(status_code=502, detail="Tracking blob store unavailable") from None
        return Response(content=verified[0], media_type=verified[1], headers=headers)

    app.include_router(router)
    return app


__all__ = ("create_tracker_app",)
