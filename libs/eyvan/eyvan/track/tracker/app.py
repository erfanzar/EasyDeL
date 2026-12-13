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
Record, _Opt = dict[str, tp.Any], str | None
_Act, _Env = tp.Annotated[_Opt, Query(max_length=64)], tp.Annotated[_Opt, Query(max_length=128)]
_Rnk, _Off = tp.Annotated[int | None, Query(ge=0, le=9999)], tp.Annotated[int, Query(ge=0)]
_Stp, _Pos = tp.Annotated[int | None, Query(ge=0)], tp.Annotated[int, Query(ge=1)]
_L500, _L1k = tp.Annotated[int, Query(ge=1, le=500)], tp.Annotated[int, Query(ge=1, le=1000)]
_P2k, _P5k = tp.Annotated[int, Query(ge=1, le=2000)], tp.Annotated[int, Query(ge=1, le=5000)]
_Bins, _Keys = tp.Annotated[int, Query(ge=1, le=256)], tp.Annotated[list[str], Query(min_length=1, max_length=32)]


def _validate_scope(org_id: str, project_id: str, run_id: _Opt = None) -> None:
    try:
        for v in (org_id, project_id) if run_id is None else (org_id, project_id, run_id):
            validate_run_id(v)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid organization, project or run id") from None


def _run_scope(run_id: str, org_id: str, project_id: str) -> tuple[str, str, str]:
    _validate_scope(org_id, project_id, run_id)
    return org_id, project_id, run_id


def _p500(limit: _L500 = 50, offset: _Off = 0, include_replayed: bool = False) -> tuple[int, int, bool]:
    return limit, offset, include_replayed


def _p1k(limit: _L1k = 100, offset: _Off = 0, include_replayed: bool = False) -> tuple[int, int, bool]:
    return limit, offset, include_replayed


_Sc = tp.Annotated[tuple[str, str, str], Depends(_run_scope)]
_Pg500 = tp.Annotated[tuple[int, int, bool], Depends(_p500)]
_Pg1k = tp.Annotated[tuple[int, int, bool], Depends(_p1k)]


def create_tracker_app(
    store: TrackingStore, index: TrackingIndex, *, token: _Opt = None, scan_interval_s: float = 5.0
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
        org_id, project_id = request.query_params.get("org_id"), request.query_params.get("project_id")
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

    def auth(authorization: _Opt = Header(default=None)) -> None:
        if not token:
            return
        scheme, _, supplied = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(supplied.encode("utf-8"), token.encode("utf-8")):
            raise HTTPException(status_code=401, detail="Bearer token required", headers={"WWW-Authenticate": "Bearer"})

    def _q(
        sc: tuple[str, str, str], fn: tp.Callable[..., Record | None], *args: tp.Any, bad: str = "", **kw: tp.Any
    ) -> Record:
        try:
            out = fn(*sc, *args, **kw)
        except ValueError:
            raise HTTPException(status_code=400, detail=bad or "Invalid tracking request parameters") from None
        if out is None:
            raise HTTPException(status_code=404, detail="Tracking run not found")
        return out

    @app.get(f"{_BASE}/health")
    def health() -> Record:
        return {"status": "ok", "service": "eyvan-tracker", "store": store.root, **index.scan_state()}

    rt = APIRouter(prefix=_BASE, dependencies=[Depends(auth)])

    @rt.get("/runs")
    def runs(org_id: str, project_id: str, status: _Opt = None, limit: _Pos = 200) -> Record:
        _validate_scope(org_id, project_id)
        return {"runs": index.list_runs(org_id, project_id, status, limit)}

    @rt.get("/runs/{run_id}")
    def run(sc: _Sc) -> Record:
        return _q(sc, index.run_detail)

    @rt.get("/runs/{run_id}/series")
    def series(
        sc: _Sc, key: _Keys, x: str = "step", points: _P5k = 1000, rank: _Rnk = None, include_replayed: bool = False
    ) -> Record:
        bad = "Invalid metric keys, axis or series parameters"
        return _q(sc, index.series, key, x, points, rank, include_replayed, bad=bad)

    @rt.get("/runs/{run_id}/histograms")
    def histograms(
        sc: _Sc, key: str, x: str = "step", points: _L1k = 200, bins: _Bins = 64, rank: _Rnk = None
    ) -> Record:
        return _q(sc, index.histograms, key, x, points, bins, rank)

    @rt.get("/runs/{run_id}/episodes")
    def episodes(sc: _Sc, pg: _Pg1k, kind: _Opt = None, actor: _Act = None, env: _Env = None) -> Record:
        return _q(sc, index.episodes, kind, actor, env, *pg)

    @rt.get("/runs/{run_id}/episodes/curve")
    def ep_curve(
        sc: _Sc,
        metric: str = "return",
        kind: str = "train",
        x: str = "step",
        points: _P2k = 200,
        env: _Env = None,
        actor: _Act = None,
    ) -> Record:
        return _q(sc, index.episode_curve, metric, kind, x, points, env, actor)

    @rt.get("/runs/{run_id}/episodes/breakdown")
    def ep_breakdown(sc: _Sc, kind: str = "train", last: _P5k = 200) -> Record:
        return _q(sc, index.episode_breakdown, kind, last)

    @rt.get("/runs/{run_id}/rollouts")
    def rollouts(sc: _Sc, pg: _Pg500, kind: _Opt = None, actor: _Act = None) -> Record:
        return _q(sc, index.rollouts, kind, actor, *pg, store=store)

    @rt.get("/runs/{run_id}/rollouts/{rollout_id}")
    def rollout_detail(sc: _Sc, rollout_id: str) -> Record:
        return _q(sc, index.rollout_detail, rollout_id, store=store)

    @rt.get("/runs/{run_id}/completions")
    def completions(sc: _Sc, pg: _Pg500, step: _Stp = None, sort: str = "recent") -> Record:
        return _q(sc, index.completions, step, pg[0], pg[1], sort, pg[2])

    @rt.get("/runs/{run_id}/completions/stats")
    def completion_stats(sc: _Sc, points: _P2k = 200) -> Record:
        return _q(sc, index.completion_stats, points)

    @rt.get("/runs/{run_id}/completions/{completion_id}")
    def completion_detail(sc: _Sc, completion_id: str) -> Record:
        return _q(sc, index.completion_detail, completion_id)

    @rt.get("/runs/{run_id}/tables")
    def tables(sc: _Sc, key: _Opt = None, step: _Stp = None) -> Record:
        return _q(sc, index.tables, key, step, store=store)

    @rt.get("/runs/{run_id}/media")
    def media(sc: _Sc, key: _Opt = None, limit: _L1k = 100, offset: _Off = 0) -> Record:
        return _q(sc, index.media, key, limit, offset, store=store)

    @rt.get("/runs/{run_id}/blobs/{sha256}")
    def blob(sc: _Sc, sha256: str) -> Response:
        try:
            verified = index.blob(*sc, sha256, store=store)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid tracking request parameters") from None
        except BlobIntegrityError:
            raise HTTPException(status_code=500, detail="blob integrity check failed") from None
        except TrackingStoreError:
            raise HTTPException(status_code=502, detail="Tracking blob store unavailable") from None
        if verified is None:
            raise HTTPException(status_code=404, detail="blob not available")
        return Response(content=verified[0], media_type=verified[1], headers=_BLOB_HEADERS)

    app.include_router(rt)
    return app


__all__ = ("create_tracker_app",)
