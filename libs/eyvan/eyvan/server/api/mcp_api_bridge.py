# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Generic MCP access to this plane's own HTTP API, dispatched in process."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import typing as tp
import uuid
from dataclasses import dataclass

from fastapi import FastAPI, Request
from fastapi.dependencies.models import Dependant
from fastapi.routing import APIRoute
from starlette.routing import Match

from eyvan.server.local.auth import LOCAL_DEVELOPMENT_CREDENTIAL_HEADER

if tp.TYPE_CHECKING:
    import httpx

_Obj: tp.TypeAlias = dict[str, tp.Any]
API_PREFIX, BRIDGE_BASE_URL, DISPATCH_TIMEOUT_S = "/api/v1/", "http://eyvan-mcp-bridge.invalid", 120.0
MAX_BODY_BYTES, MAX_RESPONSE_BYTES = 1_048_576, 8 * 1_048_576
MAX_PATH_CHARS, MAX_QUERY_ITEMS, MAX_QUERY_VALUE_CHARS = 1024, 64, 2000
DETAILED_LISTING_LIMIT, LISTING_BUDGET_CHARS, MAX_SCHEMA_CHARS = 25, 12_000, 2500
WRITE_METHODS: tp.Final = frozenset({"POST", "PUT", "PATCH", "DELETE"})

_DENIED_TABLE = """
the MCP endpoint itself (no recursion) ;; mcp
a sign-in/session flow ;; team/login team/logout team/invites/accept team/invites/preview team/status
personal token management (use `eyvan tokens` or dashboard) ;; team/tokens team/tokens/{token_id}
an interactive browser sign-in ;; \
assistant/oauth/openrouter/start assistant/oauth/openrouter/callback/{state} assistant/claude-code/login
a streaming response (use curated tools or JSON routes) ;; \
events/stream workloads/{workload_id}/logs/stream assistant/chat/stream
a binary/plain-text transfer, not JSON ;; workloads/{workload_id}/logs artifacts/results/{result_id} \
artifacts/callables/{digest} artifacts/workspaces/{digest} tracking/runs/{run_id}/blobs/{sha256}
a worker callback authenticated by a job capability token ;; artifacts/results/{result_id}/content \
artifacts/callables/{digest}/content artifacts/workspaces/{digest}/content secrets/content \
workloads/{workload_id}/progress-reports workloads/{workload_id}/endpoint POST:workloads/{workload_id}/children
the Prometheus scrape endpoint ;; /metrics
an unauthenticated probe ;; /healthz /readyz
account creation (outlives agent token; use dashboard or `eyvan users invite`) ;; POST:team/invites
a durable grant of authority (outlives agent token; use dashboard or CLI) ;; POST:grants PUT:team/users/{subject}/tier
account re-activation (outlives agent token) ;; POST:team/users/{subject}/enable
per-account governance rules (outlives agent token) ;; PUT:team/users/{subject}/rules
raw SQL over the plane's database ;; POST:query
deployment-wide signing-credential rotation ;; POST:secrets/rotate
durable federation authority (outlives agent token) ;; \
PUT:federation/peers/{plane_id} POST:federation/budget-grants POST:federation/quota-grants
"""
DENIED_PATHS: tp.Final[dict[str, str]] = {}
DENIED_OPERATIONS: tp.Final[dict[tuple[str, str], str]] = {}
for _line in _DENIED_TABLE.strip().splitlines():
    _reason, _, _tgts = _line.partition(" ;; ")
    for _tok in _tgts.split():
        _m, _sep, _p = _tok.partition(":") if ":" in _tok else ("", "", _tok)
        _path = _p if _p.startswith("/") else f"{API_PREFIX}{_p}"
        if _sep:
            DENIED_OPERATIONS[(_m, _path)] = _reason
        else:
            DENIED_PATHS[_path] = _reason
DENIED_PREFIXES: tp.Final[tuple[tuple[str, str], ...]] = (
    ("/api/v1/dashboard/", "dashboard sign-in, session cookies and browser configuration"),
    ("/api/v1/attachments/", "local attachment operations (subprocesses/SSH) that need the plane's real URL"),
)
_DESTRUCTIVE = frozenset("cancel drain force-finalize stop disable kick reclaim collect roll rotate".split())
_SEGMENT, _QUERY_KEY = re.compile(r"^[A-Za-z0-9._~:@+=,-]+$"), re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_IDEMPOTENCY_KEY = re.compile(r"^[\x21-\x7e]{1,200}$")
_DEV_HEADERS = ("X-Eyvan-User", "X-Eyvan-Roles", LOCAL_DEVELOPMENT_CREDENTIAL_HEADER)
_SCOPE_HEADERS = ("X-Eyvan-Org", "X-Eyvan-Project")
_ORPHANED: set[asyncio.Future[tp.Any]] = set()


class ApiBridgeError(Exception):
    def __init__(
        self, message: str, *, status: int, kind: str | None = None, idempotency_key: str | None = None
    ) -> None:
        super().__init__(message)
        self.message, self.status, self.kind, self.idempotency_key = message, status, kind, idempotency_key


def _req(cond: bool, msg: str, status: int = 400) -> None:
    if not cond:
        raise ApiBridgeError(msg, status=status)


def denial_reason(template: str, method: str | None = None) -> str | None:
    if template in DENIED_PATHS:
        return DENIED_PATHS[template]
    for prefix, reason in DENIED_PREFIXES:
        if template == prefix.rstrip("/") or template.startswith(prefix):
            return reason
    return DENIED_OPERATIONS.get((method.upper(), template)) if method is not None else None


@dataclass(frozen=True, slots=True)
class Operation:
    method: str
    path: str
    area: str
    summary: str
    description: str
    parameters: tuple[_Obj, ...]
    query_names: frozenset[str]
    body_schema: _Obj | None
    body_required: bool
    idempotency: str | None
    read_only: bool
    destructive: bool

    def compact(self) -> str:
        return f"{self.method} {self.path}"

    def document(self, *, with_body: bool) -> _Obj:
        doc: _Obj = {k: getattr(self, k) for k in ("method", "path", "area", "summary", "read_only", "destructive")}
        doc["tool"] = "eyvan_api_get" if self.method == "GET" else "eyvan_api_call"
        if self.description:
            doc["description"] = self.description
        if self.parameters:
            doc["parameters"] = list(self.parameters)
        if self.idempotency is not None:
            doc["idempotency_key"] = self.idempotency
        if self.body_schema is not None:
            omitted = "omitted to stay small; narrow with search to see it"
            doc |= {"body_required": self.body_required, "body_schema": self.body_schema if with_body else omitted}
        return doc


@dataclass(frozen=True, slots=True)
class Catalogue:
    operations: tuple[Operation, ...]
    by_route: dict[tuple[int, str], Operation]


def _inline(node: tp.Any, comps: _Obj, depth: int, stack: frozenset[str]) -> tp.Any:
    if isinstance(node, list):
        return [_inline(i, comps, depth, stack) for i in node]
    if not isinstance(node, dict):
        return node
    if isinstance(ref := node.get("$ref"), str) and ref.startswith("#/components/schemas/"):
        name = ref.rsplit("/", 1)[1]
        if depth <= 0 or name in stack or not isinstance(target := comps.get(name), dict):
            return {"$ref": name}
        return _inline(target, comps, depth - 1, stack | {name})
    out: _Obj = {}
    for k, v in node.items():
        if k == "title" and isinstance(v, str):
            continue
        if k == "properties" and isinstance(v, dict):
            out[k] = {n: _inline(vi, comps, depth, stack) for n, vi in v.items()}
        else:
            out[k] = _inline(v, comps, depth, stack)
    return out


def _jlen(v: tp.Any) -> int:
    return len(json.dumps(v, separators=(",", ":"), default=str))


def _bounded_schema(schema: tp.Any, comps: _Obj, limit: int = MAX_SCHEMA_CHARS) -> tp.Any:
    for depth in (6, 3, 1, 0):
        if _jlen(cand := _inline(schema, comps, depth, frozenset())) <= limit:
            return cand
    top = _inline(schema, comps, 1, frozenset())
    props = top.get("properties") if isinstance(top, dict) else None
    return {"type": "object", "properties_too_large_to_list": list(props)[:40] if isinstance(props, dict) else []}


def _para(text: tp.Any, limit: int = 240) -> str:
    p = " ".join(text.strip().split("\n\n", 1)[0].split()) if isinstance(text, str) else ""
    return p if len(p) <= limit else p[: limit - 3] + "..."


def _build_catalogue(app: FastAPI) -> Catalogue:
    from eyvan.server.api.auth import authenticated_principal

    def _walk(dep: Dependant) -> tp.Iterator[Dependant]:
        yield dep
        for c in dep.dependencies:
            yield from _walk(c)

    schema = app.openapi()
    paths, comps = schema.get("paths") or {}, (schema.get("components") or {}).get("schemas") or {}
    ops, by_route = [], {}
    for route in app.router.routes:
        if not isinstance(route, APIRoute) or not route.include_in_schema:
            continue
        if not (tpl := route.path_format).startswith(API_PREFIX) or denial_reason(tpl) is not None:
            continue
        nodes = tuple(_walk(route.dependant))
        hdrs = {str(f.alias).lower() for n in nodes for f in n.header_params} - {"idempotency-key"}
        if not any(n.call is authenticated_principal for n in nodes) or any(n.cookie_params for n in nodes) or hdrs:
            continue
        for method in sorted(route.methods or ()):
            if method == "HEAD" or denial_reason(tpl, method) is not None:
                continue
            if not isinstance(od := (paths.get(tpl) or {}).get(method.lower()), dict):
                continue
            params, qnames, idemp = [], set(), None
            for p in (p for p in od.get("parameters") or () if isinstance(p, dict)):
                loc, name = p.get("in"), str(p.get("name", ""))
                if loc == "header" and name.lower() == "idempotency-key":
                    idemp = "required" if p.get("required") else "optional"
                elif loc in {"path", "query"}:
                    if loc == "query":
                        qnames.add(name)
                    sch = _bounded_schema(p.get("schema") or {}, comps, 300)
                    desc = {"description": _para(p["description"], 160)} if p.get("description") else {}
                    params.append({"name": name, "in": loc, "required": bool(p.get("required")), "schema": sch, **desc})
            body = od.get("requestBody") if isinstance(od.get("requestBody"), dict) else {}
            jbody = (
                (body.get("content") or {}).get("application/json") if isinstance(body.get("content"), dict) else None
            )
            b_sch = _bounded_schema(jbody.get("schema") or {}, comps) if isinstance(jbody, dict) else None
            area, summ = str((od.get("tags") or route.tags or ["other"])[0]), str(od.get("summary") or route.name)
            dest = method == "DELETE" or (method in WRITE_METHODS and tpl.rstrip("/").rsplit("/", 1)[-1] in _DESTRUCTIVE)
            head = (method, tpl, area, summ, _para(od.get("description")), tuple(params), frozenset(qnames))
            op = Operation(*head, b_sch, bool(body.get("required")), idemp, method == "GET", dest)
            ops.append(op)
            by_route[(id(route), method)] = op
    ops.sort(key=lambda item: (item.path, item.method))
    return Catalogue(operations=tuple(ops), by_route=by_route)


def catalogue(app: FastAPI) -> Catalogue:
    if isinstance(cached := getattr(app.state, "mcp_api_catalogue", None), Catalogue):
        return cached
    built = app.state.mcp_api_catalogue = _build_catalogue(app)
    return built


def list_operations(app: FastAPI, *, area: str | None = None, search: str | None = None) -> _Obj:
    ops = catalogue(app).operations
    w, q = area.strip().lower() if area else None, search.strip().lower() if search else None

    def _hit(op: Operation) -> bool:
        hay = f"{op.path}\n{op.summary}\n{op.description}".lower()
        return (not w or op.area.lower() == w) and (not q or q == op.method.lower() or q in hay)

    matched = [op for op in ops if _hit(op)]
    detailed, shown, used = len(matched) <= DETAILED_LISTING_LIMIT, [], 0
    for op in matched:
        entry: tp.Any = op.document(with_body=True) if detailed else op.compact()
        if detailed and used + _jlen(entry) > LISTING_BUDGET_CHARS:
            entry = op.document(with_body=False)
        if used + (size := _jlen(entry)) > LISTING_BUDGET_CHARS:
            break
        shown.append(entry)
        used += size
    note = (
        "call GET operations with eyvan_api_get and others with eyvan_api_call; org_id/project_id default to MCP scope."
    )
    if not detailed:
        note += f" {len(matched)} matches: pass area or search to see parameters and body schemas."
    if len(shown) < len(matched):
        note += f" Only {len(shown)} of {len(matched)} fit; narrow with area or search."
    areas = sorted({o.area for o in ops})
    return {"total": len(matched), "shown": len(shown), "areas": areas, "operations": shown, "note": note}


def resolve(app: FastAPI, method: str, path: str) -> Operation:
    known, mismatch = catalogue(app), False
    probe: _Obj = {"type": "http", "path": path, "root_path": "", "method": method, "headers": []}
    for route in app.router.routes:
        match, _ = route.matches(probe)
        if match is Match.PARTIAL:
            mismatch = True
        elif match is Match.FULL:
            if not isinstance(route, APIRoute) or not isinstance(tpl := route.path_format, str):
                break
            if (reason := denial_reason(tpl, method)) is not None:
                raise ApiBridgeError(f"refused: {method} {tpl} is {reason}", status=403, kind="Refused")
            if (op := known.by_route.get((id(route), method))) is None:
                msg = f"refused: {method} {tpl} is not available to agents (not a user-authenticated JSON operation)"
                raise ApiBridgeError(msg, status=403, kind="Refused")
            return op
    if mismatch:
        raise ApiBridgeError(f"{method} is not allowed on {path}; see eyvan_api_operations", status=405)
    raise ApiBridgeError(f"no operation matches {path}; list them with eyvan_api_operations", status=404)


def forwarded_headers(request: Request, *, dev_auth: bool) -> dict[str, str]:
    names = ("Authorization", *_SCOPE_HEADERS, *(_DEV_HEADERS if dev_auth else ()))
    return {name: val for name in names if (val := request.headers.get(name)) is not None}


async def dispatch(request: Request, *, method: str, path: tp.Any, dev_auth: bool, **opts: tp.Any) -> _Obj:
    import httpx

    query, body, idemp = opts.get("query"), opts.get("body"), opts.get("idempotency_key")
    default_scope: tuple[str | None, str | None] = opts.get("default_scope", (None, None))
    method = method.upper()
    _req(method == "GET" or method in WRITE_METHODS, "method must be GET, POST, PUT, PATCH or DELETE")
    _req(isinstance(path, str) and 0 < len(path) <= MAX_PATH_CHARS, f"path must be 1-{MAX_PATH_CHARS} chars")
    _req(path.startswith(API_PREFIX), "refused: only /api/v1/ operations are reachable through this tool", 403)
    ok_segs = not path.endswith("/") and all(s not in {".", ".."} and _SEGMENT.fullmatch(s) for s in path[1:].split("/"))
    _req(ok_segs, "path must be a plain /api/v1/... path with no query string, percent-encoding, '.' or '..' segments")
    pairs: list[tuple[str, str]] = []
    if query is not None:
        _req(isinstance(query, dict), "query must be an object of parameter names to values")
        qmsg = f"query values must be strings (<= {MAX_QUERY_VALUE_CHARS} chars), numbers or booleans"
        for k, v in query.items():
            _req(isinstance(k, str) and bool(_QUERY_KEY.fullmatch(k)), "query keys must match [A-Za-z0-9_.-]{1,64}")
            for item in () if v is None else (v if isinstance(v, list) else [v]):
                ok_s = isinstance(item, str) and len(item) <= MAX_QUERY_VALUE_CHARS
                _req(isinstance(item, (bool, int, float)) or ok_s, qmsg)
                pairs.append((k, ("true" if item else "false") if isinstance(item, bool) else str(item)))
        _req(len(pairs) <= MAX_QUERY_ITEMS, f"at most {MAX_QUERY_ITEMS} query values")
    _req(not (method == "GET" and body is not None), "GET operations take no body")
    if body is not None:
        _req(_jlen(body) <= MAX_BODY_BYTES, f"body exceeds {MAX_BODY_BYTES} bytes", 413)
    if idemp is not None:
        ok_id = isinstance(idemp, str) and bool(_IDEMPOTENCY_KEY.fullmatch(idemp))
        _req(ok_id, "idempotency_key must be 1-200 printable ASCII chars")
    op = resolve(request.app, method, path)
    present = {k for k, _ in pairs}
    for n, d in zip(("org_id", "project_id"), default_scope, strict=True):
        if n in op.query_names and n not in present and d:
            pairs.append((n, d))
    headers = forwarded_headers(request, dev_auth=dev_auth)
    raw_k = idemp or (f"mcp-{uuid.uuid4().hex}" if op.idempotency is not None and method in WRITE_METHODS else None)
    sent_key = raw_k if raw_k is not None and op.idempotency is not None else None
    retry = ""
    if sent_key is not None:
        headers["Idempotency-Key"] = sent_key
        retry = f" Retrying with idempotency_key {sent_key!r} is safe (plane replays original outcome)."
    client = (request.client.host, request.client.port) if request.client is not None else ("unknown", 0)
    tr = httpx.ASGITransport(app=request.app, raise_app_exceptions=False, client=client)

    async def send() -> httpx.Response:
        kw: _Obj = {"transport": tr, "base_url": BRIDGE_BASE_URL, "follow_redirects": False, "trust_env": False}
        async with httpx.AsyncClient(timeout=None, **kw) as c:
            return await c.request(method, path, params=tuple(pairs), json=body, headers=headers)

    task = asyncio.ensure_future(send())
    if task not in (await asyncio.wait({task}, timeout=DISPATCH_TIMEOUT_S))[0]:
        _ORPHANED.add(task)
        task.add_done_callback(lambda t: (_ORPHANED.discard(t), None if t.cancelled() else t.exception()))
        out = "the write may still complete; its result is unknown." if method in WRITE_METHODS else ""
        msg = f"{method} {op.path} did not answer within {DISPATCH_TIMEOUT_S:.0f}s; {out}{retry}".rstrip()
        raise ApiBridgeError(msg, status=504, idempotency_key=sent_key)
    resp = task.result()
    if resp.status_code >= 300:
        detail: tp.Any = None
        with contextlib.suppress(ValueError):
            detail = payload.get("detail") if isinstance(payload := resp.json(), dict) else None
        if isinstance(detail, list):
            locs = ((i.get("loc", ()), i.get("msg", "invalid")) for i in detail[:10] if isinstance(i, dict))
            detail = "; ".join(f"{'.'.join(map(str, loc)) or 'value'}: {m}" for loc, m in locs)
        msg = str(detail or f"HTTP {resp.status_code}")[:1000] + retry
        raise ApiBridgeError(msg, status=resp.status_code, kind="HTTPError", idempotency_key=sent_key)
    _req(len(resp.content) <= MAX_RESPONSE_BYTES, "the response is too large for an agent; narrow the request", 413)
    ct, parsed = resp.headers.get("content-type", "").split(";", 1)[0].strip().lower(), None
    if resp.content:
        msg = f"{method} {op.path} answered {ct or 'an untyped body'}, not JSON; this tool returns JSON only"
        _req(ct == "application/json" or ct.endswith("+json"), msg, 415)
        try:
            parsed = resp.json()
        except ValueError:
            raise ApiBridgeError(f"{method} {op.path} returned invalid JSON", status=502) from None
    extra = (("idempotency_key", sent_key), ("replayed", resp.headers.get("idempotent-replay") == "true"))
    return {"status": resp.status_code, "body": parsed, **{k: v for k, v in extra if v}}


__all__ = tuple(
    "DENIED_OPERATIONS DENIED_PATHS DENIED_PREFIXES WRITE_METHODS ApiBridgeError Catalogue Operation "
    "catalogue denial_reason dispatch forwarded_headers list_operations resolve".split()
)
