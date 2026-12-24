# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Generic MCP access to this plane's own HTTP API, dispatched in process."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import math
import re
import typing as tp
import uuid
from dataclasses import dataclass
from functools import cached_property

from fastapi import FastAPI, Request
from fastapi.dependencies.models import Dependant
from fastapi.routing import APIRoute
from starlette.routing import Match

from eyvan.server.api.mcp_results import fits_result, workload_lookup
from eyvan.server.local.auth import LOCAL_DEVELOPMENT_CREDENTIAL_HEADER

if tp.TYPE_CHECKING:
    import httpx

_Obj: tp.TypeAlias = dict[str, tp.Any]
API_PREFIX, BRIDGE_BASE_URL, DISPATCH_TIMEOUT_S = "/api/v1/", "http://eyvan-mcp-bridge.invalid", 120.0
MAX_BODY_BYTES, MAX_RESPONSE_BYTES = 1_048_576, 8 * 1_048_576
MAX_PATH_CHARS, MAX_QUERY_ITEMS, MAX_QUERY_VALUE_CHARS = 1024, 64, 2000
DETAILED_LISTING_LIMIT, LISTING_BUDGET_CHARS, MAX_SCHEMA_CHARS = 25, 12_000, 2500
MAX_PAGE_LIMIT = 200
_CURSOR = re.compile(r"v1\.([1-9][0-9]{0,8})\.[0-9a-f]{24}")
WRITE_METHODS: tp.Final = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_SCHEMA_MAPS = frozenset({"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"})
_SCHEMA_LISTS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})
_SCHEMA_SINGLE = frozenset(
    {
        "items",
        "additionalProperties",
        "contains",
        "not",
        "if",
        "then",
        "else",
        "unevaluatedProperties",
        "propertyNames",
        "unevaluatedItems",
        "additionalItems",
        "contentSchema",
    }
)

_DENIED_TABLE = """
the MCP endpoint itself (no recursion) ;; mcp
an exact capacity review (use preflight_workload) ;; POST:capacity/resolve
a callable submission (MCP accepts commands only) ;; POST:fleets/{fleet_name}/callables
a sign-in/session flow ;; team/login team/logout team/invites/accept team/invites/preview team/status
personal token management (use `eyvan tokens` or dashboard) ;; team/tokens team/tokens/{token_id}
an operation returning a plaintext inference credential (use dashboard or CLI) ;; \
POST:inference/deployments POST:inference/deployments/{deployment_id}/api-key/reveal \
POST:inference/deployments/{deployment_id}/api-key/rotate
deployment changes require operator review (use deployment previews) ;; POST:inference/deployment-approvals \
POST:inference/lifecycle-approvals \
PATCH:inference/deployments/{deployment_id} DELETE:inference/deployments/{deployment_id} \
POST:inference/deployments/{deployment_id}/scale POST:inference/deployments/{deployment_id}/pause \
POST:inference/deployments/{deployment_id}/resume POST:inference/deployments/{deployment_id}/replicas/{replica_id}/drain
an operation returning a webhook signing secret or receiver URL ;; webhooks webhooks/{webhook_id}
an outbound request to a webhook receiver (use dashboard or `eyvan webhook test`) ;; POST:webhooks/{webhook_id}/test
an interactive browser sign-in ;; \
assistant/oauth/openrouter/start assistant/oauth/openrouter/callback/{state} assistant/claude-code/login
a streaming response (use curated tools or JSON routes) ;; \
events/stream workloads/{workload_id}/logs/stream assistant/chat/stream
raw workload output (use get_workload_logs) ;; workloads/{workload_id}/log-page workloads/{workload_id}/exec
raw tracker data (use compare_runs or experiment_summary) ;; tracking/compare \
collaboration/experiments/{exp_id}/leaderboard collaboration/feed
raw evaluation metrics (use get_evaluation) ;; evaluations evaluations/{workload_id}
raw tracker data in workflow launches (use list_runs or get_run_metrics) ;; \
GET:workflows/{workflow_id} GET:workflows/{workflow_id}/launches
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
team request decisions require dashboard review ;; POST:team/requests/{request_id}/resolve
private local grants (use preview_policy_change for scoped previews) ;; \
team/local-grants team/local-grants/preview POST:team/local-grants/{grant_id}/revoke
reservations require scoped reads or interactive admin review ;; \
team/reservations team/reservations/preview POST:team/reservations/{reservation_id}/cancel
reclaim requires a reviewed owner decision (use preview_reclaim and request_reclaim) ;; \
POST:team/reclaim POST:team/workloads/{workload_id}/reclaim
recovery requires a reviewed generation (use checkpoint_workload or retry_workload) ;; \
POST:workloads/{workload_id}/checkpoint POST:workloads/{workload_id}/retry
priority review requires a selected project (use preview_priority_change and reprioritize_workload) ;; \
POST:workloads/{workload_id}/priority POST:workloads/{workload_id}/priority/preview
workflow launch requires a reviewed revision and destination (use launch_workflow) ;; POST:workflows/{workflow_id}/launch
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
    ("/api/v1/tracking/runs/", "raw tracker data; use list_runs, get_run_metrics or run_manifest"),
    ("/api/v1/research/plans/", "use scoped research tools for inspection; the owner approves in the dashboard"),
    ("/api/v1/dashboard/", "dashboard sign-in, session cookies and browser configuration"),
    ("/api/v1/attachments/", "local attachment operations (subprocesses/SSH) that need the plane's real URL"),
)
# Only these authenticated reads may supply the curated projections. They
# must not appear in the public catalogue or accept a caller-provided opt-in.
_CURATED_GET = frozenset(
    f"{API_PREFIX}{path}"
    for path in (
        "tracking/runs",
        "tracking/runs/{run_id}",
        "tracking/runs/{run_id}/series",
        "tracking/runs/{run_id}/samples",
        "collaboration/experiments/{exp_id}/leaderboard",
    )
)
_DESTRUCTIVE = frozenset("cancel drain force-finalize stop disable kick reclaim collect roll rotate".split())
_SEGMENT, _QUERY_KEY = re.compile(r"^[A-Za-z0-9._~:@+=,-]+$"), re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_IDEMPOTENCY_KEY = re.compile(r"^[\x21-\x7e]{1,200}$")
# These routes take a key but report neither an Idempotent-Replay header
# nor a replay flag. Absence of the header here does not mean a fresh write.
_NO_REPLAY_SIGNAL = frozenset(f"{API_PREFIX}{path}" for path in ("batches", "groups", "dags"))
_DEV_HEADERS = ("X-Eyvan-User", "X-Eyvan-Roles", LOCAL_DEVELOPMENT_CREDENTIAL_HEADER)
_SCOPE_HEADERS = ("X-Eyvan-Org", "X-Eyvan-Project")
_ORPHANED: set[asyncio.Future[tp.Any]] = set()


class ApiBridgeError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status: int,
        kind: str | None = None,
        idempotency_key: str | None = None,
        replayed: bool | None = None,
    ) -> None:
        super().__init__(message)
        self.message, self.status, self.kind, self.idempotency_key = message, status, kind, idempotency_key
        self.replayed = replayed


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
    parameters_partial: bool = False

    def compact(self) -> str:
        return f"{self.method} {self.path}"

    def document(self, *, with_body: bool, section: str | None = None) -> _Obj:
        doc: _Obj = {k: getattr(self, k) for k in ("method", "path", "area", "read_only", "destructive")}
        doc["tool"] = "eyvan_api_get" if self.method == "GET" else "eyvan_api_call"
        if section in (None, "all", "summary"):
            doc["summary"] = self.summary
            if self.description:
                doc["description"] = self.description
        if section in (None, "all", "parameters") and self.parameters:
            doc["parameters"] = list(self.parameters)
        if section in (None, "all", "parameters") and self.parameters_partial:
            doc["schema_partial"] = True
        if self.idempotency is not None:
            doc["idempotency_key"] = self.idempotency
        if section in (None, "all", "body") and self.body_schema is not None:
            schema = self.body_schema if with_body else _required_schema(self.body_schema)
            doc |= {"body_required": self.body_required, "body_schema": schema}
        if _schema_partial(doc.get("body_schema")) or any(
            _schema_partial(p.get("schema")) for p in doc.get("parameters", ())
        ):
            doc["schema_partial"] = True
        return doc


@dataclass(frozen=True)
class Catalogue:
    operations: tuple[Operation, ...]
    by_route: dict[tuple[int, str], Operation]

    @cached_property
    def revision(self) -> str:
        documents = [op.document(with_body=True) for op in self.operations]
        return hashlib.sha256(json.dumps(documents, sort_keys=True, default=str).encode()).hexdigest()


def _map_schema(node: _Obj, visit: tp.Callable[[tp.Any], tp.Any]) -> _Obj:
    """Visit schema positions only; enum/const/default values are literal JSON."""
    out = dict(node)
    for key, value in node.items():
        if key in _SCHEMA_MAPS and isinstance(value, dict):
            out[key] = {name: visit(child) for name, child in value.items()}
        elif key in _SCHEMA_LISTS and isinstance(value, list):
            out[key] = [visit(child) for child in value]
        elif key in _SCHEMA_SINGLE:
            out[key] = visit(value)
    return out


def _inline(node: tp.Any, comps: _Obj, depth: int, stack: frozenset[str]) -> tp.Any:
    if isinstance(node, list):
        return [_inline(i, comps, depth, stack) for i in node]
    if not isinstance(node, dict):
        return node
    if isinstance(ref := node.get("$ref"), str):
        siblings = _inline({k: v for k, v in node.items() if k != "$ref"}, comps, depth, stack)
        name = ref.removeprefix("#/components/schemas/").replace("~1", "/").replace("~0", "~")
        target = comps.get(name) if ref.startswith("#/components/schemas/") else None
        if depth <= 0 or name in stack or not isinstance(target, dict):
            return {"$ref": ref, **siblings, "x-eyvan-partial": True}
        resolved = _inline(target, comps, depth - 1, stack | {name})
        # Reference siblings are conjunctive constraints, never replacements.
        if any(k in resolved and resolved[k] != v for k, v in siblings.items()):
            return {"allOf": [resolved, siblings]}
        return {**resolved, **siblings}
    out = _map_schema(node, lambda child: _inline(child, comps, depth, stack))
    out.pop("title", None)
    return out


def _jlen(v: tp.Any) -> int:
    return len(json.dumps(v, separators=(",", ":"), default=str))


def _schema_partial(node: tp.Any) -> bool:
    if not isinstance(node, dict):
        return False
    if node.get("x-eyvan-partial") is True or isinstance(node.get("$ref"), str):
        return True
    for key, value in node.items():
        if key in _SCHEMA_MAPS and isinstance(value, dict) and any(_schema_partial(v) for v in value.values()):
            return True
        if key in _SCHEMA_LISTS and isinstance(value, list) and any(_schema_partial(v) for v in value):
            return True
        if key in _SCHEMA_SINGLE and _schema_partial(value):
            return True
    return False


def _without_annotations(node: tp.Any) -> tp.Any:
    if not isinstance(node, dict):
        return node
    return {
        k: v
        for k, v in _map_schema(node, _without_annotations).items()
        if k not in {"title", "description", "default", "examples", "example"}
    }


def _required_schema(schema: tp.Any) -> _Obj:
    """An explicitly incomplete skeleton; never truncate required field names.

    Keep nested required sets too, including those inside composition branches.
    If even this skeleton cannot fit a page, the caller must report a bounded
    error rather than publish a misleading, apparently complete contract.
    """
    out: _Obj = {"x-eyvan-partial": True}
    if not isinstance(schema, dict):
        return out
    for key in ("type", "required", "dependentRequired"):
        if key in schema:
            out[key] = schema[key]
    for key in sorted(_SCHEMA_MAPS):
        if isinstance(children := schema.get(key), dict):
            nested = {name: _required_schema(child) for name, child in children.items()}
            nested = {name: child for name, child in nested.items() if child.keys() - {"type", "x-eyvan-partial"}}
            if nested:
                out[key] = nested
    for key in sorted(_SCHEMA_SINGLE):
        if isinstance(schema.get(key), dict):
            child = _required_schema(schema[key])
            if child.keys() - {"type", "x-eyvan-partial"}:
                out[key] = child
    for key in sorted(_SCHEMA_LISTS):
        if isinstance(schema.get(key), list):
            out[key] = [_required_schema(child) for child in schema[key]]
    return out


def _bounded_schema(schema: tp.Any, comps: _Obj, limit: int = MAX_SCHEMA_CHARS) -> tp.Any:
    candidate = _inline(schema, comps, 6, frozenset())
    if isinstance(candidate, dict) and _schema_partial(candidate):
        candidate = {**candidate, "x-eyvan-partial": True}
    if _jlen(candidate) <= limit:
        return candidate
    if isinstance(candidate, dict):
        trimmed = {**_without_annotations(candidate), "x-eyvan-partial": True}
        if _jlen(trimmed) <= limit:
            return trimmed
    # A schema target is soft when required names alone exceed it. The hard
    # listing budget is enforced later, without silently losing required names.
    return _required_schema(candidate)


def _shrink_document(doc: _Obj) -> _Obj:
    reduced = dict(doc)
    if "body_schema" in reduced:
        reduced["body_schema"] = _bounded_schema(reduced["body_schema"], {})
    if "parameters" in reduced:
        reduced["parameters"] = [
            {**p, "schema": _bounded_schema(p.get("schema", {}), {}, 300)} for p in reduced["parameters"]
        ]
    if _jlen(reduced) > LISTING_BUDGET_CHARS:
        if "body_schema" in reduced:
            reduced["body_schema"] = _required_schema(reduced["body_schema"])
        if "parameters" in reduced:
            reduced["parameters"] = [
                {
                    **{k: p[k] for k in ("name", "in", "required") if k in p},
                    "schema": _required_schema(p.get("schema", {})),
                }
                for p in reduced["parameters"]
                if p.get("required")
            ]
        for key in ("summary", "description", "area"):
            reduced.pop(key, None)
        reduced["details_omitted"] = "operation schema exceeds listing budget"
    reduced["schema_partial"] = True
    return reduced


def _para(text: tp.Any, limit: int = 240) -> str:
    p = " ".join(text.strip().split("\n\n", 1)[0].split()) if isinstance(text, str) else ""
    return p if len(p) <= limit else p[: limit - 3] + "..."


def _reference_object(node: object, components: _Obj, section: str) -> tuple[_Obj | None, bool]:
    """Resolve bounded local OpenAPI object references, never remote documents.

    Reference Objects are not JSON Schema: only summary/description siblings
    may override the target. In particular, a dangling ref's name/in siblings
    must never become entries in the dispatch query allowlist.
    """
    seen: set[str] = set()
    annotations: _Obj = {}
    partial = False
    while isinstance(node, dict):
        if "$ref" not in node:
            return {**node, **annotations}, partial
        ref = node["$ref"]
        prefix = f"#/components/{section}/"
        if not isinstance(ref, str) or not ref.startswith(prefix) or ref in seen or len(seen) >= 16:
            break
        token = ref[len(prefix) :]
        if not token or "/" in token or re.search(r"~(?![01])", token):
            break
        seen.add(ref)
        for key in ("summary", "description"):
            if key in node:
                annotations.setdefault(key, node[key])
        partial |= bool(node.keys() - {"$ref", "summary", "description"})
        targets = components.get(section)
        name = token.replace("~1", "/").replace("~0", "~")
        node = targets.get(name) if isinstance(targets, dict) else None
    return None, True


def _operation_parameters(path_item: _Obj, operation: _Obj, components: _Obj) -> tuple[list[_Obj], bool]:
    """Merge inherited parameters by (in, name); operation entries override."""
    merged: dict[tuple[str, str], _Obj] = {}
    partial = False
    for owner in (path_item, operation):
        entries = owner.get("parameters", [])
        if not isinstance(entries, list):
            partial = True
            continue
        for entry in entries:
            parameter, incomplete = _reference_object(entry, components, "parameters")
            partial |= incomplete
            if parameter is None:
                continue
            loc, name = parameter.get("in"), parameter.get("name")
            if not isinstance(loc, str) or not isinstance(name, str) or not name:
                partial = True
                continue
            merged[(loc, name)] = parameter
    return list(merged.values()), partial


def _build_catalogue(app: FastAPI) -> Catalogue:
    from eyvan.server.api.auth import authenticated_principal

    def _walk(dep: Dependant) -> tp.Iterator[Dependant]:
        yield dep
        for c in dep.dependencies:
            yield from _walk(c)

    schema = app.openapi()
    paths, components = schema.get("paths") or {}, schema.get("components") or {}
    comps = components.get("schemas") or {}
    ops, by_route = [], {}
    for route in app.router.routes:
        if not isinstance(route, APIRoute) or not route.include_in_schema:
            continue
        if not (tpl := route.path_format).startswith(API_PREFIX):
            continue
        nodes = tuple(_walk(route.dependant))
        hdrs = {str(f.alias).lower() for n in nodes for f in n.header_params} - {"idempotency-key"}
        if not any(n.call is authenticated_principal for n in nodes) or any(n.cookie_params for n in nodes) or hdrs:
            continue
        path_item, path_partial = _reference_object(paths.get(tpl), components, "pathItems")
        if path_item is None:
            continue
        for method in sorted(route.methods or ()):
            internal = method == "GET" and tpl in _CURATED_GET
            if method == "HEAD" or (not internal and denial_reason(tpl, method) is not None):
                continue
            if not isinstance(od := path_item.get(method.lower()), dict):
                continue
            params, qnames, idemp = [], set(), None
            declared, parameters_partial = _operation_parameters(path_item, od, components)
            parameters_partial |= path_partial
            for p in declared:
                loc, name = p.get("in"), str(p.get("name", ""))
                if loc == "header" and name.lower() == "idempotency-key":
                    idemp = "required" if p.get("required") else "optional"
                elif loc in {"path", "query"}:
                    if loc == "query":
                        qnames.add(name)
                    sch = _bounded_schema(p.get("schema", {"x-eyvan-partial": True}), comps, 300)
                    desc = {"description": _para(p["description"], 160)} if p.get("description") else {}
                    params.append({"name": name, "in": loc, "required": bool(p.get("required")), "schema": sch, **desc})
                else:
                    # The bridge cannot forward arbitrary headers or cookies.
                    parameters_partial = True
            body, body_partial = (
                _reference_object(od["requestBody"], components, "requestBodies") if "requestBody" in od else ({}, False)
            )
            body = body or {}
            jbody = (
                (body.get("content") or {}).get("application/json") if isinstance(body.get("content"), dict) else None
            )
            b_sch = _bounded_schema(jbody.get("schema") or {}, comps) if isinstance(jbody, dict) else None
            if (body or body_partial) and b_sch is None:
                b_sch = {"x-eyvan-partial": True, "body_omitted": "request body is not an inline JSON schema"}
            elif body_partial and isinstance(b_sch, dict):
                b_sch = {**b_sch, "x-eyvan-partial": True}
            area, summ = str((od.get("tags") or route.tags or ["other"])[0]), str(od.get("summary") or route.name)
            dest = method == "DELETE" or (method in WRITE_METHODS and tpl.rstrip("/").rsplit("/", 1)[-1] in _DESTRUCTIVE)
            head = (method, tpl, area, summ, _para(od.get("description")), tuple(params), frozenset(qnames))
            op = Operation(*head, b_sch, bool(body.get("required")), idemp, method == "GET", dest, parameters_partial)
            if not internal:
                ops.append(op)
            by_route[(id(route), method)] = op
    ops.sort(key=lambda item: (item.path, item.method))
    return Catalogue(operations=tuple(ops), by_route=by_route)


def catalogue(app: FastAPI) -> Catalogue:
    if isinstance(cached := getattr(app.state, "mcp_api_catalogue", None), Catalogue):
        return cached
    built = app.state.mcp_api_catalogue = _build_catalogue(app)
    return built


def list_operations(
    app: FastAPI,
    *,
    area: str | None = None,
    search: str | None = None,
    limit: int | None = None,
    cursor: str | None = None,
    method: str | None = None,
    path: str | None = None,
    section: str | None = None,
    cursor_context: tuple[str, ...] = (),
) -> _Obj:
    """List only catalogued routes; method/path together select an exact detail.

    Methods are case-normalized, while paths are literal route templates (not
    concrete request URLs). An explicit section forces detailed dictionaries;
    None retains the compact listing for broad queries. Cursors bind every
    normalized filter, section and caller context, but permit changing the page limit.
    """
    if limit is not None:
        _req(type(limit) is int and 1 <= limit <= MAX_PAGE_LIMIT, f"limit must be an integer from 1 to {MAX_PAGE_LIMIT}")
    if method is not None:
        _req(
            isinstance(method, str) and method.upper() in {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"},
            "method must be GET, POST, PUT, PATCH, DELETE, HEAD or OPTIONS",
        )
        method = method.upper()
    if path is not None:
        _req(
            isinstance(path, str) and len(path) <= MAX_PATH_CHARS,
            "path must be a route template of at most 1024 characters",
        )
    if section is not None:
        _req(
            isinstance(section, str) and section in {"summary", "parameters", "body", "all"},
            "section must be summary, parameters, body or all",
        )
    known = catalogue(app)
    ops = known.operations
    w, q = (area or "").strip().lower(), (search or "").strip().lower()

    def _hit(op: Operation) -> bool:
        hay = f"{op.path}\n{op.summary}\n{op.description}".lower()
        return (
            (not w or op.area.lower() == w)
            and (not q or q == op.method.lower() or q in hay)
            and (method is None or op.method == method)
            and (path is None or op.path == path)
        )

    matched = [op for op in ops if _hit(op)]

    def page_cursor(offset: int) -> str:
        # A stateless consistency check, not an authorization token. Bind the
        # position to the complete catalogue and filters, not the page size.
        data = (offset, w, q, method, path, section, known.revision, cursor_context)
        digest = hashlib.sha256(json.dumps(data).encode()).hexdigest()
        return f"v1.{offset}.{digest[:24]}"

    start = 0
    if cursor is not None:
        match = _CURSOR.fullmatch(cursor) if isinstance(cursor, str) else None
        if match is None:
            raise ApiBridgeError("invalid cursor; restart without a cursor", status=400, kind="InvalidCursor")
        start = int(match[1])
        if start >= len(matched) or cursor != page_cursor(start):
            msg = "stale cursor or different listing filters/section; restart without a cursor"
            raise ApiBridgeError(msg, status=400, kind="InvalidCursor")

    detailed, used = section is not None or len(matched) <= DETAILED_LISTING_LIMIT, 0
    shown: list[str | _Obj] = []
    for op in matched[start : None if limit is None else start + limit]:
        entry = op.document(with_body=True, section=section) if detailed else op.compact()
        if isinstance(entry, dict) and _jlen(entry) > LISTING_BUDGET_CHARS:
            entry = _shrink_document(entry)
        size = _jlen(entry) + bool(shown)
        if used + size > LISTING_BUDGET_CHARS:
            _req(bool(shown), "operation details exceed listing budget; request a narrower section", 413)
            break
        shown.append(entry)
        used += size
    note = (
        "call GET operations with eyvan_api_get and others with eyvan_api_call; org_id/project_id default to MCP scope."
    )
    if not detailed:
        note += f" {len(matched)} matches: pass area, search, method/path or section to see operation details."
    areas = sorted({o.area for o in ops})
    if _jlen(areas) > 2500:
        areas = []
        note += " Area index omitted to fit the result."
    # The raw schema budget is a fast first pass. Redaction can expand strings;
    # advance only past operations that fit with the complete sanitized envelope.
    hint = " Pass next_cursor as cursor with the same filters and section to continue."
    while True:
        end = start + len(shown)
        next_cursor = page_cursor(end) if end < len(matched) else None
        page = {
            "total": len(matched),
            "shown": len(shown),
            "areas": areas,
            "operations": shown,
            "note": note + hint if next_cursor else note,
            "next_cursor": next_cursor,
        }
        if fits_result(page):
            return page
        if areas:
            areas = []
            note += " Area index omitted to fit the result."
            continue
        _req(len(shown) > 1, "operation details exceed listing budget; request a narrower section", 413)
        shown = shown[: len(shown) // 2]


def resolve(app: FastAPI, method: str, path: str, *, curated_read: bool = False) -> Operation:
    known, mismatch = catalogue(app), False
    probe: _Obj = {"type": "http", "path": path, "root_path": "", "method": method, "headers": []}
    for route in app.router.routes:
        match, _ = route.matches(probe)
        if match is Match.PARTIAL:
            mismatch = True
        elif match is Match.FULL:
            if not isinstance(route, APIRoute) or not isinstance(tpl := route.path_format, str):
                break
            internal = curated_read and method == "GET" and tpl in _CURATED_GET
            if not internal and (reason := denial_reason(tpl, method)) is not None:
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


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite JSON number")
    return number


def _project_workloads(value: object) -> object:
    """Workloads can be top-level, list entries or nested in admission receipts."""
    if isinstance(value, list):
        return [_project_workloads(item) for item in value]
    if not isinstance(value, dict):
        return value
    if "id" in value and "state" in value and isinstance(value.get("spec"), dict):
        fields = (
            "id",
            "state",
            "org_id",
            "project_id",
            "created_by",
            "created_at",
            "updated_at",
            "generation",
            "attempt",
        )
        return {key: value[key] for key in fields if key in value}
    return {key: _project_workloads(item) for key, item in value.items()}


async def dispatch(
    request: Request, *, method: str, path: tp.Any, dev_auth: bool, curated_read: bool = False, **opts: tp.Any
) -> _Obj:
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
    op = resolve(request.app, method, path, curated_read=curated_read)
    if method == "POST" and isinstance(body, dict):
        route = op.path.removeprefix(API_PREFIX)
        if route in {"workloads", "fleets/{fleet_name}/node-types/{node_type}/workloads"}:
            has_review = "capacity" in body or "capacity_fingerprint" in body
            _req(not has_review, "Use preflight_workload and submit_workload for exact capacity", 403)
        if route in {"workloads", "batches", "groups", "dags"}:
            specs = [body.get("spec"), body.get("template")]
            for key in ("roles", "nodes"):
                if isinstance(items := body.get(key), list):
                    specs.extend(item.get("template") for item in items if isinstance(item, dict))
            for spec in specs:
                if isinstance(spec, dict) and isinstance(execution := spec.get("execution"), dict):
                    _req(execution.get("kind") != "callable", "MCP accepts command workloads only", 403)
    if method == "POST" and path == f"{API_PREFIX}workflows/eval-kickoff" and isinstance(body, dict):
        _req(body.get("live_endpoint") is None, "Use start_evaluation for approved live destinations", 403)
    # Scope is one choice, never two independent defaults. An explicit org
    # filter on e.g. quotas must not silently become a project filter.
    scope_names = ("org_id", "project_id")
    supported = op.query_names.intersection(scope_names)
    if not any(k in supported for k, _ in pairs):
        pairs.extend((k, v) for k, v in zip(scope_names, default_scope, strict=True) if k in supported and v)
    if len(supported) == 2:
        present = {k for k, _ in pairs if k in supported}
        if len(present) == 1:
            org_only = "org_id" in present and any(
                p["in"] == "query" and p["name"] == "project_id" and not p["required"] for p in op.parameters
            )
            _req(org_only, "provide both org_id and project_id or omit both to use the MCP scope")
    headers = forwarded_headers(request, dev_auth=dev_auth)
    sent_key = None
    if op.idempotency is not None and method in WRITE_METHODS:
        sent_key = idemp or f"mcp-{uuid.uuid4().hex}"
        headers["Idempotency-Key"] = sent_key
    client = (request.client.host, request.client.port) if request.client is not None else ("unknown", 0)
    tr = httpx.ASGITransport(app=request.app, raise_app_exceptions=False, client=client)

    async def send() -> httpx.Response:
        kw: _Obj = {"transport": tr, "base_url": BRIDGE_BASE_URL, "follow_redirects": False, "trust_env": False}
        async with httpx.AsyncClient(timeout=None, **kw) as c:
            return await c.request(method, path, params=tuple(pairs), json=body, headers=headers)

    replayed: bool | None = None

    def uncertain(reason: str, status: int) -> ApiBridgeError:
        msg = f"{op.compact()} {reason}."
        if method not in WRITE_METHODS:
            return ApiBridgeError(msg, status=status)
        msg += " Write outcome unknown; the write may still complete. Check resource state with eyvan_api_get."
        if sent_key is None:
            msg += " No idempotency key was sent; do not retry automatically."
        else:
            msg += " If retrying after reconciliation, use the same idempotency_key and identical request."
        if replayed:
            msg += " The API flagged this response as a replay."
        return ApiBridgeError(
            msg, status=status, kind="WriteOutcomeUnknown", idempotency_key=sent_key, replayed=replayed
        )

    task = asyncio.ensure_future(send())
    if task not in (await asyncio.wait({task}, timeout=DISPATCH_TIMEOUT_S))[0]:
        _ORPHANED.add(task)
        task.add_done_callback(lambda t: (_ORPHANED.discard(t), None if t.cancelled() else t.exception()))
        raise uncertain(f"did not answer within {DISPATCH_TIMEOUT_S:g}s", 504)
    try:
        resp = task.result()
    except httpx.HTTPError:
        raise uncertain("failed during transport", 502) from None
    if sent_key is not None:
        replayed = {"true": True, "false": False}.get(resp.headers.get("idempotent-replay", "").lower())
    if len(resp.content) > MAX_RESPONSE_BYTES:
        raise uncertain("returned a response too large for an agent", 413)
    if method in WRITE_METHODS and (resp.status_code >= 500 or resp.status_code == 408 or 300 <= resp.status_code < 400):
        raise uncertain(f"returned HTTP {resp.status_code}", resp.status_code)
    if resp.status_code >= 300:
        detail: tp.Any = None
        with contextlib.suppress(ValueError, RecursionError):
            detail = payload.get("detail") if isinstance(payload := resp.json(), dict) else None
        if isinstance(detail, list):
            locs = ((i.get("loc", ()), i.get("msg", "invalid")) for i in detail[:10] if isinstance(i, dict))
            detail = "; ".join(f"{'.'.join(map(str, loc)) or 'value'}: {m}" for loc, m in locs)
        msg = str(detail or f"HTTP {resp.status_code}")[:1000]
        raise ApiBridgeError(msg, status=resp.status_code, kind="HTTPError", idempotency_key=sent_key, replayed=replayed)
    parsed = None
    if resp.content:
        ct = resp.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if ct != "application/json" and not ct.endswith("+json"):
            raise uncertain("returned a non-JSON response", 415)
        try:
            parsed = resp.json(parse_float=_finite_float, parse_constant=_finite_float)
        except (ValueError, RecursionError):
            raise uncertain("returned invalid JSON", 502) from None
    elif resp.status_code not in {204, 205}:
        raise uncertain("returned an empty response instead of JSON", 502)
    if op.path in {f"{API_PREFIX}inference/deployments", f"{API_PREFIX}inference/deployments/{{deployment_id}}"}:
        # A deployment record also contains the sealed key, environment, mounts and full workflow.
        # Preserve the read operations, but never send their raw envelopes through the bridge.
        def summary(row: object) -> _Obj:
            dep = row.get("deployment") if isinstance(row, dict) else None
            if not isinstance(dep, dict):
                raise ApiBridgeError("Unrecognized deployment response", status=502)
            fields = ("id", "slug", "org_id", "project_id", "revision", "desired_replicas", "state")
            return {"deployment": {k: dep[k] for k in fields if k in dep}}

        parsed = [summary(row) for row in parsed] if isinstance(parsed, list) else summary(parsed)
    result: _Obj = {"status": resp.status_code, "body": parsed if curated_read else _project_workloads(parsed)}
    if not curated_read and isinstance(parsed, dict) and isinstance(workload := parsed.get("workload"), dict):
        if "spec" in workload and isinstance(wid := workload.get("id"), str):
            result.update(truncated=True, omitted=["body.workload.spec"], next_action=workload_lookup(wid))
    if sent_key is not None:
        result["idempotency_key"] = sent_key
        if replayed is not None:
            result["replayed"] = replayed
        elif isinstance(parsed, dict) and isinstance(parsed.get("replayed"), bool):
            result["replayed"] = parsed["replayed"]
        elif op.path not in _NO_REPLAY_SIGNAL:
            result["replayed"] = False
    return result


__all__ = tuple(
    "DENIED_OPERATIONS DENIED_PATHS DENIED_PREFIXES WRITE_METHODS ApiBridgeError Catalogue Operation "
    "catalogue denial_reason dispatch forwarded_headers list_operations resolve".split()
)
