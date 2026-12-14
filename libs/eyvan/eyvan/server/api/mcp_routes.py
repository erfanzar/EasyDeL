# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The plane as an MCP (streamable HTTP) tool server for agents such as Xerxes."""

from __future__ import annotations

import functools
import json
import logging
import re
import typing as tp
import uuid
from dataclasses import dataclass, field, replace
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse, Response
from pydantic import ValidationError

from eyvan.records import Permission, Principal
from eyvan.server.api.assistant import TOOL_SPECS as ASSISTANT_TOOL_SPECS
from eyvan.server.api.assistant import _pick, _schema
from eyvan.server.local.auth import LOCAL_DEVELOPMENT_CREDENTIAL_HEADER
from eyvan.server.service import errors as svc_err

if tp.TYPE_CHECKING:
    from eyvan.config import EyvanSettings
    from eyvan.server.service import ControlPlaneService

logger = logging.getLogger(__name__)
_Obj: tp.TypeAlias = dict[str, tp.Any]
MCP_PATH, REDACTED = "/api/v1/mcp", "<redacted>"
SUPPORTED_PROTOCOL_VERSIONS: tp.Final = ("2025-06-18", "2025-03-26", "2024-11-05")
LATEST_PROTOCOL_VERSION: tp.Final = SUPPORTED_PROTOCOL_VERSIONS[0]
MAX_REQUEST_BYTES, MAX_RESULT_CHARS = 1_048_576, 16_000
DEFAULT_LOG_LINES, MAX_LOG_LINES, MAX_LOG_CHARS = 200, 2000, 12_000
PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS = -32700, -32600, -32601, -32602

_LOOPBACK_HOSTS: tp.Final = frozenset({"127.0.0.1", "localhost", "::1"})
_RUN_ID, _METRIC_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"), re.compile(r"^[A-Za-z0-9_./-]{1,128}$")
_TEAM_TOKEN_TEXT: tp.Final = re.compile(r"eyv_[A-Za-z0-9_-]{16,}")
_TRACKER_UNCONFIGURED = (
    "run tracking is not configured on this plane; run `eyvan track up --local` or set EYVAN_TRACKER_URL"
)
_INSTRUCTIONS = (
    "Eyvan control plane tools. Every tool runs with the signed-in user's own permissions in one org/project: "
    "pass org_id/project_id, or rely on the X-Eyvan-Org/X-Eyvan-Project headers or the user's single granted "
    "scope. submit_workload and cancel_workload act immediately; draft_workload and draft_easydel_launch only "
    "prepare a spec for submit_workload."
)


class McpToolError(Exception):
    def __init__(
        self, message: str, *, status: int | None = None, kind: str | None = None, idempotency_key: str | None = None
    ) -> None:
        super().__init__(message)
        self.message, self.status, self.kind, self.idempotency_key = message, status, kind, idempotency_key

    def document(self) -> _Obj:
        extra = (("type", self.kind), ("status", self.status), ("idempotency_key", self.idempotency_key))
        return {"error": self.message, **{k: v for k, v in extra if v is not None}}


@dataclass(frozen=True, slots=True)
class McpScope:
    org_id: str | None
    project_id: str | None
    team_mode: bool = False
    candidates: tuple[tuple[str, str], ...] = ()
    settings: EyvanSettings | None = None
    app: FastAPI | None = None
    credential_grants: tuple[tp.Any, ...] | None = None
    request: Request | None = None

    def require(self) -> tuple[str, str]:
        if self.org_id and self.project_id:
            return self.org_id, self.project_id
        known = ", ".join(f"{o}/{p}" for o, p in self.candidates[:10])
        hint = f"; you have access to {known}" if known else ""
        raise McpToolError(f"pass org_id and project_id: this tool needs one org/project scope{hint}", status=400)

    def or_default(self) -> tuple[str, str]:
        from eyvan.server.api.auth import DEFAULT_DEVELOPMENT_SCOPE

        return self.org_id or DEFAULT_DEVELOPMENT_SCOPE, self.project_id or DEFAULT_DEVELOPMENT_SCOPE


Handler = tp.Callable[["ControlPlaneService", Principal, McpScope, _Obj], tp.Awaitable[tp.Any]]


@dataclass(frozen=True, slots=True)
class McpTool:
    name: str
    description: str
    input_schema: _Obj
    handler: Handler
    scoped: bool = False
    annotations: _Obj = field(default_factory=dict)

    def listing(self) -> _Obj:
        extra = {"annotations": self.annotations} if self.annotations else {}
        return {"name": self.name, "description": self.description, "inputSchema": self.input_schema, **extra}


TOOLS: dict[str, McpTool] = {}
_ANN_KEYS = ("readOnlyHint", "openWorldHint", "destructiveHint", "idempotentHint")
_ANN_SPEC = "ro:TF ro_idemp:TFFT w_closed:FFF w_open:FTFF d_open:FTTF d_idemp:FTTT"
_ANNS = {
    k: dict(zip(_ANN_KEYS, (c == "T" for c in f), strict=False)) for k, f in (t.split(":") for t in _ANN_SPEC.split())
}


def register_tool(tool: McpTool) -> McpTool:
    if tool.scoped:
        props = dict(tool.input_schema.get("properties") or {})
        props.setdefault("org_id", {"type": "string", "description": "Org to act in (default: your scope)."})
        props.setdefault("project_id", {"type": "string", "description": "Project to act in (default: your scope)."})
        tool = replace(tool, input_schema={**tool.input_schema, "properties": props})
    TOOLS[tool.name] = tool
    return tool


def redact_secrets(text: str, secrets: tp.Iterable[str] = ()) -> str:
    for secret in sorted(set(secrets), key=len, reverse=True):
        text = text.replace(secret, REDACTED)
    return _TEAM_TOKEN_TEXT.sub(f"eyv_{REDACTED}", text)


def bounded_text(value: tp.Any, limit: int = MAX_RESULT_CHARS, *, secrets: tp.Iterable[str] = ()) -> str:
    text = redact_secrets(json.dumps(value, separators=(",", ":"), ensure_ascii=False, default=str), secrets)
    if len(text) <= limit:
        return text
    note = f" ...[truncated: {len(text)} characters; narrow the request (filters, tail, keys, points)]"
    return text[: max(0, limit - len(note))] + note


_ERR_SPEC = (
    "AuthorizationError:403 NotFoundError:404 NoMatchingCapacityPoolError:404 "
    "ConflictError:409 CapacityClassUnavailableError:409 UnavailableError:503 InputError:400"
)
_ERR_BY_NAME: tp.Final = {k: int(v) for k, v in (t.split(":") for t in _ERR_SPEC.split())}


def _validation_text(exc: ValidationError) -> str:
    locs = ((e.get("loc", ()), e.get("msg", "invalid")) for e in exc.errors()[:10])
    return "; ".join(f"{'.'.join(map(str, loc)) or 'value'}: {m}" for loc, m in locs)[:1000]


def _opt_str(args: _Obj, name: str, limit: int = 200, *, req: bool = False) -> str | None:
    if (val := args.get(name)) is None:
        if req:
            raise McpToolError(f"{name} is required", status=400)
        return None
    if not isinstance(val, str) or not val.strip() or len(val) > limit:
        raise McpToolError(f"{name} must be a non-empty string of at most {limit} characters", status=400)
    return val.strip()


def _integer(args: _Obj, name: str, *, default: int, low: int, high: int) -> int:
    if (val := args.get(name)) is None:
        return default
    if isinstance(val, bool) or not isinstance(val, int) or not low <= val <= high:
        raise McpToolError(f"{name} must be an integer from {low} to {high}", status=400)
    return val


def _granted_scope(principal: Principal) -> tuple[str | None, str | None, tuple[tuple[str, str], ...]]:
    from eyvan.server.api.auth import DEFAULT_DEVELOPMENT_SCOPE

    pairs = tuple(sorted({(g.org_id, g.project_id) for g in principal.grants if g.org_id and g.project_id}))
    if len(pairs) == 1:
        return pairs[0][0], pairs[0][1], pairs
    if not pairs and not any(g.org_id or g.project_id for g in principal.grants):
        return DEFAULT_DEVELOPMENT_SCOPE, DEFAULT_DEVELOPMENT_SCOPE, pairs
    return None, None, pairs


_SCOPED_ASSISTANT = frozenset(
    "list_fleets list_capacity get_quota list_workloads draft_workload file_request propose_research_plan".split()
)
_DRAFT_NOTE = "not submitted; call submit_workload with draft.spec (and draft.org_id/project_id) to submit it"


async def _run_assistant_tool(
    name: str, service: ControlPlaneService, principal: Principal, scope: McpScope, args: _Obj
) -> tp.Any:
    from eyvan.server.api.assistant import AssistantTools

    org_id, project_id = scope.require() if name in _SCOPED_ASSISTANT else scope.or_default()
    tools = AssistantTools(service, principal, org_id=org_id, project_id=project_id)
    tools.team_mode = scope.team_mode
    outcome = await tools.call(name, args)
    res = outcome.result
    if not outcome.ok:
        msg = str((res.get("error") if isinstance(res, dict) else None) or res)
        kind, sep, _ = msg.partition(": ")
        if sep and kind in _ERR_BY_NAME:
            raise McpToolError(msg, status=_ERR_BY_NAME[kind], kind=kind)
        raise McpToolError(msg, status=400)
    if isinstance(res, dict) and set(res) == {"error"}:
        raise McpToolError(str(res["error"]), status=404)
    if name == "draft_workload" and isinstance(res, dict) and res.get("drafted") and tools.drafts:
        return {**res, "note": _DRAFT_NOTE, "draft": tools.drafts[-1]}
    return res


async def _tracker_get(sc: McpScope, path: str, params: list[tuple[str, str]]) -> tp.Any:
    import httpx

    url, token = (sc.settings.tracker_url, sc.settings.tracker_token) if sc.settings else (None, None)
    if url is None:
        from eyvan.server.local.daemon import LocalDaemonError
        from eyvan.server.local.tracker import LocalTrackerError, read_tracker_record, read_tracker_token

        try:
            if (rec := read_tracker_record()) is not None:
                url, token = rec.url, read_tracker_token(rec)
        except (OSError, ValueError, LocalDaemonError, LocalTrackerError):
            url = None
    if url is None:
        raise McpToolError(_TRACKER_UNCONFIGURED, status=503)
    tr = getattr(sc.app.state, "tracking_transport", None) if sc.app else None
    hdrs = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        async with httpx.AsyncClient(transport=tr, timeout=30.0, trust_env=False, follow_redirects=False) as client:
            resp = await client.get(f"{url.rstrip('/')}{path}", params=tuple(params), headers=hdrs)
        payload = resp.json()
    except (httpx.HTTPError, ValueError):
        raise McpToolError("the run tracker is unreachable or returned invalid JSON", status=502) from None
    if resp.status_code != 200:
        detail = payload.get("detail") if isinstance(payload, dict) else None
        raise McpToolError(str(detail or f"tracker answered HTTP {resp.status_code}"), status=resp.status_code)
    return payload


async def _curated_call(name: str, svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> tp.Any:
    def _wl_doc(w: tp.Any) -> _Obj:
        base = _pick(w, "id state org_id project_id created_by created_at")
        return {**base, "name": w.spec.name, "accelerator_type": w.spec.accelerator_type}

    if name == "draft_easydel_launch":
        _opt_str(args, "easydel_trainer", req=True)
        if not isinstance(args.get("easydel_launch"), dict):
            raise McpToolError("easydel_launch must be an object with at least model and dataset", status=400)
        return await _run_assistant_tool("draft_workload", svc, p, sc, args)
    if name == "submit_workload":
        from eyvan.server.api.schemas import WorkloadSubmitRequest

        org_id, project_id = sc.require()
        key, pwid = _opt_str(args, "idempotency_key") or f"mcp-{uuid.uuid4().hex}", args.get("parent_workload_id")
        doc = {"org_id": org_id, "project_id": project_id, "spec": args.get("spec"), "parent_workload_id": pwid}
        try:
            req = WorkloadSubmitRequest.model_validate(doc)
        except ValidationError as exc:
            raise McpToolError(f"invalid workload: {_validation_text(exc)}", status=422) from None
        kw = dict(org_id=req.org_id, project_id=req.project_id, spec=req.spec, parent_workload_id=req.parent_workload_id)
        wl, replayed = await svc.submit_workload(p, idempotency_key=key, **kw)
        return {"submitted": True, "replayed": replayed, "idempotency_key": key, "workload": _wl_doc(wl)}
    if name == "get_workload":
        return (await svc.get_workload(p, _opt_str(args, "workload_id", req=True) or "")).model_dump(mode="json")
    if name == "cancel_workload":
        wid = _opt_str(args, "workload_id", req=True) or ""
        key = _opt_str(args, "idempotency_key") or f"mcp-cancel-{uuid.uuid4().hex}"
        if not isinstance(cascade := args.get("cascade", True), bool):
            raise McpToolError("cascade must be a boolean", status=400)
        wl, replayed = await svc.cancel_workload(p, wid, idempotency_key=key, cascade=cascade)
        return {"cancel_requested": True, "replayed": replayed, "workload": _wl_doc(wl)}
    if name == "get_workload_logs":
        from eyvan.worker.agent.client import CellAgentUnavailableError

        wid = _opt_str(args, "workload_id", req=True) or ""
        tail = _integer(args, "tail", default=DEFAULT_LOG_LINES, low=1, high=MAX_LOG_LINES)
        wl = await svc.get_workload(p, wid)
        if (ctrl := getattr(sc.app.state, "controller", None) if sc.app else None) is None:
            raise McpToolError("this plane serves no workload logs", status=503)
        try:
            text = await ctrl.workload_logs(wid)
        except CellAgentUnavailableError:
            text = (
                "cell agent unreachable; live output is unavailable right now. "
                "Archived output remains available via 'eyvan workload logs' once the run settles."
            )
        lines = str(text).splitlines()
        shown = "\n".join(lines[-tail:])
        clipped = len(shown) > MAX_LOG_CHARS
        meta = {"workload_id": wl.id, "state": wl.state, "total_lines": len(lines), "lines_shown": min(tail, len(lines))}
        return meta | {"truncated": clipped or len(lines) > tail, "logs": shown[-MAX_LOG_CHARS:] if clipped else shown}
    if name in {"approve_research_plan", "stop_research_plan"}:
        from eyvan.server.api.research_routes import plan_document

        plan_id = _opt_str(args, "plan_id", req=True) or ""
        if name == "stop_research_plan":
            await svc.stop_research_plan(p, plan_id, reason=_opt_str(args, "reason", 2000) or "")
        else:
            await svc.approve_research_plan(p, plan_id, credential_grants=sc.credential_grants)
        return plan_document(*await svc.describe_research_plan(p, plan_id))
    if name in {"list_runs", "get_run_metrics"}:
        org_id, project_id = sc.require()
        svc.authorizer.require(p, Permission.READ, org_id=org_id, project_id=project_id)
        sp = [("org_id", org_id), ("project_id", project_id)]
        if name == "list_runs":
            params = [*sp, ("limit", str(_integer(args, "limit", default=50, low=1, high=200)))]
            if (st := _opt_str(args, "status", 32)) is not None:
                params.append(("status", st))
            payload = await _tracker_get(sc, "/api/v1/tracking/runs", params)
            runs = payload.get("runs", []) if isinstance(payload, dict) else []
            rf = "run_id name group status workload_id attempts last_step updated_at keys_count".split()
            rows = [{k: r.get(k) for k in rf} for r in runs if isinstance(r, dict)]
            return {"org_id": org_id, "project_id": project_id, "runs": rows}
        run_id = _opt_str(args, "run_id", 128, req=True) or ""
        if not _RUN_ID.fullmatch(run_id):
            raise McpToolError("run_id must match [A-Za-z0-9][A-Za-z0-9._-]{0,127}", status=400)
        pts = _integer(args, "points", default=50, low=1, high=1000)
        x_axis, keys = _opt_str(args, "x", 128) or "step", args.get("keys")
        if keys is not None:
            ok_k = isinstance(keys, list) and 1 <= len(keys) <= 16
            if not (ok_k and all(isinstance(k, str) and _METRIC_KEY.fullmatch(k) for k in keys)):
                raise McpToolError("keys must be a list of 1 to 16 metric names", status=400)
        raw_d = await _tracker_get(sc, f"/api/v1/tracking/runs/{run_id}", sp)
        detail = raw_d if isinstance(raw_d, dict) else {}
        avail = [str(k) for k in detail.get("keys", ()) if isinstance(k, str)]
        sel, series = list(keys) if keys is not None else avail[:8], []
        if sel:
            q = [*sp, ("x", x_axis), ("points", str(pts)), *(("key", k) for k in sel)]
            pl = await _tracker_get(sc, f"/api/v1/tracking/runs/{run_id}/series", q)
            series = pl.get("series", []) if isinstance(pl, dict) else []
        rf = "run_id name status workload_id attempts last_step updated_at summary".split()
        sf = "key rank points total downsampled nonfinite".split()
        s_rows = [{k: i.get(k) for k in sf} for i in series if isinstance(i, dict)]
        out = {"run": {k: detail.get(k) for k in rf}, "available_keys": avail[:100], "x": x_axis}
        return out | {"series": s_rows, "point_format": "[x, mean, min, max]"}
    from eyvan.server.api import mcp_api_bridge

    if name == "eyvan_api_operations":
        if sc.app is None:
            raise McpToolError("this plane publishes no API catalogue", status=503)
        area, search = _opt_str(args, "area", 64), _opt_str(args, "search", 200)
        return mcp_api_bridge.list_operations(sc.app, area=area, search=search)
    if (req := sc.request) is None:
        raise McpToolError("the API tools are only available over the MCP HTTP endpoint", status=503)
    dev_auth = bool(sc.settings and sc.settings.dev_auth_enabled)
    if not req.headers.get("authorization") and not dev_auth:
        msg = "the API tools act with your bearer token; connect with an `Authorization: Bearer <token>` header"
        raise McpToolError(msg, status=401)
    m_raw = "GET" if name == "eyvan_api_get" else args.get("method")
    if name != "eyvan_api_get" and (not isinstance(m_raw, str) or m_raw.upper() not in mcp_api_bridge.WRITE_METHODS):
        raise McpToolError("method must be POST, PUT, PATCH or DELETE (use eyvan_api_get to read)", status=400)
    try:
        kw = {k: args.get(k) for k in ("path", "query", "body", "idempotency_key")}
        kw |= {"method": str(m_raw).upper(), "dev_auth": dev_auth, "default_scope": (sc.org_id, sc.project_id)}
        return await mcp_api_bridge.dispatch(req, **kw)
    except mcp_api_bridge.ApiBridgeError as exc:
        raise McpToolError(exc.message, status=exc.status, kind=exc.kind, idempotency_key=exc.idempotency_key) from None


for _spec in ASSISTANT_TOOL_SPECS:
    _n, _d = str(_spec["name"]), str(_spec["description"])
    if _n == "draft_workload":
        _d = _d.replace("NOT", "not") + " Returns the draft; submit with submit_workload."
    _ak = "w_closed" if _n in {"file_request", "propose_research_plan"} else "ro"
    _h = functools.partial(_run_assistant_tool, _n)
    register_tool(McpTool(_n, _d, dict(_spec["parameters"]), _h, _n in _SCOPED_ASSISTANT, dict(_ANNS[_ak])))

_D_PROPS = TOOLS["draft_workload"].input_schema.get("properties") or {}
_EASYDEL_SCHEMA = _schema(extra={k: v for k, v in _D_PROPS.items() if k not in {"command", "org_id", "project_id"}})
_EASYDEL_SCHEMA["required"] = ["name", "easydel_trainer", "easydel_launch"]
_CURATED_TABLE = f"""
draft_easydel_launch;;1;;ro;;;;Render a runnable EasyDeL eLarge launch and return a draft workload (not submitted).
submit_workload;;1;;w_open;;*spec:o idempotency_key:s parent_workload_id:s;;\
Submit a workload NOW via POST /api/v1/workloads (spec or draft).
get_workload;;0;;ro;;*workload_id:s;;One workload's full record: state, spec, attempts, scheduling reason.
cancel_workload;;0;;d_idemp;;*workload_id:s cascade:b idempotency_key:s;;Cancel a workload NOW (and children).
get_workload_logs;;0;;ro;;*workload_id:s tail:i;;\
Last `tail` lines (default {DEFAULT_LOG_LINES}, max {MAX_LOG_LINES}) of workload output.
approve_research_plan;;0;;w_open;;*plan_id:s;;Approve your proposed research plan NOW (owner only) to start it.
stop_research_plan;;0;;d_open;;*plan_id:s reason:s;;Stop a research plan NOW and cancel its running workloads.
list_runs;;1;;ro;;status:s limit:i;;Experiment-tracking runs (eyvan.track) in a project, newest first.
get_run_metrics;;1;;ro;;*run_id:s keys:[s] points:i x:s;;Metric series of one tracked run (default 50 points).
eyvan_api_operations;;0;;ro;;area:s search:s;;\
List HTTP API operations callable via eyvan_api_get/call (filter by area/search).
eyvan_api_get;;0;;ro_idemp;;*path:s query:o;;Call one catalogued GET API operation as you and return {{status, body}}.
eyvan_api_call;;0;;d_open;;*method:POST|PUT|PATCH|DELETE *path:s query:o body:a idempotency_key:s;;\
Call one catalogued POST/PUT/PATCH/DELETE API operation NOW as you and return {{status, body}}.
"""
for _line in _CURATED_TABLE.strip().splitlines():
    _n, _sc, _ak, _fs, _d = _line.split(";;")
    _sch = _EASYDEL_SCHEMA if _n == "draft_easydel_launch" else _schema(_fs)
    register_tool(McpTool(_n, _d, _sch, functools.partial(_curated_call, _n), _sc == "1", dict(_ANNS[_ak])))


async def call_tool(
    tool: McpTool, arguments: _Obj, *, service: ControlPlaneService, principal: Principal, scope: McpScope
) -> _Obj:
    req = scope.request
    auth = req.headers.get("authorization", "").strip() if req else ""
    dev = req.headers.get(LOCAL_DEVELOPMENT_CREDENTIAL_HEADER, "").strip() if req else ""
    secrets = tuple(v for v in (auth, auth.partition(" ")[2].strip(), dev) if len(v) >= 8)

    def _out(val: tp.Any, error: bool = False) -> _Obj:
        return {"content": [{"type": "text", "text": bounded_text(val, secrets=secrets)}], "isError": error}

    args, props = dict(arguments), tool.input_schema.get("properties") or {}
    if tool.input_schema.get("additionalProperties") is False and (unknown := sorted(set(args) - set(props))):
        return _out({"error": f"unknown argument(s): {', '.join(unknown)}", "status": 400}, True)
    if missing := [n for n in tool.input_schema.get("required") or () if args.get(n) is None]:
        return _out({"error": f"missing argument(s): {', '.join(missing)}", "status": 400}, True)
    try:
        if tool.scoped:
            oid, pid = _opt_str(args, "org_id", 128), _opt_str(args, "project_id", 128)
            args.pop("org_id", None)
            args.pop("project_id", None)
            scope = replace(scope, org_id=oid or scope.org_id, project_id=pid or scope.project_id)
        return _out(await tool.handler(service, principal, scope, args))
    except McpToolError as exc:
        return _out(exc.document(), True)
    except svc_err.EyvanServiceError as exc:
        code = next((_ERR_BY_NAME[c.__name__] for c in type(exc).__mro__ if c.__name__ in _ERR_BY_NAME), 400)
        return _out(McpToolError(str(exc), status=code, kind=type(exc).__name__).document(), True)
    except (ValidationError, TypeError, ValueError) as exc:
        detail = _validation_text(exc) if isinstance(exc, ValidationError) else str(exc)[:500]
        return _out({"error": f"invalid arguments: {detail}", "status": 400}, True)
    except HTTPException as exc:
        return _out({"error": str(exc.detail)[:500], "status": exc.status_code}, True)
    except Exception as exc:
        logger.error("mcp tool %s failed with %s", tool.name, type(exc).__name__, exc_info=True)
        return _out({"error": f"internal error running {tool.name}", "status": 500}, True)


def origin_allowed(origin: str, *, public_url: str, host_header: str, scheme: str) -> bool:
    def _norm(value: str) -> str | None:
        try:
            s = urlsplit(value.strip())
            port = s.port
        except ValueError:
            return None
        sc, host = s.scheme.lower(), (s.hostname or "").lower()
        if sc not in {"http", "https"} or not host:
            return None
        port = None if port in {None, 80 if sc == "http" else 443} else port
        return f"{sc}://{f'[{host}]' if ':' in host else host}{f':{port}' if port is not None else ''}"

    if (presented := _norm(origin)) is None:
        return False
    if presented == _norm(public_url):
        return True
    own = _norm(f"{scheme}://{host_header}") if host_header else None
    return own is not None and (urlsplit(own).hostname or "") in _LOOPBACK_HOSTS and presented == own


def register_mcp_routes(app: FastAPI, *, settings: EyvanSettings, service: ControlPlaneService) -> None:
    """Mount ``POST /api/v1/mcp`` (JSON-RPC) and its stateless ``GET``/``DELETE`` 405 answers."""

    from eyvan.server.api.auth import authenticated_principal as auth_p

    app.state.mcp_settings = settings
    too_big = f"MCP messages are limited to {MAX_REQUEST_BYTES} bytes"

    def _safe_origin(request: Request) -> None:
        origin, host, sch = request.headers.get("origin"), request.headers.get("host", ""), request.url.scheme
        if origin and not origin_allowed(origin, public_url=settings.public_url, host_header=host, scheme=sch):
            raise HTTPException(status.HTTP_403_FORBIDDEN, "MCP requests from this origin are refused")

    def _ok(mid: tp.Any, res: tp.Any) -> JSONResponse:
        return JSONResponse({"jsonrpc": "2.0", "id": mid, "result": res})

    def _err(code: int, msg: str, mid: tp.Any = None, *, http: int = 200) -> JSONResponse:
        return JSONResponse({"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": msg}}, status_code=http)

    def _bad(msg: str, http: int = 400, mid: tp.Any = None) -> JSONResponse:
        return _err(INVALID_REQUEST, msg, mid, http=http)

    @app.post(MCP_PATH, tags=["mcp"], response_model=None, dependencies=[Depends(_safe_origin)])
    async def mcp_endpoint(request: Request, principal: Principal = Depends(auth_p)) -> Response:
        ct = request.headers.get("content-type", "application/json").split(";", 1)[0].strip().lower()
        ver, cl = request.headers.get("mcp-protocol-version"), request.headers.get("content-length")
        if ct != "application/json":
            return _bad("Content-Type must be application/json", 415)
        if ver is not None and ver not in SUPPORTED_PROTOCOL_VERSIONS:
            return _bad(f"unsupported MCP-Protocol-Version; supported: {', '.join(SUPPORTED_PROTOCOL_VERSIONS)}")
        if cl is not None and not (cl.strip().isdigit() and int(cl) <= MAX_REQUEST_BYTES):
            return _bad(too_big, 413)
        raw_body = bytearray()
        async for chunk in request.stream():
            if len(raw_body) + len(chunk) > MAX_REQUEST_BYTES:
                return _bad(too_big, 413)
            raw_body.extend(chunk)
        try:
            msg = json.loads(raw_body)
        except (ValueError, UnicodeDecodeError):
            return _err(PARSE_ERROR, "Parse error", http=400)
        if isinstance(msg, list):
            return _bad("JSON-RPC batches are not supported; send one message per POST")
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            return _bad("Invalid Request: expected one JSON-RPC 2.0 object")
        method, no_m = msg.get("method"), "Invalid Request: no method"
        if "id" not in msg:
            return Response(status_code=202) if isinstance(method, str) else _bad(no_m)
        mid = msg["id"]
        if isinstance(mid, bool) or not isinstance(mid, (int, str)):
            return _bad("Invalid Request: id must be a string or integer")
        if not isinstance(method, str):
            return Response(status_code=202) if ("result" in msg or "error" in msg) else _bad(no_m, 400, mid)
        if not isinstance(params := ({} if msg.get("params") is None else msg.get("params")), dict):
            return _err(INVALID_PARAMS, "params must be an object", mid)
        if method == "initialize":
            from eyvan._version import __version__

            rv = params.get("protocolVersion")
            pver = rv if rv in SUPPORTED_PROTOCOL_VERSIONS else LATEST_PROTOCOL_VERSION
            info, caps = {"name": "eyvan", "version": __version__}, {"tools": {"listChanged": False}}
            res = {"protocolVersion": pver, "capabilities": caps, "serverInfo": info, "instructions": _INSTRUCTIONS}
            return _ok(mid, res)
        if method in {"ping", "tools/list"}:
            return _ok(mid, {} if method == "ping" else {"tools": [t.listing() for t in TOOLS.values()]})
        if method != "tools/call":
            return _err(METHOD_NOT_FOUND, f"Method not found: {method[:100]}", mid)
        if (tool := TOOLS.get(name) if isinstance(name := params.get("name"), str) else None) is None:
            return _err(INVALID_PARAMS, f"unknown tool {str(name)[:100]!r}", mid)
        if not isinstance(arguments := ({} if params.get("arguments") is None else params.get("arguments")), dict):
            return _err(INVALID_PARAMS, "arguments must be an object", mid)
        g_org, g_proj, cands = _granted_scope(principal)
        oid = (request.headers.get("x-eyvan-org", "").strip()[:128] or None) or g_org
        pid = (request.headers.get("x-eyvan-project", "").strip()[:128] or None) or g_proj
        cg = getattr(request.state, "credential_grants", None)
        scope = McpScope(oid, pid, settings.team_mode, cands, settings, request.app, cg, request)
        return _ok(mid, await call_tool(tool, arguments, service=service, principal=principal, scope=scope))

    @app.api_route(MCP_PATH, methods=["GET", "DELETE"], tags=["mcp"], include_in_schema=False, response_model=None)
    async def mcp_no_stream() -> Response:
        msg = "this MCP endpoint is stateless; POST JSON-RPC messages to it"
        return JSONResponse({"detail": msg}, status_code=405, headers={"Allow": "POST"})


__all__ = tuple(
    "MAX_REQUEST_BYTES MAX_RESULT_CHARS MCP_PATH SUPPORTED_PROTOCOL_VERSIONS TOOLS McpScope McpTool "
    "McpToolError bounded_text call_tool origin_allowed register_mcp_routes register_tool".split()
)
