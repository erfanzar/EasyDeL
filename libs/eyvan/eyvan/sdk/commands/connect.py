# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""``eyvan connect`` -- point this machine at a control plane somebody else runs."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass, field, replace
from urllib.parse import urlsplit, urlunsplit

import click

from eyvan.sdk.commands.common import emit_json, json_option, scope_options

if tp.TYPE_CHECKING:
    from eyvan.sdk.commands.state import CliSession

DEFAULT_CONTROL_PLANE_PORT = 8080
_DEFAULT_ORG_ID = _DEFAULT_PROJECT_ID = "default"


@dataclass(frozen=True, slots=True)
class ConnectTarget:
    """The plane this command resolved, before anything is saved."""

    url: str
    reachable: bool
    detail: str = ""
    fleets: tuple[str, ...] = ()
    pools: int = 0
    subject: str | None = None
    roles: tuple[str, ...] = ()


@dataclass
class ConnectOutcome:
    """What was found and what, if anything, was written."""

    target: ConnectTarget
    saved_context: str | None = None
    scope: tuple[str, str] = (_DEFAULT_ORG_ID, _DEFAULT_PROJECT_ID)
    notes: list[str] = field(default_factory=list)


def resolve_url(host: str, port: int | None, *, scheme: str | None = None) -> str:
    """Build the control-plane URL from a bare host, host:port, or full URL."""
    from eyvan.sdk.client.endpoint import ControlPlaneEndpoint

    if not (value := host.strip()):
        raise ValueError("a host is required")
    split = urlsplit(value if "://" in value else f"{scheme or 'http'}://{value}")
    if not split.hostname:
        raise ValueError(f"{host!r} does not name a host")
    resolved_port = port or split.port or DEFAULT_CONTROL_PLANE_PORT
    hostname = f"[{split.hostname}]" if ":" in split.hostname else split.hostname
    raw = urlunsplit((split.scheme, f"{hostname}:{resolved_port}", split.path.rstrip("/"), "", ""))
    return ControlPlaneEndpoint.parse(raw).url


def _json(response: object) -> object:
    try:
        return response.json()  # type: ignore[attr-defined]
    except Exception:
        return None


def _fleets_and_count(response: object) -> tuple[tuple[str, ...], int]:
    if getattr(response, "status_code", 200) != 200:
        return (), 0
    payload = _json(response)
    items: list[dict[str, tp.Any]] | None = None
    if isinstance(payload, list) and (not payload or any(isinstance(i, dict) for i in payload)):
        items = [i for i in payload if isinstance(i, dict)]
    elif isinstance(payload, dict) and isinstance(pools := payload.get("pools"), list):
        items = [i for i in pools if isinstance(i, dict)]
    if items is not None:
        names = (item.get("fleet_name") or item.get("fleet") for item in items)
        return tuple(sorted({name for name in names if isinstance(name, str) and name})), len(items)
    if isinstance(payload, list):
        return tuple(sorted({name for name in payload if isinstance(name, str) and name})), 0
    return (), 0


def _candidate_submit_scopes(payload: object, org_id: str, project_id: str) -> tuple[tuple[str, str], ...]:
    scopes: list[tuple[str, str]] = []

    def add(org: object, proj: object) -> None:
        if isinstance(org, str) and org and isinstance(proj, str) and proj and (org, proj) not in scopes:
            scopes.append((org, proj))

    add(org_id, project_id)
    if isinstance(payload, dict):
        for scope in payload.get("scopes") or ():
            if isinstance(scope, dict) and not (isinstance(p := scope.get("permissions"), list) and "submit" not in p):
                add(scope.get("org_id"), scope.get("project_id"))
        for grant in payload.get("grants") or ():
            if isinstance(grant, dict) and grant.get("role") != "project_viewer" and (g_org := grant.get("org_id")):
                add(g_org, grant.get("project_id") or project_id or _DEFAULT_PROJECT_ID)
    return tuple(scopes)


def _discover_submit_capacity(
    client: tp.Any, base: str, headers: tp.Mapping[str, str], payload: object, org_id: str, project_id: str
) -> tuple[tuple[str, ...], int]:
    for s_org, s_proj in _candidate_submit_scopes(payload, org_id, project_id):
        params = {"org_id": s_org, "project_id": s_proj}
        cap = client.get(f"{base}/api/v1/capacity", headers=headers, params=params)
        if cap.status_code == 200:
            return _fleets_and_count(cap)
        if cap.status_code not in (401, 403):
            if (fleets := client.get(f"{base}/api/v1/fleets", headers=headers, params=params)).status_code == 200:
                return _fleets_and_count(fleets)
    return (), 0


def probe(
    url: str,
    *,
    token: str | None = None,
    headers: tp.Mapping[str, str] | None = None,
    org_id: str = _DEFAULT_ORG_ID,
    project_id: str = _DEFAULT_PROJECT_ID,
    timeout_s: float = 10.0,
) -> ConnectTarget:
    """Probe the plane's health, identity, and available capacity without modifying state."""
    import httpx

    from eyvan._internal.plane_tls import control_plane_httpx_options
    from eyvan.sdk.team_credentials import plane_trust_httpx_options

    req_headers = {**(headers or {}), **({"Authorization": f"Bearer {token}"} if token else {})}
    base = url.rstrip("/")
    try:
        verify: tp.Any = plane_trust_httpx_options(base) or control_plane_httpx_options()
        with httpx.Client(timeout=timeout_s, trust_env=False, **verify) as client:
            if (health := client.get(f"{base}/api/v1/health", headers=req_headers)).status_code != 200:
                return ConnectTarget(url, False, f"control plane answered {health.status_code} on /health")
            if (session := client.get(f"{base}/api/v1/session", headers=req_headers)).status_code in (401, 403):
                msg = (
                    "the control plane is up but refused this identity; ask whoever runs it for a token and pass --token"
                )
                return ConnectTarget(url, False, msg)
            payload = _json(session)
            pools = client.get(
                f"{base}/api/v1/capacity-pools", headers=req_headers, params={"org_id": org_id, "project_id": project_id}
            )
            fleets, count = (
                _fleets_and_count(pools)
                if pools.status_code == 200
                else _discover_submit_capacity(client, base, req_headers, payload, org_id, project_id)
                if pools.status_code in (401, 403)
                else ((), 0)
            )
    except httpx.HTTPError as error:
        return ConnectTarget(url, False, f"could not reach {base}: {error}")

    sub, grants = (payload.get("subject"), payload.get("grants")) if isinstance(payload, dict) else (None, None)
    roles = (
        tuple(sorted({g["role"] for g in grants if isinstance(g, dict) and isinstance(g.get("role"), str)}))
        if isinstance(grants, list)
        else ()
    )
    return ConnectTarget(base, True, "", fleets, count, sub if isinstance(sub, str) else None, roles)


def choose_fleet(target: ConnectTarget, requested: str | None) -> tuple[str | None, str | None]:
    """Return ``(fleet_to_save, optional_note)`` for a probed target."""
    if requested:
        warn = target.fleets and requested not in target.fleets
        return requested, (f"{requested!r} is not applied on this plane yet; saved anyway" if warn else None)
    if len(target.fleets) == 1:
        return target.fleets[0], None
    if not target.fleets:
        return None, "this plane has no fleet applied yet; run `eyvan connect --fleet NAME` once one exists"
    return None, f"this plane has several fleets: {', '.join(target.fleets)}; re-run with --fleet NAME"


def connect(
    session: CliSession,
    *,
    host: str,
    port: int | None,
    fleet: str | None,
    token: str | None,
    org_id: str | None,
    project_id: str | None,
    probe_plane: tp.Callable[..., ConnectTarget] = probe,
) -> ConnectOutcome:
    """Resolve a plane and save it as the active context when one fleet is clear."""
    from eyvan.sdk.client.endpoint import ControlPlaneEndpoint
    from eyvan.server.local.auth import LOCAL_DEVELOPMENT_CREDENTIAL_HEADER

    url = resolve_url(host, port)
    headers = session.identity.headers()
    if not ControlPlaneEndpoint.parse(url).is_loopback:
        headers.pop(LOCAL_DEVELOPMENT_CREDENTIAL_HEADER, None)
    target = probe_plane(
        url,
        token=token,
        headers=headers,
        org_id=org_id or session.org_id or _DEFAULT_ORG_ID,
        project_id=project_id or session.project_id or _DEFAULT_PROJECT_ID,
    )
    if not target.reachable:
        return ConnectOutcome(target)
    chosen, note = choose_fleet(target, fleet)
    notes = [note] if note else []
    if chosen is None:
        return ConnectOutcome(target, notes=notes)
    session.overrides = replace(session.overrides, base_url=url)
    ctx = session.select_context(chosen, org_id=org_id, project_id=project_id)
    return ConnectOutcome(target, chosen, (ctx.org_id, ctx.project_id), notes)


def render(outcome: ConnectOutcome) -> str:
    """Render human-readable output for one connect attempt."""
    t = outcome.target
    if not t.reachable:
        return f"could not connect to {t.url}: {t.detail}"
    lines = [f"connected to {t.url}"]
    if t.subject:
        roles = f" · {', '.join(t.roles)}" if t.roles else ""
        lines.append(f"  you are {t.subject}{roles}")
    lines.extend((f"  {len(t.fleets)} fleet(s), {t.pools} capacity pool(s)", *(f"  {n}" for n in outcome.notes)))
    if outcome.saved_context:
        org, project = outcome.scope
        lines.extend(
            (
                f"  saved as the active context: {outcome.saved_context} ({org}/{project})",
                "",
                "  eyvan capacity list            what you can submit to",
                "  eyvan run --tpu SHAPE -- CMD   submit from this directory",
                f"  open {t.url}/".ljust(33) + "the same dashboard everyone else sees",
            )
        )
    return "\n".join(lines)


@click.command("connect")
@click.option("--host", required=True, help="Control plane host, host:port, or full URL.")
@click.option(
    "--port",
    type=int,
    default=None,
    help=f"Port, when the host does not carry one  [default: {DEFAULT_CONTROL_PLANE_PORT}]",
)
@click.option("--fleet", help="Fleet to make active. Only needed when the plane has more than one.")
@click.option("--token", envvar="EYVAN_TOKEN", help="Bearer credential, when the plane requires one.")
@scope_options(org_help="Organization to work in.", project_help="Project to work in.")
@json_option("Emit the result as JSON.")
@click.pass_obj
def connect_command(session: CliSession, as_json: bool, **kw: tp.Any) -> None:
    """Point this machine at a control plane somebody else runs.

    For the team case Eyvan's own setup path does not cover: one CPU server runs
    the plane, everybody else submits to it from their own checkout. Saves the
    address so later commands need no flags, and reports what the plane holds so
    nobody has to know a fleet name before seeing the fleet.

    Reads only. The credential is never written to disk.
    """
    try:
        outcome = connect(session, **kw)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    t = outcome.target
    if as_json:
        doc: dict[str, tp.Any] = {
            **{k: getattr(t, k) for k in ("url", "reachable", "pools", "subject")},
            "detail": t.detail or None,
            "fleets": list(t.fleets),
            "saved_context": outcome.saved_context,
            "notes": outcome.notes,
        }
        emit_json(doc)
    else:
        click.echo(render(outcome))
    if not t.reachable:
        raise SystemExit(1)


def register_connect_commands(group: click.Group) -> None:
    """Attach the connect command to the CLI root."""
    group.add_command(connect_command)


__all__ = (
    "DEFAULT_CONTROL_PLANE_PORT",
    "ConnectOutcome",
    "ConnectTarget",
    "choose_fleet",
    "connect",
    "connect_command",
    "probe",
    "register_connect_commands",
    "render",
    "resolve_url",
)
