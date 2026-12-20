# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Team accounts from the CLI: ``eyvan login``/``logout``, ``eyvan users``, ``eyvan tokens``."""

from __future__ import annotations

import socket
import sys
import typing as tp
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

import click

from eyvan.sdk.commands import common

if tp.TYPE_CHECKING:
    import httpx

    from eyvan._internal.json_types import JsonValue
    from eyvan.sdk.commands.state import CliSession, WorkloadScope
    from eyvan.sdk.team_credentials import PlaneTrust

_ROLES = click.Choice(
    ("fleet_admin", "org_admin", "project_admin", "project_operator", "project_submitter", "project_viewer")
)
_TIERS = click.Choice(("admin", "trusted", "user"))
_CONNECT_ATTR = "connect_plane"
_opt = click.option
users = click.Group("users", help="Team accounts on this plane (team mode).")
tokens = click.Group("tokens", help="Your personal API tokens (team mode).")


def __getattr__(name: str) -> tp.Any:
    if name == _CONNECT_ATTR:
        from eyvan.sdk.commands.connect import connect as value

        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _req(method: str, path: str, session: CliSession, **kw: tp.Any) -> dict[str, tp.Any]:
    payload = session.client.request(method, path, **kw)
    if not isinstance(payload, dict):
        raise click.ClickException("the plane returned an unexpected answer")
    return payload


def _objs(value: object) -> list[dict[str, tp.Any]]:
    return [i for i in value if isinstance(i, dict)] if isinstance(value, list) else []


def _emit(as_json: bool, payload: tp.Any, text: str) -> None:
    if as_json:
        common.emit_json(payload)
    else:
        click.echo(text)


def _http(url: str, trust: PlaneTrust | None = None) -> httpx.Client:
    import httpx

    from eyvan._internal.plane_tls import control_plane_httpx_options as plane_opts
    from eyvan.sdk import team_credentials as tc
    from eyvan.sdk.client.endpoint import ControlPlaneEndpoint

    ep = ControlPlaneEndpoint.parse(url)
    opts = tc.plane_trust_httpx_options(url) or plane_opts()
    verify: dict[str, tp.Any] = {"verify": trust.ssl_context()} if trust else opts
    return httpx.Client(base_url=url, timeout=20.0, trust_env=not ep.is_loopback, **verify)


def _resolve_trust(url: str, *, ca_file: str | None, fingerprint: str | None, can_prompt: bool) -> PlaneTrust | None:
    import ssl

    from eyvan._internal.plane_tls import control_plane_ssl_context
    from eyvan.sdk import team_credentials as tc

    if ca_file is not None:
        try:
            return tc.PlaneTrust.from_pem(tc.TRUST_CA, Path(ca_file).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise click.ClickException(f"--ca-file {ca_file}: {exc}") from exc
    if not url.startswith("https://"):
        if fingerprint is not None:
            raise click.UsageError("--fingerprint only applies to an https:// plane")
        return None
    sp = urlsplit(url)
    addr = (sp.hostname or "", sp.port or 443)
    expected = None
    if fingerprint is not None:
        try:
            expected = tc.normalize_fingerprint(fingerprint)
        except ValueError as exc:
            raise click.BadParameter(str(exc), param_hint="--fingerprint") from exc
    else:
        ctx = control_plane_ssl_context() or ssl.create_default_context()
        try:
            with socket.create_connection(addr, timeout=10) as raw, ctx.wrap_socket(raw, server_hostname=addr[0]):
                return None
        except ssl.SSLCertVerificationError:
            pass
        except OSError:
            return None
    try:
        trust = tc.PlaneTrust.from_pem(tc.TRUST_PINNED, ssl.get_server_certificate(addr, timeout=10))
    except (OSError, ValueError) as exc:
        raise click.ClickException(f"could not read the TLS certificate of {url}: {exc}") from exc
    shown = tc.display_fingerprint(trust.fingerprint)
    if expected is not None:
        if trust.fingerprint != expected:
            raise click.ClickException(f"{url} presented {shown}, not --fingerprint; refusing to send password")
        return trust
    hdr = f"{url} uses an untrusted certificate.\n  fingerprint {shown}"
    msg = f"{hdr}\n  Compare via `openssl x509 -fingerprint -sha256`"
    if not can_prompt:
        raise click.ClickException(f"{msg};\n  then re-run with --fingerprint {shown} (or --ca-file FILE)")
    click.echo(msg + ".", err=True)
    if not click.confirm("Trust this certificate for this plane?", default=False, err=True):
        raise click.ClickException("certificate not trusted; nothing was sent")
    return trust


def _detail(resp: httpx.Response) -> str:
    try:
        p = resp.json()
    except ValueError:
        return resp.text[:300] or f"HTTP {resp.status_code}"
    return str(p["detail"]) if isinstance(p, dict) and p.get("detail") else f"HTTP {resp.status_code}"


def _borrow(row: tp.Mapping[str, tp.Any]) -> bool | None:
    r = row.get("rules")
    v = r.get("can_borrow") if isinstance(r, dict) and isinstance(r.get("can_borrow"), bool) else row.get("can_borrow")
    return v if isinstance(v, bool) else None


@click.command("login")
@click.argument("url")
@_opt("--username", "--email", "email")
@_opt("--invite")
@_opt("--display-name", default="")
@_opt("--password-stdin", is_flag=True)
@_opt("--fleet")
@_opt("--ca-file", type=click.Path(exists=True, dir_okay=False))
@_opt("--fingerprint")
@common.json_option("Emit the result as JSON.")
@click.pass_obj
def login(session: CliSession, url: str, **opts: tp.Any) -> None:
    """Sign in to a team Eyvan plane and remember a personal token for it."""
    import httpx

    from eyvan.sdk import team_credentials as tc
    from eyvan.sdk.client.endpoint import ControlPlaneEndpoint
    from eyvan.sdk.commands.connect import resolve_url

    if opts["ca_file"] is not None and opts["fingerprint"] is not None:
        raise click.UsageError("pass --ca-file or --fingerprint, not both")
    if opts["invite"] is not None and opts["email"] is not None:
        raise click.UsageError("pass --invite or --email/--username, not both")
    invite_tok = str(opts["invite"]).strip() if opts["invite"] is not None else None
    if invite_tok is not None:
        if "/accept-invite/" in invite_tok:
            invite_tok = invite_tok.split("/accept-invite/", 1)[1].split("?")[0].split("#")[0].split("/")[0].strip()
        if not invite_tok:
            raise click.BadParameter("invite token must not be empty", param_hint="--invite")
    try:
        base = resolve_url(url, None)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    ep = ControlPlaneEndpoint.parse(base)
    stdin = bool(opts["password_stdin"])
    if not ep.is_loopback and ep.url.startswith("http://"):
        click.echo("warning: plain HTTP; password/token cross the network unencrypted. Enable TLS.", err=True)
    can_prompt = not stdin and sys.stdin.isatty()
    trust = _resolve_trust(ep.url, ca_file=opts["ca_file"], fingerprint=opts["fingerprint"], can_prompt=can_prompt)

    def _pw(p: str, c: bool = False) -> str:
        return sys.stdin.readline().rstrip("\n") if stdin else click.prompt(p, hide_input=True, confirmation_prompt=c)

    with _http(base, trust) as client:
        try:
            st = client.get("/api/v1/team/status")
        except httpx.HTTPError as exc:
            raise click.ClickException(f"could not reach {base}: {exc}") from exc
        if st.status_code != 200 or not st.json().get("team_mode"):
            raise click.ClickException(f"{base} does not run team accounts; use `eyvan connect` instead")
        if invite_tok is not None:
            prev = client.post("/api/v1/team/invites/preview", json={"token": invite_tok})
            if prev.status_code != 200:
                raise click.ClickException(f"invite check failed: {_detail(prev)}")
            if not isinstance(p := prev.json(), dict):
                raise click.ClickException("the plane returned an unexpected answer")
            address = str(p.get("email") or p.get("subject") or "")
            if not opts["as_json"]:
                click.echo(f"redeeming invite for {p.get('subject') or address} ({address})", err=True)
            pw = _pw("Set password", True)
            acc_j = {"token": invite_tok, "password": pw, "display_name": opts["display_name"]}
            if (acc := client.post("/api/v1/team/invites/accept", json=acc_j)).status_code != 200:
                raise click.ClickException(f"could not accept invite: {_detail(acc)}")
        else:
            address = opts["email"] or click.prompt("User name or email")
            pw = _pw("Password")
        login_body = {"email": address, "password": pw, "token_name": f"cli-{socket.gethostname()}"[:64] or "cli"}
        if (resp := client.post("/api/v1/team/login", json=login_body)).status_code != 200:
            raise click.ClickException(f"sign-in failed: {_detail(resp)}")
        body = resp.json()
        mine = client.get("/api/v1/team/me", headers={"Authorization": f"Bearer {body.get('token')}"})
    me_d: dict[str, tp.Any] = m if mine.status_code == 200 and isinstance(m := mine.json(), dict) else {}
    store = tc.TeamCredentialStore()
    u = body.get("user") or {}
    sub = u.get("subject", "")
    mail = u.get("email", address)
    cred = tc.TeamCredential(ep.url, body["token"], body["record"]["id"], sub, mail, trust=trust)
    try:
        store.put(cred)
    except (OSError, tc.TeamCredentialError) as exc:
        raise click.ClickException(f"signed in, but could not save the token: {exc}") from exc
    grants = _objs(me_d.get("grants", []))
    pairs = {(str(g["org_id"]), str(g["project_id"])) for g in grants if g.get("org_id") and g.get("project_id")}
    orgs = {str(g["org_id"]) for g in grants if g.get("org_id")}
    org_id, proj_id = next(iter(pairs)) if len(pairs) == 1 else (None, None)
    org_id = next(iter(orgs)) if not pairs and len(orgs) == 1 else org_id
    c_fn = getattr(sys.modules[__name__], _CONNECT_ATTR)
    flt = opts["fleet"]
    outcome = c_fn(session, host=ep.url, port=None, fleet=flt, token=cred.token, org_id=org_id, project_id=proj_id)
    notes = list(outcome.notes)
    saved = outcome.saved_context
    if saved is None:
        saved, _ = session.save_plane_context(ep.url, org_id=org_id, project_id=proj_id)
        notes = [n for n in notes if "eyvan connect" not in n and "re-run with --fleet" not in n]
        notes.append("later commands target this plane; pick a fleet with `eyvan use FLEET` when it has several")
    uv: dict[str, tp.Any] = me_d["user"] if isinstance(me_d.get("user"), dict) else (u if isinstance(u, dict) else {})
    tier = str(me_d.get("tier") or uv.get("tier") or ("admin" if me_d.get("fleet_admin") else "user"))
    rules = uv["rules"] if isinstance(uv.get("rules"), dict) else {}
    guar = rules.get("guaranteed_tpu_units")
    mx = rules.get("max_tpu_units")
    fleets = [str(n) for n in (getattr(getattr(outcome, "target", None), "fleets", ()) or ())]
    g_lbl = "none" if guar is None else f"{guar} TPU units"
    m_lbl = "no limit" if mx is None else f"{mx} TPU units"
    lines = [f"signed in to {ep.url} as {cred.subject} ({cred.email})"]
    if invite_tok is not None:
        lines.append("  invite redeemed; account created and personal CLI token issued")
    lines.append(f"  tier: {tier} | guaranteed TPU: {g_lbl} | max TPU: {m_lbl}")
    lines.append(f"  ready fleets: {', '.join(fleets) if fleets else 'none yet'}")
    lines.append(f"  token {cred.token_id} saved in {store.path} (owner-only)")
    if trust is not None:
        lbl = "its CA" if trust.kind == tc.TRUST_CA else "pinned certificate"
        lines.append(f"  trusting {lbl} {tc.display_fingerprint(trust.fingerprint)}")
    lines.extend([f"  active context: {saved} ({session.org_id}/{session.project_id})", *(f"  {n}" for n in notes)])
    scope = {"org_id": session.org_id, "project_id": session.project_id}
    td = None if trust is None else {"kind": trust.kind, "fingerprint": trust.fingerprint}
    doc: dict[str, tp.Any] = {"url": ep.url, "subject": cred.subject, "tier": tier, "fleets": fleets, "notes": notes}
    doc.update(guaranteed_tpu_units=guar, max_tpu_units=mx, invite_redeemed=invite_tok is not None)
    doc.update(token_id=cred.token_id, saved_context=saved, scope=scope, trust=td)
    _emit(opts["as_json"], doc, "\n".join(lines))


@click.command("logout")
@click.argument("url", required=False)
@click.pass_obj
def logout(session: CliSession, url: str | None) -> None:
    """Revoke this machine's token for a plane (default: the current one) and forget it."""
    import httpx

    from eyvan.sdk import team_credentials as tc
    from eyvan.sdk.client.endpoint import ControlPlaneEndpoint
    from eyvan.sdk.commands.connect import resolve_url

    base = ControlPlaneEndpoint.parse(resolve_url(url, None) if url else session.base_url).url
    try:
        store = tc.TeamCredentialStore()
        cred = store.get(base)
    except tc.TeamCredentialError as exc:
        raise click.ClickException(str(exc)) from exc
    if cred is None:
        raise click.ClickException(f"not signed in to {base}")
    try:
        with _http(base) as client:
            r = client.delete(f"/api/v1/team/tokens/{cred.token_id}", headers={"Authorization": f"Bearer {cred.token}"})
        revoked = r.status_code in (200, 401, 404)
    except httpx.HTTPError:
        revoked = False
    store.remove(base)
    msg = f"signed out of {base}; token {cred.token_id} revoked"
    err_msg = f"forgot token for {base}, could not revoke {cred.token_id}; run `eyvan tokens revoke`"
    click.echo(msg if revoked else err_msg, err=not revoked)


def _add_list(method: str, path: str, grp: click.Group, name: str, key: str, empty: str) -> None:
    @grp.command(name, help="Show who this CLI is signed in as." if key == "me" else f"List {key}.")
    @common.json_option()
    @click.pass_obj
    def _cmd(session: CliSession, as_json: bool) -> None:
        p = _req(method, path, session)
        if key == "me":
            roles = ", ".join(str(g.get("role")) for g in _objs(p.get("grants", [])))
            return _emit(as_json, p, f"{p.get('subject')}  roles: {roles or 'none'}")
        lines: list[str] = []
        for r in _objs(p.get(key, [])):
            if key == "users":
                b = _borrow(r)
                st = "disabled" if r["disabled"] else "active"
                tag = "  can-borrow" if b is True else "  no-borrow" if b is False else ""
                lines.append(f"{r['subject']:<20} {r['email']:<32} {r.get('tier') or '-'!s:<8} {st}{tag}")
            elif key == "invites":
                st = "accepted" if r["accepted_at"] else "revoked" if r["revoked"] else f"open until {r['expires_at']}"
                lines.append(f"{r['id']}  {r['email']:<32} {st}")
            else:
                st = "revoked" if r["revoked_at"] else f"last used {r['last_used_at'] or 'never'}"
                lines.append(f"{r['id']}  {r['name']:<24} {r['prefix']}…  {st}")
        _emit(as_json, p, "\n".join(lines) or empty)


def _add_action(
    method: str, tmpl: str, grp: click.Group, name: str, arg: str, msg: str, help_text: str | None = None
) -> None:
    @grp.command(name, help=help_text)
    @click.argument(arg)
    @click.pass_obj
    def _cmd(session: CliSession, **kw: str) -> None:
        t = kw[arg]
        session.client.request(method, tmpl.format(t=t))
        click.echo(msg.format(t=t))


_add_list("GET", "/api/v1/team/me", users, "me", "me", "")
_add_list("GET", "/api/v1/team/users", users, "list", "users", "no accounts yet; invite with `eyvan users invite`")
_add_list("GET", "/api/v1/team/invites", users, "invites", "invites", "no invites")
_add_list("GET", "/api/v1/team/tokens", tokens, "list", "tokens", "no personal tokens")
_add_action(
    "POST",
    "/api/v1/team/users/{t}/disable",
    users,
    "disable",
    "subject",
    "disabled {t}; all of its tokens are revoked",
    "Disable an account and revoke all of its tokens.",
)
_add_action(
    "POST",
    "/api/v1/team/users/{t}/enable",
    users,
    "enable",
    "subject",
    "enabled {t}",
    "Re-enable an account (its old tokens stay revoked).",
)
_add_action(
    "DELETE",
    "/api/v1/team/invites/{t}",
    users,
    "revoke-invite",
    "invite_id",
    "revoked {t}",
    "Revoke an open invite.",
)
_add_action(
    "DELETE", "/api/v1/team/tokens/{t}", tokens, "revoke", "token_id", "revoked {t}", "Revoke a personal API token."
)


@users.command("invite")
@click.argument("email")
@_opt("--subject")
@_opt("--role", type=_ROLES)
@_opt("--tier", type=_TIERS)
@common.scope_options()
@common.json_option()
@click.pass_obj
def users_invite(session: CliSession, email: str, **opts: tp.Any) -> None:
    """Invite someone; prints a one-time link to send them privately."""
    role = opts["role"]
    tier = opts["tier"]
    oid = opts["org_id"]
    pid = opts["project_id"]
    if role is not None and tier is not None:
        raise click.UsageError("pass --tier or --role, not both")
    name = (opts["subject"] or email.split("@", 1)[0]).strip().lower()
    body: dict[str, tp.Any] = {"email": email, "subject": name}
    if tier is not None:
        body["tier"] = tier
        if tier != "admin":
            body.update(common.scoped_params(session, org_id=oid, project_id=pid))
    elif role is not None:
        sc = session.workload_scope(org_id=oid, project_id=pid)
        body.update(role=role, **({} if role == "fleet_admin" else {"org_id": sc.org_id}))
        if role.startswith("project_"):
            body["project_id"] = sc.project_id
    p = _req("POST", "/api/v1/team/invites", session, json=body)
    url = str(p["url"])
    tok = p.get("token")
    lines = [f"invited {email} as {name}", f"  link (shown once, send it privately): {url}"]
    if isinstance(tok, str) and tok:
        plane_url = url.split("/#/accept-invite/", 1)[0] if "/#/accept-invite/" in url else session.base_url
        lines.append(f"  cli (one-command login): eyvan login {plane_url} --invite {tok}")
    _emit(opts["as_json"], p, "\n".join(lines))


@users.command("tier")
@click.argument("subject")
@click.argument("tier", type=_TIERS)
@common.scope_options()
@common.json_option()
@click.pass_obj
def users_tier(session: CliSession, subject: str, tier: str, **opts: tp.Any) -> None:
    """Make an account admin, trusted or user (fleet admins)."""
    body: dict[str, tp.Any] = {"tier": tier}
    if tier != "admin":
        body.update(common.scoped_params(session, org_id=opts["org_id"], project_id=opts["project_id"]))
    p = _req("PUT", f"/api/v1/team/users/{subject}/tier", session, json=body)
    where = "" if tier == "admin" else f" in {body['org_id']}/{body['project_id']}"
    _emit(opts["as_json"], p, f"{subject} is now {p.get('tier', tier)}{where}")


@users.command("rules")
@click.argument("subject")
@_opt("--fleet", "fleets", multiple=True)
@_opt("--approval-threshold", type=click.IntRange(min=0))
@_opt("--guarantee", type=click.IntRange(min=0))
@_opt("--max-tpu", type=click.IntRange(min=0, max=1_000_000))
@_opt("--max-cpu", type=click.FloatRange(0, 1_000_000))
@_opt("--max-gpu", type=click.IntRange(0, 1_000_000))
@_opt("--can-borrow/--no-can-borrow", "can_borrow", default=None)
@common.json_option()
@click.pass_obj
def users_rules(session: CliSession, subject: str, **opts: tp.Any) -> None:
    """Replace one account's governance rules (fleet admins); omitted options clear (except --can-borrow)."""
    body: dict[str, tp.Any] = {"allowed_fleets": list(opts["fleets"]) or None}
    body.update(approval_tpu_threshold=opts["approval_threshold"], guaranteed_tpu_units=opts["guarantee"])
    body.update(max_tpu_units=opts["max_tpu"], max_cpu_units=opts["max_cpu"], max_gpu_units=opts["max_gpu"])
    if opts["can_borrow"] is not None:
        body["can_borrow"] = opts["can_borrow"]
    p = _req("PUT", f"/api/v1/team/users/{subject}/rules", session, json=body)
    if not isinstance(rules := p.get("rules", {}), dict):
        raise click.ClickException("the plane returned an unexpected answer")
    b = _borrow(p)
    al = rules.get("allowed_fleets")
    lims = [(k.upper(), rules.get(f"max_{k}_units")) for k in ("tpu", "cpu", "gpu")]
    caps = "; ".join(f"max {k} {'no limit' if v is None else v}" for k, v in lims)
    fl = "any" if al is None else (", ".join(al) or "none")
    bl = "allowed" if b is True else "denied" if b is False else "tier default"
    thr = "never" if (t := rules.get("approval_tpu_threshold")) is None else t
    guar = "none" if (g := rules.get("guaranteed_tpu_units")) is None else g
    _emit(opts["as_json"], p, f"{subject}: fleets {fl}; approval above {thr}; guarantee {guar}; borrow {bl}; {caps}")


_GRANTS = "/api/v1/team/local-grants"
_GRANT_HANDOFF = "To issue or revoke a grant, open the Users page with a dashboard session."


@users.group("local-grants", help=f"Read-only checks and human review handoffs. {_GRANT_HANDOFF}")
def local_grants() -> None:
    pass


def _grant_list(session: CliSession, subject: str | None) -> dict[str, list[dict[str, object]]]:
    payload = _req("GET", _GRANTS, session, params=common.compact_params(subject=subject))
    rows = payload.get("grants")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise click.ClickException("the plane returned an unexpected grant list")
    return payload


@local_grants.command("list")
@_opt("--subject", help="View another user's grants (admins only). Defaults to yourself.")
@common.json_option()
@click.pass_obj
def list_local_grants(session: CliSession, subject: str | None, as_json: bool) -> None:
    """List temporary grants, including revoked grants."""
    payload = _grant_list(session, subject)
    rows = payload["grants"]
    if as_json:
        from eyvan._internal.json_types import is_json_value

        if not is_json_value(payload):
            raise click.ClickException("the plane returned an unexpected grant list")
        common.emit_json(payload)
        return
    if not rows:
        click.echo("no temporary grants")
    for row in rows:
        revoked = f"; revoked at {row['revoked_at']} by {row['revoked_by']}" if row.get("revoked_at") else ""
        ceiling = row.get("priority_ceiling")
        click.echo(
            f"{row['id']} revision {row['revision']} {row['subject']} {row['org_id']}/{row['project_id']} "
            f"{row['fleet']} {row['shape']}: "
            f"TPU delta {row['tpu_quota_delta']}, priority ceiling {ceiling if ceiling is not None else 'none'}; "
            f"{row['starts_at']} to {row['expires_at']}; issued by {row['issuer']}: {row['reason']}{revoked}"
        )
    click.echo(_GRANT_HANDOFF)


def _grant_time(value: str, option: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        parsed = None
    if parsed is None or parsed.tzinfo is None:
        raise click.BadParameter("expected an ISO 8601 timestamp with timezone", param_hint=option)
    return parsed


def _grant_review(
    as_json: bool,
    scope: WorkloadScope,
    fleet: str,
    shape: str,
    *,
    grant_id: str | None = None,
    revision: int | None = None,
) -> None:
    # Never forward a plane-provided URL, raw preview or grant to the handoff.
    target = {"org_id": scope.org_id, "project_id": scope.project_id, "fleet": fleet, "shape": shape}
    if any(not v.strip() or not v.isprintable() or "://" in v for v in target.values()):
        raise click.ClickException("Cannot display an invalid grant scope")
    steps = (
        "On this plane, use a fleet admin dashboard session. Open Settings > Team & tokens (Users page) > "
        "Temporary local grants. Select the same Grant subject. "
    )
    if grant_id is None:
        steps += (
            "Re-enter the scope, UTC window, limits and reason. Choose Review grant, check the fresh preview "
            "and admin identity, then choose Issue grant only if everything matches."
        )
    else:
        steps += (
            f"Match {grant_id} revision {revision} and scope. Choose Revoke {grant_id}, check the grant and "
            "admin identity, then choose Confirm revoke only if everything matches."
        )
    payload = {
        "action": "issue" if grant_id is None else "revoke",
        "status": "dashboard_review_required",
        "changed": False,
        **target,
        **common.compact_params(grant_id=grant_id, revision=revision),
        "steps": steps,
    }
    label = f"{scope.org_id}/{scope.project_id} {fleet} {shape}"
    _emit(as_json, payload, f"No change made. Human review required for {label}.\n{steps}")


def _verify_grant_preview(
    preview: tp.Mapping[str, object], body: tp.Mapping[str, object], start: datetime, end: datetime
) -> None:
    def timestamp(key: str) -> datetime:
        value = preview[key]
        if not isinstance(value, str):
            raise ValueError
        return datetime.fromisoformat(value)

    try:
        for key, expected in body.items():
            if key in {"reason", "starts_at", "expires_at"}:
                continue
            if type(preview[key]) is not type(expected) or preview[key] != expected:
                raise ValueError
        if (
            timestamp("starts_at") != start
            or timestamp("expires_at") != end
            or not start <= timestamp("effective_at") < end
            or end <= datetime.now(UTC)
        ):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise click.ClickException("Invalid, expired or mismatched grant preview; run preview again") from None
    if preview.get("vetoes") != []:
        raise click.ClickException("Grant preview is vetoed or incomplete; check vetoes with preview")


def _add_grant_preview(name: tp.Literal["preview", "issue"], help_text: str) -> None:
    @local_grants.command(name, help=help_text)
    @click.argument("subject")
    @common.scope_options()
    @_opt("--fleet", required=True)
    @_opt("--shape", required=True)
    @_opt("--reason", required=True)
    @_opt("--starts-at", required=True, help="ISO 8601 timestamp with timezone.")
    @_opt("--expires-at", required=True, help="ISO 8601 timestamp with timezone, at most seven days after start.")
    @_opt("--tpu-quota-delta", type=int, default=0)
    @_opt("--priority-ceiling", type=int)
    @common.json_option()
    @click.pass_obj
    def _cmd(
        session: CliSession,
        subject: str,
        org_id: str | None,
        project_id: str | None,
        fleet: str,
        shape: str,
        reason: str,
        starts_at: str,
        expires_at: str,
        tpu_quota_delta: int,
        priority_ceiling: int | None,
        as_json: bool,
    ) -> None:
        start = _grant_time(starts_at, "--starts-at")
        end = _grant_time(expires_at, "--expires-at")
        if not timedelta(0) < end - start <= timedelta(days=7):
            raise click.UsageError("--expires-at must be after --starts-at and no more than seven days later")
        scope = session.workload_scope(org_id=org_id, project_id=project_id)
        body = {
            "org_id": scope.org_id,
            "project_id": scope.project_id,
            "subject": subject,
            "fleet": fleet,
            "shape": shape,
            "reason": reason,
            "starts_at": starts_at,
            "expires_at": expires_at,
            "tpu_quota_delta": tpu_quota_delta,
            "priority_ceiling": priority_ceiling,
        }
        payload = _req("POST", f"{_GRANTS}/preview", session, json=body)
        if name == "issue":
            _verify_grant_preview(payload, body, start, end)
            _grant_review(as_json, scope, fleet, shape)
            return
        common.emit_json(payload)
        if not as_json:
            click.echo(_GRANT_HANDOFF)


_add_grant_preview("preview", "Preview a temporary grant without issuing it (admins only).")
_add_grant_preview("issue", "Prepare a dashboard handoff after a fresh preview; does not issue a grant.")


@local_grants.command("revoke")
@click.argument("grant_id")
@_opt("--subject", required=True, help="Grant recipient from the list.")
@_opt("--revision", required=True, type=click.IntRange(min=1), help="Exact revision from the list.")
@common.scope_options()
@common.json_option()
@click.pass_obj
def revoke_local_grant(
    session: CliSession,
    grant_id: str,
    subject: str,
    revision: int,
    org_id: str | None,
    project_id: str | None,
    as_json: bool,
) -> None:
    """Prepare a dashboard handoff after checking the current list; does not revoke a grant."""
    from eyvan.records import LocalGrantRecord

    scope = session.workload_scope(org_id=org_id, project_id=project_id)
    rows = _grant_list(session, subject)["grants"]
    matches = [row for row in rows if row.get("id") == grant_id]
    if len(matches) != 1:
        raise click.ClickException("Expected exactly one matching grant; check the current list")
    try:
        grant = LocalGrantRecord.model_validate(matches[0])
    except ValueError:
        raise click.ClickException("Invalid grant record; check the current list") from None
    if (
        grant.subject != subject
        or grant.org_id != scope.org_id
        or grant.project_id != scope.project_id
        or grant.revision != revision
        or grant.revoked_at is not None
        or grant.expires_at <= datetime.now(UTC)
    ):
        raise click.ClickException("Grant is expired, revoked or does not match subject, scope and revision; list again")
    _grant_review(as_json, scope, grant.fleet, grant.shape, grant_id=grant.id, revision=grant.revision)


def _public_calendar(value: JsonValue) -> JsonValue:
    if isinstance(value, dict):
        return {k: _public_calendar(v) for k, v in value.items() if k not in {"reason", "private_reason"}}
    if isinstance(value, list):
        return [_public_calendar(item) for item in value]
    return value


@click.command("calendar")
@common.scope_options()
@_opt("--offset", type=click.IntRange(0, 1_000_000), default=0, show_default=True)
@_opt("--limit", type=click.IntRange(1, 100), default=25, show_default=True)
@common.json_option()
@click.pass_obj
def team_calendar(
    session: CliSession, org_id: str | None, project_id: str | None, offset: int, limit: int, as_json: bool
) -> None:
    """Read one page of the project's reservation calendar without booking capacity."""
    params = common.scoped_params(session, org_id=org_id, project_id=project_id, offset=offset, limit=limit)
    for flag, scope_id in (
        ("--org", params["org_id"] if org_id is None else org_id),
        ("--project", params["project_id"] if project_id is None else project_id),
    ):
        if not scope_id.strip() or len(scope_id) > 128:
            raise click.BadParameter("must be nonblank and at most 128 characters", param_hint=flag)
    page = _req("GET", "/api/v1/team/reservations", session, params=params)
    if as_json:
        common.emit_json(_public_calendar(page))
        return
    lines = ["New reservations: " + ("enabled" if page.get("enabled") else "disabled")]
    columns = ("reservation_id", "workload_id", "status", "supply", "starts_at", "ends_at")
    for row in _objs(page.get("items")):
        lines.append("  ".join(str(row.get(key, "-")) for key in columns))
    if len(lines) == 1:
        lines.append("No reservations on this page.")
    if page.get("next_offset") is not None:
        lines.append(f"Next page: --offset {page['next_offset']}")
    click.echo("\n".join(lines))


@users.command("capacity")
@common.json_option()
@click.pass_obj
def users_capacity(session: CliSession, as_json: bool) -> None:
    """Show your TPU share across projects, including borrowing and queued usage."""
    p = _req("GET", "/api/v1/team/me/capacity", session)
    guarantee = p.get("guaranteed_tpu_units")
    cap = p.get("max_tpu_units")
    text = (
        f"TPU units: {p['active_tpu_units']} active, {p['borrowed_tpu_units']} borrowed, "
        f"{guarantee if guarantee is not None else 'none'} guaranteed; "
        f"{p['tpu_units_in_use_or_queued']} active or queued, cap {cap if cap is not None else 'unlimited'}.\n"
        f"{p['note']}"
    )
    _emit(as_json, p, text)


def _reclaim_target(tpu_units: int, pool: tuple[str, ...], accelerator: str | None) -> dict[str, object]:
    if pool and accelerator is not None:
        raise click.UsageError("pass --pool or --accelerator, not both")
    return common.compact_params(
        tpu_units=tpu_units, compatible_pool_ids=list(pool) or None, required_accelerator_type=accelerator
    )


@users.command("reclaim-plan")
@click.argument("tpu_units", type=click.IntRange(1, 1_000_000))
@_opt("--pool", multiple=True, help="Compatible pool ID; repeat for alternatives.")
@_opt("--accelerator", help="Required accelerator type.")
@common.json_option()
@click.pass_obj
def users_reclaim_plan(
    session: CliSession, tpu_units: int, pool: tuple[str, ...], accelerator: str | None, as_json: bool
) -> None:
    """Show what reclaiming TPU_UNITS of borrowed capacity would take (read-only)."""
    params = _reclaim_target(tpu_units, pool, accelerator)
    p = _req("GET", "/api/v1/team/reclaim/plan", session, params=params)
    if not p.get("allowed"):
        msg = f"not allowed: {p.get('reason')}"
    elif "request_reclaim" not in p.get("choices", []):
        msg = "Wait: graceful checkpoint and requeue unavailable. No action taken."
    else:
        msg = (
            f"Would request {p['freed_tpu_units']} TPU units; grace up to {p['grace_seconds_max']} seconds.\n"
            f"{p['note']}\nPreview: {p['preview_id']}"
        )
    _emit(as_json, p, msg)


@users.command("reclaim")
@click.argument("tpu_units", type=click.IntRange(1, 1_000_000))
@_opt("--pool", multiple=True, help="Use the same pool IDs as reclaim-plan.")
@_opt("--accelerator", help="Use the same accelerator type as reclaim-plan.")
@_opt("--preview-id", help="Reject changes since this reviewed reclaim-plan.")
@_opt("--reason", default="")
@common.idempotency_option("Save and reuse this key with identical arguments after a timeout.")
@common.json_option()
@click.pass_obj
def users_reclaim(
    session: CliSession,
    tpu_units: int,
    pool: tuple[str, ...],
    accelerator: str | None,
    preview_id: str | None,
    reason: str,
    idempotency_key: str | None,
    as_json: bool,
) -> None:
    """Request a graceful handoff. Preview with reclaim-plan before requesting it."""
    body = _reclaim_target(tpu_units, pool, accelerator)
    body.update(common.compact_params(reason=reason, preview_id=preview_id))
    headers = common.idempotency_headers("reclaim", idempotency_key)
    p = _req("POST", "/api/v1/team/reclaim", session, headers=headers, json=body)
    verb = "Replayed" if p["replayed"] else "Issued"
    msg = f"{verb} {p['receipt_id']} for {p['freed_tpu_units']} TPU units; deadline {p['deadline_at']}."
    _emit(as_json, p, f"{msg}\n{p['note']}\nIdempotency key: {p['idempotency_key']}")


@users.command("reclaim-workload")
@click.argument("workload_id")
@_opt("--reason", required=True)
@common.idempotency_option("Reuse this key after a timeout.")
@click.pass_obj
def users_reclaim_workload(session: CliSession, workload_id: str, reason: str, idempotency_key: str | None) -> None:
    """Request administrative reclaim; this may stop work without a checkpoint."""
    headers = common.idempotency_headers("reclaim", idempotency_key)
    p = _req("POST", f"/api/v1/team/workloads/{workload_id}/reclaim", session, headers=headers, json={"reason": reason})
    click.echo(f"{p['id']} {p['state']}; idempotency key: {headers['Idempotency-Key']}")


@tokens.command("create")
@click.argument("name")
@_opt("--expires-in-days", type=click.IntRange(1, 3650))
@click.pass_obj
def tokens_create(session: CliSession, name: str, expires_in_days: int | None) -> None:
    """Mint a token for a script or CI; printed once."""
    body = common.compact_params(name=name, expires_in_days=expires_in_days)
    p = _req("POST", "/api/v1/team/tokens", session, json=body)
    click.echo(f"{p['token']}\n(shown once; use it as EYVAN_TOKEN)", err=False)


def register_team_commands(group: click.Group) -> None:
    """Attach login/logout/users/tokens to the CLI root."""
    common.register_all(group, login, logout, users, tokens)


__all__ = ("register_team_commands", "team_calendar")
