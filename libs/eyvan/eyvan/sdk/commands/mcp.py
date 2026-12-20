# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""``eyvan mcp``: connect an MCP client (Xerxes, Claude Code, Codex, Cursor) to this plane."""

from __future__ import annotations

import json
import os
import re
import socket
import stat
import typing as tp
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import click
import httpx

from eyvan.sdk.client.endpoint import ControlPlaneEndpoint
from eyvan.sdk.commands import common
from eyvan.sdk.commands.http import EyvanApiError

if tp.TYPE_CHECKING:
    from datetime import datetime

    from eyvan._internal.json_types import JsonObject, JsonValue
    from eyvan.sdk.commands.state import CliSession

REDACTED = "<redacted>"
_PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")
_TOKEN_GUIDANCE = (
    "Team agent tokens expire after 90 days by default. Check expiry with `eyvan tokens list`; "
    "revoke unused or exposed tokens with `eyvan tokens revoke TOKEN_ID`."
)
_MIB = 1_048_576
_PORTABLE_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_TABLE_HEADER = re.compile(r"^\s*\[(\[?)([^\[\]]+)\](\]?)\s*(?:#.*)?$")
_KEY_PART = re.compile(r"""\s*(?:"((?:[^"\\]|\\.)*)"|'([^']*)'|([A-Za-z0-9_-]+))\s*(\.|$)""")
_TOML_BARE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")
_opt = click.option
mcp = click.Group("mcp", help="Use this plane as an MCP tool server (Xerxes, Claude Code, Codex, Cursor).")


def agent_token_name(client_key: str, host: str, now: datetime | None = None) -> str:
    """Return ``agent-<client>-<YYYYMMDD-HHMM>-<host>`` (local time, at most 64 characters)."""
    from datetime import datetime as _dt

    return f"agent-{client_key}-{(now or _dt.now()).strftime('%Y%m%d-%H%M')}-{host}"[:64]


def needs_private_network(url: str) -> bool:
    """Whether Xerxes would refuse ``url`` without ``allowPrivateNetwork``."""
    import ipaddress

    host = (urlsplit(url).hostname or "").strip("[]").rstrip(".").lower()
    try:
        return host in {"localhost", "localhost.localdomain"} or not ipaddress.ip_address(host).is_global
    except ValueError:
        return False


@dataclass(frozen=True, slots=True)
class McpClient:
    """One MCP client whose configuration file ``install`` can update."""

    key: str
    label: str
    rel_path: str
    max_bytes: int = _MIB

    def default_path(self) -> Path:
        if self.key == "codex":
            return Path(os.environ.get("CODEX_HOME") or "~/.codex").expanduser() / "config.toml"
        return Path(self.rel_path).expanduser()

    def read_raw(self, path: Path) -> bytes | None:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise click.ClickException(f"could not open {path}: {exc}") from exc
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise click.ClickException(f"{path} is not a regular file")
            raw = stream.read(self.max_bytes + 1)
        if len(raw) > self.max_bytes:
            raise click.ClickException(f"{path} is larger than {self.max_bytes // _MIB} MiB; refusing to rewrite it")
        return raw

    def shape(self, entry: dict[str, tp.Any]) -> dict[str, tp.Any]:
        if self.key == "xerxes":
            return entry
        h = dict(entry.get("headers") or {})
        u = entry["url"]
        extra = {"type": "http"} if self.key == "claude-code" else {}
        return {"url": u, "http_headers": h} if self.key == "codex" else {**extra, "url": u, "headers": h}

    def load(self, path: Path) -> tuple[bytes | None, tp.Any]:
        raw = self.read_raw(path)
        is_codex = self.key == "codex"
        if raw is None or not raw.strip():
            return raw, None
        try:
            text = raw.decode("utf-8")
            doc: tp.Any = __import__("tomllib").loads(text) if is_codex else json.loads(text)
        except UnicodeDecodeError:
            raise click.ClickException(f"{path} is not UTF-8 text; nothing was changed") from None
        except ValueError:
            kind = "TOML" if is_codex else "JSON"
            raise click.ClickException(f"{path} is not valid {kind}; fix or move it (nothing was changed)") from None
        mkey = "mcp_servers" if is_codex else "mcpServers"
        if self.key == "xerxes" and not isinstance(doc, (dict, list)):
            raise click.ClickException(f"{path} is neither a server map nor a list; nothing was changed")
        if self.key != "xerxes" and (not isinstance(doc, dict) or (mkey in doc and not isinstance(doc[mkey], dict))):
            what = "is not a JSON object" if not isinstance(doc, dict) else f": {mkey} is not a table/object"
            raise click.ClickException(f"{path} {what}; nothing was changed")
        return raw, doc

    def has_entry(self, doc: tp.Any, name: str) -> bool:
        if self.key == "xerxes":
            s = doc if isinstance(doc, list) else (doc.get("servers") if isinstance(doc, dict) else None)
            if isinstance(s, list):
                return any(isinstance(i, dict) and str(i.get("name", "")).strip() == name for i in s)
            return isinstance(doc, dict) and name in doc
        mkey = "mcp_servers" if self.key == "codex" else "mcpServers"
        return isinstance(doc, dict) and isinstance(s := doc.get(mkey), dict) and name in s

    def snippet(self, name: str, entry: dict[str, tp.Any]) -> str:
        if self.key == "codex":
            return _codex_table(name, entry).rstrip("\n")
        return json.dumps({name: entry} if self.key == "xerxes" else {"mcpServers": {name: entry}}, indent=2)

    def render(self, raw: bytes | None, doc: tp.Any, name: str, entry: dict[str, tp.Any]) -> str:
        if self.key == "codex":
            return _render_codex((raw or b"").decode("utf-8"), name, entry)
        if self.key != "xerxes":
            base: dict[str, tp.Any] = doc if isinstance(doc, dict) else {}
            updated: tp.Any = {**base, "mcpServers": {**(base.get("mcpServers") or {}), name: entry}}
        elif doc is None or not isinstance(s := doc if isinstance(doc, list) else doc.get("servers"), list):
            updated = {**(doc or {}), name: entry}
        else:
            kept = [i for i in s if not (isinstance(i, dict) and str(i.get("name", "")).strip() == name)]
            kept.append({"name": name, **entry})
            updated = kept if isinstance(doc, list) else {**doc, "servers": kept}
        return json.dumps(updated, indent=2, ensure_ascii=False) + "\n"


CLIENTS: tp.Final[dict[str, McpClient]] = {
    "xerxes": McpClient("xerxes", "Xerxes", "~/.xerxes/mcp.json"),
    "claude-code": McpClient("claude-code", "Claude Code", "~/.claude.json", 64 * _MIB),
    "codex": McpClient("codex", "Codex", "~/.codex/config.toml"),
    "cursor": McpClient("cursor", "Cursor", "~/.cursor/mcp.json"),
}


def mcp_endpoint(url: str) -> ControlPlaneEndpoint:
    """Validate before constructing the authenticated CLI client or probing from an embedded session."""
    try:
        endpoint = ControlPlaneEndpoint.parse(url)
    except ValueError:
        raise click.ClickException("Use an HTTP(S) --url without credentials, query or fragment.") from None
    if urlsplit(endpoint.url).scheme != "https" and not endpoint.is_loopback:
        raise click.ClickException("Use HTTPS for MCP --url; plain HTTP is allowed only on loopback.")
    return endpoint


def _request(
    session: CliSession,
    stage: str,
    method: str,
    path: str,
    *,
    body: JsonObject | None = None,
    headers: dict[str, str] | None = None,
) -> JsonValue:
    # Transport exceptions may contain a response body or a URL with secrets.
    try:
        return session.client.request(method, path, json=body, headers=headers)
    except (click.ClickException, httpx.HTTPError, OSError, ValueError, RecursionError) as exc:
        if isinstance(exc, EyvanApiError) and exc.status_code in (401, 403):
            hint = "check access and token expiry or revocation; sign in with `eyvan login`"
        else:
            hint = "check --url, connectivity and plane version; verify access with `eyvan login` on team planes"
        raise click.ClickException(f"{stage} failed: {hint}.") from None


def _team_mode(session: CliSession) -> bool:
    mcp_endpoint(session.base_url)
    p = _request(session, "Team status", "GET", "/api/v1/team/status")
    return isinstance(p, dict) and p.get("team_mode") is True


def _scope_headers(session: CliSession) -> dict[str, str]:
    return {k: v for k, v in (("X-Eyvan-Org", session.org_id), ("X-Eyvan-Project", session.project_id)) if v}


def _build_entry(session: CliSession, *, team_mode: bool, token: str | None = None) -> dict[str, tp.Any]:
    url = session.base_url.rstrip("/") + "/api/v1/mcp"
    ident = session.identity
    scope = _scope_headers(session)
    if team_mode or ident.token is not None:
        headers = {"Authorization": f"Bearer {REDACTED if token is None else token}", **scope}
    else:
        if not ident.dev_user:
            raise click.ClickException("no dev identity; sign in with `eyvan login` or --user")
        headers = {"X-Eyvan-User": ident.dev_user, "X-Eyvan-Roles": ",".join(ident.dev_roles), **scope}
        if ident.local_development_credential:
            from eyvan.server.local.auth import LOCAL_DEVELOPMENT_CREDENTIAL_HEADER as DEV_HDR

            headers[DEV_HDR] = REDACTED if token is None else ident.local_development_credential
    priv = needs_private_network(url)
    return {"transport": "streamable_http", "url": url, "headers": headers, "allowPrivateNetwork": priv}


def _codex_table(name: str, entry: dict[str, tp.Any]) -> str:
    q = json.dumps
    lines = [f"[mcp_servers.{name if _TOML_BARE_KEY.fullmatch(name) else q(name)}]", f"url = {q(entry['url'])}"]
    if hdrs := entry.get("http_headers"):
        lines.append("http_headers = { " + ", ".join(f"{q(k)} = {q(v)}" for k, v in hdrs.items()) + " }")
    return "\n".join(lines) + "\n"


def _render_codex(text: str, name: str, entry: dict[str, tp.Any]) -> str:
    import tomllib

    before = tomllib.loads(text) if text.strip() else {}
    kept = []
    skip = False
    for line in text.splitlines(keepends=True):
        if (hdr := _TABLE_HEADER.match(line)) is not None:
            parts = []
            pos = 0
            raw_h = hdr.group(2)
            while pos < len(raw_h) and (m := _KEY_PART.match(raw_h, pos)) is not None:
                b, lit, bare, sep = m.groups()
                try:
                    parts.append(json.loads(f'"{b}"') if b is not None else (lit if lit is not None else bare))
                except ValueError:
                    parts = []
                    break
                pos = m.end()
                if not sep:
                    break
            skip = pos == len(raw_h) and parts[:2] == ["mcp_servers", name]
        if not skip:
            kept.append(line)
    s = "".join(kept)
    sep = ("\n" if s and not s.endswith("\n") else "") + ("\n" if s.strip() else "")
    result = s + sep + _codex_table(name, entry)
    refusal = f"could not add [mcp_servers.{name}] safely; edit it by hand. Nothing was changed"
    try:
        after = tomllib.loads(result)
    except tomllib.TOMLDecodeError:
        raise click.ClickException(refusal) from None
    expected = {"url": entry["url"], **({"http_headers": entry["http_headers"]} if entry.get("http_headers") else {})}
    b_ms = before.get("mcp_servers") or {}
    a_ms = after.get("mcp_servers") or {}
    same = {k: v for k, v in a_ms.items() if k != name} == {k: v for k, v in b_ms.items() if k != name}
    if a_ms.get(name) != expected or not same or {**after, "mcp_servers": None} != {**before, "mcp_servers": None}:
        raise click.ClickException(refusal)
    return result


def write_private_text(path: Path, text: str) -> None:
    """Atomically replace ``path`` with ``text``, owner-only (0600)."""
    from eyvan._internal.workspace import create_private_directory

    create_private_directory(path.parent)
    tmp = path.with_name(f".{path.name}-{uuid.uuid4().hex}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _client_options(fn: tp.Any) -> tp.Any:
    fn = _opt("--xerxes", is_flag=True)(_opt("--name", default="eyvan", show_default=True)(fn))
    return _opt("--client", "client_key", type=click.Choice(sorted(CLIENTS)), default=None)(fn)


def _select(client_key: str | None, xerxes: bool, name: str, *, required: bool) -> McpClient:
    if xerxes and client_key not in {None, "xerxes"}:
        raise click.UsageError("--xerxes is an alias of --client xerxes; pass only one of them")
    if (key := "xerxes" if xerxes else (client_key or (None if required else "xerxes"))) is None:
        raise click.UsageError("pass --client xerxes|claude-code|codex|cursor (or --xerxes)")
    client = CLIENTS[key]
    if not name.strip() or len(name) > 128:
        raise click.BadParameter("must be 1-128 characters", param_hint="--name")
    if client.key != "xerxes" and not _PORTABLE_NAME.fullmatch(name):
        raise click.BadParameter(f"{client.label} server names must match [A-Za-z0-9_-]{{1,64}}", param_hint="--name")
    return client


def _context_scope(result: JsonObject, session: CliSession) -> JsonObject | None:
    """Only disclose the two scope IDs, never arbitrary context fields or tool errors."""
    invalid = click.ClickException("Invalid get_context response; check the plane version and your org/project access.")
    context = result.get("structuredContent")
    if context is None:
        blocks = result.get("content")
        if not isinstance(blocks, list) or not blocks or not isinstance(blocks[0], dict):
            raise invalid
        text = blocks[0].get("text")
        if blocks[0].get("type") != "text" or not isinstance(text, str):
            raise invalid
        try:
            context = json.loads(text)
        except (ValueError, RecursionError):
            raise invalid from None
    if not isinstance(context, dict) or "scope" not in context:
        raise invalid
    if (scope := context["scope"]) is None:
        return None
    if not isinstance(scope, dict):
        raise invalid
    safe: JsonObject = {}
    secrets = (session.identity.token, session.identity.local_development_credential)
    for key in ("org_id", "project_id"):
        value = scope.get(key)
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", value):
            raise invalid
        if "eyv_" in value or any(secret and secret in value for secret in secrets):
            raise invalid
        safe[key] = value
    return safe


def _probe(session: CliSession) -> tuple[str, int, JsonObject | None]:
    from eyvan._version import __version__

    mcp_endpoint(session.base_url)
    headers = {"Accept": "application/json, text/event-stream", **_scope_headers(session)}

    def rpc(mid: int, method: str, params: JsonObject) -> JsonObject:
        stage = "get_context" if method == "tools/call" else method
        body: JsonObject = {"jsonrpc": "2.0", "id": mid, "method": method, "params": params}
        reply = _request(session, stage, "POST", "/api/v1/mcp", body=body, headers=headers)
        if (
            not isinstance(reply, dict)
            or reply.get("jsonrpc") != "2.0"
            or type(reply.get("id")) is not int
            or reply["id"] != mid
            or "error" in reply
            or not isinstance(result := reply.get("result"), dict)
            or result.get("isError", False) is not False
        ):
            raise click.ClickException(f"{stage} failed; check the plane's MCP version and your org/project access.")
        return result

    info: JsonObject = {"name": "eyvan-cli", "version": __version__}
    init = rpc(1, "initialize", {"protocolVersion": _PROTOCOLS[0], "capabilities": {}, "clientInfo": info})
    version = init.get("protocolVersion")
    if not isinstance(version, str) or version not in _PROTOCOLS:
        raise click.ClickException("initialize returned an unsupported protocol; update the CLI or plane.")
    headers["MCP-Protocol-Version"] = version
    tools = rpc(2, "tools/list", {}).get("tools")
    if not isinstance(tools, list) or not any(isinstance(t, dict) and t.get("name") == "get_context" for t in tools):
        raise click.ClickException("tools/list did not advertise get_context; check --url and update the Eyvan plane.")
    result = rpc(3, "tools/call", {"name": "get_context", "arguments": {}})
    return version, len(tools), _context_scope(result, session)


@mcp.command("doctor")
@common.json_option("Report MCP readiness as JSON.")
@click.pass_obj
def mcp_doctor(session: CliSession, as_json: bool) -> None:
    """Check MCP with the CLI identity, without writing config or creating tokens."""
    try:
        version, count, scope = _probe(session)
    except click.ClickException as exc:
        if not as_json:
            raise
        common.emit_json({"ok": False, "error": exc.message})
        raise click.exceptions.Exit(1) from None
    hint = "No unique scope. Run `eyvan --org ORG --project PROJECT mcp doctor` before installing."
    if as_json:
        common.emit_json(
            {
                "ok": True,
                "protocol_version": version,
                "tool_count": count,
                "scope": scope,
                "guidance": _TOKEN_GUIDANCE if scope else f"{hint} {_TOKEN_GUIDANCE}",
            }
        )
        return
    click.echo(f"MCP OK (CLI identity): initialize {version}, tools/list ({count} tools), get_context.")
    click.echo(f"Scope: {scope['org_id']}/{scope['project_id']}" if scope else hint)
    click.echo(_TOKEN_GUIDANCE)


@mcp.command("config")
@_client_options
@common.json_option("Print only the JSON entry.")
@click.pass_obj
def mcp_config(session: CliSession, client_key: str | None, xerxes: bool, name: str, as_json: bool) -> None:
    """Print a client's MCP entry for the active plane (secrets redacted; default client Xerxes)."""
    client = _select(client_key, xerxes, name, required=False)
    team_mode = _team_mode(session)
    entry = client.shape(_build_entry(session, team_mode=team_mode))
    if as_json:
        return common.emit_json({name: entry})
    click.echo(client.snippet(name, entry))
    if team_mode:
        click.echo(f"the bearer is redacted; `eyvan mcp install --client {client.key}` mints a token", err=True)
        click.echo(_TOKEN_GUIDANCE, err=True)
    else:
        ex = " and local dev credential (redacted)" if REDACTED in str(entry) else ""
        click.echo(f"development-auth plane: no team token is needed; entry carries CLI identity headers{ex}", err=True)


@mcp.command("install")
@_client_options
@_opt("--path", "path_text", type=click.Path(dir_okay=False))
@_opt("--yes", is_flag=True)
@_opt("--expires-in-days", type=click.IntRange(1, 3650), default=90, show_default=True)
@_opt("--no-expiry", is_flag=True)
@common.json_option("Report the result as JSON (secrets redacted).")
@click.pass_obj
def mcp_install(session: CliSession, **opts: tp.Any) -> None:
    """Write this plane into an MCP client's config with a fresh personal token.

    Claude Code rewrites ~/.claude.json while it runs; quit it first or re-run.
    """
    name = opts["name"]
    client = _select(opts["client_key"], opts["xerxes"], opts["name"], required=True)
    path = Path(opts["path_text"]).expanduser() if opts["path_text"] else client.default_path()
    raw, doc = client.load(path)
    replacing = client.has_entry(doc, name)
    if replacing and not opts["yes"]:
        raise click.ClickException(f"{path} already has an MCP server named {name!r}; pass --yes to replace it")
    team_mode = _team_mode(session)
    if team_mode and session.identity.token is None:
        raise click.ClickException("this plane runs team mode; sign in first with `eyvan login`")
    if not team_mode and session.identity.token is not None:
        raise click.ClickException("this plane is not team mode; use `eyvan mcp config`")
    preview = client.shape(_build_entry(session, team_mode=team_mode))
    client.render(raw, doc, name, preview)
    notes = []
    cleanup = []
    minted = None
    secret = None
    text = ""
    try:
        if team_mode:
            tname = agent_token_name(client.key, socket.gethostname())
            days = opts["expires_in_days"]
            no_exp = opts["no_expiry"]
            body: JsonObject = {"name": tname, "expires_in_days": None if no_exp else days}
            p = _request(session, "Token creation", "POST", "/api/v1/team/tokens", body=body)
            rec = r if isinstance(p, dict) and isinstance(r := p.get("record"), dict) else {}
            tid = rec.get("id")
            if not isinstance(tid, str) or not re.fullmatch(r"tok_[a-f0-9]{1,64}", tid):
                raise click.ClickException("invalid token record; check `eyvan tokens list` and revoke any new token")
            minted = {"id": tid, "name": tname}
            secret = p.get("token") if isinstance(p, dict) else None
            if not isinstance(secret, str) or not secret.strip():
                raise click.ClickException("the plane returned an unexpected answer when minting the token")
            life = "never expires" if no_exp else f"expires in {days} days"
            notes.append(f"minted token {tid} ({tname}, {life}); revoke: `eyvan tokens revoke {tid}`")
            if replacing:
                notes.append("Replacing the entry does not revoke the previous token; review `eyvan tokens list`.")
        else:
            secret = session.identity.local_development_credential or ""
            notes.append("development-auth plane: no team token is needed and none was minted")
        text = client.render(raw, doc, name, client.shape(_build_entry(session, team_mode=team_mode, token=secret)))
        if client.read_raw(path) != raw:
            raise click.ClickException(f"{path} changed while this command ran; run it again")
        write_private_text(path, text)
    except BaseException as exc:
        if minted and (tid := minted.get("id")):
            try:
                _request(session, "Token revocation", "DELETE", f"/api/v1/team/tokens/{tid}")
                cleanup.append(f"revoked {tid} again because the install did not finish")
            except click.ClickException:
                cleanup.append(f"could not revoke {tid}; revoke with `eyvan tokens revoke {tid}`")
        sfx = "".join(f"; {n}" for n in cleanup)
        if isinstance(exc, (OSError, click.ClickException)):
            msg = exc.message if isinstance(exc, click.ClickException) else f"could not write {path}: {exc}"
            raise click.ClickException(f"{msg}{sfx}") from exc
        if cleanup:
            click.echo("; ".join(cleanup), err=True)
        raise
    finally:
        secret = None
        text = ""
    if urlsplit(session.base_url).scheme == "https":
        notes.append("If the plane uses a private CA, configure trust separately in the agent; CLI trust is not copied.")
    notes.append("Check the CLI identity with `eyvan mcp doctor`; ask the restarted agent to call get_context.")
    if opts["as_json"]:
        out = {"client": client.key, "path": str(path), "name": name, "entry": preview, "token": minted, "notes": notes}
        return common.emit_json(out)
    lines = [f"wrote MCP server {name!r} -> {preview['url']} into {path} for {client.label} (owner-only)"]
    lines.extend(f"  {n}" for n in notes)
    if client.key == "xerxes" and preview.get("allowPrivateNetwork"):
        lines.append("  allowPrivateNetwork set for loopback/private address")
    if client.key == "codex":
        lines.append("  older Codex releases also need experimental_use_rmcp_client")
    common.emit_lines([*lines, f"  restart {client.label} (or reload its MCP servers) to connect"])


def register_mcp_commands(group: click.Group) -> None:
    """Attach ``eyvan mcp`` to the CLI root."""
    group.add_command(mcp)


__all__ = ("CLIENTS", "mcp_endpoint", "register_mcp_commands")
