# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Hosted dashboard launcher and source-checkout Vite development server."""

from __future__ import annotations

import os
import shutil
import subprocess
import typing as tp
from contextlib import suppress
from pathlib import Path
from urllib.parse import quote

import click

from eyvan.sdk.client.endpoint import ControlPlaneEndpoint
from eyvan.sdk.commands import common

if tp.TYPE_CHECKING:
    from eyvan.sdk.commands.state import CliSession

DEFAULT_LOCAL_CREDENTIAL_PATH = Path("~/.eyvan/local-development-credential")
_opt = click.option
_PATH = click.Path(path_type=Path)


def _ensure_loopback_plane(endpoint: tp.Any) -> tp.Any:
    from eyvan.server.local.daemon import ensure_loopback_control_plane

    return ensure_loopback_control_plane(endpoint)


def _ensure_local_tracker() -> tp.Any:
    from eyvan.server.local.tracker import ensure_local_tracker

    return ensure_local_tracker()


def _probe_dashboard(session: CliSession) -> bool:
    import httpx

    from eyvan.sdk.client.transport import EyvanUnavailableError
    from eyvan.sdk.commands.http import EyvanApiError

    try:
        session.client.request("GET", "/")
    except EyvanApiError as error:
        if error.status_code == 404:
            msg = f"the control plane at {session.base_url} serves its API but hosts no dashboard."
            hint = "Re-run `eyvan head up` with `npm --prefix dashboard run build`, or use `eyvan dashboard-dev`."
            raise click.ClickException(f"{msg} {hint}") from error
    except (EyvanUnavailableError, httpx.ConnectError, httpx.ConnectTimeout):
        return True
    except Exception:
        return False
    return False


def _dashboard_root() -> Path:
    import eyvan

    root = Path(eyvan.__file__).resolve().parent.parent / "dashboard"
    if not (root / "package.json").is_file():
        msg = f"the Eyvan dashboard sources are not present at {root}; 'eyvan dashboard-dev' requires a source checkout,"
        raise click.ClickException(f"{msg} while 'eyvan dashboard' opens the hosted production UI")
    return root


@click.command("dashboard")
@_opt("--open/--no-open", "open_browser", default=True, help="Open the hosted dashboard in a browser.")
@_opt("--auto-start/--no-auto-start", default=True, show_default=True, help="Auto-start loopback plane and tracker.")
@click.pass_obj
def dashboard(session: CliSession, open_browser: bool, auto_start: bool) -> None:
    """Open the dashboard hosted by the configured control plane."""
    endpoint = ControlPlaneEndpoint.parse(session.base_url)
    unreachable = _probe_dashboard(session)
    if endpoint.is_loopback and auto_start:
        from eyvan.server.local.daemon import LocalDaemonError, LocalDaemonState
        from eyvan.server.local.tracker import LocalTrackerError

        if unreachable:
            try:
                res = _ensure_loopback_plane(endpoint)
            except (LocalDaemonError, OSError, ValueError) as exc:
                msg = f"could not start the local control plane at {endpoint.url}: {exc}"
                raise click.ClickException(f"{msg} (pass --no-auto-start to skip)") from exc
            if verb := {LocalDaemonState.STARTED: "Started", LocalDaemonState.REUSED: "Using"}.get(res.state):
                click.echo(f"{verb} local Eyvan control plane at {endpoint.url}")
            session.refresh_loopback_identity()
            _probe_dashboard(session)
        if not os.environ.get("EYVAN_TRACKER_URL"):
            try:
                record, started = _ensure_local_tracker()
                if started:
                    click.echo(f"Started local Eyvan run tracker at {record.url}")
            except (LocalTrackerError, LocalDaemonError, OSError, ValueError) as exc:
                click.echo(f"Warning: could not start local run tracker ({exc}); continuing without tracking.", err=True)
    cred = session.identity.local_development_credential if endpoint.is_loopback else None
    url = f"{session.base_url.rstrip('/')}/" + (f"#eyvan-local-credential={quote(cred)}" if cred else "")
    click.echo(f"Eyvan dashboard: {url}")
    if open_browser:
        click.launch(url)


@click.command("dashboard-dev")
@_opt("--port", default=4173, show_default=True, help="Port for the dashboard Vite development server.")
@_opt("--role", "role_override", help="Dashboard role; defaults to this session's role.")
@_opt("--credential-path", type=_PATH, default=DEFAULT_LOCAL_CREDENTIAL_PATH, show_default=True, help="Credential path.")
@_opt("--open/--no-open", "open_browser", default=True, help="Open the development dashboard in a browser.")
@_opt("--print-env", is_flag=True, help="Print the resolved Vite environment and exit without starting.")
@click.pass_obj
def dashboard_dev(session: CliSession, **opts: tp.Any) -> None:
    """Run the source-checkout-only Vite dashboard against this session."""
    port = opts["port"]
    cred_path = opts["credential_path"]
    root = _dashboard_root()
    endpoint = ControlPlaneEndpoint.parse(session.base_url)
    roles = opts["role_override"] or ",".join(session.identity.dev_roles) or "fleet_admin"
    cred: str | None = None
    with suppress(OSError):
        cred = cred_path.expanduser().read_text("utf-8").strip() or None if endpoint.is_loopback else None
    env = {"EYVAN_DASHBOARD_API": session.base_url, "VITE_EYVAN_DEV_AUTH": "true", "VITE_EYVAN_DEV_ROLE": roles}
    pairs = (("DEV_USER", session.identity.dev_user), ("ORG", session.org_id), ("PROJECT", session.project_id))
    env |= {f"VITE_EYVAN_{k}": v for k, v in (*pairs, ("LOCAL_CREDENTIAL", cred)) if v}
    if opts["print_env"]:
        shown = env | ({"VITE_EYVAN_LOCAL_CREDENTIAL": "<redacted>"} if cred else {})
        return common.emit_lines(f"{k}={v}" for k, v in sorted(shown.items()))
    if cred is None and endpoint.is_loopback:
        click.echo(f"No development credential at {cred_path}; run 'eyvan runtime init' first.", err=True)
    if (npm := shutil.which("npm")) is None:
        raise click.ClickException("npm is required to run the dashboard development server")
    click.echo(f"Eyvan dashboard development server -> {session.base_url} as {roles}\n  http://localhost:{port}/")
    if opts["open_browser"]:
        click.launch(f"http://localhost:{port}/")
    process_env = {**os.environ, **env}
    if not endpoint.is_loopback:
        process_env.pop("VITE_EYVAN_LOCAL_CREDENTIAL", None)
    try:
        subprocess.run([npm, "run", "dev", "--", "--port", str(port)], cwd=root, env=process_env, check=True)
    except KeyboardInterrupt:  # pragma: no cover - interactive exit
        click.echo("dashboard stopped")
    except subprocess.CalledProcessError as exc:
        raise click.ClickException(f"the dashboard development server exited with {exc.returncode}") from exc


def register_dashboard_commands(group: click.Group) -> None:
    """Attach hosted and source-development dashboard commands."""
    common.register_all(group, dashboard, dashboard_dev)


__all__ = ("dashboard", "dashboard_dev", "register_dashboard_commands")
