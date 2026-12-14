# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Browse existing TPU VMs and attach them without provisioning hardware."""

from __future__ import annotations

import contextlib
import importlib
import math
import sys
import time
import typing as tp
from pathlib import Path
from types import SimpleNamespace

import click

from eyvan.sdk.commands.common import emit_json, emit_lines, json_option, scoped_params

_imp = importlib.import_module
_GCP = "eyvan.capacity.providers.gcp"
_TPU_MOD = f"{_GCP}.tpu_nodes"
_F = click.Path(path_type=Path, dir_okay=False)
_EM = click.Choice(("public", "internal", "tunnel"))
_CC = click.Choice(("reserved", "on_demand"))
_BAD_FLAGS = "--cpus, --memory-gib, --capacity-class and --region"
_LAZY_ATTRS: dict[str, str] = {
    **dict.fromkeys(("AttachError", "GcpConnector"), "eyvan.sdk.commands.gcp_connect"),
    **dict.fromkeys(("autoscale_console", "is_interactive"), "eyvan.sdk.commands.autoscale"),
    "TpuNodeApi": _TPU_MOD,
    "resolve_attach_runtime": "eyvan.sdk.commands.gcp_host_access",
}


def _o(flags: str, help_text: str, opt_type: tp.Any = None, **kw: tp.Any) -> tp.Callable[[tp.Any], tp.Any]:
    if opt_type is not None:
        kw["type"] = opt_type
    if kw.get("default") is not None:
        kw.setdefault("show_default", True)
    return click.option(*flags.split(), help=help_text, **kw)


_ACCT_OPT = _o("--account", "gcloud account to use; gcloud config is not changed.", metavar="EMAIL")


def _attr(name: str) -> tp.Any:
    return getattr(sys.modules[__name__], name)


def __getattr__(name: str) -> tp.Any:
    if (mod := _LAZY_ATTRS.get(name)) is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return globals().setdefault(name, getattr(_imp(mod), name))


def _tpu_node_api(account: str | None) -> tp.Any:
    cls = _attr("TpuNodeApi")
    if account is None:
        return cls()
    tok = _imp(f"{_GCP}.accelerator_catalog").gcloud_access_token
    return cls(token_source=lambda: tok(account=account), account_source=lambda: account)


@contextlib.contextmanager
def _phase(con: tp.Any, label: str, live: bool) -> tp.Iterator[tp.Any]:
    t0 = time.monotonic()
    ok = False
    try:
        with con.status(f"{label}…", spinner="dots") if live else contextlib.nullcontext() as st:
            yield SimpleNamespace(update=lambda t: st.update(f"{label}… [dim]{t[:100]}[/]") if st else None)
            ok = True
    finally:
        dt = time.monotonic() - t0
        mk = "[green]✓[/]" if ok else "[red]✗[/]"
        con.print(f"{mk} {label}{f' [dim]{dt:.0f}s[/]' if dt >= 1 else ''}", highlight=False)


def _print_table(title: str, cols: tuple[str, ...], rows: tp.Sequence[tuple[str, ...]]) -> None:
    table = _imp("rich.table").Table(title=title, pad_edge=False)
    for col in cols:
        table.add_column(col)
    for row in rows:
        table.add_row(*row)
    _imp("eyvan.sdk.terminal").print_block(_attr("autoscale_console")(), table)
    if not rows:
        click.echo("No TPU VMs observed.")


def _finish(connector: tp.Any, plan: tp.Any, *, timeout: float, as_json: bool) -> None:
    if as_json:
        connector.progress = _attr("GcpConnector").progress
        return emit_json(connector.up(plan, timeout=timeout))
    con = _attr("autoscale_console")(err=True)
    connector.progress = lambda lbl: _phase(con, lbl, con.is_terminal)
    connector.up(plan, timeout=timeout)
    body = _imp("rich.table").Table.grid(padding=(0, 2))
    body.add_column(style="dim")
    body.add_column()
    body.add_row("fleet", f"[bold]{plan.fleet}[/]")
    body.add_row("use it", f'[cyan]init(fleet="{plan.fleet}")[/]')
    body.add_row("config", str(plan.fleet_path))
    panel = _imp("rich.panel").Panel(body, title="[bold green]Connected[/]", border_style="green", expand=False)
    _imp("eyvan.sdk.terminal").print_block(_attr("autoscale_console")(), panel)
    emit_lines(f"Note: {lim}" for lim in plan.limitations)


def _plan_connect(session: tp.Any, o: SimpleNamespace, connector: tp.Any, overrides: bool) -> tp.Any:
    connector.api = _tpu_node_api(o.account)
    if o.ssh_host is None:
        proj = o.project_id
        if not proj:
            with contextlib.suppress(FileNotFoundError):
                proj = _imp("eyvan.sdk.commands.gcp_connect")._runtime_profile(session.base_url)[1].project_id
        if not proj:
            if len(ps := connector.api.list_projects()) != 1:
                avail = ", ".join(p.project_id for p in ps) or "none visible"
                raise click.ClickException(f"specify --project P to choose a GCP project; available: {avail}")
            proj = ps[0].project_id
        node = connector.resolve(project=proj, name=o.tpu_name, zone=o.zone)
        if o.endpoint_mode == "tunnel":
            raise click.UsageError("--endpoint-mode tunnel needs an SSH entry host; use --ssh HOST")
        return connector.plan_tpu(node, fleet=o.fleet, endpoint_mode=o.endpoint_mode or "public")

    def _plan_tpu(node: tp.Any, src: str, mode: str, info: str, dest: tp.Any = None, w: int | None = None) -> tp.Any:
        if overrides:
            m = f"{o.ssh_host} is TPU VM {node.name!r}; its shape and class come from {src}, so "
            raise click.UsageError(f"{m}{_BAD_FLAGS} do not apply")
        if not o.as_json:
            click.echo(info, err=True)
        return connector.plan_tpu(node, fleet=o.fleet, endpoint_mode=mode, ssh_entry=dest, entry_worker=w)

    tn, fmode, notes = connector.find_tpu_by_address(o.ssh_host, project=o.project_id, zone=o.zone)
    if tn is not None:
        cls = tn.capacity_class.value.replace("_", "-")
        loc = f"{tn.project}/{tn.zone}"
        info = f"{o.ssh_host} is TPU VM {tn.name} ({tn.accelerator_type}, {cls}) in {loc}"
        return _plan_tpu(tn, "the TPU API", o.endpoint_mode or fmode, info)
    try:
        dest = _imp("eyvan._internal.ssh").SshDestination.parse(o.ssh_host)
    except ValueError as exc:
        raise click.UsageError(f"--ssh must be [user@]host without options, paths or shell syntax ({exc})") from exc
    if (disc := connector.discover_over_ssh(dest)) is not None:
        node, worker = disc
        chosen = o.endpoint_mode or connector.endpoint_mode_for(node)
        cls = node.capacity_class.value.replace("_", "-")
        w = "?" if worker is None else worker
        hd = f"{o.ssh_host} is worker {w} of TPU VM {node.name} ({node.accelerator_type}, {len(node.hosts)}"
        info = f"{hd} host(s), {cls}) in {node.project}/{node.zone}; read over SSH, workers reached via {chosen}"
        return _plan_tpu(node, "the host", chosen, info, dest, worker)
    if o.project_id or o.zone or o.endpoint_mode is not None:
        raise click.UsageError("--project, --zone and --endpoint-mode apply only to TPU VMs")
    kw = dict(cpus=o.cpus, memory_gib=o.memory_gib, fleet=o.fleet, capacity_class=o.capacity_class)
    return connector.plan_ssh(o.ssh_host, **kw, region=o.region, notes=notes)


@click.group("gcp")
def gcp() -> None:
    """Browse and connect operator-owned hardware (never create or delete TPUs)."""


@gcp.command("browse")
@_o("--project project_id", "List only this GCP project; otherwise list all visible projects.")
@_ACCT_OPT
@json_option("List only; never prompt or modify hardware.")
@click.pass_obj
def browse(session: tp.Any, project_id: str | None, account: str | None, as_json: bool) -> None:
    """List projects and TPU VMs; in a terminal optionally pick one to connect."""
    tpu = _imp(_TPU_MOD)
    api = _tpu_node_api(account)
    try:
        projects = (tpu.GcpProject(project_id, None, None),) if project_id else api.list_projects()
        nodes = []
        unreach = {}
        for proj in projects:
            found, missing = api.list_nodes(proj.project_id)
            nodes.extend(found)
            if missing:
                unreach[proj.project_id] = list(missing)
    except (tpu.TpuApiError, tpu.TpuNodeParseError, ValueError) as exc:
        raise click.ClickException(f"eyvan gcp browse discovery failed: {exc}") from exc
    if as_json:
        pdocs = [{"project_id": p.project_id, "name": p.name, "state": p.state} for p in projects]
        ndocs = []
        for n in nodes:
            d = {"project": n.project, "name": n.name, "zone": n.zone, "accelerator_type": n.accelerator_type}
            ndocs.append({**d, "state": n.state, "capacity_class": n.capacity_class.value, "hosts": len(n.hosts)})
        payload: tp.Any = {"projects": pdocs, "nodes": ndocs, "unreachable": unreach}
        return emit_json(payload)
    click.echo("Projects: " + (", ".join(p.project_id for p in projects) or "none visible"))
    rows = []
    for i, n in enumerate(nodes, 1):
        cls = n.capacity_class.value.replace("_", "-")
        rows.append((str(i), n.project, n.name, n.zone, n.accelerator_type, n.state, cls, str(len(n.hosts))))
    _print_table("Existing TPU VMs", ("#", "Project", "Name", "Zone", "Type", "State", "Class", "Hosts"), rows)
    emit_lines(f"Unreachable locations in {p}: {', '.join(ls)} (inventory is incomplete)" for p, ls in unreach.items())
    if not nodes or not _attr("is_interactive")():
        return
    node = nodes[click.prompt("Select TPU to connect", type=click.IntRange(1, len(nodes))) - 1]
    connector = _attr("GcpConnector")(session, api=api, account=account)
    try:
        plan = connector.plan_tpu(node)
        if click.confirm(f"Install Eyvan workers and attach {node.project}/{node.zone}/{node.name} as {plan.fleet!r}?"):
            _finish(connector, plan, timeout=300.0, as_json=False)
    except _attr("AttachError") as exc:
        raise click.ClickException(str(exc)) from exc


_SSH_HELP = (
    "Any host you can SSH into. A TPU VM (found via the TPU API, or by asking the host itself when your "
    "credential cannot see its project) is attached as that whole slice; any other machine is attached as a "
    "prepared native-worker host with CPU and memory read over SSH. The user comes from your SSH config unless given."
)
_EM_HELP = (
    "How the local agent reaches the workers. Default: probed (public when the worker port is reachable "
    "from here, else an SSH tunnel through the --ssh host); public for --tpu."
)
_PY_HELP = (
    "Worker interpreter for TPU hosts. Default: runtime_python from the autoscale defaults profile, "
    "else this machine's Python (callables only load on the interpreter that pickled them)."
)
_INIT_HELP = (
    "Shell run on every TPU host after the worker environment exists (repeatable); "
    "appended to runtime_init_commands from the defaults profile."
)
_DRY_HELP = "Read inventory (TPU API, or read-only SSH probes) and print every step/YAML; no mutations or builds."
_IMG_HELP = "OCI image workloads run in on TPU hosts. Default: runtime_container_image from the defaults profile."


@gcp.command("connect")
@_o("--tpu tpu_name", "Existing TPU VM node name (never provisioned).", metavar="NAME")
@_o("--ssh ssh_host", _SSH_HELP, metavar="[USER@]HOST")
@_o("--project project_id", "GCP project; defaults to the local native-runtime profile.", metavar="P")
@_o("--zone", "TPU zone; required when its name is ambiguous across zones.", metavar="Z")
@_ACCT_OPT
@_o("--fleet", "Fleet name; default is deterministic for this node/host.", metavar="NAME")
@_o("--endpoint-mode", _EM_HELP, _EM)
@_o("--cpus", "For a plain --ssh host: override the CPU count read over SSH.", float)
@_o("--memory-gib", "For a plain --ssh host: override the memory GiB read over SSH.", float)
@_o("--capacity-class", "For --ssh only; TPUs retain their actual provider purchase class.", _CC, default="reserved")
@_o("--region", "For --ssh: operator-owned region label.", default="onprem")
@_o("--timeout", "Seconds to wait for worker health and fleet readiness.", float, default=300.0)
@_o("--dry-run", _DRY_HELP, is_flag=True)
@_o("--python runtime_python", _PY_HELP, metavar="X.Y")
@_o("--init-command init_commands", _INIT_HELP, multiple=True)
@_o("--container-image", _IMG_HELP)
@_o("--defaults defaults_path", "Read runtime setup from this YAML instead of ~/.eyvan/autoscale/defaults.yaml.", _F)
@_o("-y --yes", "Accepted for compatibility; connect never prompts.", is_flag=True, hidden=True)
@json_option("Emit one plan/result JSON document; prompts use stderr.")
@click.pass_obj
def connect(session: tp.Any, **opts: tp.Any) -> None:
    """Attach --tpu NAME or a prepared --ssh USER@HOST and activate its fleet."""
    o = SimpleNamespace(**opts)
    if (o.tpu_name is None) == (o.ssh_host is None):
        raise click.UsageError("choose exactly one of --tpu NAME or --ssh USER@HOST")
    if not math.isfinite(o.timeout) or o.timeout <= 0:
        raise click.UsageError("--timeout must be a positive finite number")
    connector = _attr("GcpConnector")(session, account=o.account)
    tpu = _imp(_TPU_MOD)
    try:
        defs = _imp("eyvan.capacity.autoscale.cache").AutoscaleConfigCache().load_defaults(o.defaults_path)
        rt_kw = dict(python=o.runtime_python, init_commands=o.init_commands, container_image=o.container_image)
        connector.runtime = _attr("resolve_attach_runtime")(defaults=defs, **rt_kw)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    overrides = o.cpus is not None or o.memory_gib is not None or o.capacity_class != "reserved" or o.region != "onprem"
    if o.ssh_host is None and overrides:
        raise click.UsageError(f"{_BAD_FLAGS} apply only to --ssh")
    try:
        plan = _plan_connect(session, o, connector, overrides)
        if o.dry_run:
            return emit_json(plan.as_document()) if o.as_json else emit_lines(plan.render_lines())
        _finish(connector, plan, timeout=o.timeout, as_json=o.as_json)
    except (_attr("AttachError"), tpu.TpuApiError, tpu.TpuNodeParseError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


@gcp.command("sync")
@_o("--project project_ids", "Only these GCP projects (repeatable); default all.", multiple=True)
@_ACCT_OPT
@json_option("Emit the discovery index as JSON.")
@click.pass_obj
def sync(session: tp.Any, project_ids: tuple[str, ...], account: str | None, as_json: bool) -> None:
    """List every TPU VM your gcloud account can see and give each a ready fleet name.

    Read-only: nothing is installed, tagged or opened. A TPU is connected the
    first time a job names its fleet (``init(fleet=...)``) or by ``eyvan gcp connect``.
    """
    tpu = _imp(_TPU_MOD)
    idx_cls = _imp(f"{_GCP}.tpu_discovery").DiscoveryIndex
    try:
        api = _tpu_node_api(account) if account is not None else None
        snapshot = idx_cls().refresh(api=api, projects=project_ids or None)
    except (tpu.TpuApiError, tpu.TpuNodeParseError, ValueError) as exc:
        raise click.ClickException(f"eyvan gcp sync: could not list GCP projects: {exc}") from exc
    connected: set[str] = set()
    with contextlib.suppress(Exception):
        res = session.client.request("GET", "/api/v1/fleets", params=scoped_params(session))
        connected = {n for n in res if isinstance(n, str)} if isinstance(res, list) else set()
    if as_json:
        doc = snapshot.as_document()
        for item in doc["tpus"]:
            item["connected"] = item["fleet"] in connected
        return emit_json(doc)
    rows = []
    for t in snapshot.tpus:
        cls = t.capacity_class.replace("_", "-")
        conn = "yes" if t.fleet in connected else "on first use"
        rows.append((t.fleet, t.project, t.zone, t.name, t.accelerator_type, cls, t.state, conn))
    hdrs = ("Fleet", "Project", "Zone", "TPU", "Type", "Class", "State", "Connected")
    _print_table("TPU VMs available as fleets", hdrs, rows)
    emit_lines(f"{proj}: skipped ({reason})" for proj, reason in sorted(snapshot.skipped.items()))
    if snapshot.tpus:
        click.echo('Use any of them with init(fleet="<fleet or TPU name>"); it connects on first use.')


def register_gcp_commands(main: click.Group) -> None:
    """Register the GCP inventory/attachment group at the composition root."""
    main.add_command(gcp)


__all__ = ("gcp", "register_gcp_commands")
