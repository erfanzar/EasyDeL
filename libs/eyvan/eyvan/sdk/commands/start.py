# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""``eyvan start`` -- guided first-run discovery and connection screen."""

from __future__ import annotations

import contextlib
import importlib
import shlex
import sys
import typing as tp
from dataclasses import dataclass, field

import click

from eyvan.sdk.commands.common import emit_json, json_option

if tp.TYPE_CHECKING:
    from rich.console import Console

    from eyvan.sdk.commands.head import HeadCommandRunner
    from eyvan.sdk.commands.head_discovery import DiscoveredHead

LOCAL_URL = "http://127.0.0.1:8080"
_LAZY_ATTRS = {
    "HeadCommandError": ("eyvan.sdk.commands.head", "HeadCommandError"),
    "configured_project": ("eyvan.sdk.commands.head_discovery", "configured_project"),
    "discover_heads": ("eyvan.sdk.commands.head_discovery", "discover_heads"),
}
_NEW_STEPS: dict[str, tuple[tuple[str, str], ...]] = {
    "new-head": (
        ("eyvan head up fleet.yaml --dry-run", "read every gcloud call before one is issued"),
        ("eyvan head up fleet.yaml --yes", "create the head and start it under systemd"),
        ("eyvan start", "come back here; it will be listed"),
    ),
    "new-local": (
        ("eyvan up examples/laptop.yaml", "supervise a plane and apply a no-cost fleet"),
        ("eyvan start", "come back here; it will be listed"),
    ),
}


def _attr(name: str) -> tp.Any:
    return getattr(sys.modules[__name__], name)


def __getattr__(name: str) -> tp.Any:
    if (target := _LAZY_ATTRS.get(name)) is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return globals().setdefault(name, getattr(importlib.import_module(target[0]), target[1]))


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__, *_LAZY_ATTRS})


@dataclass(frozen=True, slots=True)
class PlaneTarget:
    """One control plane option presented on the start screen."""

    kind: str
    label: str
    detail: str
    url: str | None = None
    fleet: str | None = None
    reachable: bool = False
    project: str | None = None
    instance: str | None = None
    zone: str | None = None


@dataclass
class StartOutcome:
    """Discovery results returned by :func:`discover` and :func:`start_flow`."""

    project: str | None = None
    heads: list[DiscoveredHead] = field(default_factory=list)
    local_reachable: bool = False
    local_url: str = LOCAL_URL
    discovery_error: str | None = None
    targets: list[PlaneTarget] = field(default_factory=list)


def plan_targets(
    heads: tp.Sequence[DiscoveredHead], *, local_reachable: bool, local_url: str = LOCAL_URL, project: str | None = None
) -> list[PlaneTarget]:
    """Order discovered planes: running heads, local plane, stopped heads, then creation choices."""

    def _head(h: DiscoveredHead, running: bool) -> PlaneTarget:
        detail = (
            f"{h.zone} · {h.address or 'no internal address'}"
            if running
            else f"{h.zone} · {h.status.lower()}, start it before connecting"
        )
        return PlaneTarget(
            "head",
            f"{h.fleet} — {h.instance}",
            detail,
            h.url if running else None,
            h.fleet,
            running and h.url is not None,
            project,
            h.instance,
            h.zone,
        )

    local = PlaneTarget("local", "this machine", f"a plane is already answering on {local_url}", local_url, None, True)
    new_head = PlaneTarget(
        "new-head", "a new head on GCP", "one small CPU VM; prints the plan before it creates anything"
    )
    new_local = PlaneTarget(
        "new-local", "this machine, as a head", "supervised locally; for trying things, not for a team"
    )
    return [
        *(_head(h, True) for h in heads if h.status == "RUNNING"),
        *((local,) if local_reachable else ()),
        *(_head(h, False) for h in heads if h.status != "RUNNING"),
        new_head,
        *(new_local for _ in (() if local_reachable else (1,))),
    ]


def render_targets(console: Console, targets: tp.Sequence[PlaneTarget]) -> None:
    """Print the candidate targets as a numbered table."""
    from rich import box
    from rich.table import Table

    from eyvan.sdk.terminal import print_block

    table = Table(box=box.SIMPLE_HEAD, pad_edge=False, show_edge=False)
    table.add_column("", justify="right", style="dim", width=3)
    table.add_column("control plane")
    table.add_column("", style="dim")
    for idx, t in enumerate(targets, start=1):
        prefix = "" if t.reachable or t.kind.startswith("new") else "·"
        table.add_row(str(idx), f"{prefix}{t.label}".strip(), t.detail)
    print_block(console, table)


def python_snippet(url: str, fleet: str | None, accelerator: str = "v5p-8") -> str:
    """Return a minimal Python submission snippet targeting ``url``."""
    args = f'"{url}", fleet="{fleet}"' if fleet else f'"{url}"'
    return (
        f"import eyvan\nfrom eyvan import TpuConfig, execute\n\neyvan.init({args})\n\n\n"
        f'@execute(TpuConfig(type="{accelerator}"))\ndef train():\n    import jax\n\n'
        f"    print(jax.device_count())\n\n\ntrain()"
    )


def _probe(url: str, timeout_s: float = 3.0) -> bool:
    import httpx

    try:
        return httpx.get(f"{url.rstrip('/')}/api/v1/health", timeout=timeout_s).status_code == 200
    except httpx.HTTPError:
        return False


def discover(
    project: str | None,
    *,
    runner: HeadCommandRunner | None = None,
    probe: tp.Callable[[str], bool] | None = None,
    local_url: str = LOCAL_URL,
) -> StartOutcome:
    """Discover existing local and GCP control planes without mutating state."""
    proj = project or _attr("configured_project")(runner)
    local_ok = (_probe if probe is None else probe)(local_url)
    heads = []
    err = None
    if proj:
        try:
            heads = _attr("discover_heads")(proj, runner=runner)
        except _attr("HeadCommandError") as error:
            err = str(error)
    targets = plan_targets(heads, local_reachable=local_ok, local_url=local_url, project=proj)
    return StartOutcome(proj, heads, local_ok, local_url, err, targets)


def _next_steps(target: PlaneTarget) -> list[tuple[str, str]]:
    if (static := _NEW_STEPS.get(target.kind)) is not None:
        return list(static)
    if not target.reachable:
        if not (target.project and target.instance and target.zone):
            return [("eyvan start", "rediscover the head's project, instance, and zone before starting it")]
        cmd = shlex.join(
            [
                "gcloud",
                "compute",
                "instances",
                "start",
                target.instance,
                "--project",
                target.project,
                "--zone",
                target.zone,
            ]
        )
        return [
            (cmd, "start the head that exists"),
            (shlex.join(["eyvan", "start", "--project", target.project]), "connect once it is running"),
        ]
    return [
        (f"eyvan --url {target.url} use {target.fleet or 'FLEET'}", "save this plane as the active context"),
        ("eyvan doctor", "confirm the connection and what is missing"),
        ("eyvan capacity quota", "what this project's TPU quota actually is"),
        ("eyvan autoscale init", "declare the identity generated fleets are built with"),
        ("eyvan up --region us-east5", "generate spot fleets for a region and apply one"),
    ]


def render_outcome(console: Console, outcome: StartOutcome) -> None:
    """Print discovered project status, errors, and target choices."""
    no_proj = (
        "[dim]No GCP project configured.[/dim] "
        "Run [bold]gcloud config set project PROJECT[/bold] to have heads discovered here."
    )
    console.print(f"[dim]GCP project[/dim] {outcome.project}" if outcome.project else no_proj)
    if outcome.discovery_error:
        console.print(f"[yellow]Could not list heads:[/yellow] {outcome.discovery_error}")
    console.print()
    render_targets(console, outcome.targets)


def _local_url_from_context(context: click.Context) -> str:
    from eyvan.sdk.client.endpoint import ControlPlaneEndpoint
    from eyvan.sdk.commands.state import CliSession

    session = context.find_root().obj
    if isinstance(session, CliSession) and session.base_url:
        with contextlib.suppress(ValueError):
            if (endpoint := ControlPlaneEndpoint.parse(session.base_url)).is_loopback:
                return endpoint.url
    return LOCAL_URL


def start_flow(
    console: Console,
    *,
    project: str | None,
    runner: HeadCommandRunner | None = None,
    probe: tp.Callable[[str], bool] | None = None,
    choose: tp.Callable[[int], int] | None = None,
    local_url: str = LOCAL_URL,
) -> StartOutcome:
    """Run the guided first screen and print next-step instructions."""
    from rich import box
    from rich.panel import Panel
    from rich.table import Table

    from eyvan.sdk.terminal import print_block

    outcome = discover(project, runner=runner, probe=probe, local_url=local_url)
    render_outcome(console, outcome)
    if not outcome.targets:
        return outcome
    n = len(outcome.targets)
    pick = choose(n) if choose else click.prompt("\nWhich one", type=click.IntRange(1, n), default=1)
    target = outcome.targets[pick - 1]
    console.print()
    steps = Table(box=box.SIMPLE, pad_edge=False, show_edge=False, show_header=False)
    steps.add_column(style="bold", no_wrap=True, overflow="fold")
    steps.add_column(style="dim")
    for command, why in _next_steps(target):
        steps.add_row(command, why)
    print_block(console, Panel(steps, title=f"[bold]{target.label}[/bold]", border_style="dim", title_align="left"))
    if target.reachable and target.url:
        console.print("\n[dim]…and from Python, against that plane:[/dim]\n")
        print_block(console, Panel(python_snippet(target.url, target.fleet), border_style="dim", box=box.SQUARE))
    return outcome


@click.command("start")
@click.option("--project", help="GCP project to search for heads; defaults to gcloud's configured project.")
@json_option("Emit what was discovered and exit without prompting.")
@click.pass_context
def start(context: click.Context, project: str | None, as_json: bool) -> None:
    """Find the control planes that already exist, and connect to one.

    The first screen: what is running in this project, what is running on this
    machine, and what it would take to create either. Discovers, connects, and
    prints the command for anything that would provision -- it creates nothing
    itself.
    """
    local_url = _local_url_from_context(context)
    extra: dict[str, tp.Any] = {} if local_url == LOCAL_URL else {"local_url": local_url}
    if as_json:
        out = discover(project, **extra)
        heads: list[tp.Any] = [
            {k: getattr(h, k) for k in ("fleet", "instance", "zone", "status", "url")} for h in out.heads
        ]
        doc: dict[str, tp.Any] = {
            k: getattr(out, k) for k in ("project", "local_reachable", "local_url", "discovery_error")
        }
        emit_json({**doc, "heads": heads})
        return
    from eyvan.sdk.terminal import terminal_console

    start_flow(terminal_console(sys.stdout), project=project, **extra)


def register_start_commands(group: click.Group) -> None:
    """Attach the first-run console to the CLI root."""
    group.add_command(start)


__all__ = (
    "LOCAL_URL",
    "PlaneTarget",
    "StartOutcome",
    "discover",
    "plan_targets",
    "python_snippet",
    "register_start_commands",
    "render_outcome",
    "render_targets",
    "start",
    "start_flow",
)
