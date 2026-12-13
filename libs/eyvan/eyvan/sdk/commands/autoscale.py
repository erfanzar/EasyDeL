# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Terminal setup, generation, and support functions for Eyvan autoscale."""

from __future__ import annotations

import subprocess
import sys
import typing as tp
from dataclasses import replace
from pathlib import Path

import click

from eyvan.sdk.commands.common import emit_json, json_option
from eyvan.sdk.commands.fleet_status import _capacity_class, _imp, _rich_table, is_interactive_output

if tp.TYPE_CHECKING:
    from collections.abc import Mapping

    from rich.console import Console
    from rich.table import Table

    from eyvan.capacity import autoscale as _as
    from eyvan.capacity.fleet_config import EyvanFleetConfig

_EGRESS_CHOICES: tuple[tuple[str, str, str], ...] = (
    ("1", "private-google-access", "Private Google APIs only"),
    ("2", "cloud-nat", "Private VM through Cloud NAT"),
    ("3", "public-internet", "VM with an external address"),
)
_NO_ELIGIBLE_POOLS_MESSAGE = "No eligible preemptible TPU worker pools were generated; inspect the emitted diagnostics."
_LAZY_ATTRS = {
    "GcpTpuQuotaDiscovery": ("eyvan.capacity.providers.gcp.quota_discovery", "GcpTpuQuotaDiscovery"),
    "Confirm": ("rich.prompt", "Confirm"),
    "IntPrompt": ("rich.prompt", "IntPrompt"),
    "Prompt": ("rich.prompt", "Prompt"),
}
_FILE_T = click.Path(path_type=Path, dir_okay=False)
_DIR_T = click.Path(path_type=Path, file_okay=False)


def _attr(name: str) -> tp.Any:
    return getattr(sys.modules[__name__], name)


def __getattr__(name: str) -> tp.Any:
    if name not in _LAZY_ATTRS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = _imp(*_LAZY_ATTRS[name])
    globals()[name] = value
    return value


def gcloud_default_project() -> str | None:
    """Read the active gcloud project without making a cloud API mutation."""

    from eyvan._internal.subprocess_env import provider_cli_env

    cmd = ["gcloud", "config", "get-value", "project"]
    try:
        res = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=10, env=provider_cli_env())
    except (OSError, subprocess.SubprocessError):
        return None
    val = res.stdout.strip()
    return val if res.returncode == 0 and val and val != "(unset)" else None


def is_interactive() -> bool:
    """Return whether the autoscale command can safely prompt in a terminal."""

    return sys.stdin.isatty()


def autoscale_console(
    *, err: bool = False, force_terminal: bool | None = None, environment: Mapping[str, str] | None = None
) -> Console:
    """Create a Rich console bound to Click's current output stream."""

    stream = click.get_text_stream("stderr" if err else "stdout")
    return _imp("eyvan.sdk.terminal", "terminal_console")(stream, force_terminal=force_terminal, environment=environment)


def _plural(count: int, word: str) -> str:
    return f"{count} {word if count == 1 else word + 's'}"


def _quota_label(q: _as.GenerationQuotaSnapshot) -> str:
    if q.quota_tpus is None:
        return "unbounded"
    prefix = "usage unavailable" if q.available_tpus is None else f"{q.available_tpus} available"
    return f"{prefix} of {q.quota_tpus}"


def _entry_family_summary(entry: _as.CachedAutoscaleConfig) -> str:
    counts: dict[str, int] = {}
    for p in entry.config.pools.values():
        fam = p.accelerator_type.partition("-")[0]
        counts[fam] = counts.get(fam, 0) + 1
    quotas = {q.generation: q for q in entry.generation_quotas}
    lines = [
        f"{f}: {_plural(n, 'type')}" + (f" | {_quota_label(quotas[f])}" if f in quotas else "")
        for f, n in sorted(counts.items())
    ]
    return "\n".join(lines) or "-"


def _kv_panel(console: Console, title: str, border: str, rows: tp.Sequence[tuple[str, str]], width: int = 24) -> None:
    cols = (("Setting", "bold cyan", str(width)), ("Value", "white", "fold"))
    tbl = _rich_table(cols, box_name=None, header=False, expand=False, min_widths=True)
    for k, v in rows:
        tbl.add_row(k, v)
    panel = _imp("rich.panel", "Panel")(tbl, title=title, border_style=border)
    _imp("eyvan.sdk.terminal", "print_block")(console, panel)


def _render_generation(console: Console, gen: _as.AutoscaleGenerationResult) -> None:
    tables: list[Table] = []
    if gen.has_entries:
        cols = (("Zone", "bold white", "nowrap"), ("TPU families", "", "fold"), ("Config", "dim", "fold"))
        tbl = _rich_table(cols, title="[bold cyan]Eyvan TPU Autoscale[/]", style="bold cyan", expand=False)
        for e in gen.entries:
            tbl.add_row(e.config.provider.zone or "-", _entry_family_summary(e), e.path.name)
        tables.append(tbl)
    skipped = gen.as_dict()["skipped"]
    by_reason: dict[str, tuple[int, set[str]]] = {}
    for item in skipped if isinstance(skipped, list) else ():
        if (
            isinstance(item, dict)
            and isinstance(r := item.get("reason"), str)
            and isinstance(z := item.get("zone"), str)
        ):
            cnt = item.get("type_count")
            n = cnt if isinstance(cnt, int) and not isinstance(cnt, bool) and cnt > 0 else 1
            prev_n, zones = by_reason.get(r, (0, set()))
            zones.add(z)
            by_reason[r] = (prev_n + n, zones)
    if by_reason:
        s_cols = (("Reason", "", "fold"), ("Summary", "", "nowrap"))
        s_tbl = _rich_table(s_cols, title="[bold yellow]Skipped candidates[/]", style="bold yellow", expand=False)
        for reason, (n, zones) in sorted(by_reason.items()):
            s_tbl.add_row(reason, f"{_plural(n, 'type')} across {_plural(len(zones), 'zone')}")
        tables.append(s_tbl)
    widest = max((console.measure(t).maximum for t in tables), default=0)
    print_block = _imp("eyvan.sdk.terminal", "print_block")
    for t in tables:
        t.min_width = min(widest, console.width)
        print_block(console, t)


def _render_saved(console: Console, path: Path) -> None:
    panel = _imp("rich.panel", "Panel")(
        "[bold green]Autoscale defaults saved[/]", title="[bold cyan]Eyvan[/]", border_style="green"
    )
    _imp("eyvan.sdk.terminal", "print_block")(console, panel)
    console.print(f"[dim]Profile:[/] {path}")


def _prompt_autoscale_defaults(
    current: _as.AutoscaleDefaults, *, review: bool = True, err: bool = False
) -> _as.AutoscaleDefaults:
    """Run the terminal setup wizard for user-owned autoscale YAML fields."""

    validate_proj = _imp("eyvan.capacity.autoscale", "validate_gcp_project_id")
    panel_cls = _imp("rich.panel", "Panel")
    print_block = _imp("eyvan.sdk.terminal", "print_block")
    console = autoscale_console(err=err)
    intro = "Set reusable TPU autoscale defaults. Platform routing stays hidden."
    print_block(console, panel_cls(intro, title="[bold cyan]Eyvan TPU Autoscale[/]", border_style="cyan"))
    try:
        valid_proj = validate_proj(current.project) if current.project is not None else None
    except ValueError:
        valid_proj = None
    egress_map = {c: v for c, v, _ in _EGRESS_CHOICES}

    def ask_int(label: str, default: int, ok: tp.Callable[[int], bool], msg: str) -> int:
        while not ok(val := _attr("IntPrompt").ask(label, default=default, console=console)):
            console.print(f"[bold red]{msg}[/]")
        return val

    while True:
        while True:
            raw = _attr("Prompt").ask("GCP project ID", default=valid_proj or gcloud_default_project(), console=console)
            try:
                project = validate_proj(raw.strip())
                break
            except ValueError as exc:
                console.print(f"[bold red]Invalid GCP project[/]: {exc}")
        while not (prefix := _attr("Prompt").ask("Fleet prefix", default=current.fleet_prefix, console=console).strip()):
            console.print("[bold red]Fleet prefix is required.[/]")
        e_tbl = _rich_table(
            (("#", "bold", ""), ("Route", "bold white", ""), ("Use", "", "")),
            style="bold cyan",
            box_name=None,
            expand=False,
        )
        for row in _EGRESS_CHOICES:
            e_tbl.add_row(*row)
        print_block(console, e_tbl)
        d_route = next((c for c, v, _ in _EGRESS_CHOICES if v == current.bootstrap_egress), "3")
        egress = egress_map[
            _attr("Prompt").ask("Bootstrap network", choices=list(egress_map), default=d_route, console=console)
        ]
        min_w = ask_int(
            "Warm workers", current.min_workers, lambda v: 0 <= v <= 10_000, "Warm workers must be between 0 and 10000."
        )
        max_w = ask_int(
            "Worker ceiling (0 is unbounded)",
            current.max_workers,
            lambda v, lo=min_w: 0 <= v <= 10_000 and (v == 0 or v >= lo),
            "Worker ceiling must be 0 or at least the warm-worker count.",
        )
        defaults = replace(
            current, project=project, fleet_prefix=prefix, bootstrap_egress=egress, min_workers=min_w, max_workers=max_w
        )
        if not review:
            return defaults
        rows = (
            ("GCP project", project),
            ("Fleet prefix", prefix),
            ("Bootstrap network", egress),
            ("Warm workers", str(min_w)),
            ("Worker ceiling", "unbounded" if max_w == 0 else str(max_w)),
        )
        _kv_panel(console, "[bold cyan]Review autoscale defaults[/]", "cyan", rows)
        if _attr("Confirm").ask("Save these defaults", default=True, console=console):
            return defaults
        console.print("[yellow]Nothing saved. Update the fields below.[/]")


def load_autoscale_defaults(
    cache: _as.AutoscaleConfigCache, defaults_path: Path | None, *, persist_if_prompted: bool = True
) -> _as.AutoscaleDefaults:
    """Load a complete YAML profile or create the default one through the TUI."""

    try:
        defaults = cache.load_defaults(defaults_path)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    err: ValueError | None = None
    if defaults.complete:
        try:
            defaults.validate_for_generation()
            return defaults
        except ValueError as exc:
            err = exc
    problem = str(err) if err is not None else f"missing {', '.join(defaults.missing_required_fields)}"
    if defaults_path is not None:
        raise click.ClickException(
            f"autoscale defaults {defaults_path} is invalid: {problem}; fix that YAML or run `eyvan autoscale init`"
        )
    if not is_interactive():
        raise click.ClickException(
            f"{cache.defaults_path} is invalid: {problem}; run `eyvan autoscale init` to repair the YAML profile"
        )
    if err is not None:
        autoscale_console(err=True).print(f"[yellow]Saved defaults need repair:[/] {err}")
    resolved = _prompt_autoscale_defaults(defaults, review=persist_if_prompted)
    if not persist_if_prompted:
        click.echo("Using prompted autoscale defaults for this dry run; nothing was saved.", err=True)
        return resolved
    try:
        cache.save_defaults(resolved)
    except OSError as exc:
        raise click.ClickException(f"could not save autoscale defaults {cache.defaults_path}: {exc}") from exc
    _render_saved(autoscale_console(err=True), cache.defaults_path)
    return resolved


def choose_cached_config(
    entries: tuple[_as.CachedAutoscaleConfig, ...], *, selected_fleet: str | None
) -> _as.CachedAutoscaleConfig:
    """Pick a cached fleet interactively or deterministically for automation."""

    if not entries:
        msg = "no cached autoscale configs have a live usable quota balance; rerun `eyvan up --quota-based`"
        raise click.ClickException(msg)
    avail = ", ".join(e.config.name for e in entries)
    if selected_fleet is not None:
        if (selected := next((e for e in entries if e.config.name == selected_fleet), None)) is None:
            raise click.ClickException(f"cached autoscale fleet {selected_fleet!r} was not found; available: {avail}")
        return selected
    if len(entries) == 1:
        return entries[0]
    if not is_interactive():
        raise click.ClickException(f"multiple cached autoscale configs: {avail}; rerun with --select FLEET")
    cols = (("#", "bold", "right"), ("Zone", "bold white", ""), ("TPU pools", "", "fold"), ("Fleet", "dim", "fold"))
    tbl = _rich_table(
        cols, title="[bold cyan]Cached Eyvan TPU zones[/]", style="bold cyan", box_name="HEAVY_HEAD", expand=False
    )
    for idx, e in enumerate(entries, start=1):
        tbl.add_row(str(idx), e.config.provider.zone or "-", _entry_family_summary(e), e.config.name)
    _imp("eyvan.sdk.terminal", "print_block")(autoscale_console(), tbl)
    return entries[click.prompt("Select config", type=click.IntRange(1, len(entries))) - 1]


def render_fleet_applied(
    console: Console, config: EyvanFleetConfig, *, selected: _as.CachedAutoscaleConfig | None
) -> None:
    """Render the selected fleet without exposing the internal API record."""

    groups: dict[str, int] = {}
    classes: set[str] = set()
    for p in config.pools.values():
        g = p.accelerator_type.partition("-")[0] if p.kind == "tpu" else p.kind
        groups[g] = groups.get(g, 0) + 1
        classes.add((p.capacity_class or config.capacity_class).value)
    cap = "Spot / preemptible" if classes == {"spot"} else ", ".join(_capacity_class(v) for v in sorted(classes))
    pools = config.pools.values()
    limits = (
        selected.worker_limits
        if selected is not None
        else tuple(0 if p.max_cells == 10_000 else p.max_cells for p in pools)
    )
    pool_lbl = "TPU pools" if all(p.kind == "tpu" for p in pools) else "Pools"
    rows: list[tuple[str, str]] = [
        ("Fleet", config.name),
        ("Zone", config.provider.zone or "-"),
        (pool_lbl, "\n".join(f"{g}: {_plural(c, 'type')}" for g, c in sorted(groups.items()))),
        ("Capacity", cap),
        ("Warm workers", str(sum(p.min_cells for p in pools))),
        ("Worker ceiling", "unbounded" if any(x == 0 for x in limits) else str(sum(limits))),
    ]
    if selected is not None and selected.generation_quotas:
        rows.append(
            ("Live quota", "\n".join(f"{q.generation}: {_quota_label(q)} TPU units" for q in selected.generation_quotas))
        )
    rows.append(("Config", selected.path.name if selected is not None else "provided YAML"))
    _kv_panel(console, "[bold green]Fleet applied[/]", "green", rows, width=20)


def require_preemptible_tpus(config: EyvanFleetConfig) -> None:
    """Reject an explicit preemptible apply that contains non-Spot TPU pools."""

    if not (tpus := [p for p in config.pools.values() if p.kind == "tpu"]):
        msg = "--preemptible only applies to fleets containing TPU pools; apply it to a TPU fleet or drop the flag"
        raise click.ClickException(msg)
    if non_spot := [p.accelerator_type for p in tpus if (p.capacity_class or config.capacity_class).value != "spot"]:
        raise click.ClickException(
            f"--preemptible requires Spot TPU pools; {non_spot[0]!r} is not Spot; set that pool's "
            "capacity_class to spot in the fleet configuration, or drop --preemptible"
        )


def generate_autoscale_entries(
    *,
    cache: _as.AutoscaleConfigCache,
    defaults: _as.AutoscaleDefaults,
    zones: tuple[str, ...],
    generations: tuple[str, ...],
    persist: bool = True,
    account: str | None = None,
) -> _as.AutoscaleGenerationResult:
    """Generate one zone fleet for every accessible Spot TPU quota zone."""

    svc_cls = _imp("eyvan.capacity.autoscale", "AutoscaleGenerationService")
    quota_err = _imp("eyvan.capacity.providers.gcp.quota_discovery", "GcloudQuotaError")
    cls = _attr("GcpTpuQuotaDiscovery")
    try:
        return svc_cls(cls(account=account) if account else cls()).generate(
            cache=cache, defaults=defaults, zones=zones, generations=generations, persist=persist
        )
    except (quota_err, ValueError) as exc:
        raise click.ClickException(f"could not discover preemptible TPU quotas: {exc}") from exc


@click.group("autoscale")
def autoscale_group() -> None:
    """Generate, cache, and select Spot TPU autoscale fleet configurations."""


@autoscale_group.command("init")
@click.option("--defaults", "defaults_path", type=_FILE_T, help="Write YAML profile instead of defaults.yaml.")
@click.option("--cache-dir", type=_DIR_T, help="Override ~/.eyvan/autoscale.")
@json_option("Emit the saved profile as JSON instead of the setup completion view.")
def initialize_autoscale(defaults_path: Path | None, cache_dir: Path | None, as_json: bool) -> None:
    """Create or edit the YAML profile used by autoscale generation."""

    if not is_interactive():
        raise click.ClickException(
            "autoscale init requires a terminal; create the defaults YAML directly for automation"
        )
    cache = _imp("eyvan.capacity.autoscale", "AutoscaleConfigCache")(cache_dir)
    try:
        defaults = _prompt_autoscale_defaults(cache.load_defaults(defaults_path), err=as_json)
        target = cache.save_defaults(defaults, defaults_path)
    except (OSError, ValueError) as exc:
        raise click.ClickException(f"could not save autoscale defaults: {exc}") from exc
    if as_json:
        emit_json({"defaults": defaults.as_document(), "path": str(target)})
    else:
        _render_saved(autoscale_console(), target)


@autoscale_group.command("generate")
@click.option("--zone", "zones", multiple=True, help="Generate for a zone; repeatable.")
@click.option("--tpu-generation", "generations", multiple=True, help="Generate for a TPU generation, such as v5p.")
@click.option("--defaults", "defaults_path", type=_FILE_T, help="Read autoscale defaults from YAML.")
@click.option("--quota-based", is_flag=True, expose_value=False, help="Compatibility flag (always quota-backed).")
@click.option("--cache-dir", type=_DIR_T, help="Override ~/.eyvan/autoscale.")
@click.option("--account", metavar="EMAIL", help="gcloud account for quota discovery; gcloud config is not changed.")
@json_option("Emit generated config and quota details as JSON.")
def generate_autoscale(**opts: tp.Any) -> None:
    """Cache one valid Spot TPU fleet YAML file per discovered GCP zone."""

    cache = _imp("eyvan.capacity.autoscale", "AutoscaleConfigCache")(opts["cache_dir"])
    defaults = load_autoscale_defaults(cache, opts["defaults_path"])
    gen = generate_autoscale_entries(
        cache=cache, defaults=defaults, zones=opts["zones"], generations=opts["generations"], account=opts["account"]
    )
    payload = gen.as_dict()
    del payload["cached"]
    if opts["as_json"] or not is_interactive_output():
        emit_json(payload)
    else:
        _render_generation(autoscale_console(), gen)
    if not gen.has_entries:
        click.echo(_NO_ELIGIBLE_POOLS_MESSAGE, err=True)
        raise click.exceptions.Exit(1)


def register_autoscale_commands(group: click.Group) -> None:
    """Attach autoscale terminal commands to the root command group."""

    group.add_command(autoscale_group)


__all__ = (
    "autoscale_console",
    "choose_cached_config",
    "gcloud_default_project",
    "generate_autoscale_entries",
    "is_interactive",
    "is_interactive_output",
    "load_autoscale_defaults",
    "register_autoscale_commands",
    "render_fleet_applied",
    "require_preemptible_tpus",
)
