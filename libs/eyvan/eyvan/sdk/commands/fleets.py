# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Fleet apply, teardown, status, and validation commands."""

from __future__ import annotations

import importlib
import subprocess
import sys
import typing as tp
from dataclasses import dataclass, field
from pathlib import Path

import click

from eyvan.sdk.commands import common as _c

if tp.TYPE_CHECKING:
    from eyvan._internal.json_types import JsonObject
    from eyvan.capacity import autoscale as _as
    from eyvan.capacity.fleet_config import EyvanFleetConfig
    from eyvan.capacity.providers.gcp.runtime.supervisor import NativeGcpRuntimePreparer
    from eyvan.sdk.client.endpoint import ControlPlaneEndpoint
    from eyvan.sdk.client.idempotency import IdempotencyKeyFactory
    from eyvan.sdk.commands.state import CliSession
    from eyvan.server.api.schemas import FleetApplyRequest
    from eyvan.server.local.daemon import LocalDaemonResult

LoopbackControlPlanePreparer: tp.TypeAlias = tp.Callable[["str | ControlPlaneEndpoint"], "LocalDaemonResult"]
NativeGcpRuntimeProfileAvailability: tp.TypeAlias = tp.Callable[[], bool]

_GCP_SUP = "eyvan.capacity.providers.gcp.runtime.supervisor"
_LAZY_ATTRS: dict[str, tuple[str, str | None]] = {
    "autoscale_commands": ("eyvan.sdk.commands.autoscale", None),
    "fleet_status_rendering": ("eyvan.sdk.commands.fleet_status", None),
    "AutoscaleConfigCache": ("eyvan.capacity.autoscale", "AutoscaleConfigCache"),
    "GcpNativeRuntimeSupervisor": (_GCP_SUP, "GcpNativeRuntimeSupervisor"),
    "has_gcp_native_runtime_profile": (_GCP_SUP, "has_gcp_native_runtime_profile"),
    "ensure_loopback_control_plane": ("eyvan.server.local.daemon", "ensure_loopback_control_plane"),
    "serving_runtime_profile_path": ("eyvan.server.local.daemon", "serving_runtime_profile_path"),
}
_FILE_PATH = click.Path(path_type=Path, dir_okay=False)
_DIR_PATH = click.Path(path_type=Path, file_okay=False)
_AUTO_SPEC = (
    "--quota-based:quota_based --region:region --select:selected_fleet "
    "--zone:zones --tpu-generation:generations --defaults:defaults_path --cache-dir:cache_dir"
)
_AUTO_FLAGS = tuple(item.split(":") for item in _AUTO_SPEC.split())
_GEN_ONLY_FLAGS = _AUTO_FLAGS[3:6]


def _imp(mod: str, *names: str) -> tp.Any:
    loaded = importlib.import_module(mod)
    return getattr(loaded, names[0]) if len(names) == 1 else tuple(getattr(loaded, n) for n in names)


def _attr(name: str) -> tp.Any:
    return getattr(sys.modules[__name__], name)


def _ep(url: str) -> ControlPlaneEndpoint:
    return _imp("eyvan.sdk.client.endpoint", "ControlPlaneEndpoint").parse(url)


def __getattr__(name: str) -> tp.Any:
    if name not in _LAZY_ATTRS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = _LAZY_ATTRS[name]
    mod = importlib.import_module(mod_name)
    value = mod if attr_name is None else getattr(mod, attr_name)
    globals()[name] = value
    return value


def _default_loopback(ep: str | ControlPlaneEndpoint) -> LocalDaemonResult:
    return _attr("ensure_loopback_control_plane")(ep)


def _default_gcp_profile() -> bool:
    return bool(_attr("has_gcp_native_runtime_profile")())


def _resolve_fleet_name(value: Path | str, loader: _c.FleetConfigLoader, *, path_hints: bool = True) -> str:
    if isinstance(value, Path):
        return loader.load(value).name
    cand = Path(value).expanduser()
    if cand.exists() or (path_hints and ("/" in value or "\\" in value or value.endswith((".yaml", ".yml")))):
        return loader.load(cand).name
    try:
        return _imp("eyvan.capacity.fleet_config", "validate_fleet_name")(value)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


def _zones_for_region(region: str, project: str) -> tuple[str, ...]:
    from eyvan._internal.subprocess_env import provider_cli_env

    cmd = [
        "gcloud",
        "compute",
        "zones",
        "list",
        f"--filter=region:{region}",
        f"--project={project}",
        "--format=value(name)",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60, env=provider_cli_env())
    hint = f"`gcloud compute zones list --filter=name~{region}`"
    if res.returncode != 0:
        raise click.ClickException(
            f"could not list zones for {region}: {res.stderr.strip()}; verify access and spelling with {hint}"
        )
    if not (zones := tuple(line.strip() for line in res.stdout.splitlines() if line.strip())):
        raise click.ClickException(f"no zones found for region {region!r}; check the region name with {hint}")
    return zones


def _with_init_commands(config: EyvanFleetConfig, commands: tuple[str, ...]) -> EyvanFleetConfig:
    rt_cls = _imp("eyvan.records", "NativeRuntimeConfig")
    pools = {}
    for name, pool in config.pools.items():
        rt = pool.runtime or rt_cls()
        upd = {"init_commands": (*rt.init_commands, *commands)}
        pools[name] = pool.model_copy(update={"runtime": rt.model_copy(update=upd)})
    return config.model_copy(update={"pools": pools})


def _print_capacity(session: CliSession, *, as_json: bool) -> None:
    pools = session.client.request("GET", "/api/v1/capacity", params=_c.scoped_params(session))
    if not isinstance(pools, dict) or not isinstance(rows := pools.get("pools"), list):
        raise click.ClickException(
            f"control plane at {session.base_url} returned an unexpected capacity response; "
            "a version mismatch between this CLI and the plane is the usual cause -- align them "
            "(redeploy the plane, or upgrade this CLI) rather than retrying"
        )
    if as_json:
        _c.emit_json(pools)
        return
    if not rows:
        click.echo("No enabled capacity pools available.")
        return
    lines = ["Available capacity pools:"]
    for p in rows:
        if isinstance(p, dict):
            lines.append(
                f"  {p.get('fleet', '-'):30} {p.get('accelerator_type', '-'):10} "
                f"{p.get('capacity_class', '-'):10} {p.get('region', '-'):10} "
                f"{p.get('zone') or '-':10} max={p.get('max_cells', '?')}"
            )
    _c.emit_lines(lines)


def _zone_skip_details(generation: JsonObject) -> str:
    skipped = generation.get("skipped")
    lines = [
        f"  {c['zone']}: {c['detail']}"
        for c in (skipped if isinstance(skipped, list) else ())
        if isinstance(c, dict)
        and c.get("scope") == "zone"
        and isinstance(c.get("detail"), str)
        and isinstance(c.get("zone"), str)
    ]
    if not lines:
        return ""
    hint = (
        "\nlower Warm workers with `eyvan autoscale init`, or narrow --zone/--tpu-generation"
        if any("min_workers" in x for x in lines)
        else ""
    )
    return ":\n" + "\n".join(lines) + hint


def _dict_items(payload: JsonObject, key: str) -> list[dict[str, tp.Any]]:
    return [i for i in raw if isinstance(i, dict)] if isinstance(raw := payload.get(key), list) else []


def _render_fleet_teardown(payload: JsonObject) -> tuple[str, ...]:
    """Describe what tearing a fleet down would release."""

    pools = _dict_items(payload, "pools")
    cells = _dict_items(payload, "cells")
    live = [c for c in cells if c.get("state") not in {"deleted", "deleting"}]
    enabled = [p for p in pools if p.get("enabled")]
    shapes = _imp("eyvan.sdk.shapes", "summarize_shapes")(sorted(str(p.get("accelerator_type") or "") for p in enabled))
    lines = [
        f"Would disable, drain and release fleet {payload.get('name')}",
        f"  {'pools':<16} {len(enabled)} enabled of {len(pools)}" + (f"  ·  {shapes}" if shapes else ""),
    ]
    if live:
        lines.append(f"  {'would release':<16} {len(live)} live cell(s)")
        lines.extend(f"      {c.get('state'):<12} {c.get('accelerator_type') or 'cell':<10} {c.get('id')}" for c in live)
    else:
        lines.append(f"  {'would release':<16} no live cells; this fleet holds no capacity right now")
    return tuple(lines)


def _render_planned_fleet(payload: JsonObject) -> tuple[str, ...]:
    """Describe what applying a fleet would create, for a person."""

    entries = _dict_items(payload, "pools")
    lines = [f"Would apply fleet {payload.get('fleet')}"]

    def add(label: str, val: object) -> None:
        if val not in (None, "", []):
            lines.append(f"  {label:<16} {val}")

    def spread(key: str) -> str | None:
        seen = sorted({p.get(key) for p in entries if p.get(key) is not None})  # type: ignore[type-var]
        return None if not seen else (str(seen[0]) if len(seen) == 1 else f"{seen[0]}-{seen[-1]}")

    add("zone", ", ".join(sorted({str(p["zone"]) for p in entries if p.get("zone")})))
    shapes = _imp("eyvan.sdk.shapes", "summarize_shapes")(sorted(str(p.get("accelerator_type") or "") for p in entries))
    add("pools", f"{len(entries)}  ·  {shapes}" if shapes else str(len(entries)))
    add("capacity", ", ".join(sorted({str(p["capacity_class"]) for p in entries if p.get("capacity_class")})))
    if disabled := sum(1 for p in entries if p.get("enabled") is False):
        add("disabled", f"{disabled} of {len(entries)} pools")
    if (idle := spread("idle_timeout_s")) is not None:
        try:
            mins = f" ({float(idle) / 60:.0f}m)" if "-" not in idle else ""
        except ValueError:
            mins = ""
        add("idle window", f"{idle}s{mins} before a freed cell is released")
    add("cells per pool", f"{spread('min_cells')} min, {spread('max_cells')} max")
    n_start = len(payload["desired_initial_cells"]) if isinstance(payload.get("desired_initial_cells"), list) else 0
    add("started now", f"{n_start} cell(s)" if n_start else "none; capacity is requested on demand")
    return tuple(lines)


@dataclass(frozen=True, slots=True)
class FleetCommandService:
    """Typed application service for declarative fleet operations."""

    session: CliSession
    loader: _c.FleetConfigLoader = field(default_factory=_c.FleetConfigLoader)
    renderer: _c.JsonRenderer = field(default_factory=_c.JsonRenderer)
    keys: IdempotencyKeyFactory = field(
        default_factory=lambda: _imp("eyvan.sdk.client.idempotency", "IdempotencyKeyFactory")(prefix="cli")
    )
    gcp_runtime: NativeGcpRuntimePreparer | None = None
    loopback_control_plane: LoopbackControlPlanePreparer = _default_loopback
    native_gcp_profile_available: NativeGcpRuntimeProfileAvailability = _default_gcp_profile

    @staticmethod
    def apply_request(config: EyvanFleetConfig) -> FleetApplyRequest:
        return _imp("eyvan.server.api.schemas", "FleetApplyRequest").model_validate({"pools": config.pool_payloads()})

    @staticmethod
    def initial_cell_ids(config: EyvanFleetConfig) -> tuple[str, ...]:
        cell_cls = _imp("eyvan.server.api.schemas", "CellUpsertRequest")
        return tuple(cell_cls.model_validate(c).id for c in config.desired_cells())

    def ensure_local_runtime(self, config: EyvanFleetConfig) -> None:
        if not (ep := _ep(self.session.base_url)).is_loopback:
            return
        use_gcp = (
            _imp(_GCP_SUP, "requires_native_gcp_runtime")(config)
            or _attr("serving_runtime_profile_path")(ep) is not None
            or self.native_gcp_profile_available()
        )
        if use_gcp:
            (self.gcp_runtime or _attr("GcpNativeRuntimeSupervisor").for_endpoint(ep)).ensure(ep)
        else:
            self.loopback_control_plane(ep)
        self.session.refresh_loopback_identity()

    def require_apply_endpoint(self, fleet: str) -> None:
        existing = self.session.context_config.contexts.get(fleet)
        if self.session.overrides.base_url is not None or existing is None:
            return
        saved = _ep(existing.base_url)
        current = _ep(self.session.base_url)
        if saved != current:
            if self.session.retarget_loopback_endpoint(saved.url):
                click.echo(
                    f"fleet {fleet!r} lives on local plane {saved.url}; using it instead of {current.url}", err=True
                )
                return
            raise click.ClickException(
                f"fleet {fleet!r} has a different saved control-plane endpoint; "
                f"run `eyvan use {fleet}` or supply an explicit --url before applying"
            )

    def apply(
        self,
        config: EyvanFleetConfig,
        *,
        generated_payload: JsonObject | None,
        selected: _as.CachedAutoscaleConfig | None,
        autoscale_cache_dir: Path | None,
        dry_run: bool,
        as_json: bool,
        idempotency_key: str | None,
    ) -> None:
        req_doc = _imp("eyvan._internal.json_types", "model_json")(self.apply_request(config))
        if dry_run:
            payload: JsonObject = {
                "fleet": config.name,
                "pools": req_doc["pools"],
                "desired_initial_cells": list(self.initial_cell_ids(config)),
            }
            if generated_payload is not None:
                payload["autoscale"] = generated_payload
            if as_json:
                self.renderer.emit(payload)
            else:
                _c.emit_lines(_render_planned_fleet(payload))
            return
        self.require_apply_endpoint(config.name)
        headers = {"Idempotency-Key": self.keys.create("up", idempotency_key)}
        applied = self.session.client.request("PUT", f"/api/v1/fleets/{config.name}", json=req_doc, headers=headers)
        ctx_err = _imp("eyvan.sdk.contexts", "ContextConfigError")
        val_err = _imp("pydantic", "ValidationError")
        try:
            self.session.activate_fleet(config.name, autoscale_cache_dir=autoscale_cache_dir)
        except (ctx_err, val_err, ValueError) as exc:
            raise click.ClickException(f"fleet applied, but its local context could not be saved: {exc}") from exc
        auto = _attr("autoscale_commands")
        if auto.is_interactive() and not as_json:
            auto.render_fleet_applied(auto.autoscale_console(), config, selected=selected)
        else:
            out = applied if generated_payload is None else {"apply": applied, "autoscale": generated_payload}
            self.renderer.emit(out)

    def down(
        self, config_path: Path | str, *, yes: bool, dry_run: bool, as_json: bool, idempotency_key: str | None
    ) -> None:
        name = _resolve_fleet_name(config_path, self.loader, path_hints=True)
        if dry_run:
            planned = self.session.client.request("GET", f"/api/v1/fleets/{name}")
            if not as_json and isinstance(planned, dict):
                _c.emit_lines(_render_fleet_teardown(planned))
            else:
                self.renderer.emit(planned)
            return
        if not yes:
            click.confirm(f"Disable, drain, and release fleet {name!r}?", abort=True)
        headers = {"Idempotency-Key": self.keys.create("down", idempotency_key)}
        resp = self.session.client.request("DELETE", f"/api/v1/fleets/{name}", headers=headers)
        _c.emit_result(self.renderer, resp, f"Released fleet {name}", as_json=as_json)


@click.command("up")
@click.argument("config_path", required=False, type=_FILE_PATH)
@click.option("--dry-run", is_flag=True, help="Validate and print the desired fleet without changing it.")
@click.option(
    "--quota-based", is_flag=True, help="Record Spot TPU quota provenance, then select a generated zone fleet."
)
@click.option("--region", help="Discover zones in a GCP region, generate Spot TPU fleets, and apply the first one.")
@click.option("--preemptible", is_flag=True, help="Require the selected fleet to contain only Spot TPU pools.")
@click.option("--select", "selected_fleet", metavar="FLEET", help="Choose a cached generated fleet non-interactively.")
@click.option("--zone", "zones", multiple=True, help="Limit generated autoscale configs to a GCP zone; repeatable.")
@click.option("--tpu-generation", "generations", multiple=True, help="Limit generated configs to a TPU generation.")
@click.option("--defaults", "defaults_path", type=_FILE_PATH, help="Autoscale defaults YAML path.")
@click.option("--cache-dir", type=_DIR_PATH, help="Override ~/.eyvan/autoscale.")
@click.option("--init-command", "init_commands", multiple=True, help="Append a startup command to every pool.")
@_c.json_option("Emit the full API and quota-discovery result as JSON.")
@_c.idempotency_option("Reuse one key only when retrying the same apply operation.")
@click.pass_obj
def up_fleet(session: CliSession, config_path: Path | None, **opts: tp.Any) -> None:
    """Create a declared fleet, or select a generated autoscale fleet when omitted."""

    region = opts["region"]
    zones = opts["zones"]
    selected_fleet = opts["selected_fleet"]
    dry_run = opts["dry_run"]
    quota_based = opts["quota_based"]
    as_json = opts["as_json"]
    if config_path is not None and (bad := [f for f, k in _AUTO_FLAGS if opts[k]]):
        raise click.ClickException(
            f"{', '.join(bad)} requires omitting CONFIG_PATH so Eyvan can use autoscale configuration"
        )
    if region is not None and zones:
        raise click.ClickException("--region and --zone cannot be used together")
    if (
        config_path is None
        and not quota_based
        and region is None
        and (gen_only := [f for f, k in _GEN_ONLY_FLAGS if opts[k]])
    ):
        raise click.ClickException(
            f"{', '.join(gen_only)} requires --quota-based so Eyvan can regenerate fleet "
            "configurations with those filters"
        )

    gen_payload: JsonObject | None = None
    selected: _as.CachedAutoscaleConfig | None = None
    auto_cache_dir: Path | None = None
    service = FleetCommandService(session)
    auto = _attr("autoscale_commands")
    if config_path is not None:
        config = service.loader.load(config_path)
    else:
        cache = _attr("AutoscaleConfigCache")(opts["cache_dir"])
        auto_cache_dir = cache.root
        if quota_based or region is not None:
            defaults = auto.load_autoscale_defaults(cache, opts["defaults_path"], persist_if_prompted=not dry_run)
            if region is not None:
                if not defaults.project:
                    raise click.ClickException(
                        "--region requires a project in the autoscale defaults; run `eyvan autoscale init`"
                    )
                zones = _zones_for_region(region, defaults.project)
            gen = auto.generate_autoscale_entries(
                cache=cache, defaults=defaults, zones=zones, generations=opts["generations"], persist=not dry_run
            )
            entries = gen.entries
            gen_payload = gen.as_dict()
            if not entries:
                msg = "no eligible preemptible TPU worker pools have usable live quota in the requested scope"
                raise click.ClickException(msg + _zone_skip_details(gen_payload))
        else:
            entries = cache.list_eligible()
        if region is not None and selected_fleet is None and entries:
            selected_fleet = entries[0].config.name
        selected = auto.choose_cached_config(entries, selected_fleet=selected_fleet)
        config = selected.config
    if opts["init_commands"]:
        config = _with_init_commands(config, opts["init_commands"])
    if opts["preemptible"]:
        auto.require_preemptible_tpus(config)
    if not dry_run:
        service.require_apply_endpoint(config.name)
        if _ep(session.base_url).is_loopback:
            try:
                service.ensure_local_runtime(config)
            except _imp("eyvan.server.local.daemon", "LocalDaemonError") as exc:
                raise click.ClickException(str(exc)) from exc
            if config.provider.type == "gcp":
                _imp("eyvan.capacity.providers.gcp.tpu_discovery", "refresh_in_background")()
            ident = session.identity
            resolve_id = _imp("eyvan.sdk.client.identity", "resolve_control_plane_identity")
            kw = {k: getattr(ident, k) for k in ("token", "dev_user", "dev_org", "dev_project", "dev_roles")}
            session.replace_identity(resolve_id(_ep(session.base_url), **kw))
    service.apply(
        config,
        generated_payload=gen_payload,
        selected=selected,
        autoscale_cache_dir=auto_cache_dir,
        dry_run=dry_run,
        as_json=as_json,
        idempotency_key=opts["idempotency_key"],
    )
    if region is not None and not dry_run and not as_json:
        click.echo()
        _print_capacity(session, as_json=False)
        _c.emit_lines(
            (
                "\nServer is running. Submit with:",
                "  python launch.py  # or any @eyvan.execute(eyvan.TpuConfig(...)) callable",
                "  eyvan status <fleet>",
                f"  eyvan up --region {region}  # to refresh/restart",
            )
        )


@click.command("down")
@click.argument("fleet_or_config", metavar="FLEET_OR_CONFIG")
@click.option("-y", "--yes", is_flag=True, help="Do not ask for confirmation.")
@click.option("--dry-run", is_flag=True, help="Print managed cells without draining or deleting them.")
@_c.idempotency_option("Reuse one key only when retrying the same disable operation.")
@_c.json_option()
@click.pass_obj
def down_fleet(session: CliSession, fleet_or_config: str, **opts: tp.Any) -> None:
    """Drain and release every cell managed by FLEET_OR_CONFIG (fleet name or config YAML)."""

    FleetCommandService(session).down(fleet_or_config, **opts)


@click.command("status")
@click.argument("fleet_or_config", required=False)
@_c.json_option("Emit the full server-side fleet record as JSON.")
@click.option("--cache-dir", type=_DIR_PATH, help="Override ~/.eyvan/autoscale.")
@click.pass_obj
def fleet_status(session: CliSession, fleet_or_config: str | None, as_json: bool, cache_dir: Path | None) -> None:
    """Show server-side pool and cell status for a fleet."""

    rendering = _attr("fleet_status_rendering")
    human = not as_json and rendering.is_interactive_output()
    if fleet_or_config is None:
        try:
            scope = session.workload_scope()
            raw = session.client.request(
                "GET", "/api/v1/fleets", params={"org_id": scope.org_id, "project_id": scope.project_id}
            )
            running = sorted({n for n in raw if isinstance(n, str) and n}) if isinstance(raw, list) else []
        except Exception:
            running = []
        if not running:
            raise click.ClickException(
                "no running fleet was found for this scope; name a fleet or its config path, "
                "or create one with `eyvan up CONFIG`"
            )
        if len(running) > 1:
            listing = "\n".join(f"  {n}" for n in running)
            raise click.ClickException(
                f"{len(running)} fleets are running; name the one you mean:\n{listing}\n  eyvan status {running[0]}"
            )
        fleet_or_config = running[0]
        if human:
            click.echo(f"Showing the one running fleet, {fleet_or_config!r}.", err=True)

    fleet_name = _resolve_fleet_name(fleet_or_config, _c.FleetConfigLoader(), path_hints=False)
    payload = session.client.request("GET", f"/api/v1/fleets/{fleet_name}")
    try:
        status = _imp("eyvan.server.api.schemas", "FleetStatusResponse").model_validate(payload)
    except _imp("pydantic", "ValidationError") as exc:
        if not human:
            _c.emit_json(payload)
            return
        raise click.ClickException(f"server returned an invalid fleet status response: {exc}") from exc
    cache = _attr("AutoscaleConfigCache")(cache_dir or session.autoscale_cache_dir)
    rec = _imp("eyvan.capacity.autoscale", "QueueAdmissionDenialRecorder")(cache)
    for cell in status.cells:
        rec.record_cell(cell)
    if human:
        rendering.FleetStatusRenderer(rendering.fleet_status_console()).emit(status)
    else:
        _c.emit_json(payload)


@click.group("config")
def fleet_config() -> None:
    """Inspect declarative fleet configuration."""


@fleet_config.command("validate")
@click.argument("config_path", type=_FILE_PATH)
def validate_fleet_config(config_path: Path) -> None:
    """Validate CONFIG_PATH and print its normalized capacity pools."""

    config = _c.FleetConfigLoader().load(config_path)
    req_doc = _imp("eyvan._internal.json_types", "model_json")(FleetCommandService.apply_request(config))
    n_init = len(FleetCommandService.initial_cell_ids(config))
    _c.emit_json({"valid": True, "fleet": config.name, "node_pools": req_doc["pools"], "desired_initial_cells": n_init})


def register_fleet_commands(group: click.Group) -> None:
    """Attach fleet commands to the root command group."""

    _c.register_all(group, up_fleet, down_fleet, fleet_status, fleet_config)


__all__ = ("FleetCommandService", "register_fleet_commands")
