# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""``eyvan race``: find which zones will actually grant a TPU shape, by asking all of them at once."""

from __future__ import annotations

import json
import sys
import threading
import time
import typing as tp
from pathlib import Path

import click

from eyvan.sdk.commands import common

_opt = click.option
_echo_lock = threading.Lock()
_RECEIPT = click.Path(dir_okay=False, path_type=Path)
_TIMEOUT = click.FloatRange(min=1.0)


def __getattr__(name: str) -> tp.Any:
    if name not in {"gcloud_active_account", "RaceTiming"}:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = "tpu_nodes" if name == "gcloud_active_account" else "tpu_race"
    return globals().setdefault(name, getattr(__import__(f"eyvan.capacity.providers.gcp.{mod}", fromlist=[name]), name))


def _api_factory(account: str | None) -> tp.Any:
    from eyvan.capacity.providers.gcp.tpu_race import TpuQueueRest, gcloud_token

    return TpuQueueRest(token_source=lambda: gcloud_token(account))


def _event(zone: str, message: str) -> None:
    with _echo_lock:
        click.echo(f"{time.strftime('%H:%M:%S')}  {zone:26} {message}", err=True)


def _call_cli(fn: tp.Callable[..., tp.Any], *args: tp.Any, **kwargs: tp.Any) -> tp.Any:
    try:
        return fn(*args, **kwargs)
    except (ValueError, RuntimeError) as exc:
        raise (click.UsageError if isinstance(exc, ValueError) else click.ClickException)(str(exc)) from exc


def _summary(report: tp.Any) -> None:
    from eyvan.capacity.providers.gcp.tpu_race import RaceOutcome

    r = report
    order = {o: idx for idx, o in enumerate(RaceOutcome)}
    kind = "spot" if r.spot else "on-demand"
    cmd = f"eyvan race sweep {r.run_id} --project {r.project}"
    lines = [f"\nrace {r.run_id}: {r.accelerator_type} ({kind}) in {r.project}, {len(r.zones)} zone(s)"]
    for z in sorted(r.zones, key=lambda i: (order[i.outcome], i.granted_after_s or 0.0, i.zone)):
        fallback = z.error[:110] if z.error else (f"last state {z.states[-1][1]}" if z.states else "")
        detail = f"after {z.granted_after_s}s" if z.outcome is RaceOutcome.GRANTED else fallback
        lines.append(f"  {z.zone:26} {z.outcome.value:10} {detail}{f'  [{z.cleanup}]' if z.cleanup else ''}")
    if nof := r.not_offered:
        tail = f" {len(nof)} zones (full list in receipt / --json)" if len(nof) > 12 else f": {', '.join(nof)}"
        lines.append(f"  not offered in{tail}")
    if r.unknown_offer:
        lines.append(f"  could not check (not raced): {', '.join(r.unknown_offer)}")
    if (sweep := r.sweep) is None:
        lines.append(f"cleanup: NOT confirmed; run `{cmd}`")
    elif sweep.clean:
        lines.append("cleanup: final sweep found nothing left" + (" (except the kept grant)" if r.kept else ""))
    else:
        lines += [f"cleanup: LEFT in {z}: {', '.join(ns)}" for z, ns in sweep.leftovers.items() if ns]
        lines += [f"cleanup: could not list {z} ({w}); state there is unknown" for z, w in sweep.unreadable.items()]
        lines.append(f"retry with `{cmd}`")
    if (k := r.kept) is not None:
        p = r.project
        pre = f"\nkept {k.name} in {k.zone}. It bills until deleted. Attach it with:\n"
        c = f"{pre}  eyvan gcp connect --tpu {k.name} --project {p} --zone {k.zone}\ndelete it with:\n"
        lines.append(f"{c}  gcloud compute tpus queued-resources delete {k.name} --zone {k.zone} --project {p} --force")
    common.emit_lines(lines)


@click.group("race")
def race() -> None:
    """Request capacity in many zones at once to learn (or grab) what a project can really get."""


@race.command("tpu")
@click.argument("accelerator_type", metavar="TYPE")
@_opt("--project", required=True, metavar="P", help="GCP project to request in.")
@_opt("--zone", "zones", multiple=True, metavar="Z", help="Race only these zones (repeatable).")
@_opt("--on-demand", is_flag=True, help="Request on-demand instead of Spot capacity.")
@_opt("--keep-first", is_flag=True, help="Keep the first grant (it bills) and delete everything else.")
@_opt("--internal-ips", is_flag=True, help="Request internal-only TPU nodes without external IPs.")
@_opt("--account", metavar="EMAIL", help="gcloud account to request as; gcloud config is not changed.")
@_opt("--timeout", "timeout_min", type=_TIMEOUT, default=30.0, show_default=True, help="Minutes before giving up.")
@_opt("--runtime-version", metavar="V", help="TPU software version; defaults by generation.")
@_opt("--receipt", type=_RECEIPT, help="Where to write the JSON receipt.")
@common.json_option("Print the receipt as JSON instead of a summary.")
@_opt("--yes", is_flag=True, help="Do not ask before creating billable requests.")
def race_tpu(accelerator_type: str, **opts: tp.Any) -> None:
    """Request TYPE in every zone of P that offers it, report who grants, then delete everything."""
    from eyvan.capacity.providers.gcp.tpu_race import TpuRace, default_receipt

    mod = sys.modules[__name__]
    project = opts["project"]
    acct = opts["account"]
    keep = opts["keep_first"]
    who = acct or mod.gcloud_active_account() or "the active gcloud account"
    kw = {k: opts[k] for k in ("project", "zones", "runtime_version", "account", "keep_first")}
    kw |= {"accelerator_type": accelerator_type, "spot": not opts["on_demand"], "on_event": _event}
    timing = mod.RaceTiming(timeout_s=opts["timeout_min"] * 60.0)
    tpu_race = _call_cli(TpuRace, _api_factory(acct), enable_external_ips=not opts["internal_ips"], timing=timing, **kw)
    tpu_race.receipt = opts["receipt"] or default_receipt(tpu_race.run_id)
    if not (candidates := _call_cli(tpu_race.candidate_zones)):
        raise click.ClickException(f"no zone of {project} offers {accelerator_type} (or none could be checked)")
    tpu_race.requested_zones = tuple(candidates)
    fate = "the first grant is KEPT and bills until you delete it" if keep else "every grant is deleted at once"
    kind = "on-demand" if opts["on_demand"] else "Spot"
    head = f"race {tpu_race.run_id}: request {kind} {accelerator_type} in {len(candidates)} zone(s) of {project}"
    click.echo(f"{head} as {who}: {', '.join(candidates)}\n{fate}", err=True)
    if not opts["yes"]:
        if not sys.stdin.isatty():
            raise click.UsageError("this creates billable cloud requests; pass --yes to run without a prompt")
        click.confirm("Go?", abort=True, err=True)
    click.echo(f"receipt: {tpu_race.receipt}", err=True)
    report = tpu_race.run()
    if opts["as_json"]:
        common.emit_json(report.document())
    else:
        _summary(report)
    if not report.clean:
        raise click.ClickException(f"race {report.run_id} did not confirm its cleanup; see the summary above")
    if keep and report.kept is None:
        raise click.ClickException("no zone granted the request; nothing was kept")


@race.command("sweep")
@click.argument("run_id", required=False)
@_opt("--project", metavar="P", help="Project; defaults to the one in the race's receipt.")
@_opt("--zone", "zones", multiple=True, metavar="Z", help="Zones to sweep; defaults to receipt or all TPU zones.")
@_opt("--account", metavar="EMAIL", help="gcloud account to delete as; defaults to the receipt's account.")
@_opt("--receipt", "receipt_path", type=_RECEIPT, help="Race receipt JSON; defaults to ~/.eyvan/races/RUN_ID.json.")
@_opt("--include-kept", is_flag=True, help="Also delete a grant the race kept.")
def race_sweep(run_id: str | None, **opts: tp.Any) -> None:
    """Delete everything race RUN_ID left behind (except a kept grant) and confirm the zones are clean."""
    from eyvan.capacity.providers.gcp.tpu_race import default_receipt, sweep_race

    rpath = opts["receipt_path"]
    if run_id is None and rpath is None:
        raise click.UsageError("pass RUN_ID or --receipt PATH")
    path = rpath or default_receipt(run_id or "")
    rec = {}
    if path.is_file():
        try:
            if not isinstance(loaded := json.loads(path.read_text("utf-8")), dict):
                raise ValueError("must be a JSON object")
            rec = loaded
        except (OSError, ValueError) as exc:
            if rpath is not None:
                raise click.UsageError(f"could not read receipt at {path}: {exc}") from exc
    elif rpath is not None:
        raise click.UsageError(f"receipt not found at {path}")
    strs = {k: v for k, v in rec.items() if isinstance(v, str)}
    if not (rid := run_id or strs.get("run_id")):
        raise click.UsageError(f"receipt at {path} has no run_id; pass RUN_ID explicitly")
    if not (project := opts["project"] or strs.get("project")):
        raise click.UsageError(f"no receipt at {path}; pass --project (or --receipt PATH)")
    api = _api_factory(opts["account"] or strs.get("account"))
    rz = [z for z in (rec.get("raced_zones") or ()) if isinstance(z, str)]
    rz = rz or [e["zone"] for e in (rec.get("zones") or ()) if isinstance(e, dict) and isinstance(e.get("zone"), str)]
    if not (zones := list(opts["zones"]) or rz or _call_cli(api.list_zones, project)):
        raise click.ClickException(f"no TPU zones found in {project}; pass --zone explicitly")
    keep = () if opts["include_kept"] or not isinstance(k := rec.get("kept"), dict) else (str(k.get("name")),)
    result = _call_cli(sweep_race, api, project=project, zones=zones, run_id=rid, keep=keep, on_event=_event)
    common.emit_json(result.document())
    if not result.clean:
        raise click.ClickException(f"race {rid} is not confirmed clean")


def register_race_commands(main: click.Group) -> None:
    """Register ``eyvan race`` at the composition root."""
    main.add_command(race)


__all__ = ("race", "register_race_commands")
