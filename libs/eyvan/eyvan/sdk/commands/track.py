# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Run-tracker lifecycle, safe Spot VM planning and spill replay commands."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import typing as tp
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from pathlib import Path
from urllib.parse import quote

import click

from eyvan.sdk.commands import common

if tp.TYPE_CHECKING:
    from eyvan.sdk.commands.state import CliSession
    from eyvan.track._store import TrackingStore

_o = click.option
_C = click.Choice
_R = click.IntRange
_VIS = ("private", "shared", "team")
_KINDS = ("train", "eval")
_X = _o("--x", "x_axis", default="step", show_default=True, help="step, time or a logged axis name.")
_watch_sleep: tp.Callable[[float], None] = time.sleep
track = click.Group("track", help="Start or inspect the run tracker and replay locally spilled metrics.")
runs = click.Group("runs", help="List and inspect tracked runs through the configured control plane.")
experiments = click.Group("experiments", help="Manage collaborative experiments, speedruns, and leaderboards.")


def __getattr__(name: str) -> tp.Any:
    if name == "LocalTrackerSupervisor":
        from eyvan.server.local.tracker import LocalTrackerSupervisor as value

        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def run_command(argv: tuple[str, ...]) -> None:
    """Execute an explicitly approved provider command; injectable in CLI tests."""
    from eyvan._internal.subprocess_env import provider_cli_env

    try:
        subprocess.run(argv, check=True, env=provider_cli_env(), timeout=180)
    except (OSError, subprocess.SubprocessError) as exc:
        raise click.ClickException("tracker VM creation failed; inspect gcloud diagnostics") from exc


@contextmanager
def _tracker_errors() -> tp.Iterator[tp.Any]:
    from eyvan.server.local.daemon import LocalDaemonError
    from eyvan.server.local.tracker import LocalTrackerError

    try:
        yield sys.modules[__name__].LocalTrackerSupervisor()
    except (LocalTrackerError, LocalDaemonError, OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


def _dicts(v: object) -> list[dict[str, tp.Any]]:
    return [i for i in v if isinstance(i, dict)] if isinstance(v, list) else []


def _scope(session: CliSession, **extra: tp.Any) -> dict[str, tp.Any]:
    sc = session.workload_scope()
    return {"org_id": sc.org_id, "project_id": sc.project_id, **common.compact_params(**extra)}


def _run_path(run_id: str) -> str:
    from eyvan.track._format import validate_run_id

    try:
        return quote(validate_run_id(run_id), safe="")
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


def read(path: str, session: CliSession, *, scoped: bool = True, **params: tp.Any) -> tp.Any:
    return session.client.request("GET", path, **({"params": _scope(session, **params)} if scoped else {}))


def post(path: str, session: CliSession, body: dict[str, tp.Any]) -> tp.Any:
    return session.client.request("POST", path, json={**_scope(session), **body})


def patch(path: str, session: CliSession, body: dict[str, tp.Any]) -> tp.Any:
    return session.client.request("PATCH", path, params=_scope(session), json=body)


def _int(flag: str, hi: int, default: int) -> tp.Callable[..., tp.Any]:
    return _o(flag, type=_R(1, hi), default=default, show_default=True)


def _ch(flag: str, choices: tp.Sequence[str], default: str | None = None) -> tp.Callable[..., tp.Any]:
    return _o(flag, type=_C(choices), default=default, show_default=default is not None)


_SFX: dict[str, dict[str, tp.Any]] = {"?": {"is_flag": True}, "*": {"multiple": True}, "!": {"required": True}}
_SFX["="] = {"default": ""}
_SPEC: dict[str, tp.Any] = {"+json": common.json_option(), "+obj": click.pass_obj, "+x": _X}
_SPEC.update({"+kind": _ch("--kind", _KINDS), "+vis": _ch("--visibility", _VIS), "+step": _o("--step", type=_R(0))})


def _flags(spec: str) -> tp.Callable[..., tp.Any]:
    def _wrap(fn: tp.Any) -> tp.Any:
        for tok in reversed(spec.split()):
            if tok in _SPEC:
                fn = _SPEC[tok](fn)
            elif tok.startswith("@"):
                fn = click.argument(tok[1:])(fn)
            else:
                kw = _SFX.get(tok[-1], {})
                fn = _o(*(tok[:-1] if kw else tok).split(":"), **kw)(fn)
        return fn

    return _wrap


def _fmt_row(kind: str, r: dict[str, tp.Any]) -> str:
    if kind == "runs":
        last = "-" if r.get("last_step") is None else r["last_step"]
        h = f"{r.get('run_id', '-'):40} {r.get('status', 'unknown'):9} step {last:>8}"
        return f"{h}  attempts {r.get('attempts', '?')}  {r.get('name', '')}"
    if kind == "media":
        b = v if isinstance(v := r.get("blob"), dict) else {}
        st = "" if b.get("available", True) else "  (not uploaded)"
        ct = b.get("content_type", "?")
        sha = b.get("sha256", "?")
        return f"{r.get('key', '-'):28} step {r.get('step')!s:>7}  {ct:11} {sha}{st}"
    if kind == "experiments":
        t = f" target={r['target_value']}" if r.get("target_value") is not None else ""
        m = f"{r.get('metric_key') or '-'} ({r.get('goal') or 'min'}){t}"
        h = f"{r.get('id', '-'):18} {r.get('kind', 'experiment'):10} {r.get('visibility', 'team'):7}"
        return f"{h} {r.get('owner', '-'):12} {r.get('name', ''):28} {m}"
    if kind == "episodes":
        h = f"{r.get('kind', '?'):5} step {r.get('step')!s:>8}  return {r.get('ret')!s:>10}"
        return f"{h}  length {r.get('length')!s:>6}  actor {r.get('actor') or '-'}"
    h = f"{r.get('id', '-'):32} step {r.get('step')!s:>7}"
    if kind == "rollouts":
        return f"{h}  len {r.get('length')!s:>5}  return {r.get('ret')!s:>8}  {'video' if r.get('video') else ''}"
    zv = "ZERO-VARIANCE" if r.get("zero_variance") else ""
    return f"{h}  k {r.get('k')!s:>3}  mean {r.get('mean_reward')!s:>8}  {zv}"


_TABLES = {
    "runs": ("runs", "No tracked runs in this project.", True),
    "media": ("media", "No media recorded for this run.", False),
    "experiments": ("experiments", "No experiments or speedruns in this project.", True),
    "episodes": ("episodes", "No episodes recorded for this run.", True),
    "rollouts": ("rollouts", "No rollouts recorded for this run.", False),
    "completions": ("groups", "No completion groups recorded for this run.", False),
}


def _emit_view(payload: tp.Any, view: str, as_json: bool, ctx: str | None = None) -> None:
    if as_json or not isinstance(payload, dict):
        return common.emit_json(payload)
    if view in _TABLES:
        key, empty, strict = _TABLES[view]
        rows = payload.get(key)
        if strict and not isinstance(rows, list):
            return common.emit_json(payload)
        return common.emit_lines(_fmt_row(view, r) for r in items) if (items := _dicts(rows)) else click.echo(empty)
    if view == "health":
        s = payload.get("status", "unknown")
        st = payload.get("store", "-")
        segs = payload.get("indexed_segments", "?")
        return click.echo(f"Tracker {s} · store {st} · {segs} segments indexed")
    if view == "show":
        st = v if isinstance(v := payload.get("stats"), dict) else {}
        keys = ", ".join(str(k) for k in payload.get("keys") or ()) or "-"
        return click.echo(
            f"Run {payload.get('run_id')} · {payload.get('status', 'unknown')} · {payload.get('name', '')}\n"
            f"  workload   {payload.get('workload_id') or '-'}\n"
            f"  attempts   {payload.get('attempts', '?')} · last step {payload.get('last_step')}\n"
            f"  keys       {keys}\n  records    {st.get('records', '?')} · dropped {st.get('dropped', {})}"
        )
    exp = v if isinstance(v := payload.get("experiment"), dict) else {}
    tval = payload.get("target_value")
    t_hdr = f" · target={tval}" if tval is not None else ""
    m = f"metric={payload.get('metric_key') or '-'} ({payload.get('goal', 'min')}){t_hdr}"
    click.echo(f"{exp.get('name', ctx)} ({exp.get('kind', 'experiment')}) · {m}")
    if not payload.get("tracker_available", True):
        return click.echo("Tracker is currently unavailable; no live runs loaded.")
    if not (entries := _dicts(payload.get("entries"))):
        return click.echo("No runs matched this experiment yet.")
    for e in entries:
        best = e.get("best_value")
        delta = e.get("delta_vs_baseline")
        best_s = "-" if best is None else f"{best:.4g}"
        d_s = "" if delta is None else f"  delta={delta:+.4g}"
        hit = f"  REACHED({e.get('time_to_target_s')}s/{e.get('steps_to_target')}steps)"
        t_s = "" if tval is None else (hit if e.get("reached_target") else "  in-progress")
        own = e.get("owner") or "-"
        st = e.get("status", "unknown")
        rec = " *RECORD" if e.get("is_record") else ""
        click.echo(
            f"#{e.get('rank', '?'):<3} {e.get('run_id', '-'):24} {own:12} {st:9} best={best_s:>10}{d_s}{t_s}{rec}"
        )


def get(
    tmpl: str,
    help_text: str,
    *decs: tp.Callable[..., tp.Any],
    grp: click.Group = runs,
    name: str | None = None,
    view: str | None = None,
    scoped: bool = True,
) -> None:
    arg = "run_id" if "{run_id}" in tmpl else ("exp_id" if "{exp_id}" in tmpl else None)

    def cb(session: CliSession, **kw: tp.Any) -> None:
        as_json = bool(kw.pop("as_json", False)) if view is not None else True
        val = kw.pop(arg) if arg else None
        path = tmpl.format(**{arg: _run_path(str(val))}) if arg else tmpl
        payload = read(path, session, scoped=scoped, **{("x" if k == "x_axis" else k): v for k, v in kw.items()})
        if view is None:
            common.emit_json(payload)
        else:
            _emit_view(payload, view, as_json, val)

    w: tp.Any = _flags("+json +obj" if view is not None else "+obj")(cb)
    for d in reversed((*((click.argument(arg),) if arg else ()), *decs)):
        w = d(w)
    grp.command(name or tmpl.rsplit("/", 1)[-1], help=help_text)(w)


@track.command("up")
@_flags("--local? --store:store_uri")
@_int("--port", 65535, 8095)
@_flags("--project")
@_o("--zone", default="us-central1-a", show_default=True)
@_flags("--execute?")
def track_up(local: bool, store_uri: str | None, port: int, project: str | None, zone: str, execute: bool) -> None:
    """Start locally, or review a Spot e2 CPU VM plan without making cloud changes."""
    with _tracker_errors() as supervisor:
        if local:
            if execute:
                raise click.ClickException(
                    "--execute is only for the VM plan; --local starts the local tracker directly"
                )
            rec = supervisor.up(store_uri=store_uri, port=port)
            return click.echo(f"Tracker ready at {rec.url}\nStore: {rec.store}\nLog: {rec.log}")
        from eyvan.capacity.autoscale import AutoscaleConfigCache
        from eyvan.track._store import store_for_uri

        if not (project := project or AutoscaleConfigCache().load_defaults().project):
            raise click.ClickException("set --project or save a project with `eyvan autoscale init`")
        if not re.fullmatch(r"[a-z][a-z0-9-]{4,61}[a-z0-9]", project):
            raise click.ClickException("--project must be a GCP project ID")
        if not re.fullmatch(r"[a-z][a-z0-9-]+[a-z0-9]", zone):
            raise click.ClickException("--zone must be a GCP zone name")
        if store_uri is not None and not store_uri.startswith("gs://"):
            raise click.ClickException("VM tracking needs a shared gs:// --store, not a laptop path")
        store = store_for_uri(store_uri).root if store_uri is not None else "<shared gs:// tracking root required>"
        flags = (
            f"--project={project} --zone={zone} --machine-type=e2-small --provisioning-model=SPOT "
            "--instance-termination-action=DELETE --no-restart-on-failure --image-family=debian-12 "
            "--image-project=debian-cloud --labels=eyvan-component=tracker --quiet"
        )
        argv = ("gcloud", "compute", "instances", "create", "eyvan-tracker", *flags.split())
        hdr = f"SPOT e2-small tracker VM plan\nProject: {project}\nZone: {zone}\nStore: {store}\nPort: {port}"
        note = "VM provisioning only: install this Eyvan build, grant store access "
        click.echo(f"{hdr}\n{common.shell_command(argv)}\n{note}and configure a protected tracker endpoint.")
        if not execute:
            return click.echo("Dry run; nothing created. Pass --execute to create this VM.")
        if store_uri is None:
            raise click.ClickException("--execute requires a shared gs:// --store")
        run_command(argv)
        click.echo("VM creation command completed; tracker installation and readiness are not verified.")


@track.command("status")
@_flags("+json")
def track_status(as_json: bool) -> None:
    """Show the observed local tracker state (never expose its bearer token)."""
    with _tracker_errors() as supervisor:
        payload = supervisor.status()
    if as_json:
        return common.emit_json(payload)
    click.echo(f"Local tracker: {payload['status']}")
    if isinstance(rec := payload.get("record"), dict):
        click.echo(f"URL: {rec['url']}\nStore: {rec['store']}\nLog: {rec['log']}")


@track.command("down")
def track_down() -> None:
    """Stop only the verified local tracker; preserve the store, index and log."""
    with _tracker_errors() as supervisor:
        supervisor.down()
    click.echo("Local tracker stopped; tracking data retained.")


@track.command("sync")
@click.argument("spill_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@_flags("--store:store_uri")
def track_sync(spill_dir: Path, store_uri: str | None) -> None:
    """Replay immutable spilled segments, using their original keys for idempotence."""
    from eyvan.track import replay_spill

    try:
        res: tp.Any = replay_spill(spill_dir, store_uri=store_uri)
    except (OSError, RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    payload = asdict(res) if is_dataclass(res) and not isinstance(res, type) else vars(res)
    click.echo(json.dumps(payload, sort_keys=True, indent=2, default=str))
    if getattr(res, "failed", 0):
        raise click.ClickException("some segments remain unsynced; inspect the replay result and retry")


def _open_pull_store(uri: str) -> TrackingStore:
    """Open a tracking store for ``eyvan track pull``; injectable in tests."""
    if (value := uri.strip()).startswith("gs://"):
        from eyvan.storage import default_gcp_token_provider
        from eyvan.track._gcs import GcsTrackingStore

        return GcsTrackingStore(value, token_provider=default_gcp_token_provider())
    from eyvan.track._store import store_for_uri

    return store_for_uri(value)


@track.command("pull")
@_flags("--store:store_uri")
@_o("--dest", type=click.Path(file_okay=False, path_type=Path), default=Path("~/.eyvan/tracking"), show_default=True)
@_flags("--org --project --run:run_id")
@_o("--watch", "watch_interval", type=float, default=None)
@_flags("+json")
def track_pull(**kw: tp.Any) -> None:
    """Pull immutable tracking segments from the monitoring bucket into a local tracking directory."""
    watch = kw["watch_interval"]
    as_json = kw["as_json"]
    if watch is not None and (not math.isfinite(watch) or watch <= 0):
        raise click.ClickException("--watch must be a positive number of seconds")
    from eyvan.storage import StorageConfigStore, StorageError, validate_scope_segment
    from eyvan.track._format import validate_run_id
    from eyvan.track._store import LocalTrackingStore, TrackingStoreError

    errs_t = (OSError, StorageError, TrackingStoreError, ValueError)
    try:
        if not (src_uri := kw["store_uri"]):
            if (mon := StorageConfigStore().load().monitoring) is None:
                raise ValueError(
                    "no default monitoring bucket configured; pass --store gs://... or run `eyvan storage init`"
                )
            src_uri = mon.uri
        org = "default" if kw["project"] is not None and kw["org"] is None else kw["org"]
        sc = (("org", org), ("project", kw["project"]))
        parts = [validate_scope_segment(v, field_name=n) for n, v in sc if v is not None]
        vrun = validate_run_id(kw["run_id"]) if kw["run_id"] is not None else None
        if vrun is not None and len(parts) == 2:
            parts.append(vrun)
        prefix = "/".join(parts)
        src_store = _open_pull_store(src_uri)
        dst_store = LocalTrackingStore(kw["dest"].expanduser())
        existing = set(dst_store.list(prefix))
    except errs_t as exc:
        raise click.ClickException(str(exc)) from exc

    base = {"source": src_store.root, "dest": str(dst_store.directory), "prefix": prefix}
    arrow = f"{src_store.root} -> {dst_store.directory}"

    def _emit(dl: int, sk: int, fl: int, nbytes: int, errs: list[str], poll: int | None = None) -> None:
        doc: dict[str, tp.Any] = {**base, "downloaded": dl, "skipped": sk, "failed": fl, "bytes": nbytes, "errors": errs}
        if as_json:
            return click.echo(json.dumps({"poll": poll, **doc}, sort_keys=True)) if poll else common.emit_json(doc)
        head, tail = (f"[poll {poll}] ", "") if poll is not None else ("", f" from {arrow}")
        click.echo(f"{head}Pulled {dl} file(s) ({nbytes} bytes), skipped {sk} existing{tail}")
        for err in errs:
            click.echo(f"  error: {err}", err=True)

    polls = t_dl = t_sk = t_fl = t_bytes = 0
    if watch is not None and not as_json:
        click.echo(f"Watching {arrow} every {watch:g}s (Ctrl+C to stop)...")
    try:
        while True:
            polls += 1
            dl = sk = fl = nbytes = 0
            errs: list[str] = []
            try:
                keys = src_store.list(prefix)
                if vrun is not None and len(parts) < 2:
                    keys = [k for k in keys if (p := k.split("/")) and (p[0] == vrun or (len(p) >= 3 and p[2] == vrun))]
                for key in keys:
                    if key in existing:
                        sk += 1
                        continue
                    try:
                        data = src_store.get(key)
                        dst_store.put(key, data)
                    except (FileNotFoundError, OSError, TrackingStoreError, ValueError) as exc:
                        fl += 1
                        errs.append(f"{key}: {exc}")
                    else:
                        existing.add(key)
                        dl, nbytes = dl + 1, nbytes + len(data)
            except errs_t as exc:
                if watch is None:
                    raise click.ClickException(str(exc)) from exc
                fl = 1
                errs = [str(exc)]
            if watch is None:
                _emit(dl, sk, fl, nbytes, errs)
                if fl:
                    raise click.ClickException(f"{fl} tracking file(s) failed to pull")
                return
            t_dl, t_sk, t_fl, t_bytes = t_dl + dl, t_sk + sk, t_fl + fl, t_bytes + nbytes
            if polls == 1 or dl or fl:
                _emit(dl, sk, fl, nbytes, errs, poll=polls)
            _watch_sleep(watch)
    except KeyboardInterrupt:
        pass
    if as_json:
        s = dict(base, stopped=True, polls=polls, downloaded=t_dl, skipped=t_sk, failed=t_fl, bytes=t_bytes)
        return click.echo(json.dumps(s, sort_keys=True))
    click.echo(f"Stopped watching after {polls} poll(s): pulled {t_dl} file(s) ({t_bytes} bytes), {t_fl} error(s).")


_O_LIST = (_ch("--status", ("running", "finished", "failed", "aborted", "unknown")), _int("--limit", 1000, 200))
_O_HIST = (_flags("--key! +x"), _int("--points", 1000, 50), _int("--bins", 256, 32))
_M_CH = _ch("--metric", ("return", "length"), "return")
_O_CURVE = (_M_CH, _ch("--kind", _KINDS, "train"), _X, _int("--points", 2000, 50))
_O_TAB = (_flags("--key +step"),)
_O_MED = (_flags("--key"), _int("--limit", 1000, 50))
_O_EXP = (_ch("--kind", ("experiment", "speedrun")), _flags("--subject +vis"))

get("/api/v1/tracking/health", "Ask the plane whether it can reach its run tracker.", view="health", scoped=False)
get("/api/v1/tracking/runs", "List tracked runs in the active org/project.", *_O_LIST, name="list", view="runs")
get("/api/v1/tracking/runs/{run_id}", "Show run status, attempts, keys and drop counters.", name="show", view="show")
get(
    "/api/v1/tracking/runs/{run_id}/samples",
    "Page one raw metric across ranks and attempts. Restart at offset 0 if the revision changes.",
    _flags("--key!"),
    _int("--limit", 100, 50),
    _o("--offset", type=_R(0, 2**53 - 1), default=0, show_default=True),
)
get("/api/v1/tracking/runs/{run_id}/histograms", "Print one histogram key as JSON columns.", *_O_HIST, name="hist")
get("/api/v1/tracking/runs/{run_id}/episodes/curve", "Print bucketed episode curve as JSON.", *_O_CURVE)
get("/api/v1/tracking/runs/{run_id}/tables", "List table keys, or print one table as JSON.", *_O_TAB)
get("/api/v1/tracking/runs/{run_id}/media", "List logged media; fetch with `runs blob`.", *_O_MED, view="media")
get("/api/v1/collaboration/experiments", "List experiments.", *_O_EXP, grp=experiments, name="list", view="experiments")
get("/api/v1/collaboration/experiments/{exp_id}/leaderboard", "Show ranked leaderboard.", grp=experiments, view="lb")


@runs.command("series")
@_flags("@run_id")
@_o("--key", "keys", multiple=True, required=True)
@_flags("+x")
@_int("--points", 5000, 200)
@_flags("+obj")
def runs_series(session: CliSession, run_id: str, keys: tuple[str, ...], x_axis: str, points: int) -> None:
    """Print downsampled series as JSON ([x, mean, min, max] per point)."""
    rp = _run_path(run_id)
    series = []
    for key in keys:
        payload = read(f"/api/v1/tracking/runs/{rp}/series", session, key=key, x=x_axis, points=points)
        found = payload.get("series") if isinstance(payload, dict) else None
        series.extend(found if isinstance(found, list) else [payload])
    common.emit_json({"run_id": run_id, "x": x_axis, "series": series})


@runs.command("episodes")
@_flags("@run_id +kind --actor --env:env_name")
@_int("--limit", 1000, 20)
@_flags("--breakdown? +json +obj")
def runs_episodes(session: CliSession, run_id: str, **kw: tp.Any) -> None:
    """List a run's latest RL episodes, or their aggregates with --breakdown."""
    rp = _run_path(run_id)
    as_json = kw["as_json"]
    if kw["breakdown"]:
        payload = read(f"/api/v1/tracking/runs/{rp}/episodes/breakdown", session, kind=kw["kind"])
        if as_json or not isinstance(payload, dict):
            return common.emit_json(payload)
        for g in _dicts(payload.get("actors")):
            act = g.get("actor") or "-"
            cnt = g.get("count", "?")
            mr = g.get("mean_return")
            click.echo(f"actor {act:>8}  episodes {cnt:>6}  mean return {mr}  max lag {g.get('max_lag')}")
        for e in _dicts(payload.get("evals")):
            tag = e.get("checkpoint") or e.get("policy_version") or e.get("step")
            click.echo(f"eval {tag}  mean return {e.get('mean_return')}{' *best' if e.get('best') else ''}")
        return
    q = {"limit": kw["limit"], "kind": kw["kind"], "actor": kw["actor"], "env": kw["env_name"]}
    _emit_view(read(f"/api/v1/tracking/runs/{rp}/episodes", session, **q), "episodes", as_json)


@runs.command("rollouts")
@_flags("@run_id --id:rollout_id +kind")
@_int("--limit", 500, 20)
@_flags("+json +obj")
def runs_rollouts(session: CliSession, run_id: str, **kw: tp.Any) -> None:
    """List a run's sampled rollouts, or show one with --id."""
    rp = _run_path(run_id)
    if (rid := kw["rollout_id"]) is not None:
        return common.emit_json(read(f"/api/v1/tracking/runs/{rp}/rollouts/{quote(rid, safe='')}", session))
    payload = read(f"/api/v1/tracking/runs/{rp}/rollouts", session, limit=kw["limit"], kind=kw["kind"])
    _emit_view(payload, "rollouts", kw["as_json"])


@runs.command("completions")
@_flags("@run_id --id:completion_id +step")
@_ch("--sort", ("recent", "zero_variance", "reward"), "recent")
@_flags("--stats?")
@_int("--limit", 500, 20)
@_flags("+json +obj")
def runs_completions(session: CliSession, run_id: str, **kw: tp.Any) -> None:
    """List LLM-RL completion groups, show one with --id, or print --stats."""
    rp = _run_path(run_id)
    if (cid := kw["completion_id"]) is not None:
        return common.emit_json(read(f"/api/v1/tracking/runs/{rp}/completions/{quote(cid, safe='')}", session))
    if kw["stats"]:
        return common.emit_json(read(f"/api/v1/tracking/runs/{rp}/completions/stats", session))
    q = {"limit": kw["limit"], "sort": kw["sort"], "step": kw["step"]}
    _emit_view(read(f"/api/v1/tracking/runs/{rp}/completions", session, **q), "completions", kw["as_json"])


@runs.command("blob")
@_flags("@run_id @sha256")
@_o("-o", "--output", type=click.Path(dir_okay=False, path_type=Path), required=True)
@_flags("--force? +obj")
def runs_blob(session: CliSession, run_id: str, sha256: str, output: Path, force: bool) -> None:
    """Download one media blob and verify its SHA-256 before writing it."""
    from eyvan.track._format import validate_sha256

    try:
        digest = validate_sha256(sha256)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    if (output.exists() or output.is_symlink()) and not force:
        raise click.ClickException(f"{output} already exists; pass --force to overwrite")
    url = f"/api/v1/tracking/runs/{_run_path(run_id)}/blobs/{digest}"
    data, mtype = session.client.request_bytes("GET", url, params=_scope(session))
    if hashlib.sha256(data).hexdigest() != digest:
        raise click.ClickException("downloaded bytes do not match the requested SHA-256; nothing was written")
    tmp: Path | None = None
    try:
        if force:
            fd, name = tempfile.mkstemp(prefix=f".{output.name}.", dir=output.parent)
            tmp = Path(name)
            with os.fdopen(fd, "wb") as h:
                h.write(data)
                h.flush()
                os.fsync(h.fileno())
            os.replace(tmp, output)
        else:
            with output.open("xb") as h:
                h.write(data)
    except FileExistsError:
        raise click.ClickException(f"{output} already exists; pass --force to overwrite") from None
    except OSError as exc:
        raise click.ClickException(f"could not write {output}: {exc.strerror or 'filesystem error'}") from None
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    click.echo(f"Wrote {len(data)} bytes ({mtype or 'unknown type'}) to {output}")


@track.command("share")
@_flags("@run_id +vis")
@_o("--with", "shared_with", multiple=True, metavar="USER")
@_flags("--experiment:experiment_id")
@_o("--pin/--unpin", "pinned", default=None)
@_flags("+json +obj")
def track_share(session: CliSession, run_id: str, **kw: tp.Any) -> None:
    """Update visibility, selective sharing, experiment link, or baseline pin for a run."""
    sw = kw["shared_with"]
    exp_id = kw["experiment_id"]
    body = common.compact_params(visibility=kw["visibility"] or ("shared" if sw else None), pinned=kw["pinned"])
    if sw:
        body["shared_with"] = list(sw)
    if exp_id is not None:
        cleaned = exp_id.strip()
        body["experiment_id"] = None if not cleaned or cleaned.lower() == "none" else cleaned
    if not body:
        raise click.ClickException("specify at least one of --visibility, --with, --experiment, or --pin/--unpin")
    payload = patch(f"/api/v1/collaboration/runs/{_run_path(run_id)}", session, body)
    if kw["as_json"] or not isinstance(payload, dict):
        return common.emit_json(payload)
    sw_s = f" (shared with {', '.join(str(u) for u in sl)})" if (sl := payload.get("shared_with")) else ""
    exp_s = f" · experiment {payload['experiment_id']}" if payload.get("experiment_id") else ""
    pin_s = " · pinned" if payload.get("pinned") else ""
    click.echo(f"Run {payload.get('run_id', run_id)} · {payload.get('visibility', 'team')}{sw_s}{exp_s}{pin_s}")


@track.command("compare")
@click.argument("run_ids", nargs=-1, required=True)
@_flags("--key:keys* +x")
@_int("--points", 2000, 300)
@_flags("+json +obj")
def track_compare(session: CliSession, **kw: tp.Any) -> None:
    """Compare multiple runs side by side (metrics summary and hyperparameter diffs)."""
    from eyvan.track._format import validate_run_id

    try:
        validated = [validate_run_id(rid) for rid in kw["run_ids"]]
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    body = {"run_ids": validated, "keys": list(kw["keys"]), "x": kw["x_axis"], "points": kw["points"]}
    payload = post("/api/v1/tracking/compare", session, body)
    if kw["as_json"] or not isinstance(payload, dict):
        return common.emit_json(payload)
    runs_list = _dicts(payload.get("runs"))
    click.echo(f"Comparing {len(runs_list)} run(s) on x={payload.get('x', kw['x_axis'])}:")
    for r in runs_list:
        own = r.get("owner") or "-"
        click.echo(f"  {r.get('run_id', '-'):24} {r.get('status', 'unknown'):9} owner={own:12} name={r.get('name', '')}")
    if summaries := _dicts(payload.get("metric_summary")):
        click.echo("\nMetrics:")
        for row in summaries:
            vals = v if isinstance(v := row.get("values"), dict) else {}
            parts = []
            for rid in validated:
                lat = v.get("latest") if isinstance(v := vals.get(rid), dict) else None
                parts.append(f"{rid}={'-' if lat is None else f'{lat:.4g}'}")
            click.echo(f"  {row.get('key', '-'):24} {'  '.join(parts)}")
    if diffs := [i for i in _dicts(payload.get("config_diff")) if i.get("differs")]:
        click.echo("\nConfig differences:")
        for item in diffs:
            vals = v if isinstance(v := item.get("values"), dict) else {}
            click.echo(f"  {item.get('key', '-'):24} {'  '.join(f'{rid}={vals.get(rid)!r}' for rid in validated)}")


@track.command("note")
@_flags("@run_id @message --metric:metric_ref")
@_o("--step", "step_ref", type=_R(0))
@_flags("+json +obj")
def track_note(session: CliSession, run_id: str, message: str, **kw: tp.Any) -> None:
    """Attach a team note to a tracked run."""
    _run_path(run_id)
    body = {"target_type": "run", "target_id": run_id, "body": message, "metric_ref": kw["metric_ref"]}
    body["step_ref"] = kw["step_ref"]
    payload = post("/api/v1/collaboration/notes", session, body)
    if kw["as_json"] or not isinstance(payload, dict):
        return common.emit_json(payload)
    m = payload.get("metric_ref")
    st = payload.get("step_ref")
    refs = ([f"metric={m}"] if m else []) + ([f"step={st}"] if st is not None else [])
    suf = f" ({', '.join(refs)})" if refs else ""
    click.echo(f"Note {payload.get('id', '-')} added to run {run_id}{suf}")


@experiments.command("create")
@_flags("@name --subject= --speedrun? --description= --metric:metric_key")
@_ch("--goal", ("min", "max"), "min")
@_o("--target", "target_value", type=float)
@_flags("--group:group_filter --tag:tag_filter*")
@_ch("--visibility", ("team", "private", "shared"), "team")
@_o("--with", "shared_with", multiple=True, metavar="USER")
@_flags("+json +obj")
def experiments_create(session: CliSession, **kw: tp.Any) -> None:
    """Create a new experiment or speedrun leaderboard."""
    keys = "name subject description metric_key goal target_value group_filter visibility".split()
    body = {**{k: kw[k] for k in keys}, "kind": "speedrun" if kw["speedrun"] else "experiment"}
    body.update(tag_filter=list(kw["tag_filter"]), shared_with=list(kw["shared_with"]))
    payload = post("/api/v1/collaboration/experiments", session, body)
    if kw["as_json"] or not isinstance(payload, dict):
        return common.emit_json(payload)
    k = payload.get("kind", "experiment")
    nm = payload.get("name", kw["name"])
    click.echo(f"Created {k} {payload.get('id', '-')} · {nm} ({payload.get('visibility', kw['visibility'])})")


def register_track_commands(main: click.Group) -> None:
    """Add tracking and collaboration commands without changing existing CLI defaults or sessions."""
    common.register_all(main, track, runs, experiments)
