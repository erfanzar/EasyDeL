# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read-only capacity inspection for the Eyvan CLI."""

from __future__ import annotations

import sys
import typing as tp
from pathlib import Path

import click

from eyvan.sdk.commands import common

if tp.TYPE_CHECKING:
    from eyvan.sdk.commands.state import CliSession

UNKNOWN_QUOTA = "unknown"
_o = click.option
capacity = click.Group("capacity", help="Inspect available capacity, pools, cells, and leases.")
lease = click.Group("lease", help="Inspect one capacity lease.")
pool = click.Group("pool", help="Inspect capacity pools (declared via `eyvan up`; no `pool create`).")
cell = click.Group("cell", help="Inspect one execution cell.")
ingress = click.Group("ingress", help="Inspect and remove firewall rules opened for native GCP workers.")
common.register_all(capacity, lease, pool, cell, ingress)


def __getattr__(name: str) -> tp.Any:
    if name == "GcpTpuQuotaDiscovery":
        from eyvan.capacity.providers.gcp.quota_discovery import GcpTpuQuotaDiscovery as value

        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_SFX: dict[str, dict[str, tp.Any]] = {"?": {"is_flag": True}, "*": {"multiple": True}, "!": {"required": True}}
_SPEC: dict[str, tp.Any] = {"+json": common.json_option(), "+obj": click.pass_obj, "+scope": common.scope_options()}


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


def _is_int(v: object) -> tp.TypeGuard[int]:
    return isinstance(v, int) and not isinstance(v, bool)


def _dicts(v: object) -> list[tp.Any]:
    return [i for i in v if isinstance(i, dict)] if isinstance(v, list) else []


def _qage(s: object) -> str:
    if not isinstance(s, int | float) or isinstance(s, bool) or s < 0:
        return UNKNOWN_QUOTA
    return f"{int(s)}s ago" if s < 60 else (f"{int(s // 60)}m ago" if s < 5400 else f"{int(s // 3600)}h ago")


def _refused_spot_queues(cache_dir: Path | None, project: object) -> frozenset[tuple[str, str]]:
    if not isinstance(project, str) or not project:
        return frozenset()
    from eyvan.capacity.autoscale.cache import AutoscaleConfigCache
    from eyvan.records import CapacityClass

    try:
        ds = AutoscaleConfigCache(cache_dir).list_queue_admission_denials()
    except (OSError, ValueError):
        return frozenset()
    sp = CapacityClass.SPOT
    return frozenset(
        (d.key.zone, d.key.accelerator_type) for d in ds if d.key.project == project and d.key.capacity_class is sp
    )


def _bad_response(session: CliSession, kind: str) -> tp.NoReturn:
    raise click.ClickException(
        f"control plane at {session.base_url} returned an unexpected {kind} response; "
        "a version mismatch between this CLI and the plane is the usual cause -- align them "
        "(redeploy the plane, or upgrade this CLI) rather than retrying"
    )


def _echo_unreachable(entries: object) -> None:
    for e in entries if isinstance(entries, list) else ():
        click.echo(f"could not reach cell agent {e.get('endpoint')}: {e.get('detail')}", err=True)


def _direct_quota_snapshot(*, project: str, zones: tuple[str, ...], account: str | None = None) -> dict[str, tp.Any]:
    from eyvan.capacity.providers.gcp.quota_discovery import GcloudQuotaError
    from eyvan.records import CapacityClass, utcnow
    from eyvan.server.api.schemas import TpuQuotaEntry, TpuQuotaFailure, TpuQuotaSnapshot, TpuQuotaStatus

    cls = sys.modules[__name__].GcpTpuQuotaDiscovery
    disc = cls(account=account) if account else cls()
    entries: list[tp.Any] = []
    now = utcnow()
    failures = []
    for cap in (CapacityClass.SPOT, CapacityClass.ON_DEMAND):
        try:
            rows = disc.discover(project=project, zones=zones, preemptible=cap is CapacityClass.SPOT)
        except (GcloudQuotaError, ValueError) as exc:
            failures.append(TpuQuotaFailure.from_reason(capacity_class=cap, reason=str(exc), project=project))
            continue
        entries.extend(TpuQuotaEntry.from_availability(r, capacity_class=cap, observed_at=now) for r in rows)
    entries.sort(key=lambda e: (e.zone, e.accelerator_type, e.capacity_class))
    status = TpuQuotaStatus.UNAVAILABLE if len(failures) == 2 else TpuQuotaStatus.OK
    kw: dict[str, tp.Any] = {"observed_at": now, "project": project, "available_projects": [project], "status": status}
    kw.update(refreshed_at=now, age_s=0.0, cached=False, ttl_s=0.0, entries=entries, failures=failures)
    return TpuQuotaSnapshot(**kw).model_dump(mode="json")


def _echo_quota_rows(heading: str, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    cols = f"{'ZONE':18} {'TYPE':14} {'CLASS':10} {'LIMIT':>8} {'IN USE':>8} {'FREE':>8} {'SLICES':>7}  USAGE"
    click.echo(f"\n{heading}:\n  {cols}")
    keyed = [
        (-(f if _is_int(f := r.get("free_chips")) else -1), str(r.get("zone")), str(r.get("accelerator_type")), r)
        for r in rows
    ]
    fkeys = ("limit_chips", "in_use_chips", "free_chips", "free_slices")
    for _f, _z, _a, r in sorted(keyed, key=lambda t: t[:3]):
        head = f"  {r.get('zone', '-')!s:18} {r.get('accelerator_type', '-')!s:14} {r.get('capacity_class', '-')!s:10}"
        vals = [str(v) if _is_int(v := r.get(k)) else UNKNOWN_QUOTA for k in fkeys]
        click.echo(f"{head} {vals[0]:>8} {vals[1]:>8} {vals[2]:>8} {vals[3]:>7}  {_qage(r.get('usage_age_s'))}")


@capacity.command("builds")
@_flags("+json +obj")
def capacity_builds(session: CliSession, as_json: bool) -> None:
    """Show which build each cell agent runs, beside this control plane's."""
    payload = session.client.request("GET", "/api/v1/capacity/builds")
    doc: dict[str, tp.Any] = payload if isinstance(payload, dict) else {}
    agreement = doc.get("in_agreement")
    if as_json:
        common.emit_json(payload)
        if agreement is not True:
            raise click.exceptions.Exit(1)
        return
    from eyvan._internal.build_identity import build_identity

    plane = doc.get("plane") or {}
    agents = doc.get("agents") or []
    unreachable = doc.get("unreachable") or []
    unscanned = doc.get("unscanned_pools") or []
    p_dig = plane.get("source_digest")
    cli = build_identity()
    silent = 0
    lines = [
        f"control plane  {plane.get('version')}  {p_dig or 'no digest: ' + str(plane.get('digest_detail'))}",
        f"this client   {cli.version}  {cli.source_digest or 'no digest: ' + str(cli.digest_detail)}",
    ]
    if cli.source_digest and p_dig and cli.source_digest != p_dig:
        msg = "  this client and the control plane are different builds; "
        lines.append(msg + "run 'eyvan runtime deploy' to bring the plane up to this source")

    def _verdict(entry: dict[str, tp.Any]) -> str:
        nonlocal silent
        b = entry.get("build")
        if not (dig := b.get("source_digest") if isinstance(b, dict) else None):
            silent += 1
            return "does not report a build"
        return "same build" if dig == p_dig else f"DIFFERENT BUILD  {dig}"

    for e in _dicts(agents):
        lines.append(f"agent {e.get('endpoint')}  pool={e.get('pool_id')}  {_verdict(e)}")
        if (workers := e.get("workers")) is None:
            silent += 1
            lines.append(f"  cell {e.get('cell_id')}: its workers could not be asked")
        else:
            lines.extend(f"  rank {w.get('rank')} {w.get('endpoint')}  {_verdict(w)}" for w in _dicts(workers))
    common.emit_lines(lines)
    _echo_unreachable(unreachable)
    for pid in unscanned if isinstance(unscanned, list) else ():
        click.echo(f"pool {pid} holds no cell, so its agent was not scanned", err=True)
    if agreement is False:
        raise click.ClickException(
            "at least one cell agent is running different code than this control plane; "
            "list cells with `eyvan cells`, recycle each stale one with `eyvan cell-drain <id>` then "
            "`eyvan cell-delete <id>`, or redeploy every component from one source with `eyvan runtime deploy`"
        )
    if agreement is None:
        m = f"the fleet could not be shown to agree: {len(agents)} agent(s) answered, "
        raise click.ClickException(f"{m}{silent} without a digest, {len(unreachable)} unreachable")
    click.echo(f"every reachable agent and worker of {len(agents)} cell(s) runs this control plane's build")


@capacity.command("orphans")
@_flags("+json +obj")
def capacity_orphans(session: CliSession, as_json: bool) -> None:
    """List cells an agent still holds that this control plane does not claim."""
    payload = session.client.request("GET", "/api/v1/capacity/orphans")
    doc: dict[str, tp.Any] = payload if isinstance(payload, dict) else {"orphans": payload or []}
    orphans = doc.get("orphans") or []
    scanned = doc.get("scanned_endpoints") or []
    unreachable = doc.get("unreachable") or []
    if as_json:
        common.emit_json(payload)
        if unreachable or not scanned:
            raise click.exceptions.Exit(1)
        return
    for e in _dicts(orphans):
        st = f"state={e.get('state')}  desired={e.get('desired_state')}"
        click.echo(f"{e.get('name')}  {st}  qr={e.get('qr_id')}  agent={e.get('endpoint')}")
    if unreachable:
        _echo_unreachable(unreachable)
        msg = f"{len(unreachable)} of {len(scanned)} cell agent(s) could not be reached; "
        raise click.ClickException(msg + "this is not a report that nothing is orphaned")
    if not scanned:
        raise click.ClickException(
            "this control plane knows no cell agents, so nothing was scanned. That is expected when its "
            "database has been replaced -- which is also when orphans are most likely -- so point a client at "
            "the agent directly rather than reading this as a clean result."
        )
    if not orphans:
        click.echo(f"no orphaned cell records ({len(scanned)} agent(s) scanned)")


@capacity.command("list")
@_flags("+scope --accelerator-type --capacity-class +json +obj")
def list_capacity(session: CliSession, **kw: tp.Any) -> None:
    """Show the capacity pools this project may submit to."""
    sc = session.workload_scope(org_id=kw["org_id"], project_id=kw["project_id"])
    q = {"org_id": sc.org_id, "project_id": sc.project_id}
    payload = session.client.request("GET", "/api/v1/capacity", params=q, headers=session.workload_headers(sc))
    pools = payload.get("pools") if isinstance(payload, dict) else None
    if not isinstance(pools, list):
        _bad_response(session, "capacity")
    ac = kw["accelerator_type"]
    cc = kw["capacity_class"]
    rows = [
        p for p in _dicts(pools) if ac in (None, p.get("accelerator_type")) and cc in (None, p.get("capacity_class"))
    ]
    if kw["as_json"]:
        return common.emit_json({"pools": rows})
    if not rows:
        msg = "No capacity pools match those filters."
        return click.echo(msg if pools else "No enabled capacity pools are available to this project.")
    click.echo("Available capacity pools:")
    for p in rows:
        at = p.get("accelerator_type", "-") or "-"
        cap = p.get("capacity_class", "-")
        loc = f"{p.get('region', '-'):12} {p.get('zone') or '-':14}"
        click.echo(f"  {p.get('fleet', '-'):30} {at:12} {cap:10} {loc} max={p.get('max_cells', '?')}")


@capacity.command("quota")
@_flags("--project --zone:zones* --generation:generations* --capacity-class:capacity_classes* --fits --refresh?")
@_o("--account", metavar="EMAIL")
@_o("--cache-dir", type=click.Path(file_okay=False, path_type=Path))
@_flags("+json +obj")
def capacity_quota(session: CliSession, **kw: tp.Any) -> None:
    """Show provider TPU quota, live usage, and free capacity per zone and type."""
    from eyvan.sdk.client.transport import EyvanUnavailableError

    project = kw["project"]
    zones = kw["zones"]
    account = kw["account"]
    if account:
        if not project:
            raise click.UsageError("--project is required when passing --account for direct GCP quota discovery")
        payload: tp.Any = _direct_quota_snapshot(project=project, zones=zones, account=account)
    else:
        q = {"refresh": "true" if kw["refresh"] else "false", **({"project": project} if project else {})}
        q.update({"zone": list(zones)} if zones else {})
        try:
            payload = session.client.request("GET", "/api/v1/capacity/quota", params=q)
        except EyvanUnavailableError:
            if not project:
                raise
            msg = f"control plane unavailable at {session.base_url}; reading TPU quota directly from GCP for {project}"
            click.echo(msg, err=True)
            payload = _direct_quota_snapshot(project=project, zones=zones)
    if not isinstance(payload, dict):
        _bad_response(session, "quota")
    if kw["as_json"]:
        return common.emit_json(payload)
    if (status := payload.get("status")) == "unconfigured":
        return click.echo("No GCP capacity pool declares a provider project, and --project was not given.")
    gens = {v.strip().lower() for v in kw["generations"] if v.strip()}
    classes = {v.strip().lower().replace("-", "_") for v in kw["capacity_classes"] if v.strip()}
    ft = None
    fc = 0
    if kw["fits"]:
        ft, sep, raw = kw["fits"].strip().partition(":")
        if not ft:
            raise click.ClickException("--fits needs an accelerator type, for example v6e-8 or v6e-8:2")
        fc = int(raw) if (sep and raw.strip().lstrip("+-").isdigit()) else (0 if sep else 1)
        if fc < 1:
            raise click.ClickException("--fits count must be a positive integer, for example v6e-8:2")
    proj_name = payload.get("project")
    cache_dir = kw["cache_dir"] if kw["cache_dir"] is not None else session.autoscale_cache_dir
    refused_q = _refused_spot_queues(cache_dir, proj_name)
    refused = []
    fitting = []
    unknown = []
    for r in _dicts(payload.get("entries")):
        cc = str(r.get("capacity_class", "")).lower()
        at = r.get("accelerator_type")
        if gens and str(r.get("generation", "")).lower() not in gens:
            continue
        if (classes and cc not in classes) or ft not in (None, at):
            continue
        if cc == "spot" and (r.get("zone"), at) in refused_q:
            refused.append(r)
        elif not _is_int(s := r.get("free_slices")):
            unknown.append(r)
        elif s >= fc:
            fitting.append(r)
    src = "cached" if payload.get("cached") else "read now"
    age = _qage(payload.get("age_s"))
    click.echo(f"TPU quota for {proj_name or 'the configured project'} -- provider read {age} ({src})")
    for f in _dicts(payload.get("failures")):
        reason = f.get("summary") or f.get("reason")
        click.echo(f"  {f.get('capacity_class', 'capacity')} quota could not be read: {reason}")
        if isinstance(rem := f.get("remediation"), str) and rem.strip():
            click.echo(f"    hint: {rem}")
    if status == "unavailable":
        raise click.ClickException("no TPU quota could be read for this project")
    _echo_quota_rows("Free capacity" if not kw["fits"] else f"Fits {fc} x {ft}", fitting)
    _echo_quota_rows("Usage unknown -- not proven empty and not proven full", unknown)
    hdr = "Spot queue refused this project -- quota is not access (recorded by an earlier request; expires after 24h)"
    _echo_quota_rows(hdr, refused)
    if not (fitting or unknown or refused):
        click.echo("  no quota rows match those filters")


def get(
    path: str,
    help_text: str,
    *,
    grp: click.Group = capacity,
    name: str | None = None,
    opt: tuple[str, str] | None = None,
) -> None:
    arg = path.rsplit("{", 1)[1].rstrip("}") if "{" in path else None

    def cb(session: CliSession, as_json: bool, **kw: tp.Any) -> None:
        del as_json
        url = path.format(**{arg: kw.pop(arg)}) if arg else path
        common.emit_json(session.client.request("GET", url, params=common.compact_params(**kw) or None))

    w: tp.Any = _flags("+json +obj")(cb)
    w = _o(*opt)(w) if opt else (click.argument(arg)(w) if arg else w)
    grp.command(name or path.rsplit("/", 1)[-1], help=help_text)(w)


get("/api/v1/capacity/warmth", "Report each pool's warm floor and whether it is currently held.")
get("/api/v1/capacity/launch-latency", "Report how long each pool takes to hand over usable capacity.")
get("/api/v1/system/invariants", "Report which durability invariants the fleet is currently violating.")
get("/api/v1/capacity/carbon", "Report grid intensity for the regions this fleet occupies.")
get("/api/v1/capacity/billing", "Report accrued and idle cell cost.", opt=("--pool", "pool_id"))
get("/api/v1/leases/{lease_id}", "Show one lease record.", grp=lease, name="get")
get("/api/v1/capacity-pools", "List capacity pool records.", grp=pool, name="list", opt=("--fleet", "fleet_name"))
get("/api/v1/capacity-pools/{pool_id}", "Show one capacity pool record.", grp=pool, name="get")
get("/api/v1/cells/{cell_id}", "Show one execution cell record.", grp=cell, name="get")


@capacity.command("availability")
@_flags("+scope +json +obj")
def availability(session: CliSession, **kw: tp.Any) -> None:
    """Report free cells per pool and this project's waiting workloads."""
    q = common.scoped_params(session, org_id=kw["org_id"], project_id=kw["project_id"])
    common.emit_json(session.client.request("GET", "/api/v1/capacity/availability", params=q))


@capacity.command("queue-trend")
@_flags("+scope")
@_o("--window-s", type=float, default=86_400.0, show_default=True)
@_o("--buckets", type=int, default=24, show_default=True)
@_flags("+json +obj")
def queue_trend(session: CliSession, **kw: tp.Any) -> None:
    """Report how deep the queue has been over a window."""
    q = common.scoped_params(session, org_id=kw["org_id"], project_id=kw["project_id"])
    q.update(window_s=str(kw["window_s"]), buckets=str(kw["buckets"]))
    common.emit_json(session.client.request("GET", "/api/v1/capacity/queue-trend", params=q))


@capacity.command("fleets")
@_flags("+scope --all:include_all? +json +obj")
def fleets(session: CliSession, **kw: tp.Any) -> None:
    """List the fleets this project can submit to, and what each provides."""
    from eyvan.domain.accelerators import sort_accelerator_types
    from eyvan.sdk.contexts import DEFAULT_ORG_ID, DEFAULT_PROJECT_ID
    from eyvan.sdk.shapes import summarize_shapes

    if kw["include_all"]:
        pools: tp.Any = session.client.request("GET", "/api/v1/capacity-pools")
    else:
        oid = kw["org_id"] or session.org_id or DEFAULT_ORG_ID
        pid = kw["project_id"] or session.project_id or DEFAULT_PROJECT_ID
        payload = session.client.request("GET", "/api/v1/capacity", params={"org_id": oid, "project_id": pid})
        pools = payload.get("pools") if isinstance(payload, dict) else payload
    grouped: dict[str, dict[str, tp.Any]] = {}
    for p in _dicts(pools):
        name = str(p.get("fleet") or p.get("fleet_name") or "")
        row = grouped.setdefault(name, {"pools": 0, "shapes": set(), "zones": set(), "disabled": 0})
        row["pools"] += 1
        row["disabled"] += int(p.get("enabled") is False)
        for k, dst in (("accelerator_type", "shapes"), ("zone", "zones")):
            if isinstance(v := p.get(k), str) and v:
                row[dst].add(v)
    rows: list[tp.Any] = []
    for n, r in sorted(grouped.items()):
        d = {"fleet": n, "pools": r["pools"], "disabled_pools": r["disabled"]}
        rows.append({**d, "zones": sorted(r["zones"]), "shapes": sort_accelerator_types(r["shapes"])})
    if kw["as_json"]:
        return common.emit_json(rows)
    if not rows:
        return click.echo("No fleets are applied. Generate one with `eyvan autoscale generate --zone ZONE`.")
    live = [r for r in rows if r["pools"] != r["disabled_pools"]]
    drained = [r for r in rows if r["pools"] == r["disabled_pools"]]
    click.echo("Fleets you can submit to:" if live else "No fleet can accept work; every applied fleet is drained.")
    for e in live + drained:
        if drained and e is drained[0]:
            click.echo("\nDrained (apply a config to bring one back):")
        dis = f"  ({e['disabled_pools']} disabled)" if e["disabled_pools"] else ""
        zones_s = ", ".join(e["zones"]) or "local"
        click.echo(f"  {e['fleet']:26} {zones_s:16} {e['pools']:>3} pools  {summarize_shapes(e['shapes'])}{dis}")


@capacity.command("usage")
@_flags("--since +json +obj")
def usage(session: CliSession, since: str | None, as_json: bool) -> None:
    """Report what each person in this project used, and what it cost."""
    from eyvan.sdk.contexts import DEFAULT_ORG_ID, DEFAULT_PROJECT_ID

    oid = session.org_id or DEFAULT_ORG_ID
    pid = session.project_id or DEFAULT_PROJECT_ID
    q = common.compact_params(org_id=oid, project_id=pid, since=since)
    payload = session.client.request("GET", "/api/v1/usage", params=q)
    if as_json:
        return common.emit_json(payload)
    subjects = _dicts(payload.get("subjects")) if isinstance(payload, dict) else []
    if not subjects:
        return click.echo("Nobody has submitted work in this project yet.")
    click.echo(f"{'subject':16} {'runs':>5} {'hours':>8} {'cost':>10}")
    for e in subjects:
        note = "  (no unit price on the pools used)" if e.get("unpriced_leases") else ""
        hrs = float(e.get("accelerator_hours") or 0)
        cost = float(e.get("settled_cost") or 0)
        click.echo(f"{e.get('subject', '?')!s:16} {int(e.get('workloads') or 0):>5} {hrs:>8.2f} {cost:>10.2f}{note}")


@pool.command("disable")
@_flags("@pool_id")
@_o("-y", "--yes", is_flag=True)
@common.idempotency_option()
@_flags("+json +obj")
def disable_pool(session: CliSession, pool_id: str, yes: bool, idempotency_key: str | None, as_json: bool) -> None:
    """Disable one capacity pool so no new workloads place on it."""
    if not yes:
        click.confirm(f"Disable capacity pool {pool_id!r}?", abort=True)
    headers = common.idempotency_headers("pool-disable", idempotency_key)
    payload = session.client.request("DELETE", f"/api/v1/capacity-pools/{pool_id}", headers=headers)
    common.emit_result(common.JSON_RENDERER, payload, f"Disabled pool {pool_id}", as_json=as_json)


def _managed_rules(project: str) -> list[tp.Any]:
    from eyvan.capacity.providers.gcp.native_worker_ingress import list_managed_ingress_rules

    return list(list_managed_ingress_rules(project=project))


@ingress.command("list")
@_flags("--project! +json")
def list_ingress(project: str, as_json: bool) -> None:
    """List firewall rules this runtime created in a project."""
    payload: list[tp.Any] = []
    for r in _managed_rules(project):
        item = {"name": r.name, "network": r.network.canonical_name, "network_tag": r.network_tag}
        payload.append({**item, "port": r.port, "source_range": r.source_range})
    if as_json:
        return common.emit_json(payload)
    if not payload:
        return click.echo(f"no Eyvan-managed native worker ingress rules in {project}")
    common.emit_lines(f"{e['name']}  tcp:{e['port']}  from {e['source_range']}  tag {e['network_tag']}" for e in payload)


@ingress.command("release")
@_flags("--project! --rule:rule_names* --all:release_all? --yes?")
def release_ingress(project: str, rule_names: tuple[str, ...], release_all: bool, yes: bool) -> None:
    """Delete managed ingress rules, refusing anything this runtime does not own."""
    from eyvan.capacity.providers.gcp.native_worker_ingress import release_managed_ingress_rule

    if release_all == bool(rule_names):
        raise click.UsageError("pass either --all or one or more --rule values, not both and not neither")
    targets = [r.name for r in _managed_rules(project)] if release_all else list(rule_names)
    if not targets:
        return click.echo(f"no Eyvan-managed native worker ingress rules in {project}")
    common.emit_lines([f"about to delete {len(targets)} firewall rule(s) in {project}:", *(f"  {n}" for n in targets)])
    if not yes:
        click.confirm("proceed?", abort=True)
    for name in targets:
        release_managed_ingress_rule(project=project, rule_name=name)
        click.echo(f"released {name}")


def register_capacity_commands(main: click.Group) -> None:
    """Attach the capacity command group to the CLI root."""
    main.add_command(capacity)


__all__ = ("capacity", "register_capacity_commands")
