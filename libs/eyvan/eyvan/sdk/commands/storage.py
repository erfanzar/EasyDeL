# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Regional GCS storage and default monitoring bucket CLI commands."""

from __future__ import annotations

import os
import sys
import typing as tp
from contextlib import contextmanager
from pathlib import Path

import click

from eyvan.sdk.commands import common

if tp.TYPE_CHECKING:
    from eyvan.storage import BucketLocation, GcpContext, StorageBackend, StorageConfig

_o = click.option
storage = click.Group("storage", help="Configure and query Eyvan regional GCS storage and default monitoring bucket.")
_location_resolver: tp.Callable[[str], BucketLocation | None] | None = None


def __getattr__(name: str) -> tp.Any:
    if name in {"default_gcp_token_provider", "resolve_bucket_location"}:
        import eyvan.storage as st

        return getattr(st, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _backend_factory() -> StorageBackend:
    from eyvan.storage import GcsBucketBackend

    return GcsBucketBackend()


def _context_detector(path: Path | None) -> GcpContext:
    from eyvan.storage import detect_gcp_context

    return detect_gcp_context(config_path=path)


def _default_location_resolver(bucket: str) -> BucketLocation | None:
    mod = sys.modules[__name__]
    return mod.resolve_bucket_location(bucket, token_provider=mod.default_gcp_token_provider())


def _is_interactive() -> bool:
    try:
        return bool(sys.stdin.isatty() and sys.stdout.isatty())
    except Exception:
        return False


@contextmanager
def _storage_errors() -> tp.Iterator[tp.Any]:
    import eyvan.storage as st

    try:
        yield st
    except (st.StorageError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


def _storage_ctx(
    st: tp.Any, *, interactive: bool | None = None, **extra: tp.Any
) -> tuple[tp.Any, tp.Any, dict[str, tp.Any]]:
    store = st.StorageConfigStore()
    ctx = _context_detector(store.path)
    opts: dict[str, tp.Any] = {"persist": True, "config_path": store.path, "backend": _backend_factory()}
    opts.update(gcp_context=ctx, **extra)
    if interactive is not None:
        opts["is_interactive"] = lambda: interactive
    return store, ctx, opts


def _emit_summary(headline: str, cfg: StorageConfig, *, show_missing_mon: bool = False) -> None:
    lines = [headline, f"  project      {cfg.project or '-'}", f"  auto_create  {cfg.auto_create}"]
    if (mon := cfg.monitoring) is not None:
        lines.append(f"  monitoring   {mon.uri} (bucket={mon.bucket}, location={mon.location})")
    elif show_missing_mon:
        lines.append("  monitoring   (not configured)")
    common.emit_lines(lines)


def _flags(spec: str) -> tp.Callable[..., tp.Any]:
    sfx: dict[str, dict[str, tp.Any]] = {"?": {"is_flag": True, "default": False}, "*": {"multiple": True}}

    def _wrap(fn: tp.Any) -> tp.Any:
        for tok in reversed(spec.split()):
            if tok.startswith("@"):
                fn = click.argument(tok[1:])(fn)
            else:
                kw = sfx.get(tok[-1], {})
                fn = _o(*(tok[:-1] if kw else tok).split(":"), **kw)(fn)
        return fn

    return _wrap


@storage.command("init")
@_flags("--project --region --zone --bucket --monitoring-bucket --monitoring-region")
@_o("--monitoring-prefix", default="tracking", show_default=True)
@_o("--auto-create/--no-auto-create", "auto_create", default=None)
@_o("--yes", "-y", is_flag=True)
@common.json_option("Print the resulting storage configuration as JSON.")
def storage_init(**kw: tp.Any) -> None:
    """Initialize Eyvan default monitoring storage and optional regional storage."""
    as_json = kw["as_json"]
    yes = kw["yes"]
    with _storage_errors() as st:
        interactive = _is_interactive() and not yes
        store, ctx, shared = _storage_ctx(st, interactive=interactive, create=True if yes else None)
        cur = store.load()
        proj = kw["project"] or cur.project or ctx.project
        if proj is None and interactive:
            proj = click.prompt("GCP project ID", err=as_json).strip()
        if not proj:
            raise click.ClickException("GCP project ID is required; pass --project or configure gcloud")
        proj = st.validate_project_id(proj)
        reg = kw["region"]
        zone = kw["zone"]
        raw_bkt = kw["bucket"]
        rreg = None
        rzone = None
        if zone is not None:
            rzone = st.validate_zone(zone)
            rreg = st.zone_to_region(rzone)
            if reg is not None and st.validate_region(reg) != rreg:
                raise click.ClickException(f"--zone {rzone} conflicts with --region {reg}")
        elif reg is not None:
            rreg = st.validate_region(reg)
        elif ctx.region is not None and (raw_bkt is not None or not interactive):
            rreg = ctx.region
        elif interactive:
            p = (
                "GCP region for --bucket"
                if raw_bkt
                else "Regional storage GCP region (leave blank to configure monitoring only)"
            )
            default = "" if raw_bkt else (ctx.region or "")
            if entered := click.prompt(p, default=default, show_default=bool(default), err=as_json).strip():
                rreg = st.validate_region(entered)
        if rreg is None and raw_bkt is not None:
            raise click.ClickException("--region or --zone is required when --bucket is set")
        bkt = st.validate_bucket_name(raw_bkt) if raw_bkt is not None else None
        mon_bkt = st.validate_bucket_name(mb) if (mb := kw["monitoring_bucket"]) is not None else None
        mon_pfx = st.validate_relative_path(kw["monitoring_prefix"], allow_empty=True)
        raw_loc = kw["monitoring_region"] or (cur.monitoring.location if cur.monitoring else None) or rreg or ctx.region
        mon_loc = st.validate_location(raw_loc or st.DEFAULT_NAMING_POLICY.default_monitoring_location)
        if (auto := kw["auto_create"]) is None:
            q = "Allow non-interactive runs to auto-create missing regional buckets?"
            auto = click.confirm(q, default=cur.auto_create, err=as_json) if interactive else cur.auto_create
        st.configure_storage(project=proj, auto_create=auto, create=False, config_path=store.path, gcp_context=ctx)

        def confirm_cb(text: str) -> bool:
            clean = text.removesuffix("? [Y/n] ").removesuffix(" [Y/n] ").rstrip("?")
            return click.confirm(f"{clean}?", default=True, err=as_json)

        shared.update(project=proj, confirm=confirm_cb if interactive else None)
        created = []
        skipped = []

        def provision(label: str, fn: tp.Callable[[], tp.Any]) -> tp.Any:
            try:
                handle = fn()
            except st.StorageConsentRequiredError as exc:
                if not interactive:
                    raise click.ClickException(f"{exc} (pass --yes to create non-interactively)") from exc
                skipped.append(label)
                return None
            if handle.created:
                created.append(handle.bucket)
            return handle

        mon_h = provision(
            "monitoring", lambda: st.get_monitoring_storage(location=mon_loc, bucket=mon_bkt, prefix=mon_pfx, **shared)
        )
        if mon_h is not None and (cfg := store.load()).monitoring is not None and cfg.monitoring.prefix != mon_pfx:
            store.save(cfg.with_monitoring(st.MonitoringBucketConfig(mon_h.bucket, mon_h.region, mon_pfx)))
        if rreg is not None:
            provision(f"regional:{rreg}", lambda: st.get_storage(region=rreg, zone=rzone, bucket=bkt, **shared))
        final_cfg = store.load()
        payload = {**st.storage_status(config_path=store.path, gcp_context=ctx), "created": created, "skipped": skipped}

    if as_json:
        return common.emit_json(payload)
    _emit_summary(f"Saved Eyvan storage config to {store.path}", final_cfg, show_missing_mon=True)
    common.emit_lines(f"  regional     {reg:20} {entry.uri}" for reg, entry in sorted(final_cfg.regional.items()))
    for label, vals in (("Created bucket(s)", created), ("Skipped bucket creation", skipped)):
        if vals:
            click.echo(f"{label}: {', '.join(vals)}")


@storage.command("auto")
@_flags("--project --region:regions*")
@_o("--create/--no-create", "create", default=True, show_default=True)
@_o("--label/--no-label", "label_in_gcs", default=True, show_default=True)
@common.json_option("Print the sync result as JSON.")
def storage_auto(as_json: bool, **kw: tp.Any) -> None:
    """Auto-discover, mark, and provision one regional mother bucket per GCP region."""
    with _storage_errors() as st:
        store, _ctx, opts = _storage_ctx(st, configure_monitoring=True, enable_auto_create=kw["create"], **kw)
        result = st.ensure_mother_buckets(**opts)
    if as_json:
        return common.emit_json(result.as_document())
    _emit_summary(f"Synced Eyvan regional mother buckets to {store.path}", result.config)
    for reg, entry in sorted(result.config.regional.items()):
        tag = "created" if reg in result.created else ("discovered" if reg in result.discovered else "existing")
        click.echo(f"  mother       {reg:20} {entry.uri}  [{tag}]")
    if result.labeled:
        click.echo(f"Marked as mother in GCS: {', '.join(result.labeled)}")


@storage.command("status")
@common.json_option("Print storage status as JSON.")
def storage_status(as_json: bool) -> None:
    """Show detected GCP context and configured Eyvan storage buckets."""
    with _storage_errors() as st:
        store = st.StorageConfigStore()
        cfg = store.load()
        ctx = _context_detector(store.path)
        payload = st.storage_status(config_path=store.path, gcp_context=ctx)
    if as_json:
        return common.emit_json(payload)
    mon_s = "not configured (run `eyvan storage init`)"
    if mon := cfg.monitoring:
        mon_s = f"{mon.uri} (location={mon.location}, prefix={mon.prefix or '/'})"
    ctx_a = f"on_gcp={ctx.on_gcp}  project={ctx.project or '-'}  region={ctx.region or '-'}"
    ctx_b = f"zone={ctx.zone or '-'}  accelerator={ctx.accelerator_type or '-'}  source={ctx.source}"
    click.echo(f"Eyvan storage config: {store.path} ({'present' if store.path.exists() else 'not initialized'})")
    click.echo(f"GCP context: {ctx_a}  {ctx_b}")
    click.echo(f"Default project: {cfg.project or '-'}  auto_create={cfg.auto_create}\nMonitoring bucket: {mon_s}")
    if cfg.regional:
        common.emit_lines(["Regional buckets:", *(f"  {r:20} {e.uri}" for r, e in sorted(cfg.regional.items()))])
    else:
        click.echo("Regional buckets: none configured")


@storage.command("path")
@click.argument("parts", nargs=-1)
@_flags("--region --zone --project --bucket")
@_o("--role", type=click.Choice(["regional", "monitoring"]), default="regional", show_default=True)
@_flags("--create?")
def storage_path_cmd(parts: tuple[str, ...], role: str, create: bool, **kw: tp.Any) -> None:
    """Print a canonical ``gs://`` URI for Eyvan regional or monitoring storage."""
    with _storage_errors() as st:
        _store, _ctx, opts = _storage_ctx(st, interactive=False, create=bool(create), **kw)
        click.echo((st.get_monitoring_storage if role == "monitoring" else st.get_storage)(**opts).path(*parts))


@storage.command("check-region")
@_flags("@uri --region --strict?")
@_o("--allow-bucket", "allowed_buckets", multiple=True, metavar="BUCKET")
@common.json_option("Print locality verdict as JSON.")
def storage_check_region(uri: str, **kw: tp.Any) -> None:
    """Check whether URI is local to the active or specified TPU region."""
    import eyvan.storage as st

    strict = kw["strict"]
    as_json = kw["as_json"]
    if (st.extract_bucket_from_gcs_uri(uri) or st.extract_bucket_from_gcs_http_url(uri)) is None:
        raise click.ClickException(f"expected a gs:// URI or GCS URL, got {uri!r}")
    with _storage_errors():
        allowlist = tuple(st.validate_bucket_name(item) for item in kw["allowed_buckets"])
        env_reg = (os.environ.get(st.HOST_REGION_ENV) or "").strip()
        raw = kw["region"] or env_reg or _context_detector(st.StorageConfigStore().path).region
        if not raw:
            msg = "could not detect an active TPU/GCP region; pass --region REGION (e.g. --region europe-west4)"
            raise click.ClickException(msg)
        if not (cleaned := raw.strip()):
            raise ValueError("region must be non-empty")
        try:
            resolved = st.validate_region(cleaned)
        except ValueError:
            resolved = st.zone_to_region(cleaned)
    opts: dict[str, tp.Any] = {"host_region": resolved, "allowed_buckets": allowlist, "allow_multiregion": not strict}
    loc = _location_resolver or _default_location_resolver
    res = st.check_gcs_uri_locality(uri, operation="check", location_resolver=loc, on_unknown="allow", **opts)
    if as_json:
        keys = ("allowed", "host_region", "bucket", "bucket_location", "location_type", "uri", "reason")
        common.emit_json({**{k: getattr(res, k) for k in keys}, "strict": strict})
    elif res.allowed:
        info = f"bucket={res.bucket}, location={res.bucket_location}, type={res.location_type}"
        click.echo(f"OK: {res.uri} is local to {res.host_region} ({info})")
    else:
        detail = f"(bucket {res.bucket!r} is in {res.bucket_location}, type={res.location_type})."
        hint = "Use a same-region bucket (e.g. eyvan.storage_path()) or allowlist it with --allow-bucket."
        click.echo(f"CROSS-REGION BLOCKED: host in {res.host_region} cannot access {res.uri} {detail} {hint}", err=True)
    if not res.allowed:
        raise SystemExit(1)


def register_storage_commands(main: click.Group) -> None:
    """Register the ``eyvan storage`` command group."""
    main.add_command(storage)


__all__ = ("register_storage_commands", "storage")
