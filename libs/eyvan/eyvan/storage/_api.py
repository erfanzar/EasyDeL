# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""High-level regional and monitoring GCS storage API for Eyvan."""

from __future__ import annotations

import sys
import typing as tp
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path

from eyvan.storage import _gcp, _naming
from eyvan.storage._config import (
    DEFAULT_STORAGE_CONFIG_PATH,
    BucketNameConflictError,
    MonitoringBucketConfig,
    RegionalBucketConfig,
    StorageConfig,
    StorageConfigStore,
    StorageConsentRequiredError,
    StorageError,
    StorageNotConfiguredError,
)
from eyvan.storage._gcp import BucketInfo, GcpContext, GcsBucketBackend, StorageBackend
from eyvan.storage._naming import DEFAULT_NAMING_POLICY, BucketNamingPolicy, StorageUri

MOTHER_BUCKET_LABEL_KEY = "eyvan-mother"
MOTHER_BUCKET_LABEL_VALUE = "true"
ROLE_LABEL_KEY = "eyvan-role"
MOTHER_BUCKET_LABELS: tp.Final[dict[str, str]] = {
    MOTHER_BUCKET_LABEL_KEY: MOTHER_BUCKET_LABEL_VALUE,
    ROLE_LABEL_KEY: "mother",
}
MONITORING_BUCKET_LABELS: tp.Final[dict[str, str]] = {ROLE_LABEL_KEY: "monitoring"}

_EXCLUDED_MOTHER_PREFIXES: tp.Final[tuple[str, ...]] = tuple(
    "dataflow-temp run-sources- gcf-sources gcf-v2 cloudbuild artifacts. staging. datadog".split()
)
_EXCLUDED_MOTHER_DASHED: tp.Final[tuple[str, ...]] = tuple(
    "-cloudbuild -tpuwatch -logs -audit -temp -tmp -rescue -backup -archive -collector -evals -trash daisy-chain".split()
)

ConfirmCallback = tp.Callable[[str], bool]
InteractiveCheck = tp.Callable[[], bool]


def _config_summary(config: StorageConfig) -> dict[str, object]:
    return {k: v for k, v in config.as_document().items() if k not in {"schema", "version"}}


@dataclass(frozen=True, slots=True)
class StorageHandle:
    """Resolved regional or monitoring GCS bucket handle."""

    uri: str
    bucket: str
    region: str
    zone: str | None = None
    project: str | None = None
    role: str = "regional"
    prefix: str = ""
    created: bool = False
    _backend: StorageBackend | None = field(default=None, repr=False, compare=False)
    _config_path: Path | None = field(default=None, repr=False, compare=False)

    def path(self, *parts: str) -> str:
        """Join validated relative path segments onto this handle's URI."""
        return _naming.join_storage_path(self.uri, *parts)

    def tracking_uri(self, org: str = "default", project: str = "default") -> str:
        """Return the canonical tracking scope URI under this bucket."""
        norm_org = _naming.validate_scope_segment(org, field_name="org")
        norm_proj = _naming.validate_scope_segment(project, field_name="project")
        parts = (norm_org, norm_proj)
        return self.path(*(parts if (self.role == "monitoring" or self.prefix) else ("tracking", *parts)))

    def exists(self, *, backend: StorageBackend | None = None) -> bool:
        """Return whether this handle's backing GCS bucket currently exists."""
        return (backend or self._backend or GcsBucketBackend()).bucket_exists(self.bucket)

    def ensure(
        self,
        *,
        create: bool | None = None,
        persist: bool = True,
        backend: StorageBackend | None = None,
        confirm: ConfirmCallback | None = None,
        is_interactive: InteractiveCheck | None = None,
        config_path: Path | str | None = None,
    ) -> StorageHandle:
        """Ensure this handle's bucket exists, following consent-by-default rules."""
        is_mon = self.role == "monitoring"
        return _resolve_storage(
            "monitoring" if is_mon else "regional",
            region=None if is_mon else self.region,
            location=self.region if is_mon else None,
            zone=self.zone,
            project=self.project,
            bucket=self.bucket,
            prefix=self.prefix if is_mon else None,
            create=create,
            persist=persist,
            config_path=self._config_path if config_path is None else config_path,
            backend=backend or self._backend or GcsBucketBackend(),
            confirm=confirm,
            is_interactive=is_interactive,
        )

    def __str__(self) -> str:
        return self.uri

    def __truediv__(self, part: str) -> StorageUri:
        return StorageUri(self.path(part))


def _resolve_location_and_zone(
    *, region: str | None = None, location: str | None = None, zone: str | None = None, ctx: GcpContext | None = None
) -> tuple[str | None, str | None]:
    norm_loc = _naming.validate_location(location) if location is not None else None
    norm_reg = _naming.validate_region(region) if region is not None else None
    if norm_loc is not None and norm_reg is not None and norm_loc != norm_reg:
        raise ValueError(f"conflicting location={location!r} and region={region!r}")
    resolved_zone = _naming.validate_zone(zone) if zone is not None else None
    if resolved_zone is not None:
        zone_region = _naming.zone_to_region(resolved_zone)
        if norm_loc is not None and norm_loc != zone_region:
            raise ValueError(f"zone {resolved_zone!r} conflicts with location={location!r}")
        if norm_reg is not None and norm_reg != zone_region:
            raise ValueError(
                f"zone {resolved_zone!r} is in region {zone_region!r}, which conflicts with region={region!r}"
            )
        resolved_loc: str | None = zone_region
    else:
        resolved_loc = norm_loc or norm_reg or (ctx.region if ctx is not None else None)
    if resolved_zone is None and ctx is not None and ctx.zone and (resolved_loc is None or ctx.region == resolved_loc):
        resolved_zone = ctx.zone
    return resolved_loc, resolved_zone


def _is_default_config_store(config_path: Path | str | None, config_store: StorageConfigStore) -> bool:
    if config_path is None:
        return True
    try:
        return config_store.path.resolve() == DEFAULT_STORAGE_CONFIG_PATH.expanduser().resolve()
    except OSError:
        return config_store.path == DEFAULT_STORAGE_CONFIG_PATH.expanduser()


def _best_effort_label_bucket(backend: StorageBackend, bucket: str, labels: tp.Mapping[str, str]) -> bool:
    if callable(setter := getattr(backend, "set_bucket_labels", None)):
        with suppress(Exception):
            return bool(setter(bucket, labels))
    return False


def _list_project_buckets(backend: StorageBackend, project: str | None) -> tuple[BucketInfo, ...]:
    if project and callable(lister := getattr(backend, "list_buckets", None)):
        with suppress(StorageError, ValueError):
            if result := lister(project):
                return tuple(result)
    return ()


def _is_marked_mother(info: BucketInfo) -> bool:
    labels = info.label_map()
    return labels.get(MOTHER_BUCKET_LABEL_KEY) == MOTHER_BUCKET_LABEL_VALUE or labels.get(ROLE_LABEL_KEY) == "mother"


def _is_marked_monitoring(info: BucketInfo) -> bool:
    return info.label_map().get(ROLE_LABEL_KEY) == "monitoring"


def _select_regional_mother_bucket(
    buckets: tp.Sequence[BucketInfo],
    region: str,
    policy: BucketNamingPolicy,
    project: str | None = None,
    preferred_buckets: tp.Collection[str] = (),
) -> BucketInfo | None:
    norm_region = _naming.validate_region(region)
    canonical = set(policy.regional_candidates(norm_region, project=project))
    preferred = set(preferred_buckets)
    exact = []
    dual = []
    for info in buckets:
        if info.location_type == "zone":
            continue
        lower = info.name.strip().lower()
        excluded = lower.startswith(_EXCLUDED_MOTHER_PREFIXES) or any(
            tok in lower.replace("_", "-") for tok in _EXCLUDED_MOTHER_DASHED
        )
        if excluded and not _is_marked_mother(info) and info.name not in preferred:
            continue
        if info.location_type == "region" and info.location == norm_region:
            exact.append(info)
        elif info.location_type == "dual-region" and norm_region in info.data_locations:
            dual.append(info)
    if not (pool := exact or dual):
        return None
    prefixes = (f"{policy.regional_prefix}_{norm_region}", f"{policy.regional_prefix}-{norm_region}")
    return min(
        pool,
        key=lambda i: (
            not _is_marked_mother(i),
            not (i.name in canonical or i.name.startswith(prefixes)),
            i.name not in preferred,
            _is_marked_monitoring(i) or i.name.startswith(policy.monitoring_prefix),
            i.storage_class.upper() != "STANDARD",
            not i.uniform_access,
            len(i.name),
            i.name,
        ),
    )


def _select_monitoring_bucket(
    buckets: tp.Sequence[BucketInfo],
    policy: BucketNamingPolicy,
    project: str | None = None,
    preferred_region: str | None = None,
) -> BucketInfo | None:
    canonical = set(policy.monitoring_candidates(project=project, location=preferred_region))
    pfxs = (f"{policy.monitoring_prefix}_", f"{policy.monitoring_prefix}-")
    matches = [
        i
        for i in buckets
        if i.location_type != "zone"
        and (
            _is_marked_monitoring(i)
            or i.name in canonical
            or i.name.startswith(pfxs)
            or i.name == policy.monitoring_prefix
        )
    ]
    if not matches:
        return None
    return min(
        matches,
        key=lambda i: (
            not _is_marked_monitoring(i),
            i.name not in canonical,
            preferred_region is None or i.location != preferred_region,
            i.name,
        ),
    )


@dataclass(frozen=True, slots=True)
class MotherBucketSyncResult:
    """Summary of automatic per-region mother-bucket discovery and provisioning."""

    config: StorageConfig
    discovered: dict[str, str]
    created: dict[str, str]
    labeled: tuple[str, ...]
    monitoring_uri: str | None = None

    def as_document(self) -> dict[str, object]:
        return {
            **_config_summary(self.config),
            "monitoring_uri": self.monitoring_uri,
            "discovered": dict(sorted(self.discovered.items())),
            "created": dict(sorted(self.created.items())),
            "labeled": list(self.labeled),
        }


def _bucket_candidates(policy: BucketNamingPolicy, role: str, location: str, project: str | None) -> tuple[str, ...]:
    if role == "regional":
        return policy.regional_candidates(location, project=project)
    return policy.monitoring_candidates(project=project, location=location)


def _probe_and_create(
    candidates: tuple[str, ...],
    role: str,
    location: str,
    project: str | None,
    backend: StorageBackend,
    *,
    explicit_bucket: bool = False,
    create: bool | None = None,
    auto_create: bool = False,
    confirm: ConfirmCallback | None = None,
    is_interactive: InteractiveCheck | None = None,
) -> BucketInfo:
    remaining: tuple[str, ...] = ()
    last_conflict: BucketNameConflictError | None = None
    for idx, candidate in enumerate(candidates):
        try:
            existing = backend.get_bucket(candidate)
        except BucketNameConflictError as exc:
            last_conflict = exc
            continue
        if existing is None:
            remaining = candidates[idx:]
            break
        if explicit_bucket or existing.location == location:
            return existing
        last_conflict = BucketNameConflictError(
            f"bucket {candidate!r} exists in {existing.location!r}, expected {location!r}"
        )
    if not remaining:
        raise last_conflict or BucketNameConflictError("no available GCS bucket name candidates remained")

    target = remaining[0]
    if create is False:
        raise StorageNotConfiguredError(
            f"{role} GCS bucket for {location!r} does not exist (candidate: gs://{target}); "
            "run `eyvan storage init` or pass create=True"
        )
    if create is None:
        interactive = False
        if is_interactive is not None:
            interactive = bool(is_interactive())
        elif confirm is not None:
            interactive = True
        else:
            with suppress(Exception):
                interactive = bool(sys.stdin.isatty() and sys.stdout.isatty())
        if interactive:
            prompt = (
                f"Create {role} GCS bucket gs://{target} "
                f"(location={location}, project={project or '<unset>'}, uniform_access=True)? [Y/n] "
            )
            try:
                ok = confirm(prompt) if confirm is not None else input(prompt).strip().lower() in {"", "y", "yes"}
            except (EOFError, KeyboardInterrupt):
                ok = False
            if not ok:
                raise StorageConsentRequiredError(
                    f"declined creating {role} GCS bucket gs://{target}; run `eyvan storage init` or pass create=True"
                )
        elif not auto_create:
            raise StorageConsentRequiredError(
                f"{role} storage in {location!r} is not configured (would create gs://{target}); "
                "run `eyvan storage init`, enable auto_create, or pass create=True"
            )
    if not project:
        raise StorageNotConfiguredError(
            f"GCP project ID is required to create {role} GCS bucket gs://{target}; "
            "pass project=... or run `eyvan storage init`"
        )

    labels = MOTHER_BUCKET_LABELS if role == "regional" else MONITORING_BUCKET_LABELS
    kw: dict[str, tp.Any] = {
        "project": project,
        "location": location,
        "storage_class": "STANDARD",
        "uniform_access": True,
    }
    for candidate in remaining:
        try:
            with suppress(TypeError):
                return backend.create_bucket(candidate, **kw, labels=labels)  # type: ignore[call-arg]
            return backend.create_bucket(candidate, **kw)
        except BucketNameConflictError as exc:
            last_conflict = exc
    assert last_conflict is not None
    raise last_conflict


def _persist_discovery(store: StorageConfigStore, base: StorageConfig, proposed: StorageConfig) -> StorageConfig:
    """Keep intervening edits while applying results of a slow bucket lookup or creation."""
    with store.patch_lock():
        current = store.load()
        if current != base:
            regional = dict(current.regional)
            for key, entry in proposed.regional.items():
                if current.regional.get(key) == base.regional.get(key):
                    regional[key] = entry
            proposed = StorageConfig(
                proposed.project if current.project == base.project else current.project,
                proposed.monitoring if current.monitoring == base.monitoring else current.monitoring,
                regional,
                proposed.auto_create if current.auto_create == base.auto_create else current.auto_create,
            )
        store.save(proposed)
        return proposed


def _resolve_storage(role: tp.Literal["regional", "monitoring"], **opts: tp.Any) -> StorageHandle:
    region = opts.get("region")
    location = opts.get("location")
    zone = opts.get("zone")
    project = opts.get("project")
    bucket = opts.get("bucket")
    prefix = opts.get("prefix")
    create = opts.get("create")
    persist = opts.get("persist", True)
    config_path = opts.get("config_path")
    backend = opts.get("backend")
    naming = opts.get("naming")
    confirm = opts.get("confirm")
    is_interactive = opts.get("is_interactive")
    gcp_context = opts.get("gcp_context")

    config_store = StorageConfigStore(config_path)
    config = config_store.load()
    policy = naming or DEFAULT_NAMING_POLICY
    explicit_project = _naming.validate_project_id(project) if project is not None else None
    explicit_bucket = _naming.validate_bucket_name(bucket) if bucket is not None else None
    explicit_prefix = _naming.validate_relative_path(prefix, allow_empty=True) if prefix is not None else None
    explicit_loc, resolved_zone = _resolve_location_and_zone(region=region, location=location, zone=zone)
    resolved_project = explicit_project or config.project

    def _mk(
        bkt: str, reg: str, uri: str = "", pfx: str = "", created: bool = False, b: StorageBackend | None = backend
    ) -> StorageHandle:
        u = uri or (f"gs://{bkt}/{pfx}" if pfx else f"gs://{bkt}")
        return StorageHandle(u, bkt, reg, resolved_zone, resolved_project, role, pfx, created, b, config_store.path)

    if role == "monitoring" and explicit_bucket is None and config.monitoring is not None:
        mon = config.monitoring
        return _mk(mon.bucket, mon.location, pfx=mon.prefix if explicit_prefix is None else explicit_prefix)

    ctx = gcp_context
    if ctx is None and (explicit_loc is None or resolved_project is None):
        ctx = _gcp.detect_gcp_context(config_path=config_store.path)
    resolved_loc, resolved_zone = _resolve_location_and_zone(region=region, location=location, zone=zone, ctx=ctx)
    resolved_project = resolved_project or (ctx.project if ctx is not None else None)

    if role == "regional":
        if explicit_bucket is None and resolved_loc is not None and resolved_loc in config.regional:
            entry = config.regional[resolved_loc]
            return _mk(entry.bucket, entry.location, entry.uri)
        if resolved_loc is None:
            if explicit_bucket is not None:
                active_backend = backend or GcsBucketBackend()
                if (existing := active_backend.get_bucket(explicit_bucket)) is not None:
                    inferred = _naming.validate_region(existing.location)
                    if persist:
                        _persist_discovery(
                            config_store,
                            config,
                            config.with_regional(
                                RegionalBucketConfig(existing.name, inferred), project=resolved_project
                            ),
                        )
                    return _mk(existing.name, inferred, b=active_backend)
            raise StorageNotConfiguredError(
                "could not determine a GCP region for regional storage; "
                "pass region=... or zone=..., or run `eyvan storage init`"
            )
        target_loc = resolved_loc
        resolved_prefix = ""
    else:
        target_loc = resolved_loc or policy.default_monitoring_location
        if resolved_zone is None and ctx is not None and ctx.zone and ctx.region == target_loc:
            resolved_zone = ctx.zone
        resolved_prefix = policy.default_monitoring_path_prefix if explicit_prefix is None else explicit_prefix

    active_backend = backend or GcsBucketBackend()
    info: BucketInfo | None = None
    if explicit_bucket is None and (listed := _list_project_buckets(active_backend, resolved_project)):
        if role == "regional":
            preferred = (
                _gcp.read_local_preferred_buckets() if _is_default_config_store(config_path, config_store) else ()
            )
            info = _select_regional_mother_bucket(listed, target_loc, policy, resolved_project, preferred)
            if info is not None and not _is_marked_mother(info):
                _best_effort_label_bucket(active_backend, info.name, MOTHER_BUCKET_LABELS)
        else:
            info = _select_monitoring_bucket(listed, policy, resolved_project, target_loc)

    if info is None:
        cands = (explicit_bucket,) if explicit_bucket else _bucket_candidates(policy, role, target_loc, resolved_project)
        info = _probe_and_create(
            cands,
            role,
            target_loc,
            resolved_project,
            active_backend,
            explicit_bucket=explicit_bucket is not None,
            create=create,
            auto_create=config.auto_create,
            confirm=confirm,
            is_interactive=is_interactive,
        )

    if role == "regional":
        bucket_region = _naming.validate_region(info.location if info.location_type == "region" else target_loc)
        if persist:
            _persist_discovery(
                config_store,
                config,
                config.with_regional(RegionalBucketConfig(info.name, bucket_region), project=resolved_project),
            )
        return _mk(info.name, bucket_region, created=info.created, b=active_backend)
    mon_entry = MonitoringBucketConfig(info.name, info.location, resolved_prefix)
    if persist:
        _persist_discovery(config_store, config, config.with_monitoring(mon_entry, project=resolved_project))
    return _mk(mon_entry.bucket, mon_entry.location, mon_entry.uri, mon_entry.prefix, info.created, active_backend)


def get_storage(
    *,
    region: str | None = None,
    zone: str | None = None,
    project: str | None = None,
    bucket: str | None = None,
    create: bool | None = None,
    persist: bool = True,
    config_path: Path | str | None = None,
    backend: StorageBackend | None = None,
    naming: BucketNamingPolicy | None = None,
    confirm: ConfirmCallback | None = None,
    is_interactive: InteractiveCheck | None = None,
    gcp_context: GcpContext | None = None,
) -> StorageHandle:
    """Resolve the regional GCS bucket matching the active or requested GCP region."""
    return _resolve_storage("regional", **locals())


def storage_path(*parts: str, **kwargs: tp.Any) -> str:
    """Resolve regional storage and join ``*parts`` into a canonical ``gs://`` URI."""
    return get_storage(**kwargs).path(*parts)


def get_monitoring_storage(
    *,
    project: str | None = None,
    location: str | None = None,
    region: str | None = None,
    zone: str | None = None,
    bucket: str | None = None,
    prefix: str | None = None,
    create: bool | None = None,
    persist: bool = True,
    config_path: Path | str | None = None,
    backend: StorageBackend | None = None,
    naming: BucketNamingPolicy | None = None,
    confirm: ConfirmCallback | None = None,
    is_interactive: InteractiveCheck | None = None,
    gcp_context: GcpContext | None = None,
) -> StorageHandle:
    """Resolve the single default Eyvan monitoring bucket used for run tracking."""
    return _resolve_storage("monitoring", **locals())


def monitoring_path(*parts: str, **kwargs: tp.Any) -> str:
    """Resolve the monitoring bucket and join ``*parts`` into a canonical ``gs://`` URI."""
    return get_monitoring_storage(**kwargs).path(*parts)


def _normalize_monitoring_prefix(raw_prefix: str) -> str:
    """Validate a monitoring object prefix, tolerating a single leading display slash."""
    if not isinstance(raw_prefix, str):
        raise ValueError("monitoring prefix must be a string")
    trimmed = raw_prefix.strip().removeprefix("/")
    if len(trimmed.encode("utf-8")) > 1024:
        raise ValueError("monitoring prefix exceeds the GCS object name limit of 1024 UTF-8 bytes")
    return _naming.validate_relative_path(trimmed, allow_empty=True)


def configure_storage(
    *,
    project: str | None = None,
    clear_project: bool = False,
    region: str | None = None,
    zone: str | None = None,
    bucket: str | None = None,
    regional: tp.Mapping[str, str | RegionalBucketConfig] | None = None,
    remove_regions: tp.Iterable[str] | None = None,
    replace_regional: bool = False,
    monitoring_bucket: str | None = None,
    monitoring_location: str | None = None,
    monitoring_region: str | None = None,
    monitoring_prefix: str | None = None,
    clear_monitoring: bool = False,
    auto_create: bool | None = None,
    create: bool = False,
    config_path: Path | str | None = None,
    backend: StorageBackend | None = None,
    naming: BucketNamingPolicy | None = None,
    confirm: ConfirmCallback | None = None,
    is_interactive: InteractiveCheck | None = None,
    gcp_context: GcpContext | None = None,
) -> StorageConfig:
    """Persist Eyvan storage settings to ``~/.eyvan/storage.json``."""
    if clear_project and project is not None:
        raise ValueError("cannot set both project and clear_project=True")
    has_mon_update = any(
        v is not None for v in (monitoring_bucket, monitoring_location, monitoring_region, monitoring_prefix)
    )
    if clear_monitoring and has_mon_update:
        raise ValueError("cannot set monitoring fields alongside clear_monitoring=True")
    if create and (regional is not None or remove_regions is not None or replace_regional):
        raise ValueError("batch regional edits (regional, remove_regions, replace_regional) require create=False")

    config_store = StorageConfigStore(config_path)
    policy = naming or DEFAULT_NAMING_POLICY
    resolved_region = (
        _resolve_location_and_zone(region=region, zone=zone, ctx=gcp_context)[0]
        if (zone is not None or region is not None)
        else None
    )
    if bucket is not None and resolved_region is None:
        raise ValueError("region or zone is required when configuring a regional bucket")
    removed = {_naming.validate_region(r) for r in remove_regions or ()}
    if resolved_region in removed:
        raise ValueError(f"region {resolved_region!r} cannot be both updated and removed in one call")
    entries: dict[str, RegionalBucketConfig] = {}
    for raw_region, raw_entry in (regional or {}).items():
        key = _naming.validate_region(raw_region)
        if key in removed:
            raise ValueError(f"region {key!r} cannot be both updated and removed in one call")
        entry = raw_entry if isinstance(raw_entry, RegionalBucketConfig) else RegionalBucketConfig(raw_entry, key)
        if entry.location != key:
            raise ValueError(f"regional key {key!r} does not match bucket location {entry.location!r}")
        entries[key] = entry

    with config_store.patch_lock():
        config = config_store.load()
        resolved_project = config.project if project is None and not clear_project else project
        if resolved_project is not None:
            resolved_project = _naming.validate_project_id(resolved_project)
        next_regional = {} if replace_regional else dict(config.regional)
        for key in removed:
            next_regional.pop(key, None)
        next_regional.update(entries)
        if not create and resolved_region is not None:
            reg_name = (
                bucket
                if bucket is not None
                else policy.regional_candidates(resolved_region, project=resolved_project)[0]
            )
            next_regional[resolved_region] = RegionalBucketConfig(reg_name, resolved_region)

        monitoring = None if clear_monitoring else config.monitoring
        if has_mon_update:
            mon_loc = (
                _resolve_location_and_zone(region=monitoring_region, location=monitoring_location)[0]
                or (monitoring.location if monitoring else None)
                or resolved_region
                or (gcp_context.region if gcp_context else None)
                or policy.default_monitoring_location
            )
            mon_pfx = (
                _normalize_monitoring_prefix(monitoring_prefix)
                if monitoring_prefix is not None
                else (monitoring.prefix if monitoring else policy.default_monitoring_path_prefix)
            )
            if not create:
                mon_name = monitoring_bucket
                if mon_name is None:
                    mon_name = (
                        monitoring.bucket
                        if monitoring
                        else policy.monitoring_candidates(project=resolved_project, location=mon_loc)[0]
                    )
                monitoring = MonitoringBucketConfig(mon_name, mon_loc, mon_pfx)

        updated = StorageConfig(
            resolved_project, monitoring, next_regional, config.auto_create if auto_create is None else bool(auto_create)
        )
        config_store.save(updated)
        _gcp.clear_gcp_context_cache()

    def _provision(role: tp.Literal["regional", "monitoring"], **extra: tp.Any) -> StorageConfig:
        opts: dict[str, tp.Any] = {"project": resolved_project, "create": True, "persist": True}
        opts |= {"config_path": config_store.path, "backend": backend, "naming": policy, "confirm": confirm}
        _resolve_storage(role, **opts, is_interactive=is_interactive, gcp_context=gcp_context, **extra)
        return config_store.load()

    # Bucket provisioning may involve network access or interactive consent.
    if create and has_mon_update:
        updated = _provision("monitoring", location=mon_loc, bucket=monitoring_bucket, prefix=mon_pfx)
    if create and resolved_region is not None:
        updated = _provision("regional", region=resolved_region, zone=zone, bucket=bucket)
    return updated


def ensure_mother_buckets(
    *,
    project: str | None = None,
    regions: tp.Iterable[str] | None = None,
    create: bool = True,
    label_in_gcs: bool = True,
    configure_monitoring: bool = True,
    enable_auto_create: bool = True,
    persist: bool = True,
    config_path: Path | str | None = None,
    backend: StorageBackend | None = None,
    naming: BucketNamingPolicy | None = None,
    gcp_context: GcpContext | None = None,
    preferred_buckets: tp.Iterable[str] | None = None,
) -> MotherBucketSyncResult:
    """Auto-discover, mark, and (when missing) create one GCS mother bucket per region."""
    config_store = StorageConfigStore(config_path)
    config = config_store.load()
    policy = naming or DEFAULT_NAMING_POLICY
    ctx = gcp_context if gcp_context is not None else _gcp.detect_gcp_context(config_path=config_store.path)
    resolved_project = _naming.validate_project_id(project) if project is not None else (config.project or ctx.project)
    if not resolved_project:
        raise StorageNotConfiguredError("could not detect a GCP project ID; configure gcloud or pass project=...")

    seen_req: set[str] = {ctx.region} if ctx.region is not None else set()
    for raw in regions or ():
        try:
            seen_req.add(_naming.validate_region(raw))
        except ValueError:
            seen_req.add(_naming.zone_to_region(raw))

    active_backend = backend or GcsBucketBackend()
    listed = _list_project_buckets(active_backend, resolved_project)
    listed_by_name = {info.name: info for info in listed}
    discovered_regions = set(seen_req)
    for info in listed:
        if info.location_type == "region":
            with suppress(ValueError):
                discovered_regions.add(_naming.validate_region(info.location))

    is_default = _is_default_config_store(config_path, config_store)
    preferred = (
        tuple(preferred_buckets)
        if preferred_buckets is not None
        else (_gcp.read_local_preferred_buckets() if is_default else ())
    )
    updated_regional = dict(config.regional)
    discovered = {}
    created = {}
    labeled = []
    auto_kw: dict[str, tp.Any] = {"create": True, "auto_create": True, "is_interactive": lambda: False}

    def _maybe_label(bkt_info: BucketInfo | None) -> None:
        if label_in_gcs and bkt_info and not _is_marked_mother(bkt_info):
            if _best_effort_label_bucket(active_backend, bkt_info.name, MOTHER_BUCKET_LABELS):
                labeled.append(bkt_info.name)

    for region in sorted(discovered_regions):
        if (existing := updated_regional.get(region)) is not None:
            _maybe_label(listed_by_name.get(existing.bucket))
            continue
        picked = _select_regional_mother_bucket(listed, region, policy, resolved_project, preferred)
        if picked is None and create and region in seen_req:
            cands = _bucket_candidates(policy, "regional", region, resolved_project)
            picked = _probe_and_create(cands, "regional", region, resolved_project, active_backend, **auto_kw)
        if picked is None:
            continue
        updated_regional[region] = RegionalBucketConfig(picked.name, region)
        if picked.created:
            created[region] = picked.name
            labeled.append(picked.name)
        else:
            discovered[region] = picked.name
            _maybe_label(picked)

    updated_mon = config.monitoring
    if configure_monitoring and updated_mon is None:
        mon_loc = ctx.region or policy.default_monitoring_location
        mon_pfx = policy.default_monitoring_path_prefix
        if is_default and (local_uri := _gcp.read_local_tracker_store_uri()) is not None:
            t_bkt, t_pfx = _naming.parse_gcs_uri(local_uri)
            updated_mon = MonitoringBucketConfig(
                t_bkt, listed_by_name[t_bkt].location if t_bkt in listed_by_name else mon_loc, t_pfx
            )
        elif (existing_mon := _select_monitoring_bucket(listed, policy, resolved_project, ctx.region)) is not None:
            updated_mon = MonitoringBucketConfig(existing_mon.name, existing_mon.location, mon_pfx)
        elif updated_regional:
            mother = updated_regional.get(ctx.region or "") or updated_regional[min(updated_regional)]
            updated_mon = MonitoringBucketConfig(mother.bucket, mother.location, "eyvan-tracking")
        elif create:
            cands = _bucket_candidates(policy, "monitoring", mon_loc, resolved_project)
            mon_info = _probe_and_create(cands, "monitoring", mon_loc, resolved_project, active_backend, **auto_kw)
            updated_mon = MonitoringBucketConfig(mon_info.name, mon_info.location, mon_pfx)
            if mon_info.created:
                created[f"monitoring:{mon_info.location}"] = mon_info.name
                labeled.append(mon_info.name)

    final_cfg = StorageConfig(
        resolved_project, updated_mon, updated_regional, True if enable_auto_create else config.auto_create
    )
    if persist:
        final_cfg = _persist_discovery(config_store, config, final_cfg)
    mon_uri = None if final_cfg.monitoring is None else final_cfg.monitoring.uri
    return MotherBucketSyncResult(final_cfg, discovered, created, tuple(dict.fromkeys(labeled)), mon_uri)


def resolve_default_tracking_uri(
    *,
    project: str = "default",
    org: str = "default",
    allow_create: bool = False,
    config_path: Path | str | None = None,
    backend: StorageBackend | None = None,
    naming: BucketNamingPolicy | None = None,
    gcp_context: GcpContext | None = None,
) -> str | None:
    """Resolve the default tracking scope URI without ever prompting interactively."""
    norm_org = _naming.validate_scope_segment(org, field_name="org")
    norm_project = _naming.validate_scope_segment(project, field_name="project")
    config_store = StorageConfigStore(config_path)
    try:
        config = config_store.load_if_exists()
    except StorageError:
        return None
    if config is not None and config.monitoring is not None:
        return config.monitoring.tracking_uri(norm_org, norm_project)
    if _is_default_config_store(config_path, config_store) and (local_uri := _gcp.read_local_tracker_store_uri()):
        return _naming.join_storage_path(local_uri, norm_org, norm_project)

    shared: dict[str, tp.Any] = {"persist": True, "config_path": config_store.path, "backend": backend, "naming": naming}
    cfg_project = config.project if config is not None else None

    def _try(active_ctx: GcpContext | None, *, sync: bool, create: bool) -> str | None:
        with suppress(StorageError, ValueError):
            if sync and active_ctx is not None:
                sync_kw: dict[str, tp.Any] = {"create": create, "label_in_gcs": create, "enable_auto_create": create}
                res = ensure_mother_buckets(
                    project=cfg_project or active_ctx.project, gcp_context=active_ctx, **sync_kw, **shared
                )
                return (
                    None if res.config.monitoring is None else res.config.monitoring.tracking_uri(norm_org, norm_project)
                )
            return get_monitoring_storage(
                create=create, is_interactive=lambda: False, gcp_context=active_ctx, **shared
            ).tracking_uri(norm_org, norm_project)
        return None

    if allow_create or (config is not None and config.auto_create):
        with suppress(StorageError, ValueError):
            ctx = gcp_context or _gcp.detect_gcp_context(config_path=config_store.path)
            if (ctx.project or cfg_project) and (uri := _try(ctx, sync=True, create=True)):
                return uri
        return _try(gcp_context, sync=False, create=True)

    ctx = gcp_context or _gcp.detect_gcp_context(config_path=config_store.path, allow_gcloud=False)
    can_probe = (ctx.on_gcp and ctx.project is not None) or (backend is not None and bool(ctx.project or cfg_project))
    return (_try(ctx, sync=False, create=False) or _try(ctx, sync=True, create=False)) if can_probe else None


def storage_status(
    *,
    config_path: Path | str | None = None,
    gcp_context: GcpContext | None = None,
    allow_gcloud: bool = True,
    refresh_context: bool = False,
) -> dict[str, object]:
    """Return a non-secret JSON-ready snapshot of Eyvan storage configuration and GCP context."""
    store = StorageConfigStore(config_path)
    return _storage_status_snapshot(
        store, store.load(), gcp_context=gcp_context, allow_gcloud=allow_gcloud, refresh_context=refresh_context
    )


def _storage_status_snapshot(
    store: StorageConfigStore,
    config: StorageConfig,
    *,
    gcp_context: GcpContext | None = None,
    allow_gcloud: bool = True,
    refresh_context: bool = False,
) -> dict[str, object]:
    ctx = gcp_context or _gcp.detect_gcp_context(
        config_path=store.path, allow_gcloud=allow_gcloud, refresh=refresh_context
    )
    return {
        "config_path": str(store.path),
        "configured": store.path.exists() or config.monitoring is not None or bool(config.regional),
        **_config_summary(config),
        "context": asdict(ctx),
    }
