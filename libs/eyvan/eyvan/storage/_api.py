# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""High-level regional and monitoring GCS storage API for Eyvan.

Provides :class:`StorageHandle`, consent-by-default bucket provisioning, and
zero-config tracking URI resolution used by ``eyvan.track`` and EasyDeL.
"""

from __future__ import annotations

import sys
import typing as tp
from dataclasses import dataclass, field
from pathlib import Path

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
from eyvan.storage._gcp import (
    BucketInfo,
    GcpContext,
    GcsBucketBackend,
    StorageBackend,
    detect_gcp_context,
    read_local_preferred_buckets,
    read_local_tracker_store_uri,
)
from eyvan.storage._naming import (
    DEFAULT_NAMING_POLICY,
    BucketNamingPolicy,
    StorageUri,
    join_storage_path,
    parse_gcs_uri,
    validate_bucket_name,
    validate_location,
    validate_project_id,
    validate_region,
    validate_relative_path,
    validate_scope_segment,
    validate_zone,
    zone_to_region,
)

MOTHER_BUCKET_LABEL_KEY = "eyvan-mother"
MOTHER_BUCKET_LABEL_VALUE = "true"
ROLE_LABEL_KEY = "eyvan-role"
MOTHER_BUCKET_LABELS: tp.Final[dict[str, str]] = {
    MOTHER_BUCKET_LABEL_KEY: MOTHER_BUCKET_LABEL_VALUE,
    ROLE_LABEL_KEY: "mother",
}
MONITORING_BUCKET_LABELS: tp.Final[dict[str, str]] = {
    ROLE_LABEL_KEY: "monitoring",
}

_EXCLUDED_MOTHER_PREFIXES: tp.Final[tuple[str, ...]] = (
    "dataflow-temp",
    "run-sources-",
    "gcf-sources",
    "gcf-v2",
    "cloudbuild",
    "artifacts.",
    "staging.",
    "datadog",
)
_EXCLUDED_MOTHER_SUBSTRINGS: tp.Final[tuple[str, ...]] = (
    "_cloudbuild",
    "-cloudbuild",
    "-tpuwatch",
    "_tpuwatch",
    "-logs",
    "_logs",
    "-audit",
    "_audit",
    "-temp",
    "_temp",
    "-tmp",
    "_tmp",
    "-rescue",
    "_rescue",
    "-backup",
    "_backup",
    "-archive",
    "_archive",
    "-collector",
    "_collector",
    "-evals",
    "_evals",
    "-trash",
    "_trash",
    "daisy_chain",
    "daisy-chain",
)

ConfirmCallback = tp.Callable[[str], bool]
InteractiveCheck = tp.Callable[[], bool]


def _default_is_interactive() -> bool:
    try:
        return bool(sys.stdin.isatty() and sys.stdout.isatty())
    except Exception:
        return False


def _default_confirm(prompt: str) -> bool:
    try:
        answer = input(prompt)
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.strip().lower() in {"", "y", "yes"}


def _should_prompt(
    *,
    confirm: ConfirmCallback | None,
    is_interactive: InteractiveCheck | None,
) -> bool:
    if is_interactive is not None:
        return bool(is_interactive())
    if confirm is not None:
        return True
    return _default_is_interactive()


@dataclass(frozen=True, slots=True)
class StorageHandle:
    """Resolved regional or monitoring GCS bucket handle.

    Attributes:
        uri: Canonical root URI (``gs://<bucket>`` or ``gs://<bucket>/<prefix>``).
        bucket: GCS bucket name.
        region: Bucket region/location (normalized lowercase).
        zone: GCP zone if known (e.g. ``us-central2-b``), else ``None``.
        project: GCP project ID if known, else ``None``.
        role: ``"regional"`` or ``"monitoring"``.
        prefix: Relative object prefix (``""`` for regional, ``"tracking"`` default
            for monitoring).
        created: ``True`` if this resolution call created the bucket.
    """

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
        """Join validated relative path segments onto this handle's URI.

        Rejects ``..``, ``.``, leading slashes, backslashes, null bytes, and
        URL query/fragment characters.
        """

        return join_storage_path(self.uri, *parts)

    def tracking_uri(self, org: str = "default", project: str = "default") -> str:
        """Return the canonical tracking scope URI under this bucket."""

        norm_org = validate_scope_segment(org, field_name="org")
        norm_project = validate_scope_segment(project, field_name="project")
        if self.role == "monitoring" or self.prefix:
            return self.path(norm_org, norm_project)
        return self.path("tracking", norm_org, norm_project)

    def exists(self, *, backend: StorageBackend | None = None) -> bool:
        """Return whether this handle's backing GCS bucket currently exists."""

        active_backend = backend or self._backend or GcsBucketBackend()
        return active_backend.bucket_exists(self.bucket)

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

        active_backend = backend or self._backend or GcsBucketBackend()
        resolved_config_path = config_path if config_path is not None else self._config_path
        if self.role == "monitoring":
            return get_monitoring_storage(
                project=self.project,
                location=self.region,
                zone=self.zone,
                bucket=self.bucket,
                prefix=self.prefix,
                create=create,
                persist=persist,
                config_path=resolved_config_path,
                backend=active_backend,
                confirm=confirm,
                is_interactive=is_interactive,
            )
        return get_storage(
            region=self.region,
            zone=self.zone,
            project=self.project,
            bucket=self.bucket,
            create=create,
            persist=persist,
            config_path=resolved_config_path,
            backend=active_backend,
            confirm=confirm,
            is_interactive=is_interactive,
        )

    def __str__(self) -> str:
        return self.uri

    def __truediv__(self, part: str) -> StorageUri:
        return StorageUri(self.path(part))


def _resolve_region_and_zone(
    *,
    region: str | None,
    zone: str | None,
    ctx: GcpContext | None,
) -> tuple[str | None, str | None]:
    resolved_zone: str | None = None
    resolved_region: str | None = None
    if zone is not None:
        resolved_zone = validate_zone(zone)
        zone_region = zone_to_region(resolved_zone)
        if region is not None:
            validated_region = validate_region(region)
            if validated_region != zone_region:
                raise ValueError(
                    f"zone {resolved_zone!r} is in region {zone_region!r}, which conflicts with region={region!r}"
                )
        resolved_region = zone_region
    elif region is not None:
        resolved_region = validate_region(region)

    if resolved_region is None and ctx is not None:
        resolved_region = ctx.region
    if resolved_zone is None and ctx is not None and ctx.zone is not None:
        if resolved_region is None or ctx.region == resolved_region:
            resolved_zone = ctx.zone
    return resolved_region, resolved_zone


def _is_default_config_store(config_path: Path | str | None, config_store: StorageConfigStore) -> bool:
    """Return True when ``config_store`` targets the active user's default ``~/.eyvan/storage.json``."""

    if config_path is None:
        return True
    try:
        return config_store.path.resolve() == DEFAULT_STORAGE_CONFIG_PATH.expanduser().resolve()
    except OSError:
        return config_store.path == DEFAULT_STORAGE_CONFIG_PATH.expanduser()


def _create_bucket_with_optional_labels(
    backend: StorageBackend,
    bucket: str,
    *,
    project: str,
    location: str,
    storage_class: str = "STANDARD",
    uniform_access: bool = True,
    labels: tp.Mapping[str, str] | None = None,
) -> BucketInfo:
    """Create a bucket, passing ``labels`` when supported by ``backend``."""

    if labels:
        try:
            return backend.create_bucket(  # type: ignore[call-arg]
                bucket,
                project=project,
                location=location,
                storage_class=storage_class,
                uniform_access=uniform_access,
                labels=labels,
            )
        except TypeError:
            pass
    return backend.create_bucket(
        bucket,
        project=project,
        location=location,
        storage_class=storage_class,
        uniform_access=uniform_access,
    )


def _best_effort_label_bucket(backend: StorageBackend, bucket: str, labels: tp.Mapping[str, str]) -> bool:
    """Apply GCS labels to ``bucket`` when supported and permitted, never failing."""

    setter = getattr(backend, "set_bucket_labels", None)
    if not callable(setter):
        return False
    try:
        return bool(setter(bucket, labels))
    except Exception:
        return False


def _list_project_buckets(backend: StorageBackend, project: str | None) -> tuple[BucketInfo, ...]:
    """List accessible buckets in ``project`` when supported by ``backend``."""

    if not project:
        return ()
    lister = getattr(backend, "list_buckets", None)
    if not callable(lister):
        return ()
    try:
        result = lister(project)
    except (StorageError, ValueError):
        return ()
    return tuple(result) if result else ()


def _is_excluded_mother_candidate(bucket_name: str) -> bool:
    lower = bucket_name.strip().lower()
    if lower.startswith(_EXCLUDED_MOTHER_PREFIXES):
        return True
    return any(token in lower for token in _EXCLUDED_MOTHER_SUBSTRINGS)


def _is_marked_mother(info: BucketInfo) -> bool:
    labels = info.label_map()
    return labels.get(MOTHER_BUCKET_LABEL_KEY) == MOTHER_BUCKET_LABEL_VALUE or labels.get(ROLE_LABEL_KEY) == "mother"


def _is_marked_monitoring(info: BucketInfo) -> bool:
    return info.label_map().get(ROLE_LABEL_KEY) == "monitoring"


def _select_regional_mother_bucket(
    buckets: tp.Sequence[BucketInfo],
    *,
    region: str,
    policy: BucketNamingPolicy,
    project: str | None = None,
    preferred_buckets: tp.Collection[str] = (),
) -> BucketInfo | None:
    """Deterministically choose the best regional mother bucket in ``region``."""

    norm_region = validate_region(region)
    canonical = set(policy.regional_candidates(norm_region, project=project))
    preferred = set(preferred_buckets)
    exact_regional: list[BucketInfo] = []
    dual_regional: list[BucketInfo] = []
    for info in buckets:
        if info.location_type == "zone":
            continue
        if _is_excluded_mother_candidate(info.name) and not _is_marked_mother(info) and info.name not in preferred:
            continue
        if info.location_type == "region" and info.location == norm_region:
            exact_regional.append(info)
        elif info.location_type == "dual-region" and norm_region in info.data_locations:
            dual_regional.append(info)

    pool = exact_regional or dual_regional
    if not pool:
        return None

    def _rank(info: BucketInfo) -> tuple[int, int, int, int, int, int, int, str]:
        marked = 0 if _is_marked_mother(info) else 1
        regional_prefixes = (f"{policy.regional_prefix}_{norm_region}", f"{policy.regional_prefix}-{norm_region}")
        is_canonical = 0 if (info.name in canonical or info.name.startswith(regional_prefixes)) else 1
        is_preferred = 0 if info.name in preferred else 1
        is_mon = _is_marked_monitoring(info) or info.name.startswith(policy.monitoring_prefix)
        not_monitoring = 0 if not is_mon else 1
        is_standard = 0 if info.storage_class.upper() == "STANDARD" else 1
        is_ubla = 0 if info.uniform_access else 1
        return (marked, is_canonical, is_preferred, not_monitoring, is_standard, is_ubla, len(info.name), info.name)

    return min(pool, key=_rank)


def _select_monitoring_bucket(
    buckets: tp.Sequence[BucketInfo],
    *,
    policy: BucketNamingPolicy,
    project: str | None = None,
    preferred_region: str | None = None,
) -> BucketInfo | None:
    """Select an already-existing monitoring bucket in ``project``, if any."""

    canonical = set(policy.monitoring_candidates(project=project, location=preferred_region))
    matches = [
        info
        for info in buckets
        if info.location_type != "zone"
        and (
            _is_marked_monitoring(info)
            or info.name in canonical
            or info.name.startswith((f"{policy.monitoring_prefix}_", f"{policy.monitoring_prefix}-"))
            or info.name == policy.monitoring_prefix
        )
    ]
    if not matches:
        return None

    def _rank(info: BucketInfo) -> tuple[int, int, int, str]:
        marked = 0 if _is_marked_monitoring(info) else 1
        exact_canonical = 0 if info.name in canonical else 1
        same_region = 0 if (preferred_region is not None and info.location == preferred_region) else 1
        return (marked, exact_canonical, same_region, info.name)

    return min(matches, key=_rank)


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
            "project": self.config.project,
            "auto_create": self.config.auto_create,
            "monitoring": None if self.config.monitoring is None else self.config.monitoring.as_document(),
            "monitoring_uri": self.monitoring_uri,
            "regional": {reg: entry.as_document() for reg, entry in sorted(self.config.regional.items())},
            "discovered": dict(sorted(self.discovered.items())),
            "created": dict(sorted(self.created.items())),
            "labeled": list(self.labeled),
        }


def _probe_and_create(
    *,
    candidates: tuple[str, ...],
    explicit_bucket: bool,
    role: str,
    location: str,
    project: str | None,
    create: bool | None,
    auto_create: bool,
    backend: StorageBackend,
    confirm: ConfirmCallback | None,
    is_interactive: InteractiveCheck | None,
    labels: tp.Mapping[str, str] | None = None,
) -> BucketInfo:
    """Check candidate buckets in order; prompt or create if missing."""

    available_index: int | None = None
    last_conflict: BucketNameConflictError | None = None

    for idx, candidate in enumerate(candidates):
        try:
            existing = backend.get_bucket(candidate)
        except BucketNameConflictError as exc:
            last_conflict = exc
            continue
        if existing is not None:
            if not explicit_bucket and existing.location != location:
                last_conflict = BucketNameConflictError(
                    f"bucket {candidate!r} exists in {existing.location!r}, expected {location!r}"
                )
                continue
            return existing
        available_index = idx
        break

    if available_index is None:
        if last_conflict is not None:
            raise last_conflict
        raise BucketNameConflictError("no available GCS bucket name candidates remained")

    target_candidate = candidates[available_index]

    if create is False:
        raise StorageNotConfiguredError(
            f"{role} GCS bucket for {location!r} does not exist (candidate: gs://{target_candidate}); "
            "run `eyvan storage init` or pass create=True"
        )

    if create is None:
        if _should_prompt(confirm=confirm, is_interactive=is_interactive):
            confirm_fn = confirm or _default_confirm
            project_label = project or "<unset>"
            prompt = (
                f"Create {role} GCS bucket gs://{target_candidate} "
                f"(location={location}, project={project_label}, uniform_access=True)? [Y/n] "
            )
            if not confirm_fn(prompt):
                raise StorageConsentRequiredError(
                    f"declined creating {role} GCS bucket gs://{target_candidate}; "
                    "run `eyvan storage init` or pass create=True"
                )
        elif not auto_create:
            raise StorageConsentRequiredError(
                f"{role} storage in {location!r} is not configured "
                f"(would create gs://{target_candidate}); run `eyvan storage init`, "
                "enable auto_create, or pass create=True"
            )

    if not project:
        raise StorageNotConfiguredError(
            f"GCP project ID is required to create {role} GCS bucket gs://{target_candidate}; "
            "pass project=... or run `eyvan storage init`"
        )

    for candidate in candidates[available_index:]:
        try:
            return _create_bucket_with_optional_labels(
                backend,
                candidate,
                project=project,
                location=location,
                storage_class="STANDARD",
                uniform_access=True,
                labels=labels,
            )
        except BucketNameConflictError as exc:
            last_conflict = exc
            continue

    assert last_conflict is not None
    raise last_conflict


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
    """Resolve the regional GCS bucket matching the active or requested GCP region.

    Fast path: returns immediately without network calls or prompts when the
    region is already configured in ``~/.eyvan/storage.json`` (unless a
    different ``bucket`` is explicitly requested).

    Consent-by-default semantics when missing:
    - ``create=True`` creates and persists immediately.
    - ``create=False`` raises :class:`StorageNotConfiguredError`.
    - ``create=None`` (default) prompts interactively on a TTY (or via
      ``confirm``), creates automatically in non-interactive mode only if
      ``config.auto_create`` is ``True``, and otherwise raises
      :class:`StorageConsentRequiredError`.
    """

    config_store = StorageConfigStore(config_path)
    config = config_store.load()
    policy = naming or DEFAULT_NAMING_POLICY

    explicit_project = validate_project_id(project) if project is not None else None
    explicit_bucket = validate_bucket_name(bucket) if bucket is not None else None

    ctx = gcp_context
    if ctx is None and ((region is None and zone is None) or (explicit_project is None and config.project is None)):
        ctx = detect_gcp_context(config_path=config_store.path)

    resolved_region, resolved_zone = _resolve_region_and_zone(region=region, zone=zone, ctx=ctx)
    resolved_project = explicit_project or config.project or (ctx.project if ctx is not None else None)

    if explicit_bucket is None and resolved_region is not None and resolved_region in config.regional:
        entry = config.regional[resolved_region]
        return StorageHandle(
            uri=entry.uri,
            bucket=entry.bucket,
            region=entry.location,
            zone=resolved_zone,
            project=resolved_project,
            role="regional",
            prefix="",
            created=False,
            _backend=backend,
            _config_path=config_store.path,
        )

    if resolved_region is None:
        if explicit_bucket is not None:
            active_backend = backend or GcsBucketBackend()
            existing = active_backend.get_bucket(explicit_bucket)
            if existing is not None:
                resolved_region = validate_region(existing.location)
                if persist:
                    entry = RegionalBucketConfig(bucket=existing.name, location=resolved_region)
                    config_store.save(config.with_regional(entry, project=resolved_project))
                return StorageHandle(
                    uri=f"gs://{existing.name}",
                    bucket=existing.name,
                    region=resolved_region,
                    zone=resolved_zone,
                    project=resolved_project,
                    role="regional",
                    prefix="",
                    created=False,
                    _backend=active_backend,
                    _config_path=config_store.path,
                )
        raise StorageNotConfiguredError(
            "could not determine a GCP region for regional storage; "
            "pass region=... or zone=..., or run `eyvan storage init`"
        )

    active_backend = backend or GcsBucketBackend()
    info: BucketInfo | None = None
    if explicit_bucket is None and resolved_project is not None:
        listed = _list_project_buckets(active_backend, resolved_project)
        if listed:
            preferred = read_local_preferred_buckets() if _is_default_config_store(config_path, config_store) else ()
            discovered = _select_regional_mother_bucket(
                listed,
                region=resolved_region,
                policy=policy,
                project=resolved_project,
                preferred_buckets=preferred,
            )
            if discovered is not None:
                if not _is_marked_mother(discovered):
                    _best_effort_label_bucket(active_backend, discovered.name, MOTHER_BUCKET_LABELS)
                info = discovered

    if info is None:
        candidates = (
            (explicit_bucket,)
            if explicit_bucket is not None
            else policy.regional_candidates(resolved_region, project=resolved_project)
        )
        info = _probe_and_create(
            candidates=candidates,
            explicit_bucket=explicit_bucket is not None,
            role="regional",
            location=resolved_region,
            project=resolved_project,
            create=create,
            auto_create=config.auto_create,
            backend=active_backend,
            confirm=confirm,
            is_interactive=is_interactive,
            labels=MOTHER_BUCKET_LABELS,
        )
    bucket_region = validate_region(info.location if info.location_type == "region" else resolved_region)
    if persist:
        entry = RegionalBucketConfig(bucket=info.name, location=bucket_region)
        config_store.save(config.with_regional(entry, project=resolved_project))
    return StorageHandle(
        uri=f"gs://{info.name}",
        bucket=info.name,
        region=bucket_region,
        zone=resolved_zone,
        project=resolved_project,
        role="regional",
        prefix="",
        created=info.created,
        _backend=active_backend,
        _config_path=config_store.path,
    )


def storage_path(
    *parts: str,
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
) -> str:
    """Resolve regional storage and join ``*parts`` into a canonical ``gs://`` URI."""

    handle = get_storage(
        region=region,
        zone=zone,
        project=project,
        bucket=bucket,
        create=create,
        persist=persist,
        config_path=config_path,
        backend=backend,
        naming=naming,
        confirm=confirm,
        is_interactive=is_interactive,
        gcp_context=gcp_context,
    )
    return handle.path(*parts)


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
    """Resolve the single default Eyvan monitoring bucket used for run tracking.

    Fast path: returns immediately without network calls or prompts when
    ``monitoring`` is already configured in ``~/.eyvan/storage.json`` (unless
    an explicit ``bucket`` override is passed).
    """

    config_store = StorageConfigStore(config_path)
    config = config_store.load()
    policy = naming or DEFAULT_NAMING_POLICY

    explicit_project = validate_project_id(project) if project is not None else None
    explicit_bucket = validate_bucket_name(bucket) if bucket is not None else None
    explicit_prefix = validate_relative_path(prefix, allow_empty=True) if prefix is not None else None

    if location is not None and region is not None:
        if validate_location(location) != validate_region(region):
            raise ValueError(f"conflicting location={location!r} and region={region!r}")

    explicit_location: str | None = None
    resolved_zone: str | None = None
    if zone is not None:
        resolved_zone = validate_zone(zone)
        zone_region = zone_to_region(resolved_zone)
        if location is not None and validate_location(location) != zone_region:
            raise ValueError(f"zone {resolved_zone!r} conflicts with location={location!r}")
        if region is not None and validate_region(region) != zone_region:
            raise ValueError(f"zone {resolved_zone!r} conflicts with region={region!r}")
        explicit_location = zone_region
    elif location is not None:
        explicit_location = validate_location(location)
    elif region is not None:
        explicit_location = validate_region(region)

    if explicit_bucket is None and config.monitoring is not None:
        mon = config.monitoring
        active_prefix = explicit_prefix if explicit_prefix is not None else mon.prefix
        uri = f"gs://{mon.bucket}/{active_prefix}" if active_prefix else f"gs://{mon.bucket}"
        return StorageHandle(
            uri=uri,
            bucket=mon.bucket,
            region=mon.location,
            zone=resolved_zone,
            project=explicit_project or config.project,
            role="monitoring",
            prefix=active_prefix,
            created=False,
            _backend=backend,
            _config_path=config_store.path,
        )

    ctx = gcp_context
    if ctx is None and (explicit_location is None or (explicit_project is None and config.project is None)):
        ctx = detect_gcp_context(config_path=config_store.path)

    resolved_project = explicit_project or config.project or (ctx.project if ctx is not None else None)
    resolved_location = (
        explicit_location
        or (ctx.region if ctx is not None and ctx.region is not None else None)
        or policy.default_monitoring_location
    )
    if resolved_zone is None and ctx is not None and ctx.zone is not None and ctx.region == resolved_location:
        resolved_zone = ctx.zone
    resolved_prefix = explicit_prefix if explicit_prefix is not None else policy.default_monitoring_path_prefix

    active_backend = backend or GcsBucketBackend()
    info: BucketInfo | None = None
    if explicit_bucket is None and resolved_project is not None:
        listed = _list_project_buckets(active_backend, resolved_project)
        if listed:
            info = _select_monitoring_bucket(
                listed,
                policy=policy,
                project=resolved_project,
                preferred_region=resolved_location,
            )
    if info is None:
        candidates = (
            (explicit_bucket,)
            if explicit_bucket is not None
            else policy.monitoring_candidates(project=resolved_project, location=resolved_location)
        )
        info = _probe_and_create(
            candidates=candidates,
            explicit_bucket=explicit_bucket is not None,
            role="monitoring",
            location=resolved_location,
            project=resolved_project,
            create=create,
            auto_create=config.auto_create,
            backend=active_backend,
            confirm=confirm,
            is_interactive=is_interactive,
            labels=MONITORING_BUCKET_LABELS,
        )
    mon_entry = MonitoringBucketConfig(
        bucket=info.name,
        location=info.location,
        prefix=resolved_prefix,
    )
    if persist:
        config_store.save(config.with_monitoring(mon_entry, project=resolved_project))
    return StorageHandle(
        uri=mon_entry.uri,
        bucket=mon_entry.bucket,
        region=mon_entry.location,
        zone=resolved_zone,
        project=resolved_project,
        role="monitoring",
        prefix=mon_entry.prefix,
        created=info.created,
        _backend=active_backend,
        _config_path=config_store.path,
    )


def monitoring_path(
    *parts: str,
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
) -> str:
    """Resolve the monitoring bucket and join ``*parts`` into a canonical ``gs://`` URI."""

    handle = get_monitoring_storage(
        project=project,
        location=location,
        region=region,
        zone=zone,
        bucket=bucket,
        prefix=prefix,
        create=create,
        persist=persist,
        config_path=config_path,
        backend=backend,
        naming=naming,
        confirm=confirm,
        is_interactive=is_interactive,
        gcp_context=gcp_context,
    )
    return handle.path(*parts)


def configure_storage(
    *,
    project: str | None = None,
    region: str | None = None,
    zone: str | None = None,
    bucket: str | None = None,
    monitoring_bucket: str | None = None,
    monitoring_location: str | None = None,
    monitoring_region: str | None = None,
    monitoring_prefix: str | None = None,
    auto_create: bool | None = None,
    create: bool = False,
    config_path: Path | str | None = None,
    backend: StorageBackend | None = None,
    naming: BucketNamingPolicy | None = None,
    confirm: ConfirmCallback | None = None,
    is_interactive: InteractiveCheck | None = None,
    gcp_context: GcpContext | None = None,
) -> StorageConfig:
    """Persist Eyvan storage settings to ``~/.eyvan/storage.json``.

    When ``create=False`` (the default), records explicit or policy-named
    configuration locally without requiring cloud calls. When ``create=True``,
    ensures the configured monitoring and/or regional buckets exist in GCS
    first and persists the resolved names.
    """

    config_store = StorageConfigStore(config_path)
    config = config_store.load()
    policy = naming or DEFAULT_NAMING_POLICY

    resolved_project = validate_project_id(project) if project is not None else config.project
    resolved_auto_create = config.auto_create if auto_create is None else bool(auto_create)

    resolved_region: str | None = None
    if zone is not None or region is not None:
        resolved_region, _ = _resolve_region_and_zone(region=region, zone=zone, ctx=gcp_context)

    if monitoring_location is not None and monitoring_region is not None:
        if validate_location(monitoring_location) != validate_region(monitoring_region):
            raise ValueError(
                f"conflicting monitoring_location={monitoring_location!r} and monitoring_region={monitoring_region!r}"
            )
    resolved_mon_location = (
        validate_location(monitoring_location)
        if monitoring_location is not None
        else validate_region(monitoring_region)
        if monitoring_region is not None
        else (config.monitoring.location if config.monitoring is not None else None)
        or resolved_region
        or (gcp_context.region if gcp_context is not None else None)
        or policy.default_monitoring_location
    )
    resolved_mon_prefix = (
        validate_relative_path(monitoring_prefix, allow_empty=True)
        if monitoring_prefix is not None
        else (config.monitoring.prefix if config.monitoring is not None else policy.default_monitoring_path_prefix)
    )

    updated = StorageConfig(
        project=resolved_project,
        monitoring=config.monitoring,
        regional=dict(config.regional),
        auto_create=resolved_auto_create,
    )
    config_store.save(updated)

    if any(
        value is not None for value in (monitoring_bucket, monitoring_location, monitoring_region, monitoring_prefix)
    ):
        if create:
            get_monitoring_storage(
                project=resolved_project,
                location=resolved_mon_location,
                bucket=monitoring_bucket,
                prefix=resolved_mon_prefix,
                create=True,
                persist=True,
                config_path=config_store.path,
                backend=backend,
                naming=policy,
                confirm=confirm,
                is_interactive=is_interactive,
                gcp_context=gcp_context,
            )
            updated = config_store.load()
        else:
            mon_name = (
                validate_bucket_name(monitoring_bucket)
                if monitoring_bucket is not None
                else (
                    updated.monitoring.bucket
                    if updated.monitoring is not None
                    else policy.monitoring_candidates(project=resolved_project, location=resolved_mon_location)[0]
                )
            )
            mon_entry = MonitoringBucketConfig(
                bucket=mon_name,
                location=resolved_mon_location,
                prefix=resolved_mon_prefix,
            )
            updated = updated.with_monitoring(mon_entry, project=resolved_project, auto_create=resolved_auto_create)
            config_store.save(updated)

    if resolved_region is not None or bucket is not None:
        if resolved_region is None:
            raise ValueError("region or zone is required when configuring a regional bucket")
        if create:
            get_storage(
                region=resolved_region,
                zone=zone,
                project=resolved_project,
                bucket=bucket,
                create=True,
                persist=True,
                config_path=config_store.path,
                backend=backend,
                naming=policy,
                confirm=confirm,
                is_interactive=is_interactive,
                gcp_context=gcp_context,
            )
            updated = config_store.load()
        else:
            reg_name = (
                validate_bucket_name(bucket)
                if bucket is not None
                else policy.regional_candidates(resolved_region, project=resolved_project)[0]
            )
            reg_entry = RegionalBucketConfig(bucket=reg_name, location=resolved_region)
            updated = updated.with_regional(reg_entry, project=resolved_project, auto_create=resolved_auto_create)
            config_store.save(updated)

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
    """Auto-discover, mark, and (when missing) create one GCS mother bucket per region.

    Inspects the active GCP project's buckets (via the GCS JSON API with
    ``gcloud`` / ``gsutil`` fallback), selects one regional mother bucket per
    region, marks it in ``~/.eyvan/storage.json`` (and best-effort via GCS
    labels ``eyvan-mother=true, eyvan-role=mother``), creates a free regional
    bucket for any active or explicitly requested region that has no matching
    bucket, and ensures a default monitoring store URI is configured.
    """

    config_store = StorageConfigStore(config_path)
    config = config_store.load()
    policy = naming or DEFAULT_NAMING_POLICY
    ctx = gcp_context if gcp_context is not None else detect_gcp_context(config_path=config_store.path)

    resolved_project = validate_project_id(project) if project is not None else (config.project or ctx.project)
    if not resolved_project:
        raise StorageNotConfiguredError("could not detect a GCP project ID; configure gcloud or pass project=...")

    requested_regions: list[str] = []
    seen_req: set[str] = set()
    for raw in regions or ():
        try:
            norm = validate_region(raw)
        except ValueError:
            norm = zone_to_region(raw)
        if norm not in seen_req:
            seen_req.add(norm)
            requested_regions.append(norm)
    if ctx.region is not None and ctx.region not in seen_req:
        seen_req.add(ctx.region)
        requested_regions.append(ctx.region)

    active_backend = backend or GcsBucketBackend()
    listed = _list_project_buckets(active_backend, resolved_project)
    listed_by_name = {info.name: info for info in listed}

    discovered_regions: set[str] = set(requested_regions)
    for info in listed:
        if info.location_type == "region":
            try:
                discovered_regions.add(validate_region(info.location))
            except ValueError:
                pass

    is_default_store = _is_default_config_store(config_path, config_store)
    preferred: tuple[str, ...] = (
        tuple(preferred_buckets)
        if preferred_buckets is not None
        else (read_local_preferred_buckets() if is_default_store else ())
    )

    updated_regional = dict(config.regional)
    discovered: dict[str, str] = {}
    created: dict[str, str] = {}
    labeled: list[str] = []

    for region in sorted(discovered_regions):
        existing_entry = updated_regional.get(region)
        if existing_entry is not None:
            info_existing = listed_by_name.get(existing_entry.bucket)
            if label_in_gcs and info_existing is not None and not _is_marked_mother(info_existing):
                if _best_effort_label_bucket(active_backend, info_existing.name, MOTHER_BUCKET_LABELS):
                    labeled.append(info_existing.name)
            continue

        chosen = _select_regional_mother_bucket(
            listed,
            region=region,
            policy=policy,
            project=resolved_project,
            preferred_buckets=preferred,
        )
        if chosen is not None:
            updated_regional[region] = RegionalBucketConfig(bucket=chosen.name, location=region)
            discovered[region] = chosen.name
            if label_in_gcs and not _is_marked_mother(chosen):
                if _best_effort_label_bucket(active_backend, chosen.name, MOTHER_BUCKET_LABELS):
                    labeled.append(chosen.name)
            continue

        if create and region in seen_req:
            candidates = policy.regional_candidates(region, project=resolved_project)
            new_info = _probe_and_create(
                candidates=candidates,
                explicit_bucket=False,
                role="regional",
                location=region,
                project=resolved_project,
                create=True,
                auto_create=True,
                backend=active_backend,
                confirm=None,
                is_interactive=lambda: False,
                labels=MOTHER_BUCKET_LABELS,
            )
            updated_regional[region] = RegionalBucketConfig(bucket=new_info.name, location=region)
            if new_info.created:
                created[region] = new_info.name
                labeled.append(new_info.name)
            else:
                discovered[region] = new_info.name
                if label_in_gcs and not _is_marked_mother(new_info):
                    if _best_effort_label_bucket(active_backend, new_info.name, MOTHER_BUCKET_LABELS):
                        labeled.append(new_info.name)

    updated_monitoring = config.monitoring
    if configure_monitoring and updated_monitoring is None:
        local_tracker_uri = read_local_tracker_store_uri() if is_default_store else None
        if local_tracker_uri is not None:
            t_bucket, t_prefix = parse_gcs_uri(local_tracker_uri)
            t_info = listed_by_name.get(t_bucket)
            t_loc = t_info.location if t_info is not None else (ctx.region or policy.default_monitoring_location)
            updated_monitoring = MonitoringBucketConfig(
                bucket=t_bucket,
                location=t_loc,
                prefix=t_prefix,
            )
        else:
            existing_mon = _select_monitoring_bucket(
                listed,
                policy=policy,
                project=resolved_project,
                preferred_region=ctx.region,
            )
            if existing_mon is not None:
                updated_monitoring = MonitoringBucketConfig(
                    bucket=existing_mon.name,
                    location=existing_mon.location,
                    prefix=policy.default_monitoring_path_prefix,
                )
            elif ctx.region is not None and ctx.region in updated_regional:
                mother_entry = updated_regional[ctx.region]
                updated_monitoring = MonitoringBucketConfig(
                    bucket=mother_entry.bucket,
                    location=mother_entry.location,
                    prefix="eyvan-tracking",
                )
            elif updated_regional:
                first_region = next(iter(sorted(updated_regional)))
                mother_entry = updated_regional[first_region]
                updated_monitoring = MonitoringBucketConfig(
                    bucket=mother_entry.bucket,
                    location=mother_entry.location,
                    prefix="eyvan-tracking",
                )
            elif create:
                mon_location = ctx.region or policy.default_monitoring_location
                mon_candidates = policy.monitoring_candidates(project=resolved_project, location=mon_location)
                mon_info = _probe_and_create(
                    candidates=mon_candidates,
                    explicit_bucket=False,
                    role="monitoring",
                    location=mon_location,
                    project=resolved_project,
                    create=True,
                    auto_create=True,
                    backend=active_backend,
                    confirm=None,
                    is_interactive=lambda: False,
                    labels=MONITORING_BUCKET_LABELS,
                )
                updated_monitoring = MonitoringBucketConfig(
                    bucket=mon_info.name,
                    location=mon_info.location,
                    prefix=policy.default_monitoring_path_prefix,
                )
                if mon_info.created:
                    created[f"monitoring:{mon_info.location}"] = mon_info.name
                    labeled.append(mon_info.name)

    final_config = StorageConfig(
        project=resolved_project,
        monitoring=updated_monitoring,
        regional=updated_regional,
        auto_create=True if enable_auto_create else config.auto_create,
    )
    if persist:
        config_store.save(final_config)
    return MotherBucketSyncResult(
        config=final_config,
        discovered=discovered,
        created=created,
        labeled=tuple(dict.fromkeys(labeled)),
        monitoring_uri=None if final_config.monitoring is None else final_config.monitoring.uri,
    )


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
    """Resolve the default tracking scope URI without ever prompting interactively.

    Returns ``gs://<monitoring-bucket>/<prefix>/<org>/<project>`` when a
    default monitoring bucket is configured in ``~/.eyvan/storage.json`` (or
    discoverable/creatable non-interactively), otherwise returns ``None``.

    Safe to call from training jobs and EasyDeL: never prompts on stdin and
    converts any storage/config/network failure into ``None``.
    """

    norm_org = validate_scope_segment(org, field_name="org")
    norm_project = validate_scope_segment(project, field_name="project")
    config_store = StorageConfigStore(config_path)

    try:
        config = config_store.load_if_exists()
    except StorageError:
        return None

    if config is not None and config.monitoring is not None:
        return config.monitoring.tracking_uri(org=norm_org, project=norm_project)

    if _is_default_config_store(config_path, config_store):
        local_tracker_uri = read_local_tracker_store_uri()
        if local_tracker_uri is not None:
            return join_storage_path(local_tracker_uri, norm_org, norm_project)

    should_create = bool(allow_create or (config is not None and config.auto_create))
    if should_create:
        try:
            ctx = gcp_context if gcp_context is not None else detect_gcp_context(config_path=config_store.path)
            if ctx.project or (config is not None and config.project):
                synced = ensure_mother_buckets(
                    project=(config.project if config is not None else None) or ctx.project,
                    create=True,
                    label_in_gcs=True,
                    configure_monitoring=True,
                    enable_auto_create=True,
                    persist=True,
                    config_path=config_store.path,
                    backend=backend,
                    naming=naming,
                    gcp_context=ctx,
                )
                if synced.config.monitoring is not None:
                    return synced.config.monitoring.tracking_uri(org=norm_org, project=norm_project)
        except (StorageError, ValueError):
            pass
        try:
            handle = get_monitoring_storage(
                create=True,
                persist=True,
                config_path=config_store.path,
                backend=backend,
                naming=naming,
                is_interactive=lambda: False,
                gcp_context=gcp_context,
            )
            return handle.tracking_uri(org=norm_org, project=norm_project)
        except (StorageError, ValueError):
            return None

    # On a fresh GCP/TPU VM (or when a backend is explicitly injected), check
    # whether a monitoring or regional mother bucket already exists without
    # creating anything or shelling out to gcloud.
    ctx = gcp_context
    if ctx is None:
        ctx = detect_gcp_context(config_path=config_store.path, allow_gcloud=False)
    can_probe = (ctx.on_gcp and ctx.project is not None) or (
        backend is not None and (ctx.project is not None or (config is not None and config.project is not None))
    )
    if not can_probe:
        return None

    try:
        handle = get_monitoring_storage(
            create=False,
            persist=True,
            config_path=config_store.path,
            backend=backend,
            naming=naming,
            is_interactive=lambda: False,
            gcp_context=ctx,
        )
        return handle.tracking_uri(org=norm_org, project=norm_project)
    except (StorageError, ValueError):
        pass

    # If no dedicated monitoring bucket exists yet, adopt an existing regional
    # mother bucket in this project/region (zero bucket creation required).
    try:
        synced = ensure_mother_buckets(
            project=(config.project if config is not None else None) or ctx.project,
            create=False,
            label_in_gcs=False,
            configure_monitoring=True,
            enable_auto_create=False,
            persist=True,
            config_path=config_store.path,
            backend=backend,
            naming=naming,
            gcp_context=ctx,
        )
        if synced.config.monitoring is not None:
            return synced.config.monitoring.tracking_uri(org=norm_org, project=norm_project)
    except (StorageError, ValueError):
        return None
    return None


def storage_status(
    *,
    config_path: Path | str | None = None,
    gcp_context: GcpContext | None = None,
    allow_gcloud: bool = True,
    refresh_context: bool = False,
) -> dict[str, object]:
    """Return a non-secret JSON-ready snapshot of Eyvan storage configuration and GCP context.

    Returns:
        Dictionary containing ``configured``, ``auto_create``, ``config_path``,
        ``project``, ``monitoring``, ``regional``, and ``context``.
    """

    store = StorageConfigStore(config_path)
    config = store.load()
    ctx = (
        gcp_context
        if gcp_context is not None
        else detect_gcp_context(
            config_path=config_path,
            allow_gcloud=allow_gcloud,
            refresh=refresh_context,
        )
    )
    configured = store.path.exists() or config.monitoring is not None or bool(config.regional)
    return {
        "config_path": str(store.path),
        "configured": configured,
        "project": config.project,
        "auto_create": config.auto_create,
        "context": {
            "on_gcp": ctx.on_gcp,
            "project": ctx.project,
            "zone": ctx.zone,
            "region": ctx.region,
            "accelerator_type": ctx.accelerator_type,
            "source": ctx.source,
        },
        "monitoring": None if config.monitoring is None else config.monitoring.as_document(),
        "regional": {region: entry.as_document() for region, entry in sorted(config.regional.items())},
    }


__all__ = (
    "MONITORING_BUCKET_LABELS",
    "MOTHER_BUCKET_LABELS",
    "MOTHER_BUCKET_LABEL_KEY",
    "MOTHER_BUCKET_LABEL_VALUE",
    "ROLE_LABEL_KEY",
    "ConfirmCallback",
    "InteractiveCheck",
    "MotherBucketSyncResult",
    "StorageHandle",
    "configure_storage",
    "ensure_mother_buckets",
    "get_monitoring_storage",
    "get_storage",
    "monitoring_path",
    "resolve_default_tracking_uri",
    "storage_path",
    "storage_status",
)
