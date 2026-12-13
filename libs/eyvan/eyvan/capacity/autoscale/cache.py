# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Owner-only local persistence for autoscale defaults and generated fleets."""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
import typing as tp
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import yaml

from eyvan._internal.compat import UTC
from eyvan._internal.json_types import JsonObject, JsonValue, is_json_object
from eyvan._internal.workspace import create_private_directory
from eyvan.capacity.autoscale.models import (
    DEFAULT_AUTOSCALE_CACHE_ROOT,
    AutoscaleDefaults,
    CachedAutoscaleConfig,
    GeneratedAutoscaleConfig,
    GeneratedZoneAutoscaleConfig,
    GenerationQuotaSnapshot,
    QueueAdmissionDenial,
    QueueAdmissionDenialKey,
    QuotaSnapshot,
)
from eyvan.capacity.fleet_config import EyvanFleetConfig, NodeType, TpuNodeType, validate_generated_fleet
from eyvan.records import CapacityClass

GeneratedAutoscale = GeneratedAutoscaleConfig | GeneratedZoneAutoscaleConfig
_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_YAML_DUMPER = getattr(yaml, "CSafeDumper", yaml.SafeDumper)


def _chmod_private(path: Path) -> None:
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


def _read_json_object(path: Path) -> JsonObject:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return raw if is_json_object(raw) else {}


def _ensure_private_dirs(*paths: Path) -> None:
    create_private_directory(paths[-1])
    for p in paths:
        _chmod_private(p)


def _dump_yaml(doc: JsonObject) -> str:
    return yaml.dump(doc, Dumper=_YAML_DUMPER, sort_keys=False)


def _dump_json(doc: JsonObject) -> str:
    return json.dumps(doc, indent=2, sort_keys=True) + "\n"


def _as_generation_quota(q: QuotaSnapshot) -> GenerationQuotaSnapshot:
    return GenerationQuotaSnapshot(
        zone=q.zone,
        generation=q.generation,
        quota_tpus=q.quota_tpus,
        available_tpus=q.available_tpus,
        preemptible=q.preemptible,
        source_metric=q.source_metric,
        usage_observed_at=q.usage_observed_at,
    )


class AutoscaleDefaultsRepository:
    """Read and write the user-owned defaults YAML with stable permissions."""

    def __init__(self, path: Path | str):
        self.path = Path(path).expanduser()

    def load(self) -> AutoscaleDefaults:
        """Load defaults, returning an empty editable profile when absent."""
        if not self.path.exists():
            return AutoscaleDefaults()
        try:
            raw = yaml.load(self.path.read_text(encoding="utf-8"), Loader=_YAML_LOADER)
            if not is_json_object(raw):
                raise ValueError("autoscale defaults YAML must be a mapping")
            return AutoscaleDefaults.from_document(raw)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            raise ValueError(f"invalid autoscale defaults {self.path}: {exc}") from exc

    def save(self, defaults: AutoscaleDefaults) -> Path:
        """Atomically write one owner-only defaults document."""
        create_private_directory(self.path.parent)
        _atomic_write(self.path, _dump_yaml(defaults.as_document()), mode=0o600)
        return self.path


class GeneratedAutoscaleCache:
    """Persist generated fleet YAML files and their non-secret index metadata."""

    def __init__(self, root: Path | str):
        self.root = Path(root).expanduser()
        self.configs_dir = self.root / "configs"
        self.index_path = self.root / "index.json"
        self.index_lock_path = self.root / ".index.lock"

    def store(
        self,
        generated: GeneratedAutoscale,
        *,
        refresh_generations: tuple[str, ...] = (),
        preserve_types: tuple[str, ...] = (),
    ) -> CachedAutoscaleConfig:
        """Persist a refresh, preserving out-of-scope pools under the index lock."""
        _ensure_private_dirs(self.root, self.configs_dir)
        path = self.configs_dir / f"{generated.fleet_name}.yaml"
        with _exclusive_file_lock(self.index_lock_path):
            metadata = self._load_index()
            generated_at = datetime.now(UTC).isoformat()
            document = generated.document
            info = _metadata_for(generated, generated_at=generated_at, path=path)
            if isinstance(generated, GeneratedZoneAutoscaleConfig) and (refresh_generations or preserve_types):
                document = _merge_retained_pools(
                    path=path,
                    generated=generated,
                    document=document,
                    info=info,
                    old_info=metadata.get(generated.fleet_name),
                    refresh_generations=refresh_generations,
                    preserve_types=preserve_types,
                )
            _atomic_write(path, _dump_yaml(document), mode=0o600)
            metadata[generated.fleet_name] = info
            _atomic_write(self.index_path, _dump_json(metadata), mode=0o600)
        return _cached_from_generated(generated, path=path, generated_at=generated_at)

    def preview(self, generated: GeneratedAutoscale) -> CachedAutoscaleConfig:
        """Return a cache-shaped generated entry without writing local state."""
        return _cached_from_generated(
            generated, path=self.configs_dir / f"{generated.fleet_name}.yaml", generated_at=None
        )

    def list(self) -> tuple[CachedAutoscaleConfig, ...]:
        """Load valid cached generated fleets in deterministic selector order."""
        if not self.configs_dir.exists():
            return ()
        with _exclusive_file_lock(self.index_lock_path):
            return self._list_locked()

    def invalidate_zone(self, *, project: str, zone: str) -> tuple[Path, ...]:
        """Remove generated configs for one GCP project and zone under the cache lock."""
        if not self.configs_dir.exists():
            return ()
        with _exclusive_file_lock(self.index_lock_path):
            metadata = self._load_index()
            removed: list[Path] = []
            for path in sorted(self.configs_dir.glob("*.yaml")):
                config, _ = _load_fleet_config_document(path)
                if config is None or config.provider.project != project or config.provider.zone != zone:
                    continue
                path.unlink(missing_ok=True)
                metadata.pop(config.name, None)
                removed.append(path)
            if removed:
                _atomic_write(self.index_path, _dump_json(metadata), mode=0o600)
            return tuple(removed)

    def _list_locked(self) -> tuple[CachedAutoscaleConfig, ...]:
        metadata = self._load_index()
        values: list[tuple[CachedAutoscaleConfig, str]] = []
        for path in sorted(self.configs_dir.glob("*.yaml")):
            config, raw = _load_fleet_config_document(path)
            if config is None or raw is None:
                continue
            raw_info = metadata.get(config.name)
            info: JsonObject = raw_info if isinstance(raw_info, dict) else {}
            quota = _quota_from_dict(info.get("quota"))
            generated_at = info.get("generated_at") if isinstance(info.get("generated_at"), str) else None
            pool_max = _public_worker_bounds_from_document(raw)
            if isinstance(pool_info := info.get("pools"), dict):
                for name, meta in pool_info.items():
                    if (
                        name not in pool_max
                        and isinstance(meta, dict)
                        and (val := _non_neg_int(meta.get("max_workers"))) is not None
                    ):
                        pool_max[name] = val
            public_max = next(iter(pool_max.values())) if len(pool_max) == 1 else _non_neg_int(info.get("max_workers"))
            gen_quotas = _generation_quotas_from_dict(info.get("generation_quotas"))
            if not gen_quotas and quota is not None:
                gen_quotas = (_as_generation_quota(quota),)
            entry = CachedAutoscaleConfig(
                path=path,
                config=config,
                quota=quota,
                generated_at=generated_at,
                public_max_workers=public_max,
                pool_max_workers=tuple(sorted(pool_max.items())),
                generation_quotas=gen_quotas,
            )
            layout = info.get("layout")
            values.append((entry, layout if layout in {"profile", "zone"} else "profile"))

        grouped_zones = {_cache_zone_key(e) for e, layout in values if layout == "zone"}
        visible = [e for e, layout in values if layout == "zone" or _cache_zone_key(e) not in grouped_zones]
        return tuple(sorted(visible, key=lambda e: ((e.config.provider.zone or ""), e.config.name)))

    def get(self, fleet_name: str) -> CachedAutoscaleConfig | None:
        """Return one cached fleet by its generated fleet name."""
        return next((entry for entry in self.list() if entry.config.name == fleet_name), None)

    def _load_index(self) -> JsonObject:
        return _read_json_object(self.index_path)


class QueueAdmissionDenialCache:
    """Persist exact Spot TPU queue-admission denials for automatic selection."""

    DEFAULT_TTL_S: tp.ClassVar[float] = 24 * 3600

    def __init__(self, root: Path | str, *, ttl_s: float = DEFAULT_TTL_S):
        self.root = Path(root).expanduser()
        self.ttl_s = max(float(ttl_s), 0.0)
        self.path = self.root / "queue-admission-denials.json"
        self.lock_path = self.root / ".queue-admission-denials.lock"

    def record(self, key: QueueAdmissionDenialKey, *, observed_at: datetime | None = None) -> QueueAdmissionDenial:
        """Record or refresh one exact queue-admission denial identity."""
        denial = QueueAdmissionDenial(key=key, observed_at=datetime.now(UTC) if observed_at is None else observed_at)
        _ensure_private_dirs(self.root)
        with _exclusive_file_lock(self.lock_path):
            entries = self._load_locked()
            if (prev := entries.get(key)) is not None and prev.observed_at >= denial.observed_at:
                return prev
            entries[key] = denial
            self._write_locked(entries)
        return denial

    def blocks(self, key: QueueAdmissionDenialKey) -> bool:
        """Return whether an unexpired prior denial still blocks this Spot worker."""
        if not self.path.exists():
            return False
        with _exclusive_file_lock(self.lock_path):
            entries = self._load_locked()
            if (denial := entries.get(key)) is None:
                return False
            if self._age_s(denial) >= self.ttl_s:
                del entries[key]
                self._write_locked(entries)
                return False
            return True

    def active_keys(self) -> frozenset[QueueAdmissionDenialKey]:
        """Return all unexpired denial keys in one pass, lazily evicting expired ones."""
        if not self.path.exists():
            return frozenset()
        with _exclusive_file_lock(self.lock_path):
            entries = self._load_locked()
            expired = [k for k, d in entries.items() if self._age_s(d) >= self.ttl_s]
            if expired:
                for k in expired:
                    del entries[k]
                self._write_locked(entries)
            return frozenset(entries)

    def _age_s(self, denial: QueueAdmissionDenial) -> float:
        return (datetime.now(UTC) - denial.observed_at).total_seconds()

    def list(self, *, include_expired: bool = False) -> tuple[QueueAdmissionDenial, ...]:
        """Return durable denials in stable identity order."""
        if not self.path.exists():
            return ()
        with _exclusive_file_lock(self.lock_path):
            values = list(self._load_locked().values())
        if not include_expired:
            values = [d for d in values if self._age_s(d) < self.ttl_s]
        return tuple(sorted(values, key=_denial_sort_key))

    def clear(self, key: QueueAdmissionDenialKey | None = None) -> int:
        """Clear an exact denial, or every locally cached denial when ``key`` is absent."""
        if not self.path.exists():
            return 0
        _ensure_private_dirs(self.root)
        with _exclusive_file_lock(self.lock_path):
            entries = self._load_locked()
            if key is None:
                removed = len(entries)
                entries.clear()
            else:
                removed = int(entries.pop(key, None) is not None)
            if removed:
                self._write_locked(entries)
            return removed

    def _load_locked(self) -> dict[QueueAdmissionDenialKey, QueueAdmissionDenial]:
        raw = _read_json_object(self.path)
        if raw.get("version") != 1 or not isinstance(values := raw.get("denials"), list):
            return {}
        return {
            denial.key: denial
            for value in values
            if is_json_object(value) and (denial := _denial_from_document(value)) is not None
        }

    def _write_locked(self, entries: dict[QueueAdmissionDenialKey, QueueAdmissionDenial]) -> None:
        denials: list[JsonValue] = [d.as_document() for d in sorted(entries.values(), key=_denial_sort_key)]
        _atomic_write(self.path, _dump_json({"denials": denials, "version": 1}), mode=0o600)


class AutoscaleConfigCache:
    """Compatibility facade over defaults and generated-fleet repositories."""

    def __init__(self, root: Path | str | None = None):
        self.root = Path(root or DEFAULT_AUTOSCALE_CACHE_ROOT).expanduser()
        self.configs_dir, self.defaults_path, self.index_path = (
            self.root / "configs",
            self.root / "defaults.yaml",
            self.root / "index.json",
        )
        self._generated = GeneratedAutoscaleCache(self.root)
        self._queue_admission_denials = QueueAdmissionDenialCache(self.root)
        self.store = self._generated.store
        self.preview = self._generated.preview
        self.list = self._generated.list
        self.invalidate_zone = self._generated.invalidate_zone
        self.get = self._generated.get
        self._active_denial_keys = self._queue_admission_denials.active_keys
        self.list_queue_admission_denials = self._queue_admission_denials.list
        self.clear_queue_admission_denials = self._queue_admission_denials.clear

    def load_defaults(self, path: Path | str | None = None) -> AutoscaleDefaults:
        return AutoscaleDefaultsRepository(path or self.defaults_path).load()

    def save_defaults(self, defaults: AutoscaleDefaults, path: Path | str | None = None) -> Path:
        target = Path(path or self.defaults_path).expanduser()
        if target == self.defaults_path:
            _chmod_private(self.root)
        return AutoscaleDefaultsRepository(target).save(defaults)

    def list_eligible(self) -> tuple[CachedAutoscaleConfig, ...]:
        blocked = frozenset(d.key for d in self._queue_admission_denials.list())
        return tuple(e for entry in self._generated.list() if (e := _eligible_cached_config(entry, blocked)) is not None)

    def record_queue_admission_denial(
        self,
        *,
        project: str,
        zone: str,
        accelerator_type: str,
        capacity_class: CapacityClass,
        observed_at: datetime | None = None,
    ) -> QueueAdmissionDenial:
        return self._queue_admission_denials.record(
            QueueAdmissionDenialKey(project, zone, accelerator_type, capacity_class), observed_at=observed_at
        )

    def blocks_queue_admission_denial(
        self, *, project: str, zone: str, accelerator_type: str, capacity_class: CapacityClass
    ) -> bool:
        return self._queue_admission_denials.blocks(
            QueueAdmissionDenialKey(project, zone, accelerator_type, capacity_class)
        )


def _merge_retained_pools(
    *,
    path: Path,
    generated: GeneratedZoneAutoscaleConfig,
    document: JsonObject,
    info: JsonObject,
    old_info: JsonValue,
    refresh_generations: tuple[str, ...],
    preserve_types: tuple[str, ...],
) -> JsonObject:
    previous, previous_document = _load_fleet_config_document(path)
    if previous is None or previous_document is None or previous.provider != generated.config.provider:
        return document
    previous_types = {n: p.accelerator_type for n, p in previous.pools.items() if isinstance(p, TpuNodeType)}
    doc_pools = _document_pools(document)
    retained = {
        n: pool
        for n, pool in _document_pools(previous_document).items()
        if n in previous_types
        and n not in doc_pools
        and (
            previous_types[n] in preserve_types
            or (refresh_generations and previous_types[n].partition("-")[0] not in refresh_generations)
        )
    }
    current_limits: dict[str, int] = {}
    for pool in doc_pools.values():
        group, limit = pool.get("quota_group"), pool.get("quota_limit")
        if isinstance(group, str) and isinstance(limit, int) and not isinstance(limit, bool):
            current_limits[group] = min(current_limits.get(group, limit), limit)
    retained = {
        n: (
            {**pool, "quota_limit": current_limits[g]}
            if isinstance(g := pool.get("quota_group"), str) and g in current_limits
            else pool
        )
        for n, pool in retained.items()
    }
    merged: JsonObject = {**document, "pools": {**retained, **doc_pools}}
    validate_generated_fleet(merged)
    info["pools"] = {n: {"max_workers": _pool_max_workers(p)} for n, p in _document_pools(merged).items()}
    retained_gens = {previous_types[n].partition("-")[0] for n in retained}
    old_quotas = old_info.get("generation_quotas") if isinstance(old_info, dict) else None
    new_quotas = info["generation_quotas"]
    if isinstance(old_quotas, list) and isinstance(new_quotas, list):
        new_gens = {q.get("generation") for q in new_quotas if isinstance(q, dict)}
        info["generation_quotas"] = new_quotas + [
            q
            for q in old_quotas
            if isinstance(q, dict) and q.get("generation") in retained_gens and q.get("generation") not in new_gens
        ]
    return merged


def _denial_sort_key(d: QueueAdmissionDenial) -> tuple[str, str, str, str]:
    k = d.key
    return k.project, k.zone, k.accelerator_type, k.capacity_class.value


def _denial_from_document(value: JsonObject) -> QueueAdmissionDenial | None:
    try:
        vals = [value[k] for k in ("project", "zone", "accelerator_type", "capacity_class", "observed_at")]
        if not all(isinstance(v, str) for v in vals):
            return None
        project, zone, accel, cap, obs = vals
        return QueueAdmissionDenial(
            key=QueueAdmissionDenialKey(project, zone, accel, CapacityClass(cap)),  # type: ignore[arg-type]
            observed_at=datetime.fromisoformat(obs),  # type: ignore[arg-type]
        )
    except (KeyError, ValueError):
        return None


def _eligible_cached_config(
    entry: CachedAutoscaleConfig, blocked_keys: frozenset[QueueAdmissionDenialKey]
) -> CachedAutoscaleConfig | None:
    eligible_pools = {n: p for n, p in entry.config.pools.items() if not _cached_pool_is_blocked(entry, p, blocked_keys)}
    if not eligible_pools:
        return None
    if len(eligible_pools) == len(entry.config.pools):
        return entry
    eligible_types = {p.accelerator_type for p in eligible_pools.values() if isinstance(p, TpuNodeType)}
    gen_counts: dict[str, int] = {}
    for accel in eligible_types:
        gen = accel.partition("-")[0]
        gen_counts[gen] = gen_counts.get(gen, 0) + 1
    quota = entry.quota if entry.quota is not None and entry.quota.accelerator_type in eligible_types else None
    return CachedAutoscaleConfig(
        path=entry.path,
        config=entry.config.model_copy(update={"pools": eligible_pools}),
        quota=quota,
        generated_at=entry.generated_at,
        public_max_workers=None,
        pool_max_workers=tuple((n, m) for n, m in entry.pool_max_workers if n in eligible_pools),
        generation_quotas=tuple(
            replace(q, shared=gen_counts[q.generation] > 1)
            for q in entry.generation_quotas
            if q.generation in gen_counts
        ),
    )


def _cached_pool_is_blocked(
    entry: CachedAutoscaleConfig, pool: NodeType, blocked_keys: frozenset[QueueAdmissionDenialKey]
) -> bool:
    config = entry.config
    if config.provider.type != "gcp" or not isinstance(pool, TpuNodeType):
        return False
    if (pool.capacity_class or config.capacity_class) is not CapacityClass.SPOT:
        return False
    gen = pool.accelerator_type.partition("-")[0]
    quota = next((q for q in entry.generation_quotas if q.generation == gen), None)
    if quota is None and entry.quota is not None and entry.quota.accelerator_type == pool.accelerator_type:
        quota = entry.quota
    if quota is not None and quota.quota_tpus is not None and quota.available_tpus is None:
        return True
    project = pool.provider_project or config.provider.project
    zone = pool.zone or config.provider.zone
    return (
        project is not None
        and zone is not None
        and QueueAdmissionDenialKey(project, zone, pool.accelerator_type, CapacityClass.SPOT) in blocked_keys
    )


def _load_fleet_config_document(path: Path) -> tuple[EyvanFleetConfig | None, JsonObject | None]:
    try:
        raw = yaml.load(path.read_text(encoding="utf-8"), Loader=_YAML_LOADER)
        return (validate_generated_fleet(raw), raw) if is_json_object(raw) else (None, None)
    except (OSError, ValueError, yaml.YAMLError):
        return None, None


def _metadata_for(generated: GeneratedAutoscale, *, generated_at: str, path: Path) -> JsonObject:
    doc_pools = _document_pools(generated.document)
    base: JsonObject = {
        "generated_at": generated_at,
        "path": path.name,
        "pools": {name: {"max_workers": _pool_max_workers(pool)} for name, pool in doc_pools.items()},
    }
    if isinstance(generated, GeneratedAutoscaleConfig):
        return {
            **base,
            "layout": "profile",
            "max_workers": _pool_max_workers(doc_pools[generated.profile.accelerator_type]),
            "quota": generated.quota.as_dict() if generated.quota is not None else None,
        }
    return {**base, "layout": "zone", "generation_quotas": [q.as_dict() for q in generated.generation_quotas]}


def _cached_from_generated(
    generated: GeneratedAutoscale, *, path: Path, generated_at: str | None
) -> CachedAutoscaleConfig:
    doc_pools = _document_pools(generated.document)
    pool_max = tuple(sorted((name, _pool_max_workers(pool)) for name, pool in doc_pools.items()))
    is_profile = isinstance(generated, GeneratedAutoscaleConfig)
    return CachedAutoscaleConfig(
        path=path,
        config=generated.config,
        quota=generated.quota if is_profile else None,
        generated_at=generated_at,
        public_max_workers=_pool_max_workers(doc_pools[generated.profile.accelerator_type]) if is_profile else None,
        pool_max_workers=pool_max,
        generation_quotas=(
            (() if generated.quota is None else (_as_generation_quota(generated.quota),))
            if is_profile
            else generated.generation_quotas
        ),
    )


def _atomic_write(path: Path, content: str, *, mode: int) -> None:
    """Atomically write an owner-only cache artifact."""
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, mode)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            descriptor = -1
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        os.chmod(path, mode)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        temporary.unlink(missing_ok=True)


@contextmanager
def _exclusive_file_lock(path: Path) -> tp.Iterator[None]:
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _document_pools(document: JsonObject) -> dict[str, JsonObject]:
    raw_pools = document.get("pools")
    if not isinstance(raw_pools, dict) or not all(isinstance(v, dict) for v in raw_pools.values()):
        raise AssertionError("generated autoscale document has invalid pools")
    return raw_pools  # type: ignore[return-value]


def _pool_max_workers(pool: JsonObject) -> int:
    if (val := _non_neg_int(pool.get("max_workers"))) is None:
        raise AssertionError("generated autoscale pool has an invalid max_workers value")
    return val


def _non_neg_int(value: JsonValue | None) -> int | None:
    return value if not isinstance(value, bool) and isinstance(value, int) and value >= 0 else None


def _parse_quota_fields(value: JsonObject) -> dict[str, tp.Any]:
    obs_raw = value.get("usage_observed_at")
    observed: datetime | None = None
    if obs_raw is not None:
        if not isinstance(obs_raw, str):
            raise ValueError("cache metadata timestamp must be a string")
        parsed = datetime.fromisoformat(obs_raw)
        if parsed.tzinfo is None:
            raise ValueError("cache metadata timestamp must be timezone-aware")
        observed = parsed.astimezone(UTC)
    return {
        "zone": value.get("zone"),
        "generation": value.get("generation"),
        "quota_tpus": value.get("quota_tpus"),
        "available_tpus": value.get("available_tpus"),
        "preemptible": True if value.get("preemptible") is None else value.get("preemptible"),
        "source_metric": value.get("source_metric"),
        "usage_observed_at": observed,
    }


def _quota_from_dict(value: JsonValue | None) -> QuotaSnapshot | None:
    if not is_json_object(value):
        return None
    try:
        return QuotaSnapshot(accelerator_type=value.get("accelerator_type"), **_parse_quota_fields(value))  # type: ignore[arg-type]
    except ValueError:
        return None


def _generation_quotas_from_dict(value: JsonValue | None) -> tuple[GenerationQuotaSnapshot, ...]:
    if not isinstance(value, list):
        return ()
    snapshots: list[GenerationQuotaSnapshot] = []
    for item in value:
        if not is_json_object(item):
            continue
        try:
            shared = False if item.get("shared") is None else item.get("shared")
            snapshots.append(GenerationQuotaSnapshot(shared=shared, **_parse_quota_fields(item)))  # type: ignore[arg-type]
        except ValueError:
            continue
    return tuple(sorted(snapshots, key=lambda q: q.generation))


def _cache_zone_key(entry: CachedAutoscaleConfig) -> tuple[str | None, str | None]:
    return entry.config.provider.project, entry.config.provider.zone


def _public_worker_bounds_from_document(value: JsonObject) -> dict[str, int]:
    pools = value.get("pools")
    if not isinstance(pools, dict):
        return {}
    return {
        name: val
        for name, pool in pools.items()
        if isinstance(pool, dict) and (val := _non_neg_int(pool.get("max_workers"))) is not None
    }


__all__ = (
    "AutoscaleConfigCache",
    "AutoscaleDefaultsRepository",
    "GeneratedAutoscaleCache",
    "QueueAdmissionDenialCache",
)
