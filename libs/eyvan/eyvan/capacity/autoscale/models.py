# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Typed inputs, outputs, and stable document contracts for autoscale."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from eyvan._internal.compat import UTC, StrEnum
from eyvan._internal.json_types import JsonObject, JsonValue
from eyvan.capacity.fleet_config import EyvanFleetConfig, validate_fleet_name
from eyvan.capacity.providers._common import validate_quota_bounds
from eyvan.capacity.providers.gcp.tpu_types import TpuAcceleratorType, parse_tpu_accelerator_type
from eyvan.records import CapacityClass

_ZONE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?-[a-z][a-z0-9]*$")
_GCP_PROJECT_ID = re.compile(r"^[a-z][a-z0-9-]{4,28}[a-z0-9]$")

DEFAULT_AUTOSCALE_CACHE_ROOT = Path("~/.eyvan/autoscale")
DEFAULT_AUTOSCALE_DEFAULTS_PATH = DEFAULT_AUTOSCALE_CACHE_ROOT / "defaults.yaml"

_DEFAULTS_ALLOWED_KEYS = frozenset(
    {
        "version",
        "project",
        # Legacy Eyvan 0.1 fields accepted on load and omitted when saving.
        "agent_endpoint",
        "worker_service_account",
        "fleet_prefix",
        "bootstrap_egress",
        "min_workers",
        "max_workers",
        "runtime_python",
        "runtime_init_commands",
        "runtime_container_image",
    }
)


class AutoscaleSkipReason(StrEnum):
    """Canonical reasons why a discovered TPU type is not emitted as a pool."""

    COMPUTE_BACKED_TPU_VM = "compute-backed TPU VM is excluded from queued-resource autoscale"
    CACHED_QUEUE_ADMISSION_DENIAL = "a previous GCP queue-admission denial blocks this exact Spot worker"
    DOCUMENTED_UNSUPPORTED_TPU_ZONE = "Google documents this TPU generation as unsupported in this zone"
    UNSUPPORTED_ACCELERATOR_TYPE = "Eyvan cannot derive a typed queued-resource worker shape"
    LIVE_SPOT_QUOTA_USAGE_UNAVAILABLE = "current Spot quota usage is unavailable"
    SHARED_SPOT_QUOTA_TOO_SMALL = "available shared Spot quota cannot fit one complete worker"
    ZONE_CONFIGURATION_INVALID = "selected TPU types cannot form a valid autoscale zone configuration"


def autoscale_fleet_name(fleet_prefix: str, *parts: str) -> str:
    """Return a stable fleet name from user-facing autoscale components."""
    base = "-".join((fleet_prefix, *parts)).lower().replace("_", "-")
    if len(base) <= 63:
        candidate = base
    else:
        suffix = f"-{hashlib.sha256(base.encode()).hexdigest()[:8]}"
        candidate = f"{base[: 63 - len(suffix)].rstrip('-')}{suffix}"
    return validate_fleet_name(candidate)


def _is_int(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, int)


def _trimmed(value: object, field: str, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{field} must be a non-empty trimmed string{' when set' if optional else ''}")
    return value


def _require_trimmed(value: object, field: str) -> str:
    result = _trimmed(value, field)
    assert result is not None
    return result


def _require_zone(zone: object) -> None:
    if not isinstance(zone, str) or not _ZONE.fullmatch(zone):
        raise ValueError(f"invalid GCP zone {zone!r}")


def _require_worker_bound(value: object, field: str, *, maximum: int | None = None) -> int:
    if not _is_int(value) or value < 0 or (maximum is not None and value > maximum):  # type: ignore[operator]
        if maximum is not None:
            raise ValueError(f"{field} must be an integer from 0 through {maximum}")
        raise ValueError(f"{field} must be a non-negative integer")
    assert isinstance(value, int)
    return value


def validate_gcp_project_id(value: str) -> str:
    """Validate one GCP project ID and reject resource URIs early."""
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError("GCP project must be a non-empty trimmed project ID")
    if value.startswith("gs://"):
        raise ValueError(f"GCP project must be a project ID such as 'example-project-1', not bucket URI {value!r}")
    if _GCP_PROJECT_ID.fullmatch(value) is None:
        raise ValueError("GCP project must be a 6-30 character lowercase project ID")
    return value


@dataclass(frozen=True, slots=True)
class QueueAdmissionDenialKey:
    """Exact GCP Spot TPU identity blocked by a prior queue-admission denial."""

    project: str
    zone: str
    accelerator_type: str
    capacity_class: CapacityClass

    def __post_init__(self) -> None:
        validate_gcp_project_id(self.project)
        _require_zone(self.zone)
        if parse_tpu_accelerator_type(self.accelerator_type) is None:
            raise ValueError(f"invalid GCP TPU accelerator type {self.accelerator_type!r}")
        if not isinstance(self.capacity_class, CapacityClass):
            raise ValueError("capacity_class must be a CapacityClass")
        if self.capacity_class is not CapacityClass.SPOT:
            raise ValueError("queue-admission denial caching supports only Spot TPU workers")

    def as_document(self) -> JsonObject:
        """Return the stable owner-only cache identity document."""
        return {
            "accelerator_type": self.accelerator_type,
            "capacity_class": self.capacity_class.value,
            "project": self.project,
            "zone": self.zone,
        }


@dataclass(frozen=True, slots=True)
class QueueAdmissionDenial:
    """One durable local record of a rejected GCP Spot TPU queue request."""

    key: QueueAdmissionDenialKey
    observed_at: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.key, QueueAdmissionDenialKey):
            raise ValueError("key must be a QueueAdmissionDenialKey")
        if not isinstance(self.observed_at, datetime) or self.observed_at.tzinfo is None:
            raise ValueError("observed_at must be a timezone-aware datetime")
        object.__setattr__(self, "observed_at", self.observed_at.astimezone(UTC))

    def as_document(self) -> JsonObject:
        """Return the stable owner-only cache record document."""
        return {**self.key.as_document(), "observed_at": self.observed_at.isoformat()}


@dataclass(frozen=True, slots=True)
class AutoscaleDefaults:
    """YAML-backed operator defaults used to generate complete TPU fleet files."""

    project: str | None = None
    fleet_prefix: str = "eyvan"
    bootstrap_egress: str = "public-internet"
    runtime_python: str | None = None
    runtime_init_commands: tuple[str, ...] = ()
    runtime_container_image: str | None = None
    min_workers: int = 0
    max_workers: int = 0

    def __post_init__(self) -> None:
        for field, optional in (
            ("project", True),
            ("fleet_prefix", False),
            ("bootstrap_egress", False),
            ("runtime_python", True),
            ("runtime_container_image", True),
        ):
            object.__setattr__(self, field, _trimmed(getattr(self, field), field, optional=optional))
        _require_worker_bound(self.min_workers, "min_workers", maximum=10_000)
        _require_worker_bound(self.max_workers, "max_workers", maximum=10_000)
        if self.max_workers and self.min_workers > self.max_workers:
            raise ValueError("max_workers must be zero or at least min_workers")

    @property
    def missing_required_fields(self) -> tuple[str, ...]:
        """Return identity fields that must be present before generation."""
        return ("project",) if self.project is None else ()

    @property
    def complete(self) -> bool:
        """Return whether this profile can generate a fleet without prompting."""
        return self.project is not None

    def validate_for_generation(self) -> None:
        """Validate complete user-owned values before contacting a provider."""
        if self.project is None:
            raise ValueError(f"autoscale defaults is missing {', '.join(self.missing_required_fields)}")
        validate_gcp_project_id(self.project)

    def as_document(self) -> JsonObject:
        """Return the stable, human-editable defaults YAML document."""
        doc: JsonObject = {
            "version": 1,
            "project": self.project,
            "fleet_prefix": self.fleet_prefix,
            "bootstrap_egress": self.bootstrap_egress,
            "min_workers": self.min_workers,
            "max_workers": self.max_workers,
        }
        if self.runtime_python is not None:
            doc["runtime_python"] = self.runtime_python
        if self.runtime_init_commands:
            doc["runtime_init_commands"] = list(self.runtime_init_commands)
        if self.runtime_container_image is not None:
            doc["runtime_container_image"] = self.runtime_container_image
        return doc

    @classmethod
    def from_document(cls, value: JsonObject) -> AutoscaleDefaults:
        """Parse one strict defaults YAML mapping."""
        if not isinstance(value, dict):
            raise ValueError("autoscale defaults YAML must be a mapping")
        unknown = sorted(set(value) - _DEFAULTS_ALLOWED_KEYS)
        if unknown:
            raise ValueError(f"unknown autoscale defaults field {unknown[0]!r}")
        version = value.get("version", 1)
        if not _is_int(version) or version != 1:
            raise ValueError("autoscale defaults version must be 1")
        raw_commands = value.get("runtime_init_commands", [])
        if not isinstance(raw_commands, list) or any(not isinstance(item, str) for item in raw_commands):
            raise ValueError("runtime_init_commands must be a list of shell strings")
        return cls(
            project=value.get("project"),  # type: ignore[arg-type]
            fleet_prefix=value.get("fleet_prefix", "eyvan"),  # type: ignore[arg-type]
            bootstrap_egress=value.get("bootstrap_egress", "public-internet"),  # type: ignore[arg-type]
            min_workers=value.get("min_workers", 0),  # type: ignore[arg-type]
            max_workers=value.get("max_workers", 0),  # type: ignore[arg-type]
            runtime_python=value.get("runtime_python"),  # type: ignore[arg-type]
            runtime_init_commands=tuple(raw_commands),
            runtime_container_image=value.get("runtime_container_image"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class TpuProfile:
    """One complete TPU worker shape with all host admission resources."""

    accelerator_type: str
    cpu: int
    memory_gib: float
    tpu: int

    def _parsed(self) -> TpuAcceleratorType:
        parsed = parse_tpu_accelerator_type(self.accelerator_type)
        if parsed is None:
            raise ValueError(f"unsupported TPU accelerator type {self.accelerator_type!r}")
        return parsed

    def __post_init__(self) -> None:
        self._parsed()
        if not _is_int(self.cpu) or self.cpu <= 0:
            raise ValueError("cpu must be a positive integer")
        if (
            isinstance(self.memory_gib, bool)
            or not isinstance(self.memory_gib, int | float)
            or not math.isfinite(self.memory_gib)
            or self.memory_gib <= 0
        ):
            raise ValueError("memory_gib must be a positive number")
        if not _is_int(self.tpu) or self.tpu <= 0:
            raise ValueError("tpu must be a positive integer")

    @property
    def generation(self) -> str:
        """Return the accelerator family used by generation filters."""
        return self._parsed().generation

    @property
    def quota_tpus_per_worker(self) -> int:
        """Return the Cloud TPU quota units consumed by one worker allocation."""
        return self._parsed().size


def _validate_quota(obj: QuotaSnapshot | GenerationQuotaSnapshot) -> None:
    _require_zone(obj.zone)
    _require_trimmed(obj.generation, "generation")
    validate_quota_bounds(obj.quota_tpus, obj.available_tpus, obj.usage_observed_at)
    if not isinstance(obj.preemptible, bool):
        raise ValueError("preemptible must be a boolean")
    if obj.source_metric is not None:
        _trimmed(obj.source_metric, "source_metric", optional=True)


def _quota_dict(obj: QuotaSnapshot | GenerationQuotaSnapshot, **extra: JsonValue) -> JsonObject:
    doc: JsonObject = {
        "available_tpus": obj.available_tpus,
        "generation": obj.generation,
        "preemptible": obj.preemptible,
        "quota_tpus": obj.quota_tpus,
        "source_metric": obj.source_metric,
        "zone": obj.zone,
        **extra,
    }
    if obj.usage_observed_at is not None:
        doc["usage_observed_at"] = obj.usage_observed_at.isoformat()
    return doc


def _validate_request(req: AutoscaleRequest | AutoscaleZoneRequest) -> None:
    validate_gcp_project_id(req.project)
    _require_trimmed(req.fleet_prefix, "fleet_prefix")
    _require_trimmed(req.bootstrap_egress, "bootstrap_egress")
    _require_zone(req.zone)
    _require_worker_bound(req.min_workers, "min_workers")
    _require_worker_bound(req.max_workers, "max_workers")


@dataclass(frozen=True, slots=True)
class QuotaSnapshot:
    """One read-only provider quota observation for a TPU shape in one zone."""

    zone: str
    accelerator_type: str
    generation: str
    quota_tpus: int | None
    preemptible: bool = True
    source_metric: str | None = None
    available_tpus: int | None = None
    usage_observed_at: datetime | None = None

    def __post_init__(self) -> None:
        _require_trimmed(self.accelerator_type, "accelerator_type")
        _validate_quota(self)
        parsed = parse_tpu_accelerator_type(self.accelerator_type)
        if parsed is not None and self.generation != parsed.generation:
            raise ValueError("generation must match accelerator_type")

    def as_dict(self) -> JsonObject:
        """Return a JSON-safe representation for cache metadata and the CLI."""
        return _quota_dict(self, accelerator_type=self.accelerator_type)


@dataclass(frozen=True, slots=True)
class GenerationQuotaSnapshot:
    """A live Spot TPU quota balance shared by types in one generation/zone."""

    zone: str
    generation: str
    quota_tpus: int | None
    preemptible: bool = True
    source_metric: str | None = None
    shared: bool = False
    available_tpus: int | None = None
    usage_observed_at: datetime | None = None

    def __post_init__(self) -> None:
        _validate_quota(self)
        if not isinstance(self.shared, bool):
            raise ValueError("shared must be a boolean")

    def as_dict(self) -> JsonObject:
        """Return cache and CLI provenance without attributing it to one type."""
        return _quota_dict(self, shared=self.shared)


@dataclass(frozen=True, slots=True)
class AutoscaleRequest:
    """Operator inputs shared by generated single-zone fleet configurations."""

    project: str
    zone: str
    profile: TpuProfile
    fleet_prefix: str = "eyvan"
    min_workers: int = 0
    max_workers: int = 0
    bootstrap_egress: str = "public-internet"
    runtime_python: str | None = None
    runtime_init_commands: tuple[str, ...] = ()
    runtime_container_image: str | None = None

    def __post_init__(self) -> None:
        _validate_request(self)

    @property
    def fleet_name(self) -> str:
        """Return a deterministic valid fleet name for this zone/profile pair."""
        return autoscale_fleet_name(self.fleet_prefix, self.profile.accelerator_type, self.zone)


@dataclass(frozen=True, slots=True)
class AutoscaleZoneRequest:
    """Operator inputs for one zone fleet containing every selected TPU pool."""

    project: str
    zone: str
    profiles: tuple[TpuProfile, ...]
    fleet_prefix: str = "eyvan"
    min_workers: int = 0
    max_workers: int = 0
    bootstrap_egress: str = "public-internet"
    runtime_python: str | None = None
    runtime_init_commands: tuple[str, ...] = ()
    runtime_container_image: str | None = None

    def __post_init__(self) -> None:
        _validate_request(self)
        profiles = tuple(self.profiles)
        if not profiles:
            raise ValueError("a zone autoscale fleet requires at least one TPU profile")
        if not all(isinstance(p, TpuProfile) for p in profiles):
            raise ValueError("profiles must contain TpuProfile values")
        profiles = tuple(sorted(profiles, key=lambda p: p.accelerator_type))
        if len({p.accelerator_type for p in profiles}) != len(profiles):
            raise ValueError("a zone autoscale fleet cannot contain the same accelerator type twice")
        object.__setattr__(self, "profiles", profiles)

    @property
    def fleet_name(self) -> str:
        """Return the stable single fleet name for this GCP zone."""
        return autoscale_fleet_name(self.fleet_prefix, self.zone)


@dataclass(frozen=True, slots=True)
class _GeneratedBase:
    config: EyvanFleetConfig
    document: JsonObject

    @property
    def fleet_name(self) -> str:
        """Return the generated fleet name."""
        return self.config.name


@dataclass(frozen=True, slots=True)
class GeneratedAutoscaleConfig(_GeneratedBase):
    """A validated public YAML document plus its provenance."""

    profile: TpuProfile
    quota: QuotaSnapshot | None = None


@dataclass(frozen=True, slots=True)
class GeneratedZoneAutoscaleConfig(_GeneratedBase):
    """One zone fleet plus its typed pool and generation-quota provenance."""

    profiles: tuple[TpuProfile, ...]
    generation_quotas: tuple[GenerationQuotaSnapshot, ...] = ()


@dataclass(frozen=True, slots=True)
class CachedAutoscaleConfig:
    """One generated config persisted below the Eyvan autoscale cache."""

    path: Path
    config: EyvanFleetConfig
    quota: QuotaSnapshot | None
    generated_at: str | None
    public_max_workers: int | None = None
    pool_max_workers: tuple[tuple[str, int], ...] = ()
    generation_quotas: tuple[GenerationQuotaSnapshot, ...] = ()

    def _pool_limit(self, pool_name: str, known: dict[str, int], fallback: int) -> int:
        limit = known.get(pool_name)
        if limit is None and len(self.config.pools) == 1:
            limit = self.public_max_workers
        return fallback if limit is None else limit

    @property
    def worker_limits(self) -> tuple[int, ...]:
        """Return public worker ceilings in the same stable order as pool views."""
        known = dict(self.pool_max_workers)
        return tuple(self._pool_limit(n, known, p.max_cells) for n, p in sorted(self.config.pools.items()))

    def as_dict(self) -> JsonObject:
        """Return concise JSON-safe details for a terminal selector."""
        known = dict(self.pool_max_workers)
        pools: list[JsonValue] = [
            {
                "accelerator_type": p.accelerator_type,
                "capacity_class": (p.capacity_class or self.config.capacity_class).value,
                "max_workers": self._pool_limit(n, known, p.max_cells),
                "min_workers": p.min_cells,
                "zone": p.zone or self.config.provider.zone,
            }
            for n, p in sorted(self.config.pools.items())
        ]
        payload: JsonObject = {
            "fleet": self.config.name,
            "generated_at": self.generated_at,
            "generation_quotas": [q.as_dict() for q in self.generation_quotas],
            "path": str(self.path),
            "pools": pools,
            "zone": self.config.provider.zone,
        }
        if self.quota is not None:
            payload["quota"] = self.quota.as_dict()
        return payload


@dataclass(frozen=True, slots=True)
class AutoscaleGenerationRequest:
    """Typed input for discovery-backed zone fleet generation."""

    defaults: AutoscaleDefaults
    zones: tuple[str, ...] = ()
    generations: tuple[str, ...] = ()
    persist: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.defaults, AutoscaleDefaults):
            raise ValueError("defaults must be an AutoscaleDefaults value")
        if not isinstance(self.persist, bool):
            raise ValueError("persist must be a boolean")


@dataclass(frozen=True, slots=True)
class SkippedAutoscaleCandidate:
    """One concise group of candidates omitted by autoscale generation."""

    reason: AutoscaleSkipReason
    scope: Literal["generation", "zone"]
    zone: str
    generation: str | None = None
    generations: tuple[str, ...] = ()
    type_count: int = 0
    detail: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.reason, AutoscaleSkipReason):
            raise ValueError("reason must be an AutoscaleSkipReason")
        if self.scope not in {"generation", "zone"}:
            raise ValueError("scope must be 'generation' or 'zone'")
        _require_zone(self.zone)
        if not _is_int(self.type_count) or self.type_count <= 0:
            raise ValueError("type_count must be a positive integer")
        _trimmed(self.detail, "detail", optional=True)
        if self.scope == "generation":
            if self.generation is None or self.generations:
                raise ValueError("generation skips require only generation")
            _require_trimmed(self.generation, "generation")
        elif self.generation is not None or not self.generations:
            raise ValueError("zone skips require generations")
        elif any(not g.strip() or g != g.strip() for g in self.generations):
            raise ValueError("generations must contain non-empty trimmed strings")

    def as_dict(self) -> JsonObject:
        """Return one bounded machine-readable omission diagnostic."""
        payload: JsonObject = {
            "reason": self.reason.value,
            "scope": self.scope,
            "type_count": self.type_count,
            "zone": self.zone,
        }
        if self.scope == "generation":
            assert self.generation is not None
            payload["generation"] = self.generation
        else:
            payload["generations"] = list(self.generations)
        if self.detail is not None:
            payload["detail"] = self.detail
        return payload


__all__ = (
    "DEFAULT_AUTOSCALE_CACHE_ROOT",
    "DEFAULT_AUTOSCALE_DEFAULTS_PATH",
    "AutoscaleDefaults",
    "AutoscaleGenerationRequest",
    "AutoscaleRequest",
    "AutoscaleSkipReason",
    "AutoscaleZoneRequest",
    "CachedAutoscaleConfig",
    "GeneratedAutoscaleConfig",
    "GeneratedZoneAutoscaleConfig",
    "GenerationQuotaSnapshot",
    "QueueAdmissionDenial",
    "QueueAdmissionDenialKey",
    "QuotaSnapshot",
    "SkippedAutoscaleCandidate",
    "TpuProfile",
    "autoscale_fleet_name",
    "validate_gcp_project_id",
)
