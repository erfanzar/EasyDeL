# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Authoritative catalog of known accelerator hardware shapes and write-boundary rules."""

from __future__ import annotations

import math
import typing as tp
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

import yaml

SUPPORTED_CATALOG_VERSION = 3
CATALOG_PATH = Path(__file__).resolve().parent / "data" / "accelerator_shapes.yaml"
SUPPORTED_KINDS: tp.Final = frozenset({"gpu", "tpu"})
_COMPUTE_BACKENDS: tp.Final = frozenset({"compute", "gcp", "gcp-compute"})
_GCP_BACKENDS: tp.Final = frozenset({"gcp", "gcp-tpu", "gcp-attach", "tpu", "gcp-compute", "compute"})
_GCP_TPU_BACKENDS: tp.Final = frozenset({"gcp-tpu", "gcp-attach", "tpu"})
_T = tp.TypeVar("_T")


class HardwareCatalogError(ValueError):
    """Raised when the catalog cannot be loaded or does not describe itself."""


def _pos_int(val: object) -> bool:
    return not isinstance(val, bool) and isinstance(val, int) and val > 0


def _trimmed(val: object) -> bool:
    return isinstance(val, str) and bool(val.strip()) and val == val.strip()


@dataclass(frozen=True, slots=True)
class AcceleratorShape:
    """Dimensions of one accelerator type."""

    accelerator_type: str
    kind: str
    generation: str
    chips: int
    quota_units: int
    host_cpu: int
    host_memory_gib: float
    capacity_backend: str
    multislice_capable: bool
    source_url: str
    source_version: str
    hosts: int | None = None
    chips_per_host: int | None = None
    machine_type: str | None = None
    tpu_type: str | None = None
    image_family: str | None = None
    image_project: str | None = None
    gpu_model: str | None = None

    def __post_init__(self) -> None:
        t = self.accelerator_type
        if self.kind not in SUPPORTED_KINDS:
            raise HardwareCatalogError(f"{t}: kind {self.kind!r} is not one of {', '.join(sorted(SUPPORTED_KINDS))}")
        if self.chips <= 0 or self.quota_units <= 0:
            raise HardwareCatalogError(f"{t}: chips and quota_units must be positive")
        if not _pos_int(self.host_cpu):
            raise HardwareCatalogError(f"{t}: host_cpu must be a positive integer")
        if (
            isinstance(self.host_memory_gib, bool)
            or not isinstance(self.host_memory_gib, int | float)
            or not math.isfinite(self.host_memory_gib)
            or self.host_memory_gib <= 0
        ):
            raise HardwareCatalogError(f"{t}: host_memory_gib must be a positive finite number")
        src = urlparse(self.source_url) if isinstance(self.source_url, str) else None
        if src is None or src.scheme != "https" or not src.netloc:
            raise HardwareCatalogError(f"{t}: source_url must be an absolute HTTPS URL")
        if not _trimmed(self.source_version):
            raise HardwareCatalogError(f"{t}: source_version must be a non-empty trimmed string")
        if (self.hosts is None) != (self.chips_per_host is None):
            raise HardwareCatalogError(f"{t}: hosts and chips_per_host are recorded together or not at all")
        if self.hosts is not None and self.chips_per_host is not None and self.chips != self.hosts * self.chips_per_host:
            raise HardwareCatalogError(
                f"{t}: {self.chips} chips is not {self.hosts} hosts x {self.chips_per_host} chips per host"
            )
        if self.kind == "gpu":
            self._validate_gpu_host()
        else:
            if self.gpu_model is not None:
                raise HardwareCatalogError(f"{t}: a TPU shape cannot name a gpu_model")
            from eyvan.capacity.providers.gcp.tpu_types import parse_tpu_accelerator_type

            if (parsed := parse_tpu_accelerator_type(t)) is None:
                raise HardwareCatalogError(f"{t}: not a valid Cloud TPU accelerator type")
            if parsed.size != self.quota_units:
                raise HardwareCatalogError(
                    f"{t}: declares {self.quota_units} quota units but its name says {parsed.size}"
                )
            if parsed.generation != self.generation:
                raise HardwareCatalogError(
                    f"{t}: declares generation {self.generation!r} but its name says {parsed.generation!r}"
                )

    def _validate_gpu_host(self) -> None:
        t = self.accelerator_type
        if self.hosts is None or self.chips_per_host is None:
            raise HardwareCatalogError(f"{t}: a GPU shape must record hosts and chips_per_host")
        if self.hosts != 1:
            raise HardwareCatalogError(f"{t}: a GPU shape describes one VM host, not {self.hosts}")
        if self.quota_units != self.chips:
            raise HardwareCatalogError(
                f"{t}: a GPU shape bills one quota unit per device, "
                f"so {self.quota_units} quota units cannot describe {self.chips} devices"
            )
        if self.multislice_capable:
            raise HardwareCatalogError(f"{t}: multislice is a Cloud TPU concept, not a GPU one")
        if self.capacity_backend.strip().lower().replace("_", "-") not in _COMPUTE_BACKENDS:
            raise HardwareCatalogError(
                f"{t}: a GPU shape is provisioned as a VM, so capacity_backend {self.capacity_backend!r} cannot serve it"
            )
        for fn in ("gpu_model", "machine_type"):
            if not _trimmed(getattr(self, fn)):
                raise HardwareCatalogError(f"{t}: a GPU shape must name a non-empty trimmed {fn}")
        if self.tpu_type is not None:
            raise HardwareCatalogError(f"{t}: a GPU shape cannot name a tpu_type")

    @property
    def schedulable_tpu(self) -> int:
        return self.chips if self.kind == "tpu" else 0

    @property
    def schedulable_gpu(self) -> int:
        return self.chips if self.kind == "gpu" else 0

    @property
    def devices_per_host(self) -> int | None:
        return self.chips_per_host


@dataclass(frozen=True, slots=True)
class GenerationRule:
    """Multi-host slice derivation rule for one TPU generation."""

    generation: str
    kind: str
    quota_units_per_chip: int
    min_chips: int
    chips_per_host: int
    host_cpu: int
    host_memory_gib: float
    capacity_backend: str
    source_url: str
    source_version: str
    machine_type: str | None = None
    establishes_hosts: bool = False

    def __post_init__(self) -> None:
        g = self.generation
        if self.kind != "tpu":
            raise HardwareCatalogError(f"{g}: generation rules describe TPU slices only")
        for name in ("quota_units_per_chip", "min_chips", "chips_per_host", "host_cpu"):
            if not _pos_int(getattr(self, name)):
                raise HardwareCatalogError(f"{g}: {name} must be a positive integer")
        if not isinstance(self.host_memory_gib, (int, float)) or self.host_memory_gib <= 0:
            raise HardwareCatalogError(f"{g}: host_memory_gib must be positive")
        if self.min_chips < self.chips_per_host:
            raise HardwareCatalogError(
                f"{g}: min_chips {self.min_chips} is below one host's {self.chips_per_host} chips"
            )
        if self.min_chips % self.chips_per_host:
            raise HardwareCatalogError(f"{g}: min_chips must be whole hosts")
        for name in ("source_url", "source_version"):
            if not isinstance(v := getattr(self, name), str) or not v.strip():
                raise HardwareCatalogError(f"{g}: a generation rule must name a {name}")

    def derive(self, accelerator_type: str, quota_units: int) -> AcceleratorShape | None:
        if quota_units % self.quota_units_per_chip:
            return None
        chips = quota_units // self.quota_units_per_chip
        if chips < self.min_chips or chips % self.chips_per_host:
            return None
        return AcceleratorShape(
            accelerator_type,
            self.kind,
            self.generation,
            chips,
            quota_units,
            self.host_cpu,
            self.host_memory_gib,
            self.capacity_backend,
            True,
            self.source_url,
            self.source_version,
            hosts=chips // self.chips_per_host if self.establishes_hosts else None,
            chips_per_host=self.chips_per_host if self.establishes_hosts else None,
            machine_type=self.machine_type,
        )


@dataclass(frozen=True, slots=True)
class HardwareCatalog:
    """Indexed catalog of explicit shapes and generation derivation rules."""

    catalog_version: int
    revision: str
    shapes: tuple[AcceleratorShape, ...]
    generation_rules: tuple[GenerationRule, ...] = ()
    _by_type: dict[str, AcceleratorShape] = field(init=False, repr=False, compare=False)
    _by_gen: dict[str, GenerationRule] = field(init=False, repr=False, compare=False)
    _derived_cache: dict[str, AcceleratorShape | None] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_by_type", {s.accelerator_type: s for s in self.shapes})
        object.__setattr__(self, "_by_gen", {r.generation: r for r in self.generation_rules})
        object.__setattr__(self, "_derived_cache", {})

    def get(self, accelerator_type: str) -> AcceleratorShape | None:
        normalized = accelerator_type.strip().lower()
        if (explicit := self._by_type.get(normalized)) is not None:
            return explicit
        if normalized in self._derived_cache:
            return self._derived_cache[normalized]
        from eyvan.capacity.providers.gcp.tpu_types import parse_tpu_accelerator_type

        parsed = parse_tpu_accelerator_type(normalized)
        rule = None if parsed is None else self._by_gen.get(parsed.generation)
        derived = None if (parsed is None or rule is None) else rule.derive(normalized, parsed.size)
        if len(self._derived_cache) < 512:
            self._derived_cache[normalized] = derived
        return derived

    def require(self, accelerator_type: str) -> AcceleratorShape:
        if (shape := self.get(accelerator_type)) is not None:
            return shape
        raise HardwareCatalogError(
            f"accelerator type {accelerator_type!r} is not in hardware catalog revision {self.revision}; "
            f"known types: {', '.join(sorted(self._by_type))}"
        )

    @property
    def accelerator_types(self) -> tuple[str, ...]:
        return tuple(self._by_type)


def _parse_entries(raw: object, cls: type[_T], key_attr: str, label: str) -> tuple[_T, ...]:
    if not isinstance(raw, list):
        raise HardwareCatalogError(f"hardware catalog {label}s must be a list")
    items: list[_T] = []
    seen: set[str] = set()
    for entry in raw:
        if not isinstance(entry, dict):
            raise HardwareCatalogError(f"every hardware catalog {label} must be a mapping")
        try:
            obj = cls(**entry)
        except TypeError as exc:
            raise HardwareCatalogError(f"hardware catalog {label} {entry.get(key_attr)!r}: {exc}") from exc
        if (key := getattr(obj, key_attr)) in seen:
            raise HardwareCatalogError(f"hardware catalog declares {key!r} more than once")
        seen.add(key)
        items.append(obj)
    return tuple(items)


def _load(path: Path) -> HardwareCatalog:
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise HardwareCatalogError(f"could not read the hardware catalog at {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise HardwareCatalogError(f"hardware catalog at {path} is not valid YAML: {exc}") from exc
    if not isinstance(document, dict):
        raise HardwareCatalogError(f"hardware catalog at {path} must be a mapping")
    if (version := document.get("catalog_version")) != SUPPORTED_CATALOG_VERSION:
        raise HardwareCatalogError(
            f"hardware catalog declares schema version {version!r}; this build understands {SUPPORTED_CATALOG_VERSION}"
        )
    if not isinstance(revision := document.get("revision"), str) or not revision.strip():
        raise HardwareCatalogError("hardware catalog must declare a non-empty revision")
    if not isinstance(document.get("shapes"), list) or not document["shapes"]:
        raise HardwareCatalogError("hardware catalog must declare at least one shape")
    return HardwareCatalog(
        version,
        revision.strip(),
        _parse_entries(document["shapes"], AcceleratorShape, "accelerator_type", "shape"),
        _parse_entries(document.get("generation_rules", []), GenerationRule, "generation", "generation rule"),
    )


@lru_cache(maxsize=1)
def hardware_catalog() -> HardwareCatalog:
    return _load(CATALOG_PATH)


def load_hardware_catalog(path: str | Path) -> HardwareCatalog:
    return _load(Path(path))


def shape_for(accelerator_type: str) -> AcceleratorShape | None:
    return hardware_catalog().get(accelerator_type)


class _AdmissionResourceVector(tp.Protocol):
    cpu: float
    memory_gib: float
    gpu: int
    tpu: int


def validate_accelerator_write_boundary(
    *,
    provider: str,
    capacity_backend: str | None,
    accelerator_type: str | None,
    capacity: _AdmissionResourceVector,
    allocatable: _AdmissionResourceVector,
    boundary: str,
) -> None:
    """Validate accelerator identity and admission resources before persistence."""
    norm_provider = provider.strip().lower()
    norm_backend = (capacity_backend or "").strip().lower().replace("_", "-")
    norm_type = accelerator_type.strip().lower() if accelerator_type is not None else None
    if norm_backend in _GCP_BACKENDS and norm_provider != "gcp":
        raise ValueError(f"{boundary} capacity_backend {capacity_backend!r} requires provider 'gcp', not {provider!r}")
    type_declares = norm_type not in {None, "cpu"}
    if not (
        type_declares
        or norm_backend in _GCP_TPU_BACKENDS
        or capacity.gpu > 0
        or capacity.tpu > 0
        or allocatable.gpu > 0
        or allocatable.tpu > 0
    ):
        return
    if not type_declares or norm_type is None:
        raise ValueError(f"{boundary} accelerator resources require a non-CPU accelerator_type")

    shape = shape_for(norm_type) if norm_provider == "gcp" else None
    cap_kinds = {k for k in ("gpu", "tpu") if getattr(capacity, k) > 0}
    alloc_kinds = {k for k in ("gpu", "tpu") if getattr(allocatable, k) > 0}
    complete = (
        capacity.cpu > 0
        and capacity.memory_gib > 0
        and allocatable.cpu > 0
        and allocatable.memory_gib > 0
        and len(cap_kinds) == 1
        and alloc_kinds == cap_kinds
    )
    if norm_provider == "gcp" and shape is None and not complete:
        raise ValueError(
            f"{boundary} unknown GCP accelerator shape {accelerator_type!r} requires complete manual capacity and "
            "allocatable vectors with positive cpu, memory_gib, and the same one of gpu or tpu"
        )
    for name, res in (("capacity", capacity), ("allocatable", allocatable)):
        if res.cpu <= 0 or res.memory_gib <= 0:
            raise ValueError(f"{boundary} {name} requires positive cpu and memory_gib for accelerator admission")
    if len(cap_kinds) != 1 or alloc_kinds != cap_kinds:
        raise ValueError(f"{boundary} capacity and allocatable must advertise the same one of gpu or tpu")
    kind = next(iter(cap_kinds))
    if norm_provider != "gcp":
        return
    from eyvan.capacity.providers.gcp.tpu_types import parse_tpu_accelerator_type

    expected_kind = (
        shape.kind
        if shape is not None
        else (
            "tpu"
            if norm_type == "tpu" or parse_tpu_accelerator_type(norm_type) is not None
            else ("gpu" if norm_type == "gpu" or norm_type.startswith("nvidia-") else None)
        )
    )
    if expected_kind is not None and kind != expected_kind:
        raise ValueError(
            f"{boundary} accelerator_type {accelerator_type!r} is a {expected_kind} type, "
            f"but capacity and allocatable advertise {kind}"
        )
    if norm_backend in _GCP_TPU_BACKENDS and kind != "tpu":
        raise ValueError(f"{boundary} capacity_backend {capacity_backend!r} requires tpu resources, not {kind}")
    if norm_backend in {"gcp-compute", "compute"} and kind == "tpu":
        integrated = shape is not None and (
            shape.capacity_backend in {"gcp-compute", "compute"}
            or (shape.machine_type is not None and shape.tpu_type is not None and shape.hosts == 1)
        )
        if not integrated:
            raise ValueError(
                f"{boundary} capacity_backend {capacity_backend!r} cannot provision TPU type {accelerator_type!r}; "
                "use gcp-tpu/gcp or a cataloged gcp-compute TPU shape"
            )
    if shape is not None:
        for name, res in (("capacity", capacity), ("allocatable", allocatable)):
            if getattr(res, shape.kind) != shape.chips:
                raise ValueError(
                    f"{boundary} {name}.{shape.kind} must equal catalog count "
                    f"{shape.chips} for {shape.accelerator_type!r}"
                )


__all__: tp.Final = (
    "CATALOG_PATH",
    "SUPPORTED_CATALOG_VERSION",
    "SUPPORTED_KINDS",
    "AcceleratorShape",
    "GenerationRule",
    "HardwareCatalog",
    "HardwareCatalogError",
    "hardware_catalog",
    "load_hardware_catalog",
    "shape_for",
    "validate_accelerator_write_boundary",
)
