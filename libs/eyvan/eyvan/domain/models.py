# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Immutable domain objects for Eyvan scheduling decisions."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from enum import IntEnum

from eyvan._internal.compat import StrEnum

Scalar: tp.TypeAlias = int | float | Decimal
StringPairs: tp.TypeAlias = tp.Mapping[str, str] | tp.Iterable[tuple[str, str]]
_ZERO = Decimal(0)
_INF = Decimal("Infinity")


def _as_decimal(value: Scalar, *, field_name: str) -> Decimal:
    if isinstance(value, bool):
        raise TypeError(f"{field_name} must be numeric, not bool")
    try:
        result = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{field_name} must be a finite decimal value") from exc
    if not result.is_finite():
        raise ValueError(f"{field_name} must be finite")
    return result


def _non_empty(value: str, *, field_name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{field_name} must be a non-empty, trimmed string")
    return value


def _pos_int(value: int, *, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer")


def _canonical_pairs(values: StringPairs, *, field_name: str) -> tuple[tuple[str, str], ...]:
    items = values.items() if isinstance(values, tp.Mapping) else values
    result: dict[str, str] = {}
    for key, value in items:
        key = _non_empty(key, field_name=f"{field_name} key")
        value = _non_empty(value, field_name=f"{field_name}[{key!r}]")
        if key in result and result[key] != value:
            raise ValueError(f"{field_name} contains conflicting values for {key!r}")
        result[key] = value
    return tuple(sorted(result.items()))


@dataclass(frozen=True, slots=True, init=False)
class ResourceVector:
    """A canonical, non-negative vector of named scalar resources."""

    _items: tuple[tuple[str, Decimal], ...]
    _map: dict[str, Decimal] = field(compare=False, hash=False, repr=False)

    def __init__(
        self, values: tp.Mapping[str, Scalar] | tp.Iterable[tuple[str, Scalar]] | None = None, /, **resources: Scalar
    ) -> None:
        source = values.items() if isinstance(values, tp.Mapping) else (values or ())
        normalized: dict[str, Decimal] = {}
        for name, value in (*source, *resources.items()):
            name = _non_empty(name, field_name="resource name")
            if name in normalized:
                raise ValueError(f"resource {name!r} was provided more than once")
            qty = _as_decimal(value, field_name=f"resource {name!r}")
            if qty < _ZERO:
                raise ValueError(f"resource {name!r} must be non-negative")
            normalized[name] = qty
        object.__setattr__(self, "_items", tuple(sorted(normalized.items())))
        object.__setattr__(self, "_map", normalized)

    @classmethod
    def _from_sorted(cls, items: tuple[tuple[str, Decimal], ...], mapping: dict[str, Decimal]) -> ResourceVector:
        obj = object.__new__(cls)
        object.__setattr__(obj, "_items", items)
        object.__setattr__(obj, "_map", mapping)
        return obj

    @classmethod
    def _from_map(cls, mapping: dict[str, Decimal]) -> ResourceVector:
        return cls._from_sorted(tuple(sorted(mapping.items())), mapping) if mapping else _EMPTY_VECTOR

    def __iter__(self) -> tp.Iterator[str]:
        return (name for name, _ in self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __bool__(self) -> bool:
        return any(v > _ZERO for v in self._map.values())

    def __contains__(self, name: object) -> bool:
        return name in self._map

    def __getitem__(self, name: str) -> Decimal:
        return self._map[name]

    def get(self, name: str, default: Scalar = _ZERO) -> Decimal:
        """Return one resource quantity, or ``default`` when absent."""
        if (val := self._map.get(name)) is not None:
            return val
        return _ZERO if default is _ZERO else _as_decimal(default, field_name="resource default")

    def items(self) -> tuple[tuple[str, Decimal], ...]:
        """Return the canonical resource items."""
        return self._items

    def as_dict(self) -> dict[str, Decimal]:
        """Return a mutable copy of the resource mapping."""
        return dict(self._map)

    def __add__(self, other: ResourceVector) -> ResourceVector:
        if not isinstance(other, ResourceVector):
            return NotImplemented
        if not self._items and not other._items:
            return self
        omap = other._map
        merged = {k: (v + omap[k] if k in omap else v + _ZERO) for k, v in self._items}
        for k, ov in other._items:
            if k not in merged:
                merged[k] = _ZERO + ov
        return ResourceVector._from_map(merged)

    def __sub__(self, other: ResourceVector) -> ResourceVector:
        if not isinstance(other, ResourceVector):
            return NotImplemented
        smap = self._map
        omap = other._map
        diffs: dict[str, Decimal] = {}
        negative: list[str] = []
        for k, v in self._items:
            d = (v - omap[k]) if k in omap else (v - _ZERO)
            if d < _ZERO:
                negative.append(k)
            diffs[k] = d
        for k, ov in other._items:
            if k not in smap:
                d = _ZERO - ov
                if d < _ZERO:
                    negative.append(k)
                diffs[k] = d
        if negative:
            raise ValueError(f"resource subtraction would make {', '.join(sorted(negative))} negative")
        return ResourceVector._from_map(diffs)

    def scale(self, multiplier: Scalar) -> ResourceVector:
        """Return a vector with every quantity multiplied by ``multiplier``."""
        factor = _as_decimal(multiplier, field_name="resource multiplier")
        if factor < _ZERO:
            raise ValueError("resource multiplier must be non-negative")
        if not self._items:
            return _EMPTY_VECTOR
        items = tuple((name, value * factor) for name, value in self._items)
        return ResourceVector._from_sorted(items, dict(items))

    def fits_within(self, capacity: ResourceVector) -> bool:
        """Return whether every requested quantity exists in ``capacity``."""
        cmap = capacity._map
        return all(value <= cmap.get(name, _ZERO) for name, value in self._items)

    def within_limits(self, limits: ResourceVector) -> bool:
        """Return whether quantities constrained by ``limits`` stay below them."""
        smap = self._map
        return all(smap.get(name, _ZERO) <= limit for name, limit in limits._items)

    def dominant_share(self, denominator: ResourceVector) -> Decimal:
        """Return the largest resource share relative to ``denominator``."""
        if not self._items:
            return _ZERO
        dmap = denominator._map
        best = _ZERO
        for name, qty in self._items:
            if qty == _ZERO:
                continue
            cap = dmap.get(name, _ZERO)
            if cap <= _ZERO:
                return _INF
            if (share := qty / cap) > best:
                best = share
        return best

    def dot(self, prices: ResourceVector) -> Decimal:
        """Return the scalar product with per-resource ``prices``."""
        if not self._items or not prices._items:
            return _ZERO
        pmap = prices._map
        acc = _ZERO
        for name, qty in self._items:
            if (price := pmap.get(name)) is not None:
                acc += qty * price
        return acc

    @classmethod
    def total(cls, vectors: tp.Iterable[ResourceVector]) -> ResourceVector:
        """Sum an iterable of vectors."""
        acc: dict[str, Decimal] = {}
        for vector in vectors:
            for name, value in vector._items:
                acc[name] = (acc[name] + value) if name in acc else (_ZERO + value)
        return cls._from_map(acc)


_EMPTY_VECTOR = ResourceVector()


class PriorityBand(IntEnum):
    """Strict workload priority bands, ordered from lowest to highest."""

    BATCH = 0
    INTERACTIVE = 1
    PRODUCTION = 2


class CapacityClass(StrEnum):
    """Commercial and interruption semantics of a capacity pool."""

    RESERVED = "reserved"
    ON_DEMAND = "on_demand"
    SPOT = "spot"
    FLEX_START = "flex_start"

    @classmethod
    def parse(cls, value: CapacityClass | str) -> CapacityClass:
        """Parse a boundary value into its stable canonical representation."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeError("capacity class must be a string or CapacityClass")
        normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
        if normalized == "ondemand":
            normalized = cls.ON_DEMAND.value
        try:
            return cls(normalized)
        except ValueError as exc:
            choices = ", ".join(c.value for c in cls)
            raise ValueError(f"unknown capacity class {value!r}; expected one of: {choices}") from exc


class WorkerResourceScope(StrEnum):
    """Describe whether a workload gang is one worker or one complete atomic cell."""

    PER_WORKER = "per_worker"
    ATOMIC_CELL = "atomic_cell"


class PlacementMode(StrEnum):
    """How a workload's workers may be distributed over capacity cells."""

    ATOMIC = "atomic"
    ELASTIC = "elastic"


class CheckpointMode(StrEnum):
    """Checkpoint behavior available to a workload."""

    NONE = "none"
    ON_PREEMPTION = "on_preemption"
    PERIODIC = "periodic"


class PreemptionActionKind(StrEnum):
    """Action required before reclaiming a victim lease."""

    CHECKPOINT_AND_STOP = "checkpoint_and_stop"
    TERMINATE = "terminate"


class InfeasibilityCode(StrEnum):
    """Stable scheduler rejection categories."""

    NO_CELLS = "no_cells"
    HARD_CONSTRAINT = "hard_constraint"
    TOPOLOGY_MISMATCH = "topology_mismatch"
    CAPACITY_CLASS_MISMATCH = "capacity_class_mismatch"
    RUNTIME_UNSUPPORTED = "runtime_unsupported"
    REPLICA_COUNT_UNSUPPORTED = "replica_count_unsupported"
    REPLICA_TOO_LARGE = "replica_too_large"
    INSUFFICIENT_CAPACITY = "insufficient_capacity"
    QUOTA_EXCEEDED = "quota_exceeded"
    BUDGET_EXCEEDED = "budget_exceeded"
    UNPRICED_CELL = "unpriced_cell"
    PREEMPTION_UNSAFE = "preemption_unsafe"


@dataclass(frozen=True, slots=True)
class IdentityScope:
    """A tenant, project, or principal scope in the identity hierarchy."""

    tenant_id: str
    project_id: str | None = None
    principal_id: str | None = None

    def __post_init__(self) -> None:
        _non_empty(self.tenant_id, field_name="tenant_id")
        if self.project_id is not None:
            _non_empty(self.project_id, field_name="project_id")
        if self.principal_id is not None:
            _non_empty(self.principal_id, field_name="principal_id")
            if self.project_id is None:
                raise ValueError("principal scope requires a project_id")

    @property
    def depth(self) -> int:
        """Return hierarchy depth: tenant=1, project=2, principal=3."""
        return 1 + int(self.project_id is not None) + int(self.principal_id is not None)

    def contains(self, identity: WorkloadIdentity) -> bool:
        """Return whether ``identity`` belongs to this scope."""
        return (
            self.tenant_id == identity.tenant_id
            and (self.project_id is None or self.project_id == identity.project_id)
            and (self.principal_id is None or self.principal_id == identity.principal_id)
        )


@dataclass(frozen=True, slots=True)
class WorkloadIdentity:
    """Fully qualified identity charged for a workload."""

    tenant_id: str
    project_id: str
    principal_id: str
    _scopes: tuple[IdentityScope, IdentityScope, IdentityScope] = field(
        init=False, compare=False, hash=False, repr=False
    )

    def __post_init__(self) -> None:
        _non_empty(self.tenant_id, field_name="tenant_id")
        _non_empty(self.project_id, field_name="project_id")
        _non_empty(self.principal_id, field_name="principal_id")
        object.__setattr__(
            self,
            "_scopes",
            (
                IdentityScope(self.tenant_id),
                IdentityScope(self.tenant_id, self.project_id),
                IdentityScope(self.tenant_id, self.project_id, self.principal_id),
            ),
        )

    @property
    def scopes(self) -> tuple[IdentityScope, IdentityScope, IdentityScope]:
        """Return tenant, project, and principal scopes in order."""
        return self._scopes


@dataclass(frozen=True, slots=True)
class Quota:
    """Resource limits and fair-share weight for one identity scope."""

    scope: IdentityScope
    limit: ResourceVector
    weight: Decimal = Decimal(1)

    def __post_init__(self) -> None:
        weight = _as_decimal(self.weight, field_name="quota weight")
        if weight <= _ZERO:
            raise ValueError("quota weight must be positive")
        object.__setattr__(self, "weight", weight)


@dataclass(frozen=True, slots=True)
class Budget:
    """Monetary and accelerator-hour budgets for one identity scope."""

    scope: IdentityScope
    limit: Decimal
    spent: Decimal = _ZERO
    currency: str = "USD"
    accelerator_hour_limits: ResourceVector = field(default_factory=lambda: _EMPTY_VECTOR)
    accelerator_hours_spent: ResourceVector = field(default_factory=lambda: _EMPTY_VECTOR)
    hard_limit: bool = True

    def __post_init__(self) -> None:
        limit = _as_decimal(self.limit, field_name="budget limit")
        spent = _as_decimal(self.spent, field_name="budget spent")
        if limit < _ZERO or spent < _ZERO:
            raise ValueError("budget values must be non-negative")
        object.__setattr__(self, "limit", limit)
        object.__setattr__(self, "spent", spent)
        object.__setattr__(self, "currency", _non_empty(self.currency, field_name="budget currency").upper())

    @property
    def remaining(self) -> Decimal:
        """Return unspent budget, clamped at zero."""
        return max(self.limit - self.spent, _ZERO)


@dataclass(frozen=True, slots=True)
class CheckpointPolicy:
    """Controls whether and how a workload may be safely preempted."""

    mode: CheckpointMode = CheckpointMode.NONE
    grace_period_seconds: int = 0
    checkpoint_interval_seconds: int | None = None
    allow_forced_termination: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", CheckpointMode(self.mode))
        if self.grace_period_seconds < 0:
            raise ValueError("grace_period_seconds must be non-negative")
        if self.checkpoint_interval_seconds is not None and self.checkpoint_interval_seconds <= 0:
            raise ValueError("checkpoint_interval_seconds must be positive")
        if self.mode is CheckpointMode.PERIODIC and self.checkpoint_interval_seconds is None:
            raise ValueError("periodic checkpointing requires checkpoint_interval_seconds")

    @property
    def checkpointable(self) -> bool:
        """Return whether a preemption checkpoint can be requested."""
        return self.mode is not CheckpointMode.NONE


@dataclass(frozen=True, slots=True)
class ResourceGang:
    """An all-or-nothing group of identical resource replicas."""

    gang_id: str
    replicas: int
    resources_per_replica: ResourceVector
    required_topology: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        _non_empty(self.gang_id, field_name="gang_id")
        if self.replicas <= 0:
            raise ValueError("gang replicas must be positive")
        if not self.resources_per_replica:
            raise ValueError("gang resources_per_replica must not be empty")
        object.__setattr__(
            self, "required_topology", _canonical_pairs(self.required_topology, field_name="required_topology")
        )

    @property
    def total_resources(self) -> ResourceVector:
        """Return resources required by all replicas."""
        return self.resources_per_replica.scale(self.replicas)


_ALL_CAPACITY_CLASSES = frozenset(CapacityClass)
_DEFAULT_CAPACITY_PREFERENCE = (CapacityClass.RESERVED, CapacityClass.ON_DEMAND, CapacityClass.SPOT)
_DEFAULT_RUNTIMES = frozenset({"eyvan-native"})


@dataclass(frozen=True, slots=True)
class WorkloadSpec:
    """A globally schedulable workload and its immutable policy inputs."""

    workload_id: str
    identity: WorkloadIdentity
    gangs: tuple[ResourceGang, ...]
    priority: PriorityBand = PriorityBand.INTERACTIVE
    attempt: int = 1
    generation: int = 1
    queue_position: int = 0
    runtime: str | None = None
    required_labels: tuple[tuple[str, str], ...] = ()
    preferred_labels: tuple[tuple[str, str], ...] = ()
    allowed_label_values: tuple[tuple[str, tuple[str, ...]], ...] = ()
    denied_label_values: tuple[tuple[str, tuple[str, ...]], ...] = ()
    preferred_cells: tuple[str, ...] = ()
    allowed_capacity_classes: frozenset[CapacityClass] = field(default_factory=lambda: _ALL_CAPACITY_CLASSES)
    capacity_class_preference: tuple[CapacityClass, ...] = _DEFAULT_CAPACITY_PREFERENCE
    checkpoint_policy: CheckpointPolicy = field(default_factory=CheckpointPolicy)
    estimated_duration_seconds: int = 3600
    revocable: bool = True
    cell_group_count: int = 1
    worker_count: int = 1
    worker_resource_scope: WorkerResourceScope = WorkerResourceScope.ATOMIC_CELL
    placement: PlacementMode = PlacementMode.ATOMIC
    allowed_label_combinations: tuple[tuple[tuple[str, str], ...], ...] = ()
    tpu_chip_count: int | None = None
    tpu_chip_indexes: tuple[int, ...] | None = None
    may_preempt: bool = True  # Claimant permission, independent of whether its own lease is revocable.
    _pref_cell_ranks: dict[str, int] = field(init=False, compare=False, hash=False, repr=False)
    _cap_class_ranks: dict[CapacityClass, int] = field(init=False, compare=False, hash=False, repr=False)

    def __post_init__(self) -> None:
        _non_empty(self.workload_id, field_name="workload_id")
        if self.tpu_chip_count is not None:
            if self.tpu_chip_count <= 0:
                raise ValueError("tpu_chip_count must be positive")
            if self.worker_count != 1 or self.cell_group_count != 1 or self.placement is not PlacementMode.ATOMIC:
                raise ValueError("a TPU chip workload is one atomic single-worker placement")
            if self.tpu_chip_indexes is not None and len(self.tpu_chip_indexes) != self.tpu_chip_count:
                raise ValueError("tpu_chip_indexes must name exactly tpu_chip_count chips")
        elif self.tpu_chip_indexes is not None:
            raise ValueError("tpu_chip_indexes require tpu_chip_count")
        if self.runtime is not None:
            _non_empty(self.runtime, field_name="runtime")
        object.__setattr__(self, "placement", PlacementMode(self.placement))
        if not self.gangs:
            raise ValueError("workload must contain at least one resource gang")
        if len({g.gang_id for g in self.gangs}) != len(self.gangs):
            raise ValueError("workload gang_id values must be unique")
        for fname, val in (
            ("workload attempt", self.attempt),
            ("workload generation", self.generation),
            ("estimated_duration_seconds", self.estimated_duration_seconds),
            ("cell_group_count", self.cell_group_count),
        ):
            if val <= 0:
                raise ValueError(f"{fname} must be positive")
        if self.queue_position < 0:
            raise ValueError("queue_position must be non-negative")
        _pos_int(self.worker_count, field_name="worker_count")

        set_ = object.__setattr__
        set_(self, "priority", PriorityBand(self.priority))
        set_(self, "worker_resource_scope", WorkerResourceScope(self.worker_resource_scope))
        set_(self, "required_labels", _canonical_pairs(self.required_labels, field_name="required_labels"))
        set_(self, "preferred_labels", _canonical_pairs(self.preferred_labels, field_name="preferred_labels"))
        set_(self, "allowed_label_values", self._canonical_label_sets(self.allowed_label_values, "allowed_label_values"))
        set_(self, "denied_label_values", self._canonical_label_sets(self.denied_label_values, "denied_label_values"))
        set_(
            self,
            "allowed_label_combinations",
            tuple(
                sorted(
                    {
                        _canonical_pairs(c, field_name="allowed_label_combinations")
                        for c in self.allowed_label_combinations
                    }
                )
            ),
        )
        preferred_cells = tuple(self.preferred_cells)
        if len(preferred_cells) != len(set(preferred_cells)):
            raise ValueError("preferred_cells must not contain duplicates")
        for cid in preferred_cells:
            _non_empty(cid, field_name="preferred cell id")
        set_(self, "preferred_cells", preferred_cells)
        set_(self, "_pref_cell_ranks", {cid: idx for idx, cid in enumerate(preferred_cells)})

        allowed = frozenset(CapacityClass.parse(v) for v in self.allowed_capacity_classes)
        if not allowed:
            raise ValueError("allowed_capacity_classes must not be empty")
        preference = tuple(CapacityClass.parse(v) for v in self.capacity_class_preference)
        if len(preference) != len(set(preference)):
            raise ValueError("capacity_class_preference must not contain duplicates")
        eff = tuple(v for v in preference if v in allowed)
        eff += tuple(sorted(allowed - set(eff), key=lambda v: v.value))
        set_(self, "allowed_capacity_classes", allowed)
        set_(self, "capacity_class_preference", eff)
        set_(self, "_cap_class_ranks", {cc: idx for idx, cc in enumerate(eff)})

    @staticmethod
    def _canonical_label_sets(
        values: tp.Iterable[tuple[str, tp.Iterable[str]]], field_name: str
    ) -> tuple[tuple[str, tuple[str, ...]], ...]:
        normalized: dict[str, tuple[str, ...]] = {}
        for key, candidates in values:
            key = _non_empty(key, field_name=f"{field_name} key")
            items = tuple(sorted({_non_empty(item, field_name=f"{field_name}[{key!r}]") for item in candidates}))
            if not items:
                raise ValueError(f"{field_name}[{key!r}] must not be empty")
            if key in normalized and normalized[key] != items:
                raise ValueError(f"{field_name} contains conflicting values for {key!r}")
            normalized[key] = items
        return tuple(sorted(normalized.items()))

    @property
    def total_resources(self) -> ResourceVector:
        """Return aggregate resources for every gang."""
        if len(self.gangs) == 1:
            return self.gangs[0].total_resources
        return ResourceVector.total(g.total_resources for g in self.gangs)

    @property
    def allocation_resources(self) -> ResourceVector:
        """Return resources reserved by one physical capacity cell."""
        resources = self.total_resources
        return (
            resources.scale(self.worker_count)
            if self.worker_resource_scope is WorkerResourceScope.PER_WORKER
            else resources
        )


@dataclass(frozen=True, slots=True)
class CapacityCell:
    """A failure-isolated placement cell with one allocatable resource pool."""

    cell_id: str
    capacity: ResourceVector
    capacity_class: CapacityClass
    labels: tuple[tuple[str, str], ...] = ()
    topology: tuple[tuple[str, str], ...] = ()
    runtimes: frozenset[str] = field(default_factory=lambda: _DEFAULT_RUNTIMES)
    unit_prices: ResourceVector = field(default_factory=lambda: _EMPTY_VECTOR)
    route_priority: int = 0
    startup_latency_seconds: int = 0
    max_replica_resources: ResourceVector | None = None
    max_gang_replicas: int | None = None
    exclusive_workloads: bool = False
    autoscale_request_workload_id: str | None = None
    enabled: bool = True
    worker_count: int = 1
    chip_sharing: bool = False
    chips_per_host: int | None = None
    _labels_map: dict[str, str] = field(init=False, compare=False, hash=False, repr=False)
    _topology_map: dict[str, str] = field(init=False, compare=False, hash=False, repr=False)

    def __post_init__(self) -> None:
        _non_empty(self.cell_id, field_name="cell_id")
        if self.chips_per_host is not None and self.chips_per_host <= 0:
            raise ValueError("chips_per_host must be positive")
        if not self.capacity:
            raise ValueError("cell capacity must not be empty")
        set_ = object.__setattr__
        set_(self, "capacity_class", CapacityClass.parse(self.capacity_class))
        labels = _canonical_pairs(self.labels, field_name="cell labels")
        topology = _canonical_pairs(self.topology, field_name="cell topology")
        set_(self, "labels", labels)
        set_(self, "topology", topology)
        set_(self, "_labels_map", dict(labels))
        set_(self, "_topology_map", dict(topology))
        runtimes = (
            self.runtimes
            if self.runtimes is _DEFAULT_RUNTIMES
            else frozenset(_non_empty(r, field_name="cell runtime") for r in self.runtimes)
        )
        if not runtimes:
            raise ValueError("cell runtimes must not be empty")
        set_(self, "runtimes", runtimes)
        if self.route_priority < 0:
            raise ValueError("route_priority must be non-negative")
        if self.startup_latency_seconds < 0:
            raise ValueError("startup_latency_seconds must be non-negative")
        _pos_int(self.worker_count, field_name="worker_count")
        if self.max_replica_resources is not None and not self.max_replica_resources.fits_within(self.capacity):
            raise ValueError("max_replica_resources must fit within cell capacity")
        if self.max_gang_replicas is not None and self.max_gang_replicas <= 0:
            raise ValueError("max_gang_replicas must be positive")
        if self.autoscale_request_workload_id is not None:
            _non_empty(self.autoscale_request_workload_id, field_name="autoscale_request_workload_id")

    def hourly_cost(self, resources: ResourceVector) -> Decimal:
        """Return this cell's hourly price for ``resources``."""
        return resources.dot(self.unit_prices)

    @property
    def declares_prices(self) -> bool:
        """Return whether the operator declared a price model at all."""
        return bool(self.unit_prices._items)

    def prices_cover(self, resources: ResourceVector) -> bool:
        """Return whether every requested resource has a declared unit price."""
        pmap = self.unit_prices._map
        return all(name in pmap for name, qty in resources._items if qty)


@dataclass(frozen=True, slots=True)
class CapacityLease:
    """Capacity reserved for one workload attempt."""

    lease_id: str
    workload_id: str
    attempt: int
    identity: WorkloadIdentity
    cell_id: str
    resources: ResourceVector
    priority: PriorityBand
    hourly_cost: Decimal
    reserved_cost: Decimal
    resource_hours_reserved: ResourceVector
    checkpoint_policy: CheckpointPolicy = field(default_factory=CheckpointPolicy)
    revocable: bool = True
    fencing_epoch: int = 0
    tpu_chips: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        chips = tuple(sorted(self.tpu_chips))
        if len(set(chips)) != len(chips) or any(c < 0 for c in chips):
            raise ValueError("lease tpu_chips must be unique non-negative indexes")
        set_ = object.__setattr__
        set_(self, "tpu_chips", chips)
        for fname in ("lease_id", "workload_id", "cell_id"):
            _non_empty(getattr(self, fname), field_name=fname)
        if self.attempt <= 0:
            raise ValueError("lease attempt must be positive")
        if not self.resources:
            raise ValueError("lease resources must not be empty")
        if self.fencing_epoch < 0:
            raise ValueError("fencing_epoch must be non-negative")
        set_(self, "priority", PriorityBand(self.priority))
        hourly = _as_decimal(self.hourly_cost, field_name="lease hourly_cost")
        reserved = _as_decimal(self.reserved_cost, field_name="lease reserved_cost")
        if hourly < _ZERO or reserved < _ZERO:
            raise ValueError("lease costs must be non-negative")
        set_(self, "hourly_cost", hourly)
        set_(self, "reserved_cost", reserved)


@dataclass(frozen=True, slots=True, order=True)
class PlacementScore:
    """An explainable lexicographic cell score; lower values are preferred."""

    preferred_cell_rank: int
    preferred_label_misses: int
    route_priority: int
    capacity_class_rank: int
    startup_latency_seconds: int
    cost_unknown: bool
    estimated_cost: Decimal
    fractional_waste: Decimal
    cell_id: str


@dataclass(frozen=True, slots=True)
class CellInfeasibility:
    """One cell-specific reason a workload could not be placed."""

    cell_id: str
    code: InfeasibilityCode
    message: str


@dataclass(frozen=True, slots=True)
class Infeasibility:
    """Structured explanation for a workload rejected in one scheduling pass."""

    workload_id: str
    code: InfeasibilityCode
    message: str
    cells: tuple[CellInfeasibility, ...] = ()


@dataclass(frozen=True, slots=True)
class PlacementDecision:
    """A new lease that can be committed without preemption."""

    workload_id: str
    lease: CapacityLease
    score: PlacementScore
    member_leases: tuple[CapacityLease, ...] = ()

    def __post_init__(self) -> None:
        if any(m.lease_id == self.lease.lease_id for m in self.member_leases):
            raise ValueError("placement member leases must not repeat the leader lease")
        ids = [self.lease.lease_id, *(m.lease_id for m in self.member_leases)]
        if len(ids) != len(set(ids)):
            raise ValueError("placement member leases must be unique")
        if any(m.workload_id != self.workload_id for m in self.member_leases):
            raise ValueError("placement member leases must belong to the placement workload")

    @property
    def all_leases(self) -> tuple[CapacityLease, ...]:
        """Return every cell reservation in this atomic placement."""
        return (self.lease, *self.member_leases)


@dataclass(frozen=True, slots=True)
class PreemptionVictim:
    """A lower-priority lease and the action required to reclaim it."""

    lease_id: str
    workload_id: str
    action: PreemptionActionKind
    grace_period_seconds: int


@dataclass(frozen=True, slots=True)
class PreemptionPlan:
    """A replacement lease plus ordered victim actions needed to realize it."""

    workload_id: str
    cell_id: str
    victims: tuple[PreemptionVictim, ...]
    replacement_lease: CapacityLease
    score: PlacementScore


@dataclass(frozen=True, slots=True)
class SchedulingResult:
    """Complete deterministic output from one scheduler reconciliation pass."""

    placements: tuple[PlacementDecision, ...]
    preemptions: tuple[PreemptionPlan, ...]
    infeasibilities: tuple[Infeasibility, ...]
    considered_order: tuple[str, ...]
