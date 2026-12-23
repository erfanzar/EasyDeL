# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Declarative fleet configuration used by the Eyvan operator CLI."""

from __future__ import annotations

import re
import typing as tp
import warnings
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from eyvan._internal.json_types import JsonObject, JsonValue, is_json_object, model_json
from eyvan.capacity.drivers.base import canonical_execution_backend, capacity_backend_agent_family
from eyvan.capacity.hardware_catalog import shape_for, validate_accelerator_write_boundary
from eyvan.capacity.providers.colab.types import normalize_colab_accelerator
from eyvan.capacity.providers.gcp.queued_resources import bootstrap_egress_choices
from eyvan.capacity.providers.gcp.tpu_nodes import ATTACH_CAPACITY_BACKEND, OPTION_GCLOUD_ACCOUNT
from eyvan.records import (
    AvailabilityPolicy,
    CanonicalCapacityClass,
    CapacityClass,
    CapacityPoolRecord,
    JsonDocument,
    NativeRuntimeConfig,
    ResourceLimits,
    WarmWindow,
    validate_capacity_pool_quota_groups,
)

_NAME_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$")
_WORKER_SCALING_ALIASES = {"min_workers": "min_cells", "max_workers": "max_cells", "initial_workers": "initial_cells"}
MAX_POOL_WORKERS = _MAX_POOL_WORKERS = 10_000
_RESOURCE_KEY_ALIASES = {
    "cpu": "cpu",
    "gpu": "gpu",
    "memory": "memory_gib",
    "memory_gib": "memory_gib",
    "tpu": "tpu",
    "custom": "custom",
}
_TEMPLATE_POOL_KEYS = (
    "provider",
    "capacity_backend",
    "provider_project",
    "region",
    "zone",
    "capacity",
    "allocatable",
    "unit_prices",
    "accelerator_type",
    "capacity_class",
    "executor",
    "provider_options",
    "runtime",
    "availability_policy",
    "labels",
    "topology",
    "max_replica_resources",
    "max_gang_replicas",
)
_AUTOSCALE_KEYS = ("idle_timeout_s", "queue_timeout_s", "provisioning_timeout_s", "upscaling_speed", "launch_batch")


_IMAGE_OPTION_KEYS = ("image", "image_family", "image_project")


def _is_one(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value == 1


def _resource_values(r: ResourceLimits) -> dict[str, float]:
    return {"cpu": r.cpu, "memory_gib": r.memory_gib, "gpu": r.gpu, "tpu": r.tpu, **r.custom}


def _cell_prefix(fleet_name: str, node_type: str) -> str:
    return f"{fleet_name}-{node_type}"[:84].rstrip("-")


def validate_fleet_name(name: str) -> str:
    """Validate and return a fleet name safe for IDs and URL paths."""
    if not _NAME_PATTERN.fullmatch(name):
        raise ValueError("fleet name must contain only lowercase letters, digits, and hyphens")
    return name


def _json_object(value: tp.Mapping[str, tp.Any]) -> JsonObject:
    doc = dict(value)
    if not is_json_object(doc):
        raise ValueError("JSON mapping contains a non-JSON value")
    return doc


def _normalize_resource_fields(value: JsonObject, *, pool_name: str) -> JsonObject:
    normalized = dict(value)
    for fname in ("resources", "allocatable", "max_replica_resources"):
        if fname in normalized and is_json_object(raw := normalized[fname]):
            out: JsonObject = {}
            sources: dict[str, str] = {}
            for raw_key, amount in raw.items():
                key = _RESOURCE_KEY_ALIASES.get(raw_key.casefold(), raw_key)
                if key in out:
                    raise ValueError(
                        f"pool {pool_name!r} {fname} has conflicting resource keys {sources[key]!r} and {raw_key!r}"
                    )
                out[key] = amount
                sources[key] = raw_key
            normalized[fname] = out
    return normalized


def _apply_catalog_shape(pool: JsonObject, *, accelerator_type: str) -> None:
    shape = shape_for(accelerator_type)
    if shape is not None and shape.kind == "tpu" and is_json_object(res := pool.setdefault("resources", {})):
        res.setdefault("cpu", shape.host_cpu)
        res.setdefault("memory_gib", shape.host_memory_gib)
        res.setdefault("tpu", shape.schedulable_tpu)


def _expand_pool_zones(name: str, value: JsonValue) -> list[tuple[str, JsonValue]]:
    if not is_json_object(value) or "zones" not in value:
        return [(name, value)]
    declared = value["zones"]
    if not isinstance(declared, list) or not declared:
        raise ValueError(f"pool {name!r} zones must be a non-empty list of zone names")
    if any(not isinstance(z, str) or not z or z != z.strip() for z in declared):
        raise ValueError(f"pool {name!r} zones must contain non-empty trimmed zone names")
    if len(set(declared)) != len(declared):
        raise ValueError(f"pool {name!r} lists a zone twice")
    if value.get("zone") is not None:
        raise ValueError(f"pool {name!r} sets both zone and zones; use one")
    accel = (
        value["accelerator_type"]
        if isinstance(value.get("accelerator_type"), str) and value["accelerator_type"]
        else name
    )
    base = {k: v for k, v in value.items() if k != "zones"}
    return [(f"{name}-{z}", {**base, "zone": z, "accelerator_type": accel}) for z in declared]


def _normalize_pool_entry(name: str, value: JsonValue, *, legacy: bool) -> JsonValue:
    if not is_json_object(value):
        return value
    pool = _normalize_resource_fields(dict(value), pool_name=name)
    if "slices" in pool:
        slices = pool.pop("slices")
        if not legacy:
            raise ValueError(
                f"pool {name!r} uses removed field 'slices'; a pool defines one complete TPU worker, "
                "use TpuConfig(pods=N) to request N workers"
            )
        if not _is_one(slices):
            raise ValueError(
                f"legacy node_types.{name!r}.slices must be 1; migrate multi-slice capacity to independent pools"
            )
    if is_json_object(opts := pool.get("provider_options")):
        opts = dict(opts)
        if "node_count" in opts:
            if not legacy:
                raise ValueError(
                    f"pool {name!r} cannot set provider_options.node_count; Eyvan creates one queued resource per worker"
                )
            if not _is_one(opts.pop("node_count")):
                raise ValueError(
                    f"legacy node_types.{name!r}.provider_options.node_count must be 1; "
                    "migrate multi-node capacity to independent pools"
                )
        if "node_prefix" in opts:
            prefix = (
                f"legacy node_types.{name!r}.provider_options.node_prefix is not supported"
                if legacy
                else f"pool {name!r} cannot set provider_options.node_prefix"
            )
            raise ValueError(f"{prefix} for a one-worker pool")
        pool["provider_options"] = opts
    if legacy:
        if pool.get("kind") == "tpu" and isinstance(accel := pool.get("accelerator_type"), str):
            _apply_catalog_shape(pool, accelerator_type=accel)
        return pool
    if "label" in pool and (not isinstance(label := pool.pop("label"), str) or label != name):
        raise ValueError(f"pool {name!r} label must exactly match its mapping key")
    declared = pool.get("accelerator_type")
    if declared is None:
        accelerator_type = name
    elif not isinstance(declared, str) or not declared or declared != declared.strip():
        raise ValueError(f"pool {name!r} accelerator_type must be a non-empty trimmed string when set")
    else:
        accelerator_type = declared
    _apply_catalog_shape(pool, accelerator_type=accelerator_type)
    kind = pool.get("kind")
    if isinstance(kind, str):
        kind = pool["kind"] = kind.strip().lower()
    if kind is None:
        if is_json_object(res := pool.get("resources")):
            accels = [k for k in ("gpu", "tpu") if k in res]
            if len(accels) > 1:
                raise ValueError("a pool cannot advertise both GPU and TPU resources")
            kind = accels[0] if accels else ("cpu" if "cpu" in res else None)
        if kind is None:
            raise ValueError(f"pool {name!r} must declare kind or advertise CPU, GPU, or TPU resources")
        pool["kind"] = kind
    if kind in {"gpu", "tpu"}:
        pool["accelerator_type"] = accelerator_type
    raw_backend = pool.get("capacity_backend")
    if (
        isinstance(raw_backend, str)
        and raw_backend.strip().lower().replace("_", "-") == "colab"
        and kind in {"cpu", "gpu"}
        and "machine_type" not in pool
    ):
        pool["machine_type"] = "colab"
    return pool


class FleetConfigModel(BaseModel):
    """Strict immutable base for operator configuration models."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class ProviderConfig(FleetConfigModel):
    type: str = Field(min_length=1)
    project: str | None = Field(default=None, min_length=1)
    region: str = Field(min_length=1)
    zone: str | None = Field(default=None, min_length=1)


class AutoscalingDefaults(FleetConfigModel):
    idle_timeout_s: int = Field(default=3600, ge=0)
    queue_timeout_s: float | None = Field(default=None, gt=0)
    provisioning_timeout_s: int = Field(default=1800, gt=0)
    upscaling_speed: float = Field(default=1.0, gt=0)
    launch_batch: int = Field(default=5, ge=1)


class NodeTypeBase(FleetConfigModel):
    """Fields shared by CPU, GPU, and TPU capacity templates."""

    resources: ResourceLimits
    allocatable: ResourceLimits | None = None
    min_cells: int = Field(default=0, ge=0)
    warm_windows: tuple[WarmWindow, ...] = ()
    max_cells: int = Field(default=1, ge=0, le=10_000)
    initial_cells: int | None = Field(default=None, ge=0)
    idle_timeout_s: int | None = Field(default=None, ge=0)
    queue_timeout_s: float | None = Field(default=None, gt=0)
    provisioning_timeout_s: int | None = Field(default=None, gt=0)
    upscaling_speed: float | None = Field(default=None, gt=0)
    launch_batch: int | None = Field(default=None, ge=1)
    capacity_backend: str | None = Field(default=None, min_length=1)
    provider_project: str | None = Field(default=None, min_length=1)
    region: str | None = Field(default=None, min_length=1)
    zone: str | None = Field(default=None, min_length=1)
    capacity_class: CanonicalCapacityClass | None = None
    executor: str | None = Field(default=None, min_length=1)
    agent_endpoint: str | None = Field(default=None, min_length=1)
    provider_options: JsonDocument = Field(default_factory=dict)
    runtime: NativeRuntimeConfig | None = None
    availability_policy: AvailabilityPolicy | None = None
    max_hold_s: int | None = Field(default=None, ge=60)
    unit_prices: dict[str, float] = Field(default_factory=dict)
    labels: dict[str, str] = Field(default_factory=dict)
    topology: dict[str, str] = Field(default_factory=dict)
    max_replica_resources: ResourceLimits | None = None
    max_gang_replicas: int | None = Field(default=None, ge=1)
    chip_sharing: bool = False
    quota_group: str | None = Field(default=None, max_length=192)
    quota_limit: int | None = Field(default=None, ge=0)
    quota_units_per_cell: int | None = Field(default=None, ge=1)

    def _validate_host_admission_resources(self, *, kind: str) -> None:
        for fname, res in (("resources", self.resources), ("allocatable", self.allocatable or self.resources)):
            if res.cpu <= 0:
                raise ValueError(f"{kind} node types require {fname}.cpu > 0")
            if res.memory_gib <= 0:
                raise ValueError(f"{kind} node types require {fname}.memory_gib > 0")

    def _validate_accel_resources(self, *, kind: str, accel: str, forbidden: str) -> None:
        self._validate_host_admission_resources(kind=kind)
        if getattr(self.resources, accel) <= 0:
            raise ValueError(f"{kind} node types require resources.{accel} > 0")
        if self.allocatable is not None and getattr(self.allocatable, accel) <= 0:
            raise ValueError(f"{kind} node types require allocatable.{accel} > 0 when allocatable is set")
        if getattr(self.resources, forbidden) or (self.allocatable is not None and getattr(self.allocatable, forbidden)):
            raise ValueError(f"{kind} node types cannot advertise {forbidden.upper()} resources")

    @model_validator(mode="before")
    @classmethod
    def normalize_worker_scaling_aliases(cls, value: tp.Any) -> tp.Any:
        if not is_json_object(value):
            return value
        normalized: JsonObject = dict(value)
        for wf, cf in _WORKER_SCALING_ALIASES.items():
            if wf not in normalized:
                continue
            wv = normalized.pop(wf)
            if wf == "max_workers" and not isinstance(wv, bool) and wv == 0:
                wv = _MAX_POOL_WORKERS
                if not (bool(normalized.get("quota_group")) and normalized.get("quota_limit") is not None):
                    warnings.warn(
                        f"max_workers: 0 means unbounded and was normalized to the maximum pool ceiling of "
                        f"{_MAX_POOL_WORKERS} cells; spell max_workers: {_MAX_POOL_WORKERS} to silence this warning",
                        UserWarning,
                        stacklevel=2,
                    )
            if cf in normalized and normalized[cf] != wv:
                raise ValueError(f"{wf} conflicts with {cf}")
            normalized[cf] = wv
        return normalized

    @property
    def desired_initial_cells(self) -> int:
        return self.min_cells if self.initial_cells is None else self.initial_cells

    @property
    def cell_accelerator_type(self) -> str:
        raise NotImplementedError

    @property
    def default_capacity_backend(self) -> str:
        raise NotImplementedError

    @property
    def compiled_provider_options(self) -> JsonObject:
        return _json_object(self.provider_options)

    @model_validator(mode="after")
    def validate_scaling_bounds(self) -> NodeTypeBase:
        desired = self.desired_initial_cells
        if self.min_cells > self.max_cells:
            raise ValueError("min_cells must not exceed max_cells")
        if bad_w := next((w for w in self.warm_windows if w.min_cells > self.max_cells), None):
            raise ValueError(f"warm window min_cells {bad_w.min_cells} exceeds max_cells {self.max_cells}")
        if desired < self.min_cells:
            raise ValueError("initial_cells must be at least min_cells")
        if desired > self.max_cells:
            raise ValueError("initial_cells must not exceed max_cells")
        if any(v is not None for v in (self.quota_group, self.quota_limit, self.quota_units_per_cell)):
            if self.quota_group is None or self.quota_limit is None or self.quota_units_per_cell is None:
                raise ValueError("quota_group, quota_limit, and quota_units_per_cell must be configured together")
            if not self.quota_group or self.quota_group != self.quota_group.strip():
                raise ValueError("quota_group must be non-empty and trimmed")
            if desired * self.quota_units_per_cell > self.quota_limit:
                raise ValueError("initial quota demand exceeds quota_limit")
        if any(price < 0 for price in self.unit_prices.values()):
            raise ValueError("unit prices must be non-negative")
        if self.unit_prices and (
            unpriced := sorted(
                n
                for n, amt in _resource_values(self.resources).items()
                if amt and n not in self.unit_prices and n != "custom"
            )
        ):
            warnings.warn(
                f"pool declares unit prices but none for {', '.join(unpriced)}; its cost will be understated "
                "and any hard money budget will under-count it",
                UserWarning,
                stacklevel=2,
            )
        for sub, parent, label in (
            (self.allocatable, self.resources, "allocatable {} must fit within resources"),
            (
                self.max_replica_resources,
                self.allocatable or self.resources,
                "max per-replica {} must fit within allocatable resources",
            ),
        ):
            if sub is not None:
                pvals = _resource_values(parent)
                if bad := [n for n, a in _resource_values(sub).items() if a > pvals.get(n, 0)]:
                    raise ValueError(label.format(bad[0]))
        return self


class CpuNodeType(NodeTypeBase):
    kind: Literal["cpu"]
    machine_type: str = Field(min_length=1)
    cell_accelerator_type = property(lambda self: "cpu")  # type: ignore[assignment]
    default_capacity_backend = property(lambda self: "gcp-compute")  # type: ignore[assignment]

    @property
    def compiled_provider_options(self) -> JsonObject:
        return {**super().compiled_provider_options, "machine_type": self.machine_type}

    @model_validator(mode="after")
    def validate_cpu_resources(self) -> CpuNodeType:
        self._validate_host_admission_resources(kind="CPU")
        if self.resources.gpu or self.resources.tpu:
            raise ValueError("CPU node types cannot advertise GPU or TPU resources")
        return self


class GpuNodeType(NodeTypeBase):
    kind: Literal["gpu"]
    accelerator_type: str = Field(min_length=1)
    machine_type: str = Field(min_length=1)
    cell_accelerator_type = property(lambda self: self.accelerator_type)  # type: ignore[assignment]
    default_capacity_backend = property(lambda self: "gcp-compute")  # type: ignore[assignment]

    @property
    def compiled_provider_options(self) -> JsonObject:
        return {
            **super().compiled_provider_options,
            "machine_type": self.machine_type,
            "gpu_type": self.accelerator_type,
            "gpu_count": self.resources.gpu,
        }

    @model_validator(mode="after")
    def validate_gpu_resources(self) -> GpuNodeType:
        self._validate_accel_resources(kind="GPU", accel="gpu", forbidden="tpu")
        return self


class TpuNodeType(NodeTypeBase):
    kind: Literal["tpu"]
    accelerator_type: str = Field(min_length=1)
    cell_accelerator_type = property(lambda self: self.accelerator_type)  # type: ignore[assignment]

    @property
    def default_capacity_backend(self) -> str:
        shape = shape_for(self.accelerator_type)
        return "gcp-tpu" if shape is None else shape.capacity_backend

    @property
    def compiled_provider_options(self) -> JsonObject:
        shape = shape_for(self.accelerator_type)
        backend = (self.capacity_backend or self.default_capacity_backend).strip().lower().replace("_", "-")
        options = super().compiled_provider_options
        if shape is not None and shape.machine_type is not None and backend in {"compute", "gcp", "gcp-compute"}:
            options.update(
                {
                    "machine_type": shape.machine_type,
                    "tpu_type": shape.tpu_type,
                    "tpu_count": shape.chips,
                    "image_family": shape.image_family,
                    "image_project": shape.image_project,
                }
            )
            return options
        options.pop("node_count", None)
        return options

    @model_validator(mode="after")
    def validate_tpu_resources(self) -> TpuNodeType:
        shape = shape_for(self.accelerator_type)
        alloc = self.allocatable or self.resources
        if shape is None and any(
            v <= 0 for v in (self.resources.cpu, self.resources.memory_gib, alloc.cpu, alloc.memory_gib)
        ):
            raise ValueError(
                f"unknown TPU shape {self.accelerator_type!r} requires explicit positive CPU and memory_gib "
                "in resources and allocatable when allocatable is set"
            )
        self._validate_accel_resources(kind="TPU", accel="tpu", forbidden="gpu")
        if not _is_one(self.provider_options.get("node_count", 1)):
            raise ValueError("TPU fleet workers cannot set provider_options.node_count above one")
        if self.provider_options.get("node_prefix") is not None:
            raise ValueError("TPU fleet workers cannot set provider_options.node_prefix")
        if shape is not None:
            for fname, res in (("resources", self.resources), ("allocatable", alloc)):
                if res.tpu != shape.schedulable_tpu:
                    raise ValueError(
                        f"TPU node type {self.accelerator_type!r} requires {fname}.tpu == {shape.schedulable_tpu}"
                    )
        return self


NodeType = Annotated[CpuNodeType | GpuNodeType | TpuNodeType, Field(discriminator="kind")]


class EyvanFleetConfig(FleetConfigModel):
    """A desired fleet containing one or more node pools."""

    version: Literal[1] = 1
    name: str = Field(min_length=1, max_length=63)
    provider: ProviderConfig
    agent_endpoint: str | None = Field(default=None, min_length=1)
    executor: str = Field(default="eyvan-native", min_length=1)
    capacity_class: CanonicalCapacityClass = CapacityClass.ON_DEMAND
    autoscaling: AutoscalingDefaults = Field(default_factory=AutoscalingDefaults)
    runtime: NativeRuntimeConfig = Field(default_factory=NativeRuntimeConfig)
    availability_policy: AvailabilityPolicy = Field(default_factory=AvailabilityPolicy)
    labels: dict[str, str] = Field(default_factory=dict)
    pools: dict[str, NodeType] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def normalize_pool_schema(cls, value: tp.Any) -> tp.Any:
        if not is_json_object(value):
            return value
        normalized: JsonObject = dict(value)
        if "pools" in normalized and "node_types" in normalized:
            raise ValueError("fleet configuration must use pools or legacy node_types, not both")
        if "pools" in normalized and is_json_object(pools := normalized["pools"]):
            expanded: JsonObject = {}
            for name, pool in pools.items():
                for zname, zoned in _expand_pool_zones(name, pool):
                    if zname in expanded:
                        raise ValueError(f"pool {zname!r} is declared twice after expanding zones")
                    expanded[zname] = _normalize_pool_entry(zname, zoned, legacy=False)
            normalized["pools"] = expanded
        elif "node_types" in normalized:
            nt = normalized.pop("node_types")
            normalized["pools"] = (
                {n: _normalize_pool_entry(n, v, legacy=True) for n, v in nt.items()} if is_json_object(nt) else nt
            )
        return normalized

    @property
    def node_types(self) -> dict[str, NodeType]:
        return self.pools

    @model_validator(mode="after")
    def validate_names_and_provider(self) -> EyvanFleetConfig:
        validate_fleet_name(self.name)
        if bad := [n for n in self.pools if not _NAME_PATTERN.fullmatch(n)]:
            raise ValueError(f"invalid node type name: {bad[0]!r}")
        if len({_cell_prefix(self.name, n) for n in self.pools}) != len(self.pools):
            raise ValueError("fleet and node type names collide after cell ID normalization")
        if self.provider.type == "gcp":
            if inc := [
                n
                for n, nt in self.pools.items()
                if not (nt.provider_project or self.provider.project) or not (nt.zone or self.provider.zone)
            ]:
                raise ValueError(f"GCP node type {inc[0]!r} requires a provider project and zone")
        elif any(nt.capacity_backend is None for nt in self.pools.values()):
            raise ValueError("non-GCP node types must set capacity_backend explicitly")
        ep_executors: dict[str, str] = {}
        ep_backends: dict[str, str] = {}
        for name, nt in self.pools.items():
            ep_key = nt.agent_endpoint or self.agent_endpoint or "<platform-default-agent>"
            executor = canonical_execution_backend(nt.executor or self.executor)
            backend = (nt.capacity_backend or nt.default_capacity_backend).strip().lower().replace("_", "-")
            validate_accelerator_write_boundary(
                provider=self.provider.type,
                capacity_backend=backend,
                accelerator_type=nt.cell_accelerator_type,
                capacity=nt.resources,
                allocatable=nt.allocatable or nt.resources,
                boundary=f"fleet node type {name!r}",
            )
            if backend == "colab":
                if executor != "colab-cli":
                    raise ValueError(
                        f"node type {name!r} capacity_backend 'colab' requires executor 'colab-cli', got {executor!r}"
                    )
                normalize_colab_accelerator(nt.cell_accelerator_type)
            elif executor == "colab-cli":
                raise ValueError(
                    f"node type {name!r} executor 'colab-cli' requires capacity_backend 'colab', got {backend!r}"
                )
            native_tpu = backend in {"gcp-tpu", "tpu"} or (backend == "gcp" and nt.default_capacity_backend == "gcp-tpu")
            compute_cap = backend in {"gcp-compute", "compute"} or (
                backend == "gcp" and nt.default_capacity_backend == "gcp-compute"
            )
            if executor == "eyvan-native" and (compute_cap or native_tpu):
                options = nt.compiled_provider_options
                if not isinstance(egress := options.get("bootstrap_egress"), str) or not egress.strip():
                    raise ValueError(
                        f"node type {name!r} requires provider_options.bootstrap_egress for eyvan-native bootstrap "
                        f"(one of: {bootstrap_egress_choices()})"
                    )
                priv_key = "internal_ip_only" if compute_cap else "internal_ips"
                if options.get(priv_key, False) and egress.lower().replace("_", "-") == "public-internet":
                    raise ValueError(
                        f"node type {name!r} cannot combine provider_options.{priv_key}=true with "
                        "bootstrap_egress=public-internet; set it to false for a public IP, or keep it true and "
                        "select cloud-nat (requires configured NAT) or private-google-access "
                        "(requires staged dependencies)"
                    )
            runtime = self.runtime.merged(nt.runtime)
            if not runtime.is_empty:
                if executor != "eyvan-native":
                    raise ValueError(f"node type {name!r} runtime requires executor eyvan-native")
                if nt.provider_options.get("startup_script") is not None:
                    raise ValueError("use runtime.init_commands instead of provider_options.startup_script")
            if runtime.vm_image is not None:
                if self.provider.type != "gcp" or not compute_cap:
                    raise ValueError(f"node type {name!r} runtime.vm_image requires the gcp-compute capacity backend")
                if supplied := next((k for k in _IMAGE_OPTION_KEYS if k in nt.provider_options), None):
                    raise ValueError(
                        f"node type {name!r} cannot combine runtime.vm_image with provider_options.{supplied}"
                    )
            if (prev_ex := ep_executors.setdefault(ep_key, executor)) != executor:
                raise ValueError(
                    f"node type {name!r} selects executor {executor!r}, "
                    f"but agent endpoint {ep_key!r} already serves {prev_ex!r}"
                )
            family = capacity_backend_agent_family(backend)
            if (prev_fam := ep_backends.setdefault(ep_key, family)) != family:
                raise ValueError(
                    f"node type {name!r} selects capacity backend {backend!r}, but agent endpoint {ep_key!r} "
                    f"already serves {prev_fam!r}; give each capacity backend its own cell agent endpoint"
                )
        validate_capacity_pool_quota_groups(
            [
                CapacityPoolRecord.model_validate(
                    {**p, "agent_endpoint": p["agent_endpoint"] or "http://platform-agent.invalid"}
                )
                for p in self.pool_payloads()
            ]
        )
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> EyvanFleetConfig:
        with Path(path).expanduser().open(encoding="utf-8") as stream:
            raw = yaml.safe_load(stream)
        if not is_json_object(raw):
            raise ValueError("fleet configuration must be a YAML mapping")
        return cls.model_validate(raw)

    def desired_cells(self) -> list[JsonObject]:
        return [
            {"id": f"{_cell_prefix(self.name, name)}-{idx:04d}", **tpl}
            for name, nt in sorted(self.pools.items())
            for tpl in (self._cell_template(name, nt),)
            for idx in range(1, nt.desired_initial_cells + 1)
        ]

    def pool_payloads(self) -> list[JsonObject]:
        auto = self.autoscaling
        return [
            {
                "id": f"{self.name}-{name}",
                "fleet_name": self.name,
                "node_type": name,
                **{k: tpl[k] for k in _TEMPLATE_POOL_KEYS},
                **(
                    {"provider_account": nt.provider_options[OPTION_GCLOUD_ACCOUNT]}
                    if tpl["capacity_backend"] == ATTACH_CAPACITY_BACKEND
                    and OPTION_GCLOUD_ACCOUNT in nt.provider_options
                    else {}
                ),
                "agent_endpoint": tpl["endpoint"],
                "max_hold_s": nt.max_hold_s,
                **({"chip_sharing": True} if nt.chip_sharing else {}),
                "quota_group": nt.quota_group,
                "quota_limit": nt.quota_limit,
                "quota_units_per_cell": nt.quota_units_per_cell,
                "min_cells": nt.min_cells,
                "warm_windows": [model_json(w) for w in nt.warm_windows],
                "max_cells": nt.max_cells,
                "initial_cells": nt.desired_initial_cells,
                **{k: getattr(auto, k) if getattr(nt, k) is None else getattr(nt, k) for k in _AUTOSCALE_KEYS},
                "enabled": True,
            }
            for name, nt in sorted(self.pools.items())
            for tpl in (self._cell_template(name, nt),)
        ]

    def _cell_template(self, name: str, nt: NodeType) -> JsonObject:
        runtime = self.runtime.merged(nt.runtime)
        cap_class = nt.capacity_class
        if cap_class is None and nt.kind == "tpu" and "capacity_class" not in self.model_fields_set:
            cap_class = CapacityClass.SPOT
        executor = canonical_execution_backend(nt.executor or self.executor)
        max_gang = (
            1
            if executor in {"native-local", "eyvan-native", "colab-cli"} and nt.max_gang_replicas is None
            else nt.max_gang_replicas
        )
        options = nt.compiled_provider_options
        if runtime.vm_image is not None:
            for key in _IMAGE_OPTION_KEYS:
                options.pop(key, None)
            options["image"] = runtime.vm_image
        return {
            "provider": self.provider.type,
            "capacity_backend": nt.capacity_backend or nt.default_capacity_backend,
            "provider_project": nt.provider_project or self.provider.project,
            "region": nt.region or self.provider.region,
            "zone": nt.zone or self.provider.zone,
            "capacity": model_json(nt.resources),
            "allocatable": model_json(nt.allocatable or nt.resources),
            "unit_prices": _json_object(nt.unit_prices),
            "accelerator_type": nt.cell_accelerator_type,
            "capacity_class": (cap_class or self.capacity_class).value,
            "executor": executor,
            "endpoint": nt.agent_endpoint or self.agent_endpoint,
            "pool_id": f"{self.name}-{name}",
            "provider_options": options,
            "runtime": model_json(runtime),
            "availability_policy": model_json(nt.availability_policy or self.availability_policy),
            "labels": _json_object(
                {
                    **self.labels,
                    **nt.labels,
                    "eyvan_fleet": self.name,
                    "eyvan_pool": f"{self.name}-{name}",
                    "eyvan_node_type": name,
                    "eyvan_resource_kind": nt.kind,
                    "eyvan_managed_by": "fleet-config",
                }
            ),
            "topology": _json_object(nt.topology),
            "max_replica_resources": model_json(nt.max_replica_resources)
            if nt.max_replica_resources is not None
            else None,
            "max_gang_replicas": max_gang,
        }


def validate_generated_fleet(document: JsonObject) -> EyvanFleetConfig:
    """Validate an Eyvan-generated fleet document without hand-written YAML warnings."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="max_workers: 0 means unbounded", category=UserWarning)
        return EyvanFleetConfig.model_validate(document)


__all__ = (
    "MAX_POOL_WORKERS",
    "AutoscalingDefaults",
    "CpuNodeType",
    "EyvanFleetConfig",
    "GpuNodeType",
    "NodeType",
    "ProviderConfig",
    "TpuNodeType",
    "validate_fleet_name",
    "validate_generated_fleet",
)
