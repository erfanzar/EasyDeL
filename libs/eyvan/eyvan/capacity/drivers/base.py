# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Backend-neutral contracts for capacity and execution cells."""

from __future__ import annotations

import logging
import typing as tp
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime

from typing_extensions import TypedDict

from eyvan._internal.compat import StrEnum
from eyvan._internal.json_types import JsonObject, JsonValue
from eyvan.capacity import CapacityStatus
from eyvan.domain.availability import ProvisionOutcome

logger = logging.getLogger(__name__)

_EXECUTION_BACKEND_ALIASES: dict[str, str] = {
    "local": "native-local",
    "local-process": "native-local",
    "native": "eyvan-native",
    "native-remote": "eyvan-native",
    "native-worker": "eyvan-native",
    "eyvan": "eyvan-native",
    "colab": "colab-cli",
    "colab-cli": "colab-cli",
    "google-colab": "colab-cli",
    "ray": "ray-jobs",
    "rayjobs": "ray-jobs",
}
_AGENT_FAMILY_ALIASES: dict[str, str] = {
    **dict.fromkeys(("gcp", "gcp-tpu", "gcp-attach", "tpu", "gcp-compute", "compute"), "gcp"),
    **dict.fromkeys(("kubernetes", "k8s"), "kubernetes"),
    **dict.fromkeys(("aws", "aws-ec2", "ec2"), "aws"),
    **dict.fromkeys(("azure", "azure-vm"), "azure"),
    **dict.fromkeys(("colab", "colab-cli", "google-colab"), "colab"),
}


def canonical_execution_backend(name: str) -> str:
    norm = name.strip().lower().replace("_", "-")
    return _EXECUTION_BACKEND_ALIASES.get(norm, norm)


def capacity_backend_agent_family(name: str) -> str:
    norm = name.strip().lower().replace("_", "-")
    return _AGENT_FAMILY_ALIASES.get(norm, norm)


@dataclass(frozen=True, slots=True)
class BackendCapabilities:
    multi_worker_cells: bool = False
    max_workers_per_cell: int = 1
    existing_hardware: bool = False


_DEFAULT_BACKEND_CAPABILITIES = BackendCapabilities()
_BACKEND_CAPABILITIES: dict[str, BackendCapabilities] = {
    "gcp-tpu": BackendCapabilities(multi_worker_cells=True, max_workers_per_cell=256),
    "gcp-compute": _DEFAULT_BACKEND_CAPABILITIES,
    "aws-ec2": _DEFAULT_BACKEND_CAPABILITIES,
    "azure-vm": _DEFAULT_BACKEND_CAPABILITIES,
    "local": _DEFAULT_BACKEND_CAPABILITIES,
    "colab": _DEFAULT_BACKEND_CAPABILITIES,
    "kubernetes": BackendCapabilities(multi_worker_cells=True, max_workers_per_cell=512),
    "onprem-ssh": BackendCapabilities(multi_worker_cells=True, max_workers_per_cell=512, existing_hardware=True),
    "manual": BackendCapabilities(multi_worker_cells=True, max_workers_per_cell=512, existing_hardware=True),
    "gcp-attach": BackendCapabilities(existing_hardware=True),
}


def backend_capabilities(name: str | None) -> BackendCapabilities:
    return (
        _BACKEND_CAPABILITIES.get(name.strip().lower().replace("_", "-"), _DEFAULT_BACKEND_CAPABILITIES)
        if name
        else _DEFAULT_BACKEND_CAPABILITIES
    )


def providers_hosting_multi_worker_cells() -> frozenset[str]:
    return frozenset(capacity_backend_agent_family(n) for n, c in _BACKEND_CAPABILITIES.items() if c.multi_worker_cells)


def max_multi_worker_cell_width() -> int:
    return max((c.max_workers_per_cell for c in _BACKEND_CAPABILITIES.values()), default=1)


class StaleMutationError(RuntimeError):
    """Reject a mutation that does not own the persisted generation fence."""


class DriverBusyError(RuntimeError):
    """A shared driver mutation lease is currently owned elsewhere."""


class CapacityProviderFailureCode(StrEnum):
    PROVIDER_ERROR = "provider_error"
    QUEUE_ADMISSION_DENIED = "queue_admission_denied"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    CONFIGURATION = "configuration"
    STOCKOUT = "stockout"
    QUOTA_EXCEEDED = "quota_exceeded"
    PREEMPTED = "preempted"


_PROVISION_OUTCOMES: dict[CapacityProviderFailureCode, ProvisionOutcome] = {
    CapacityProviderFailureCode.STOCKOUT: ProvisionOutcome.STOCKOUT,
    CapacityProviderFailureCode.QUOTA_EXCEEDED: ProvisionOutcome.QUOTA_ERROR,
    CapacityProviderFailureCode.PREEMPTED: ProvisionOutcome.INTERRUPTED,
}
_DIAGNOSTIC_QUOTA_SIGNATURES = (
    "quota exceeded",
    "quota has been exceeded",
    "quota_exceeded",
    "exceeds allocated quota",
    "quota limit has been reached",
)
_DIAGNOSTIC_STOCKOUT_SIGNATURES = (
    "stockout",
    "does not have enough resources available",
    "zone_resource_pool_exhausted",
    "resource pool exhausted",
    "insufficient capacity available",
    "no more resources available in zone",
    "capacity is not available in zone",
)


def provider_failure_from_diagnostic(diagnostic: str) -> CapacityProviderFailureCode | None:
    norm = " ".join(diagnostic.casefold().split())
    if not norm:
        return None
    if any(s in norm for s in _DIAGNOSTIC_QUOTA_SIGNATURES):
        return CapacityProviderFailureCode.QUOTA_EXCEEDED
    if any(s in norm for s in _DIAGNOSTIC_STOCKOUT_SIGNATURES):
        return CapacityProviderFailureCode.STOCKOUT
    return None


def provision_outcome(
    failure_code: CapacityProviderFailureCode | None, status: CapacityStatus | None = None
) -> ProvisionOutcome:
    if failure_code is not None:
        return _PROVISION_OUTCOMES.get(failure_code, ProvisionOutcome.PROVIDER_ERROR)
    return ProvisionOutcome.QUOTA_ERROR if status is CapacityStatus.HALTED_QUOTA else ProvisionOutcome.PROVIDER_ERROR


class CapacityProviderError(RuntimeError):
    """An operator-safe diagnostic returned by an external capacity provider."""

    def __init__(
        self,
        diagnostic: str,
        *,
        code: CapacityProviderFailureCode = CapacityProviderFailureCode.PROVIDER_ERROR,
        retryable: bool | None = None,
    ) -> None:
        self.diagnostic = diagnostic.strip() or "capacity provider operation failed"
        self.code = code
        self.retryable = code is CapacityProviderFailureCode.PROVIDER_UNAVAILABLE if retryable is None else retryable
        super().__init__(self.diagnostic)


class UnsupportedCapabilityError(RuntimeError):
    """A selected backend cannot satisfy a requested capability."""


class ExecutionWorkloadStatus(StrEnum):
    PENDING = "PENDING"
    SUBMITTED = "SUBMITTED"
    RUNNING = "RUNNING"
    CHECKPOINTING = "CHECKPOINTING"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    LOST = "LOST"
    NOT_FOUND = "NOT_FOUND"
    INDETERMINATE = "INDETERMINATE"


class ExecutionWorkloadResult(TypedDict):
    remote_id: str
    status: ExecutionWorkloadStatus
    message: str


@dataclass(frozen=True, slots=True)
class ExecutionWorkloadObservation(tp.Mapping[str, JsonValue]):
    remote_id: str
    status: ExecutionWorkloadStatus
    message: str = ""

    def as_result(self) -> ExecutionWorkloadResult:
        return {"remote_id": self.remote_id, "status": self.status, "message": self.message}

    def __getitem__(self, key: str) -> JsonValue:
        if key in ("remote_id", "status", "message"):
            return tp.cast(JsonValue, getattr(self, key))
        raise KeyError(key)

    def __iter__(self) -> tp.Iterator[str]:
        return iter(("remote_id", "status", "message"))

    def __len__(self) -> int:
        return 3


ExecutionWorkloadReport: tp.TypeAlias = ExecutionWorkloadObservation | ExecutionWorkloadResult


@dataclass(frozen=True, slots=True)
class MutationContext:
    idempotency_key: str
    generation: int
    fencing_token: str
    correlation_id: str | None = field(default=None, compare=False)


MAX_IDEMPOTENCY_KEY_LENGTH = 256


def rollback_context(context: MutationContext) -> MutationContext:
    return replace(
        context, idempotency_key=f"rollback:{uuid.uuid4().hex}:{context.idempotency_key}"[:MAX_IDEMPOTENCY_KEY_LENGTH]
    )


@dataclass(frozen=True, slots=True)
class CellCapabilities:
    provider: str
    executor: str
    accelerator_types: tuple[str, ...]
    capacity_classes: tuple[str, ...]
    capacity_backends: tuple[str, ...] = ()
    supports_checkpoint: bool = True
    supports_callables: bool = False
    supports_exec: bool = False
    max_gang_replicas: int | None = None
    resource_enforcement: str = "backend"


@dataclass(frozen=True, slots=True)
class CellObservation:
    cell_id: str
    state: CapacityStatus
    generation: int
    execution_endpoint: str | None = None
    detail: str = ""
    observed_at: datetime | None = None
    metadata: JsonObject = field(default_factory=dict)
    observed_tpu_vms: int | None = None
    runtime_process_count: int | None = None
    failure_code: CapacityProviderFailureCode | None = None


CELL_ACCELERATOR_METADATA_KEY: tp.Final = "cell_accelerator"


@dataclass(frozen=True, slots=True)
class CellAccelerator:
    kind: str
    accelerator_type: str
    catalog_revision: str
    devices_per_host: int | None = None
    gpu_model: str | None = None

    def __post_init__(self) -> None:
        for f in ("kind", "accelerator_type", "catalog_revision"):
            v = getattr(self, f)
            if not isinstance(v, str) or not v.strip() or v != v.strip():
                raise ValueError(f"cell accelerator {f} must be non-empty and trimmed")
        if self.devices_per_host is not None and (
            isinstance(self.devices_per_host, bool)
            or not isinstance(self.devices_per_host, int)
            or self.devices_per_host <= 0
        ):
            raise ValueError("cell accelerator device count must be a positive integer or absent")
        if self.gpu_model is not None:
            if (
                not isinstance(self.gpu_model, str)
                or not self.gpu_model.strip()
                or self.gpu_model != self.gpu_model.strip()
            ):
                raise ValueError("cell accelerator GPU model must be non-empty and trimmed or absent")
            if self.kind != "gpu":
                raise ValueError(f"cell accelerator kind {self.kind!r} cannot name a GPU model")
        if self.kind == "gpu" and self.devices_per_host is None:
            raise ValueError("a GPU cell accelerator must state how many devices one host carries")

    @property
    def gpu_devices_per_host(self) -> int | None:
        return self.devices_per_host if self.kind == "gpu" else None

    def as_metadata(self) -> JsonObject:
        block: JsonObject = {
            "kind": self.kind,
            "accelerator_type": self.accelerator_type,
            "catalog_revision": self.catalog_revision,
        }
        if self.devices_per_host is not None:
            block["devices_per_host"] = self.devices_per_host
        if self.gpu_model is not None:
            block["gpu_model"] = self.gpu_model
        return block


def describe_cell_accelerator(
    *, accelerator_type: str | None, machine_type: str | None = None, attached_device_count: int | None = None
) -> CellAccelerator | None:
    from eyvan.capacity.hardware_catalog import hardware_catalog

    catalog = hardware_catalog()
    shape = next(
        (
            s
            for c in (accelerator_type, machine_type)
            if isinstance(c, str) and c.strip() and (s := catalog.get(c)) is not None
        ),
        None,
    )
    if shape is None or shape.devices_per_host is None:
        return None
    if attached_device_count is not None and attached_device_count != shape.devices_per_host:
        logger.warning(
            "cell accelerator %r is described by catalog row %r as %d devices per host "
            "but %d are attached; reporting the accelerator as unknown",
            accelerator_type,
            shape.accelerator_type,
            shape.devices_per_host,
            attached_device_count,
        )
        return None
    return CellAccelerator(
        kind=shape.kind,
        accelerator_type=shape.accelerator_type,
        catalog_revision=catalog.revision,
        devices_per_host=shape.devices_per_host,
        gpu_model=shape.gpu_model,
    )


def read_cell_accelerator(metadata: tp.Mapping[str, JsonValue]) -> CellAccelerator | None:
    block = metadata.get(CELL_ACCELERATOR_METADATA_KEY)
    if block is None:
        return None
    if not isinstance(block, dict):
        logger.warning("cell accelerator metadata is not a mapping; reading the accelerator as unknown")
        return None
    try:
        return CellAccelerator(
            kind=block.get("kind"),  # type: ignore[arg-type]
            accelerator_type=block.get("accelerator_type"),  # type: ignore[arg-type]
            catalog_revision=block.get("catalog_revision"),  # type: ignore[arg-type]
            devices_per_host=block.get("devices_per_host"),  # type: ignore[arg-type]
            gpu_model=block.get("gpu_model"),  # type: ignore[arg-type]
        )
    except ValueError as exc:
        logger.warning("cell accelerator metadata is unusable (%s); reading the accelerator as unknown", exc)
        return None


class CapacityDriver(tp.Protocol):
    def capabilities(self) -> CellCapabilities: ...
    def observe(self, cell_id: str) -> CellObservation: ...
    def reconcile(self, cell_id: str, context: MutationContext) -> CellObservation: ...
    def apply_capacity(
        self, cell_id: str, desired: tp.Mapping[str, JsonValue], context: MutationContext
    ) -> CellObservation: ...
    def drain(self, cell_id: str, context: MutationContext) -> CellObservation: ...
    def release(self, cell_id: str, context: MutationContext) -> CellObservation: ...


class ExecutionDriver(tp.Protocol):
    def submit(self, spec: tp.Mapping[str, JsonValue], context: MutationContext) -> str: ...
    def status(self, remote_id: str) -> ExecutionWorkloadReport: ...
    def stop(self, remote_id: str, context: MutationContext) -> None: ...
    def retire(self, remote_id: str, context: MutationContext) -> None: ...
    def checkpoint(self, remote_id: str, *, hook: str, output_uri: str | None, context: MutationContext) -> str: ...
    def logs(self, remote_id: str) -> str: ...


class ExecutionDriverResolver(tp.Protocol):
    def resolve(self, cell_id: str, observation: CellObservation) -> ExecutionDriver: ...


class CapacityProviderPlugin(tp.Protocol):
    abi_version: str
    backend_names: tp.Sequence[str]

    def create(self, name: str, *, state: tp.Any, settings: tp.Any) -> CapacityDriver: ...
