# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Opt-in single-node Slurm allocations. The trusted site owns transport and worker verification."""

from __future__ import annotations

import re
import typing as tp
from dataclasses import dataclass
from datetime import datetime
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from eyvan._internal.compat import UTC, StrEnum
from eyvan._internal.json_types import JsonObject, JsonValue, is_json_object, model_json
from eyvan.capacity import CapacityStatus as Status
from eyvan.capacity.drivers._common import (
    FencedCapacityDriverBase,
    absent_observation,
    attach_accelerator_metadata,
    is_positive_int,
    status_observation,
)
from eyvan.capacity.drivers.base import (
    CapacityProviderError,
    CellCapabilities,
    CellObservation,
    MutationContext,
    StaleMutationError,
)
from eyvan.capacity.drivers.base import CapacityProviderFailureCode as Failure
from eyvan.capacity.fleet_state import FleetCellRecord, FleetStateStore
from eyvan.capacity.hardware_catalog import shape_for

_Label = tp.Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")]


class SlurmProfile(BaseModel):
    """One exact operator-approved allocation, not caller-provided scheduler arguments."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    site: _Label
    profile: _Label
    cluster: _Label
    account: _Label
    partition: _Label
    qos: _Label
    accelerator_type: _Label
    node_count: int = Field(ge=1, le=1)
    gpu_count: int = Field(gt=0)
    time_limit_minutes: int = Field(gt=0)

    @model_validator(mode="after")
    def _check_shape(self) -> tp.Self:
        shape = shape_for(self.accelerator_type)
        if not shape or shape.kind != "gpu" or shape.hosts != 1 or shape.devices_per_host != self.gpu_count:
            raise ValueError("Slurm requires one catalog GPU host with exactly gpu_count devices")
        return self


class SlurmRequest(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    profile: SlurmProfile
    cell_id: str = Field(min_length=1)
    provider_generation: int = Field(ge=0)
    ownership_id: str = Field(pattern=r"^[0-9a-f]{32}$")


class SlurmState(StrEnum):
    SCHEDULED = "scheduled"
    RUNNING = "running"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"
    TIMEOUT = "timeout"
    PREEMPTED = "preempted"


_TERMINAL = frozenset(
    {SlurmState.COMPLETED, SlurmState.CANCELLED, SlurmState.FAILED, SlurmState.TIMEOUT, SlurmState.PREEMPTED}
)


@dataclass(frozen=True, slots=True)
class SlurmJob:
    request: SlurmRequest
    job_id: str
    state: SlurmState
    verified_worker_endpoint: str | None = None


class SlurmSite(tp.Protocol):
    """Bounded calls; return unique, independently verified evidence or None, never infer absence."""

    def submit(self, request: SlurmRequest) -> SlurmJob | None: ...
    def lookup(self, request: SlurmRequest) -> SlurmJob | None: ...
    def cancel(self, request: SlurmRequest, job_id: str) -> SlurmJob | None:
        """Atomically cancel only if both ownership and job ID still match; a receipt is not terminal."""
        ...


@dataclass(frozen=True, slots=True)
class SlurmPlugin:
    profile: SlurmProfile
    site: SlurmSite
    abi_version = "1.0"
    backend_names = ("slurm",)

    def create(self, name: str, *, state: FleetStateStore, settings: object) -> SlurmCapacityDriver:
        if name != "slurm":
            raise ValueError("Slurm plugin only serves slurm")
        return SlurmCapacityDriver(state, profile=self.profile, site=self.site)


def _matches(job: SlurmJob | None, request: SlurmRequest, job_id: JsonValue) -> tp.TypeGuard[SlurmJob]:
    return (
        isinstance(job, SlurmJob)
        and job.request == request
        and isinstance(job.state, SlurmState)
        and isinstance(job.job_id, str)
        and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", job.job_id))
        and job_id in (None, job.job_id)
    )


class SlurmCapacityDriver(FencedCapacityDriverBase):
    provider_name = "slurm"
    execution_backend = "eyvan-native"
    capacity_classes = ("on-demand",)

    def __init__(self, state: FleetStateStore, *, profile: SlurmProfile, site: SlurmSite) -> None:
        super().__init__(state)
        self.profile = profile
        self.site = site

    def capabilities(self) -> CellCapabilities:
        return CellCapabilities(
            provider=self.provider_name,
            executor=self.execution_backend,
            accelerator_types=("gpu",),
            capacity_classes=self.capacity_classes,
            capacity_backends=(self.provider_name,),
            max_gang_replicas=1,
            supports_checkpoint=False,
            resource_enforcement="none",
        )

    def _validate(self, desired: tp.Mapping[str, JsonValue]) -> None:
        self._validate_contract(desired)
        if ("provider_options" in desired) == ("provider_config" in desired):
            raise ValueError("supply exactly one Slurm options block")
        if desired.keys() & (SlurmProfile.model_fields.keys() - {"accelerator_type"} | {"script", "command", "wrap"}):
            raise ValueError("only structured Slurm options are accepted")
        options = self._options(desired).copy()
        shape = desired.get("accelerator_type")
        for key in ("gpu_type", "machine_type", "accelerator_type"):
            if options.pop(key, shape) != shape:
                raise ValueError("conflicting Slurm GPU shape")
        if SlurmProfile.model_validate({**options, "accelerator_type": shape}) != self.profile:
            raise ValueError("allocation does not match the approved Slurm profile")
        workers = desired.get("worker_count", 1)
        if not is_positive_int(workers) or workers != 1:
            raise ValueError("Slurm requires one worker")
        if "capacity" in desired:
            capacity = desired["capacity"]
            if (
                not is_json_object(capacity)
                or not is_positive_int(gpu := capacity.get("gpu"))
                or gpu != self.profile.gpu_count
            ):
                raise ValueError("capacity.gpu must match the Slurm GPU allocation")

    def _request(self, record: FleetCellRecord) -> SlurmRequest:
        request = SlurmRequest.model_validate(record.metadata.get("slurm_request"))
        if (
            request.profile != self.profile
            or request.cell_id != record.name
            or request.provider_generation != record.provider_generation
            or record.accelerator_type != request.profile.accelerator_type
            or "slurm_job_id" not in record.metadata
            or record.metadata.get("capacity_backend") != self.provider_name
        ):
            raise StaleMutationError("Slurm allocation does not belong to this site, profile or cell")
        return request

    def _recheck(self, record: FleetCellRecord) -> None:
        if self.state.get(record.name) != record:
            raise StaleMutationError("Slurm ownership changed during allocation operation")
        self.state.require_lease()

    def _save(self, record: FleetCellRecord, **changes: JsonValue) -> FleetCellRecord:
        self.state.require_lease()

        def update(current: FleetCellRecord) -> None:
            if current != record:
                raise StaleMutationError("Slurm record changed during site call")
            current.metadata.update(changes)

        return self.state.mutate_record(record.name, update)

    def apply_capacity(
        self, cell_id: str, desired: tp.Mapping[str, JsonValue], context: MutationContext
    ) -> CellObservation:
        self._validate(desired)
        with self._exclusive_lease(cell_id, "apply"):
            if record := self.state.get(cell_id):
                self._accept_mutation(record, context)
                if record.generation != context.generation or record.desired_state != "up":
                    raise StaleMutationError("release the previous Slurm allocation before applying another")
                return self._poll(record)

            request = SlurmRequest(
                profile=self.profile, cell_id=cell_id, provider_generation=context.generation, ownership_id=uuid4().hex
            )

            def claim(current: FleetCellRecord) -> None:
                if current != FleetCellRecord(name=cell_id):
                    raise StaleMutationError("Slurm cell already claimed")
                self._stamp(current, context)
                current.provider_generation = context.generation
                current.accelerator_type = self.profile.accelerator_type
                current.capacity_class = self.capacity_classes[0]
                current.state = Status.WAITING
                current.metadata = {
                    "capacity_backend": self.provider_name,
                    "slurm_request": model_json(request),
                    "slurm_job_id": None,
                }

            # Only the writer of this intent may submit, even if it dies before the call.
            record = self._mutate_or_create_locked(cell_id, claim, context)
            self._recheck(record)
            return self._poll(record, submit=True)

    def observe(self, cell_id: str) -> CellObservation:
        with self._exclusive_lease(cell_id, "observe"):
            record = self.state.get(cell_id)
            return self._poll(record) if record else absent_observation(cell_id)

    def reconcile(self, cell_id: str, context: MutationContext) -> CellObservation:
        with self._exclusive_lease(cell_id, "reconcile"):
            if not (record := self.state.get(cell_id)):
                return absent_observation(cell_id)
            self._accept_mutation(record, context)
            if record.generation != context.generation:
                raise StaleMutationError("reconcile requires the current Slurm generation")
            return self._poll(record, cleanup=context if record.state is Status.DELETING else None)

    def drain(self, cell_id: str, context: MutationContext) -> CellObservation:
        def drain(current: FleetCellRecord) -> None:
            self._request(current)
            if current.state is Status.DELETING:
                raise StaleMutationError("cannot drain a deleting Slurm allocation")
            current.desired_state = "down"
            current.state = Status.DRAINING
            self._stamp(current, context)

        with self._exclusive_lease(cell_id, "drain"):
            record = self.state.drain_record(cell_id, context.generation, context.fencing_token, drain)
            return self._observation(record, Status.DRAINING) if record else absent_observation(cell_id)

    def release(self, cell_id: str, context: MutationContext) -> CellObservation:
        with self._exclusive_lease(cell_id, "release"):
            if not self.state.get(cell_id):
                return self._finish_release(cell_id, context, None)

            def mark(current: FleetCellRecord) -> None:
                self._accept_mutation(current, context)
                self._request(current)
                current.desired_state = "down"
                current.state = Status.DELETING
                self._stamp(current, context)

            # A drain tombstone can share this generation with the still-live record.
            record = self.state.mutate_record(cell_id, mark)
            return self._poll(record, cleanup=context)

    def _finish_release(
        self, cell_id: str, context: MutationContext, expected: FleetCellRecord | None
    ) -> CellObservation:
        # Compare the exact allocation, not only the generation, inside the tombstone write.
        self.state.require_lease()
        if not self.state.tombstone_record(
            cell_id, context.generation, context.fencing_token, lambda cur: cur == expected
        ):
            raise StaleMutationError("Slurm ownership changed before release")
        return status_observation(cell_id, Status.RELEASED, context.generation)

    def _poll(
        self, record: FleetCellRecord, *, submit: bool = False, cleanup: MutationContext | None = None
    ) -> CellObservation:
        request = self._request(record)
        if record.state is Status.DRAINING:
            return self._observation(record, Status.DRAINING)
        deleting = record.state is Status.DELETING
        try:
            job = self.site.submit(request) if submit else self.site.lookup(request)
        except (TimeoutError, CapacityProviderError) as exc:
            if submit:
                if isinstance(exc, CapacityProviderError):
                    raise
                raise CapacityProviderError("Slurm submission timed out", code=Failure.PROVIDER_UNAVAILABLE) from exc
            job = None
        self._recheck(record)
        if not _matches(job, request, record.metadata.get("slurm_job_id")):
            if submit:
                raise CapacityProviderError("unconfirmed Slurm submission", code=Failure.PROVIDER_UNAVAILABLE)
            state = Status.UNAVAILABLE if job is None else Status.NEEDS_RECREATE
            return self._observation(
                record,
                Status.DELETING if deleting else state,
                "Slurm ownership unconfirmed",
                Failure.PROVIDER_UNAVAILABLE,
            )
        terminal = job.state in _TERMINAL
        if record.metadata.get("slurm_terminal") and not terminal:
            return self._observation(
                record,
                Status.DELETING if deleting else Status.UNAVAILABLE,
                "Slurm report contradicts terminal evidence",
                Failure.PROVIDER_UNAVAILABLE,
            )
        if record.metadata["slurm_job_id"] is None or (terminal and not record.metadata.get("slurm_terminal")):
            record = self._save(record, slurm_job_id=job.job_id, slurm_terminal=terminal)
        if cleanup:
            if not terminal:
                self._recheck(record)
                try:
                    result = self.site.cancel(request, job.job_id)
                except (TimeoutError, CapacityProviderError):
                    result = None
                self._recheck(record)
                if not _matches(result, request, job.job_id) or result.state not in _TERMINAL:
                    return self._observation(
                        record, Status.DELETING, "Slurm cancellation not confirmed", Failure.PROVIDER_UNAVAILABLE
                    )
            return self._finish_release(record.name, cleanup, record)
        if deleting:
            return self._observation(record, Status.DELETING, "awaiting Slurm cleanup")
        if terminal:
            failure = Failure.PREEMPTED if job.state is SlurmState.PREEMPTED else Failure.PROVIDER_ERROR
            return self._observation(record, Status.NEEDS_RECREATE, f"Slurm job {job.state}", failure)
        if job.state is SlurmState.RUNNING:
            endpoint = job.verified_worker_endpoint
            if (
                isinstance(endpoint, str)
                and (match := re.fullmatch(r"https?://[A-Za-z0-9][A-Za-z0-9.-]*:([0-9]{1,5})", endpoint))
                and 0 < int(match[1]) <= 65535
            ):
                return self._observation(record, Status.HEALTHY, endpoint=endpoint)
            return self._observation(record, Status.EXECUTION_CONNECTING, "awaiting verified site worker")
        return self._observation(record, Status.WAITING, "Slurm job scheduled")

    def _observation(
        self,
        record: FleetCellRecord,
        state: Status,
        detail: str = "",
        failure: Failure | None = None,
        *,
        endpoint: str | None = None,
    ) -> CellObservation:
        metadata: JsonObject = {
            "provider": self.provider_name,
            "capacity_backend": self.provider_name,
            "provider_generation": record.provider_generation,
            "slurm_job_id": record.metadata.get("slurm_job_id"),
            "native_worker_endpoints": [endpoint] if endpoint else [],
        }
        attach_accelerator_metadata(metadata, record.accelerator_type)
        return CellObservation(
            cell_id=record.name,
            state=state,
            generation=record.generation,
            observed_at=datetime.now(UTC),
            detail=detail,
            failure_code=failure,
            execution_endpoint=endpoint,
            runtime_process_count=1 if endpoint else None,
            metadata=metadata,
        )
