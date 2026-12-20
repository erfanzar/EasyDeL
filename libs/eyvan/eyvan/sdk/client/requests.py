# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared typed request construction and wait-loop state for Eyvan SDK clients."""

from __future__ import annotations

import time
import typing as tp

from pydantic import BaseModel

from eyvan._internal.json_types import JsonObject, model_json
from eyvan.artifacts import StoredCallableArtifact
from eyvan.artifacts.managed import ManagedArtifactKind, parse_managed_uri
from eyvan.capacity.intent import CapacityIntent
from eyvan.records import CallableExecution, CapacityClass, WorkloadState, WorkspaceRef
from eyvan.sdk.client.jobs import reject_remote_callable_signature, reject_remote_callable_signing_environment
from eyvan.sdk.client.types import QueryParams
from eyvan.server.api.schemas import PoolCallableSubmitRequest, PoolWorkloadSubmitRequest, WorkloadSubmitRequest
from eyvan.worker.runtime.callables import CallableArtifact

UNREACHABLE_GRACE_S = 90.0

_ModelT = tp.TypeVar("_ModelT", bound=BaseModel)
_OMIT_WHEN_NONE = frozenset(
    {"tpu_chips", "setup", "reclaim_policy", "cross_region_transfer_policy", "capacity", "capacity_fingerprint"}
)
_MAPPING_FIELDS = frozenset({"environment", "secret_mounts", "metadata"})


def workload_request_json(request: WorkloadSubmitRequest) -> JsonObject:
    """Leave implicit placement constraints to the review without stripping execution discriminators."""
    document = model_json(request)
    if request.capacity is not None and isinstance(spec := document["spec"], dict):
        constraints = {"capacity_class", "worker_count", "estimated_duration_seconds"}
        for field in constraints - request.spec.model_fields_set:
            spec.pop(field, None)
    return document


def pool_request_json(request: BaseModel) -> JsonObject:
    """Serialize a pool request, omitting only server-defaulted top-level fields."""

    document = model_json(request)
    for field_name in set(type(request).model_fields) - request.model_fields_set:
        document.pop(field_name, None)
    if isinstance(capacity := document.get("capacity"), dict):
        document["capacity"] = {key: value for key, value in capacity.items() if value is not None}
    return document


def _build_pool_request(model_cls: type[_ModelT], **raw: tp.Any) -> _ModelT:
    """Validate and construct a pool submit model, preserving wire omission of unset optional fields."""

    fields: dict[str, tp.Any] = {}
    for name, info in model_cls.model_fields.items():
        if name in raw:
            value = raw.pop(name)
            if name in _OMIT_WHEN_NONE and value is None:
                continue
            fields[name] = dict(value or {}) if name in _MAPPING_FIELDS else value
        elif name not in _OMIT_WHEN_NONE and not info.is_required():
            fields[name] = {} if name in _MAPPING_FIELDS else info.get_default(call_default_factory=True)
    for optional_name in _OMIT_WHEN_NONE:
        if raw.get(optional_name) is None:
            raw.pop(optional_name, None)
    if raw:
        raise TypeError(f"{model_cls.__name__} got unexpected keyword argument(s): {', '.join(sorted(raw))}")
    return model_cls(**fields)


def pool_workload_request(
    *,
    org_id: str,
    project_id: str,
    command: str,
    zone: str | None = None,
    workspace: WorkspaceRef | None = None,
    capacity: CapacityIntent | JsonObject | None = None,
    capacity_fingerprint: str | None = None,
    **common: tp.Any,
) -> PoolWorkloadSubmitRequest:
    """Build the shared pool-command request payload."""

    return _build_pool_request(
        PoolWorkloadSubmitRequest,
        org_id=org_id,
        project_id=project_id,
        command=command,
        zone=zone,
        workspace=workspace,
        capacity=capacity,
        capacity_fingerprint=capacity_fingerprint,
        **common,
    )


def pool_callable_request(
    *,
    org_id: str,
    project_id: str,
    accelerator_type: str,
    pods: int,
    capacity_class: CapacityClass,
    execution: CallableExecution,
    atomic: bool = False,
    capacity: CapacityIntent | JsonObject | None = None,
    capacity_fingerprint: str | None = None,
    **common: tp.Any,
) -> PoolCallableSubmitRequest:
    """Build the shared pool-callable request payload."""

    reject_remote_callable_signature(execution.signature)
    reject_remote_callable_signing_environment(common.get("environment"))
    return _build_pool_request(
        PoolCallableSubmitRequest,
        org_id=org_id,
        project_id=project_id,
        accelerator_type=accelerator_type,
        pods=pods,
        atomic=atomic,
        capacity_class=capacity_class,
        execution=execution,
        capacity=capacity,
        capacity_fingerprint=capacity_fingerprint,
        **common,
    )


def workload_list_params(*, org_id: str, project_id: str, state: WorkloadState | None) -> QueryParams:
    return {"org_id": org_id, "project_id": project_id, **({"state": state.value} if state else {})}


def capacity_list_params(
    *,
    org_id: str,
    project_id: str,
    accelerator_type: str | None = None,
    capacity_class: CapacityClass | None = None,
    legacy_only: bool = False,
) -> QueryParams:
    params: dict[str, str | bool] = {"org_id": org_id, "project_id": project_id}
    if accelerator_type is not None:
        params["accelerator_type"] = accelerator_type
    if capacity_class is not None:
        params["capacity_class"] = capacity_class.value
    if legacy_only:
        params["legacy_only"] = True
    return params


def managed_result_object_id(uri: str) -> str:
    reference = parse_managed_uri(uri)
    if reference.kind is not ManagedArtifactKind.RESULTS:
        raise ValueError("authenticated managed reads currently support result artifacts")
    return reference.object_id


def stored_callable_artifact(artifact: CallableArtifact, uri: str) -> StoredCallableArtifact:
    return StoredCallableArtifact(
        uri=uri,
        sha256=artifact.sha256,
        python=artifact.python,
        format_version=artifact.format_version,
        signature=artifact.signature,
    )


def cell_action_target(cell_id: str, action: tp.Literal["drain", "delete"], *, force: bool = False) -> tuple[str, str]:
    if action == "drain":
        return "POST", f"/api/v1/cells/{cell_id}/drain"
    return "DELETE", f"/api/v1/cells/{cell_id}?force=true" if force else f"/api/v1/cells/{cell_id}"


class WaitBudget:
    """Shared deadline and unreachable-grace state for sync and async ``wait_workload``."""

    __slots__ = ("deadline", "grace_s", "poll_interval", "timeout", "unreachable_since", "workload_id")

    def __init__(
        self,
        workload_id: str,
        *,
        timeout: float | None,
        poll_interval: float,
        grace_s: float = UNREACHABLE_GRACE_S,
    ) -> None:
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be non-negative")
        if poll_interval <= 0:
            raise ValueError("poll_interval must be positive")
        self.workload_id = workload_id
        self.timeout = timeout
        self.poll_interval = poll_interval
        self.grace_s = grace_s
        self.deadline = None if timeout is None else time.monotonic() + timeout
        self.unreachable_since: float | None = None

    @property
    def active_deadline(self) -> float | None:
        return self.deadline if self.timeout else None

    def timeout_error(self, *, unreachable: bool = False) -> TimeoutError:
        suffix = " and the control plane is currently unreachable" if unreachable else ""
        return TimeoutError(f"workload {self.workload_id!r} did not finish within {self.timeout:g} seconds{suffix}")

    def check_active_timeout(self) -> None:
        if self.timeout and self.deadline is not None and time.monotonic() >= self.deadline:
            raise self.timeout_error()

    def check_any_timeout(self) -> None:
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise self.timeout_error()

    def handle_inner_timeout(self, exc: TimeoutError) -> None:
        if not self.timeout or self.deadline is None or time.monotonic() < self.deadline:
            raise exc
        raise self.timeout_error() from exc

    def record_unreachable(self, exc: Exception) -> float:
        now = time.monotonic()
        if self.unreachable_since is None:
            self.unreachable_since = now
        elif now - self.unreachable_since >= self.grace_s:
            raise exc
        if self.deadline is not None and now >= self.deadline:
            raise self.timeout_error(unreachable=True) from exc
        remaining = (self.deadline - now) if self.deadline is not None else self.poll_interval
        return min(self.poll_interval, max(remaining, 0))

    def next_delay(self) -> float:
        return (
            self.poll_interval
            if self.deadline is None
            else min(self.poll_interval, max(self.deadline - time.monotonic(), 0))
        )
