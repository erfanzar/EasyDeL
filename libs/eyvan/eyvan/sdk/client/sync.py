# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Synchronous typed Eyvan SDK client."""

from __future__ import annotations

import time
import typing as tp

import httpx
from pydantic import BaseModel

from eyvan._internal.json_types import model_json
from eyvan.artifacts import StoredCallableArtifact
from eyvan.capacity.intent import CapacityDecision, CapacityIntent
from eyvan.records import (
    AuditEvent,
    BudgetRecord,
    CallableExecution,
    CapacityClass,
    CellRecord,
    LeaseRecord,
    PolicyRecord,
    WorkloadEstimate,
    WorkloadProgress,
    WorkloadRecord,
    WorkloadState,
)
from eyvan.sdk.client.identity import ClientIdentity
from eyvan.sdk.client.requests import (
    UNREACHABLE_GRACE_S,
    WaitBudget,
    capacity_list_params,
    cell_action_target,
    managed_result_object_id,
    pool_callable_request,
    pool_request_json,
    pool_workload_request,
    stored_callable_artifact,
    workload_list_params,
    workload_request_json,
)
from eyvan.sdk.client.transport import EyvanUnavailableError, SyncApiTransport, read_deadline
from eyvan.sdk.client.types import QueryParams
from eyvan.server.api.schemas import (
    CapacityPoolResponse,
    CapacityResolveRequest,
    StorageConfigUpdateRequest,
    StorageMonitoringUpdateRequest,
    StorageStatusResponse,
    WorkloadEstimateRequest,
    WorkloadSubmitRequest,
)
from eyvan.server.service.state import TERMINAL_WORKLOAD_STATES
from eyvan.worker.runtime.callables import CallableArtifact

WorkloadObserver: tp.TypeAlias = tp.Callable[[WorkloadRecord], None]
_ModelT = tp.TypeVar("_ModelT", bound=BaseModel)


class EyvanClient:
    """Synchronous Eyvan API client."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        *,
        identity: ClientIdentity | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self._transport = SyncApiTransport(base_url, identity=identity, client=client)
        self._client = self._transport.client

    def _mutating_request(
        self, method: str, path: str, *, idempotency_key: str | None, **kwargs: tp.Any
    ) -> httpx.Response:
        return self._transport.mutate(method, path, idempotency_key=idempotency_key, **kwargs)

    def _mutate_model(
        self, method: str, path: str, model: type[_ModelT], *, idempotency_key: str | None, **kwargs: tp.Any
    ) -> _ModelT:
        return model.model_validate(
            self._mutating_request(method, path, idempotency_key=idempotency_key, **kwargs).json()
        )

    def _get_model(self, method: str, path: str, model: type[_ModelT], *, params: QueryParams | None = None) -> _ModelT:
        return model.model_validate(self._transport.request_checked(method, path, params=params).json())

    def _get_list(
        self, method: str, path: str, model: type[_ModelT], *, params: QueryParams | None = None
    ) -> list[_ModelT]:
        return [
            model.model_validate(item) for item in self._transport.request_checked(method, path, params=params).json()
        ]

    def submit_workload(self, request: WorkloadSubmitRequest, *, idempotency_key: str | None = None) -> WorkloadRecord:
        return self._mutate_model(
            "POST",
            "/api/v1/workloads",
            WorkloadRecord,
            json=workload_request_json(request),
            idempotency_key=idempotency_key,
        )

    def estimate_workload(self, request: WorkloadEstimateRequest) -> WorkloadEstimate:
        return WorkloadEstimate.model_validate(
            self._transport.request_checked("POST", "/api/v1/workloads/estimate", json=model_json(request)).json()
        )

    def upload_managed_callable(
        self, artifact: CallableArtifact, *, org_id: str, project_id: str
    ) -> StoredCallableArtifact:
        response = self._mutating_request(
            "PUT",
            f"/api/v1/artifacts/callables/{artifact.sha256}",
            params={"org_id": org_id, "project_id": project_id},
            content=artifact.payload,
            headers={"Content-Type": "application/octet-stream"},
            idempotency_key=f"artifact-{artifact.sha256}",
        )
        return stored_callable_artifact(artifact, str(response.json()["uri"]))

    def upload_managed_workspace(self, payload: bytes, sha256: str, *, org_id: str, project_id: str) -> str:
        response = self._mutating_request(
            "PUT",
            f"/api/v1/artifacts/workspaces/{sha256}",
            params={"org_id": org_id, "project_id": project_id},
            content=payload,
            headers={"Content-Type": "application/gzip"},
            idempotency_key=f"workspace-{sha256}",
        )
        return str(response.json()["uri"])

    def read_managed_artifact(self, uri: str, *, org_id: str, project_id: str) -> bytes:
        return self._transport.request_checked(
            "GET",
            f"/api/v1/artifacts/results/{managed_result_object_id(uri)}",
            params={"org_id": org_id, "project_id": project_id},
        ).content

    def run(
        self,
        fleet_name: str,
        node_type: str,
        command: str,
        *,
        org_id: str,
        project_id: str,
        idempotency_key: str | None = None,
        **options: tp.Any,
    ) -> WorkloadRecord:
        req = pool_workload_request(org_id=org_id, project_id=project_id, command=command, **options)
        return self._mutate_model(
            "POST",
            f"/api/v1/fleets/{fleet_name}/node-types/{node_type}/workloads",
            WorkloadRecord,
            json=pool_request_json(req),
            idempotency_key=idempotency_key,
        )

    def submit_pool_callable(
        self,
        fleet_name: str,
        accelerator_type: str,
        execution: CallableExecution,
        *,
        org_id: str,
        project_id: str,
        pods: int = 1,
        capacity_class: CapacityClass = CapacityClass.SPOT,
        atomic: bool = False,
        idempotency_key: str | None = None,
        **options: tp.Any,
    ) -> WorkloadRecord:
        req = pool_callable_request(
            org_id=org_id,
            project_id=project_id,
            accelerator_type=accelerator_type,
            pods=pods,
            atomic=atomic,
            capacity_class=capacity_class,
            execution=execution,
            **options,
        )
        return self._mutate_model(
            "POST",
            f"/api/v1/fleets/{fleet_name}/callables",
            WorkloadRecord,
            json=pool_request_json(req),
            idempotency_key=idempotency_key,
        )

    def list_workloads(
        self, *, org_id: str, project_id: str, state: WorkloadState | None = None
    ) -> list[WorkloadRecord]:
        return self._get_list(
            "GET",
            "/api/v1/workloads",
            WorkloadRecord,
            params=workload_list_params(org_id=org_id, project_id=project_id, state=state),
        )

    def resolve_capacity(self, *, org_id: str, project_id: str, capacity: CapacityIntent) -> CapacityDecision:
        """Preview an exact capacity request in the given scope without reserving it."""
        request = CapacityResolveRequest(org_id=org_id, project_id=project_id, capacity=capacity)
        response = self._transport.request_checked(
            "POST", "/api/v1/capacity/resolve", json=model_json(request, exclude_none=True)
        )
        return CapacityDecision.model_validate(response.json())

    def list_capacity(
        self,
        *,
        org_id: str,
        project_id: str,
        accelerator_type: str | None = None,
        capacity_class: CapacityClass | None = None,
        legacy_only: bool = False,
    ) -> list[CapacityPoolResponse]:
        params = capacity_list_params(
            org_id=org_id,
            project_id=project_id,
            accelerator_type=accelerator_type,
            capacity_class=capacity_class,
            legacy_only=legacy_only,
        )
        return [
            CapacityPoolResponse.model_validate(item)
            for item in self._transport.request_checked("GET", "/api/v1/capacity", params=params).json()["pools"]
        ]

    def get_workload(self, workload_id: str) -> WorkloadRecord:
        return self._get_model("GET", f"/api/v1/workloads/{workload_id}", WorkloadRecord)

    def get_workload_progress(self, workload_id: str) -> WorkloadProgress:
        return self._get_model("GET", f"/api/v1/workloads/{workload_id}/progress", WorkloadProgress)

    def wait_workload(
        self,
        workload_id: str,
        *,
        timeout: float | None = None,
        poll_interval: float = 1.0,
        on_update: WorkloadObserver | None = None,
    ) -> WorkloadRecord:
        budget = WaitBudget(workload_id, timeout=timeout, poll_interval=poll_interval, grace_s=UNREACHABLE_GRACE_S)
        with read_deadline(budget.active_deadline):
            while True:
                budget.check_active_timeout()
                try:
                    workload = self.get_workload(workload_id)
                except TimeoutError as exc:
                    budget.handle_inner_timeout(exc)
                    raise
                except EyvanUnavailableError as exc:
                    time.sleep(budget.record_unreachable(exc))
                    continue
                budget.unreachable_since = None
                budget.check_active_timeout()
                if on_update is not None:
                    on_update(workload)
                budget.check_active_timeout()
                if workload.state in TERMINAL_WORKLOAD_STATES:
                    return workload
                budget.check_any_timeout()
                time.sleep(budget.next_delay())

    def workload_action(
        self,
        workload_id: str,
        action: tp.Literal["cancel", "checkpoint", "retry"],
        *,
        idempotency_key: str | None = None,
    ) -> WorkloadRecord:
        return self._mutate_model(
            "POST", f"/api/v1/workloads/{workload_id}/{action}", WorkloadRecord, idempotency_key=idempotency_key
        )

    def workload_log_page(self, workload_id: str, *, after: str, limit: int) -> dict[str, tp.Any]:
        return self._transport.request_checked(
            "GET", f"/api/v1/workloads/{workload_id}/log-page", params={"after": after, "limit": limit}
        ).json()

    def workload_logs(self, workload_id: str) -> str:
        return self._transport.request_checked("GET", f"/api/v1/workloads/{workload_id}/logs").text

    def force_finalize_preemption(
        self, command_id: str, *, reason: str, idempotency_key: str | None = None
    ) -> WorkloadRecord:
        return self._mutate_model(
            "POST",
            f"/api/v1/preemptions/{command_id}/force-finalize",
            WorkloadRecord,
            json={"reason": reason},
            idempotency_key=idempotency_key,
        )

    def list_cells(self) -> list[CellRecord]:
        return self._get_list("GET", "/api/v1/cells", CellRecord)

    def cell_action(
        self,
        cell_id: str,
        action: tp.Literal["drain", "delete"],
        *,
        force: bool = False,
        idempotency_key: str | None = None,
    ) -> CellRecord:
        method, path = cell_action_target(cell_id, action, force=force)
        return self._mutate_model(method, path, CellRecord, idempotency_key=idempotency_key)

    def list_leases(self, *, org_id: str, project_id: str) -> list[LeaseRecord]:
        return self._get_list("GET", "/api/v1/leases", LeaseRecord, params={"org_id": org_id, "project_id": project_id})

    def list_events(self, *, org_id: str, project_id: str, after_sequence: int = 0) -> list[AuditEvent]:
        return self._get_list(
            "GET",
            "/api/v1/events",
            AuditEvent,
            params={"org_id": org_id, "project_id": project_id, "after_sequence": after_sequence},
        )

    def list_budgets(self, *, org_id: str) -> list[BudgetRecord]:
        return self._get_list("GET", "/api/v1/budgets", BudgetRecord, params={"org_id": org_id})

    def list_policies(self, *, org_id: str) -> list[PolicyRecord]:
        return self._get_list("GET", "/api/v1/policies", PolicyRecord, params={"org_id": org_id})

    def get_storage_status(self) -> StorageStatusResponse:
        return self._get_model("GET", "/api/v1/storage/status", StorageStatusResponse)

    def update_storage_config(
        self,
        *,
        project: str | None = None,
        clear_project: bool = False,
        auto_create: bool | None = None,
        monitoring_bucket: str | None = None,
        monitoring_location: str | None = None,
        monitoring_prefix: str | None = None,
        clear_monitoring: bool = False,
        regional: dict[str, str] | None = None,
        remove_regions: list[str] | None = None,
        replace_regional: bool = False,
    ) -> StorageStatusResponse:
        fields: dict[str, tp.Any] = {}
        if project is not None:
            fields["project"] = project
        if clear_project:
            fields["clear_project"] = True
        if auto_create is not None:
            fields["auto_create"] = auto_create
        if clear_monitoring:
            fields["clear_monitoring"] = True
        elif any(v is not None for v in (monitoring_bucket, monitoring_location, monitoring_prefix)):
            mon_fields: dict[str, tp.Any] = {}
            if monitoring_bucket is not None:
                mon_fields["bucket"] = monitoring_bucket
            if monitoring_location is not None:
                mon_fields["location"] = monitoring_location
            if monitoring_prefix is not None:
                mon_fields["prefix"] = monitoring_prefix
            fields["monitoring"] = StorageMonitoringUpdateRequest.model_validate(mon_fields)
        if regional is not None:
            fields["regional"] = dict(regional)
        if remove_regions is not None:
            fields["remove_regions"] = list(remove_regions)
        if replace_regional:
            fields["replace_regional"] = True
        body = StorageConfigUpdateRequest.model_validate(fields)
        return self._mutate_model(
            "PATCH",
            "/api/v1/storage/config",
            StorageStatusResponse,
            idempotency_key=None,
            json=body.model_dump(mode="json", exclude_unset=True),
        )

    def close(self) -> None:
        self._transport.close()

    def __enter__(self) -> EyvanClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


__all__ = ("EyvanClient",)
