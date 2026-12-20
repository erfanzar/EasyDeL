# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Asynchronous typed Eyvan SDK client."""

from __future__ import annotations

import asyncio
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
from eyvan.sdk.client.transport import AsyncApiTransport, EyvanUnavailableError, read_deadline
from eyvan.sdk.client.types import QueryParams
from eyvan.server.api.schemas import (
    CapacityPoolResponse,
    CapacityResolveRequest,
    WorkloadEstimateRequest,
    WorkloadSubmitRequest,
)
from eyvan.server.service.state import TERMINAL_WORKLOAD_STATES
from eyvan.worker.runtime.callables import CallableArtifact

AsyncWorkloadObserver: tp.TypeAlias = tp.Callable[[WorkloadRecord], tp.Awaitable[None]]
_ModelT = tp.TypeVar("_ModelT", bound=BaseModel)


class AsyncEyvanClient:
    """Asynchronous Eyvan API client for services and notebooks."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        *,
        identity: ClientIdentity | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._transport = AsyncApiTransport(base_url, identity=identity, client=client)
        self._client = self._transport.client

    async def _mutating_request(
        self, method: str, path: str, *, idempotency_key: str | None, **kwargs: tp.Any
    ) -> httpx.Response:
        return await self._transport.mutate(method, path, idempotency_key=idempotency_key, **kwargs)

    async def _mutate_model(
        self, method: str, path: str, model: type[_ModelT], *, idempotency_key: str | None, **kwargs: tp.Any
    ) -> _ModelT:
        return model.model_validate(
            (await self._mutating_request(method, path, idempotency_key=idempotency_key, **kwargs)).json()
        )

    async def _get_model(
        self, method: str, path: str, model: type[_ModelT], *, params: QueryParams | None = None
    ) -> _ModelT:
        return model.model_validate((await self._transport.request_checked(method, path, params=params)).json())

    async def _get_list(
        self, method: str, path: str, model: type[_ModelT], *, params: QueryParams | None = None
    ) -> list[_ModelT]:
        return [
            model.model_validate(item)
            for item in (await self._transport.request_checked(method, path, params=params)).json()
        ]

    async def submit_workload(
        self, request: WorkloadSubmitRequest, *, idempotency_key: str | None = None
    ) -> WorkloadRecord:
        return await self._mutate_model(
            "POST",
            "/api/v1/workloads",
            WorkloadRecord,
            json=workload_request_json(request),
            idempotency_key=idempotency_key,
        )

    async def upload_managed_callable(
        self, artifact: CallableArtifact, *, org_id: str, project_id: str
    ) -> StoredCallableArtifact:
        response = await self._mutating_request(
            "PUT",
            f"/api/v1/artifacts/callables/{artifact.sha256}",
            params={"org_id": org_id, "project_id": project_id},
            content=artifact.payload,
            headers={"Content-Type": "application/octet-stream"},
            idempotency_key=f"artifact-{artifact.sha256}",
        )
        return stored_callable_artifact(artifact, str(response.json()["uri"]))

    async def upload_managed_workspace(self, payload: bytes, sha256: str, *, org_id: str, project_id: str) -> str:
        response = await self._mutating_request(
            "PUT",
            f"/api/v1/artifacts/workspaces/{sha256}",
            params={"org_id": org_id, "project_id": project_id},
            content=payload,
            headers={"Content-Type": "application/gzip"},
            idempotency_key=f"workspace-{sha256}",
        )
        return str(response.json()["uri"])

    async def read_managed_artifact(self, uri: str, *, org_id: str, project_id: str) -> bytes:
        return (
            await self._transport.request_checked(
                "GET",
                f"/api/v1/artifacts/results/{managed_result_object_id(uri)}",
                params={"org_id": org_id, "project_id": project_id},
            )
        ).content

    async def run(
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
        return await self._mutate_model(
            "POST",
            f"/api/v1/fleets/{fleet_name}/node-types/{node_type}/workloads",
            WorkloadRecord,
            json=pool_request_json(req),
            idempotency_key=idempotency_key,
        )

    async def submit_pool_callable(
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
        return await self._mutate_model(
            "POST",
            f"/api/v1/fleets/{fleet_name}/callables",
            WorkloadRecord,
            json=pool_request_json(req),
            idempotency_key=idempotency_key,
        )

    async def estimate_workload(self, request: WorkloadEstimateRequest) -> WorkloadEstimate:
        return WorkloadEstimate.model_validate(
            (
                await self._transport.request_checked("POST", "/api/v1/workloads/estimate", json=model_json(request))
            ).json()
        )

    async def list_workloads(
        self, *, org_id: str, project_id: str, state: WorkloadState | None = None
    ) -> list[WorkloadRecord]:
        return await self._get_list(
            "GET",
            "/api/v1/workloads",
            WorkloadRecord,
            params=workload_list_params(org_id=org_id, project_id=project_id, state=state),
        )

    async def resolve_capacity(self, *, org_id: str, project_id: str, capacity: CapacityIntent) -> CapacityDecision:
        """Preview an exact capacity request in the given scope without reserving it."""
        request = CapacityResolveRequest(org_id=org_id, project_id=project_id, capacity=capacity)
        response = await self._transport.request_checked(
            "POST", "/api/v1/capacity/resolve", json=model_json(request, exclude_none=True)
        )
        return CapacityDecision.model_validate(response.json())

    async def list_capacity(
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
            for item in (await self._transport.request_checked("GET", "/api/v1/capacity", params=params)).json()["pools"]
        ]

    async def get_workload(self, workload_id: str) -> WorkloadRecord:
        return await self._get_model("GET", f"/api/v1/workloads/{workload_id}", WorkloadRecord)

    async def get_workload_progress(self, workload_id: str) -> WorkloadProgress:
        return await self._get_model("GET", f"/api/v1/workloads/{workload_id}/progress", WorkloadProgress)

    async def wait_workload(
        self,
        workload_id: str,
        *,
        timeout: float | None = None,
        poll_interval: float = 1.0,
        on_update: AsyncWorkloadObserver | None = None,
    ) -> WorkloadRecord:
        budget = WaitBudget(workload_id, timeout=timeout, poll_interval=poll_interval, grace_s=UNREACHABLE_GRACE_S)
        with read_deadline(budget.active_deadline):
            while True:
                budget.check_active_timeout()
                try:
                    workload = await self.get_workload(workload_id)
                except TimeoutError as exc:
                    budget.handle_inner_timeout(exc)
                    raise
                except EyvanUnavailableError as exc:
                    await asyncio.sleep(budget.record_unreachable(exc))
                    continue
                budget.unreachable_since = None
                budget.check_active_timeout()
                if on_update is not None:
                    remaining = (
                        max(budget.deadline - time.monotonic(), 0) if budget.active_deadline is not None else None
                    )
                    try:
                        async with asyncio.timeout(remaining):
                            await on_update(workload)
                    except TimeoutError as exc:
                        budget.handle_inner_timeout(exc)
                        raise
                budget.check_active_timeout()
                if workload.state in TERMINAL_WORKLOAD_STATES:
                    return workload
                budget.check_any_timeout()
                await asyncio.sleep(budget.next_delay())

    async def workload_action(
        self,
        workload_id: str,
        action: tp.Literal["cancel", "checkpoint", "retry"],
        *,
        idempotency_key: str | None = None,
    ) -> WorkloadRecord:
        return await self._mutate_model(
            "POST", f"/api/v1/workloads/{workload_id}/{action}", WorkloadRecord, idempotency_key=idempotency_key
        )

    async def workload_log_page(self, workload_id: str, *, after: str, limit: int) -> dict[str, tp.Any]:
        return (
            await self._transport.request_checked(
                "GET", f"/api/v1/workloads/{workload_id}/log-page", params={"after": after, "limit": limit}
            )
        ).json()

    async def workload_logs(self, workload_id: str) -> str:
        return (await self._transport.request_checked("GET", f"/api/v1/workloads/{workload_id}/logs")).text

    async def force_finalize_preemption(
        self, command_id: str, *, reason: str, idempotency_key: str | None = None
    ) -> WorkloadRecord:
        return await self._mutate_model(
            "POST",
            f"/api/v1/preemptions/{command_id}/force-finalize",
            WorkloadRecord,
            json={"reason": reason},
            idempotency_key=idempotency_key,
        )

    async def list_cells(self) -> list[CellRecord]:
        return await self._get_list("GET", "/api/v1/cells", CellRecord)

    async def cell_action(
        self,
        cell_id: str,
        action: tp.Literal["drain", "delete"],
        *,
        force: bool = False,
        idempotency_key: str | None = None,
    ) -> CellRecord:
        method, path = cell_action_target(cell_id, action, force=force)
        return await self._mutate_model(method, path, CellRecord, idempotency_key=idempotency_key)

    async def list_leases(self, *, org_id: str, project_id: str) -> list[LeaseRecord]:
        return await self._get_list(
            "GET", "/api/v1/leases", LeaseRecord, params={"org_id": org_id, "project_id": project_id}
        )

    async def list_events(self, *, org_id: str, project_id: str, after_sequence: int = 0) -> list[AuditEvent]:
        return await self._get_list(
            "GET",
            "/api/v1/events",
            AuditEvent,
            params={"org_id": org_id, "project_id": project_id, "after_sequence": after_sequence},
        )

    async def list_budgets(self, *, org_id: str) -> list[BudgetRecord]:
        return await self._get_list("GET", "/api/v1/budgets", BudgetRecord, params={"org_id": org_id})

    async def list_policies(self, *, org_id: str) -> list[PolicyRecord]:
        return await self._get_list("GET", "/api/v1/policies", PolicyRecord, params={"org_id": org_id})

    async def aclose(self) -> None:
        await self._transport.aclose()

    async def __aenter__(self) -> AsyncEyvanClient:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()


__all__ = ("AsyncEyvanClient",)
