# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""HTTP client for the versioned cell-agent contract."""

from __future__ import annotations

import typing as tp

import httpx
from pydantic import BaseModel, ValidationError

from eyvan._internal.json_types import JsonObject, is_json_object
from eyvan._internal.trace_context import outgoing_trace_headers
from eyvan.capacity.drivers.base import CapacityProviderFailureCode
from eyvan.identity.mtls import MutualTlsFiles
from eyvan.worker.agent import models as _m
from eyvan.worker.agent.models import AgentBuild as AgentBuild
from eyvan.worker.device_metrics import DeviceSample, DeviceScope
from eyvan.worker.device_probe import DeviceProbeRequest, decode_samples
from eyvan.worker.runtime._runtime_common import HTTP_STATUS_ERRORS, HTTP_TRANSPORT_ERRORS, build_mtls_httpx_client

_M = tp.TypeVar("_M", bound=BaseModel)
_STAGE_TIMEOUTS = {_m.CellStageAction.MEASURE: 60.0, _m.CellStageAction.STAGE: 1800.0, _m.CellStageAction.EVICT: 300.0}
_EXEC_HTTP_TIMEOUT_MARGIN_S = 30.0
_EXEC_HTTP_TIMEOUT_MAX_S = 660.0


def _wire(request: tp.Any) -> JsonObject:
    return request.model_dump(mode="json", exclude_none=True)


class CellAgentBusyError(RuntimeError): ...


class CellAgentStaleMutationError(RuntimeError): ...


class CellAgentUnsupportedCapabilityError(RuntimeError): ...


class CellAgentInvalidConfigurationError(RuntimeError): ...


class CellAgentStagingUnsupportedError(RuntimeError): ...


class CellAgentUnavailableError(RuntimeError): ...


class CellAgentCapacityProviderError(RuntimeError):
    def __init__(self, detail: str, *, code: CapacityProviderFailureCode) -> None:
        self.code = code
        super().__init__(detail)


def _json_or_empty(response: httpx.Response) -> dict[str, tp.Any]:
    try:
        payload = response.json()
    except ValueError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _raise_for_status(response: httpx.Response) -> None:
    status = response.status_code
    if status == 409:
        try:
            conflict = _m.MutationConflict.model_validate_json(response.content)
        except (ValidationError, ValueError):
            response.raise_for_status()
            return
        if conflict.code is _m.MutationConflictCode.DRIVER_BUSY:
            raise CellAgentBusyError(conflict.detail)
        if conflict.code is _m.MutationConflictCode.STALE_MUTATION:
            raise CellAgentStaleMutationError(conflict.detail)
    if status == 400 and (payload := _json_or_empty(response)).get("code") == "invalid_configuration":
        raise CellAgentInvalidConfigurationError(str(payload.get("detail") or "").strip() or "invalid configuration")
    if status == 501:
        raw_detail = _json_or_empty(response).get("detail")
        detail = raw_detail.strip() if isinstance(raw_detail, str) else ""
        raise CellAgentUnsupportedCapabilityError(
            detail or str(response.text or "").strip() or "the cell agent backend does not support this operation"
        )
    if status == 502:
        try:
            failure = _m.CapacityProviderFailure.model_validate_json(response.content)
        except (ValidationError, ValueError):
            pass
        else:
            raise CellAgentCapacityProviderError(failure.detail, code=failure.code)
    if status >= 500:
        raise CellAgentUnavailableError(str(response.text or "").strip() or f"the cell agent returned {status}")
    response.raise_for_status()


class CellAgentClient:
    """Control-plane client for one cell agent, optionally over mutual TLS."""

    def __init__(
        self,
        base_url: str,
        *,
        token: str | None = None,
        client: httpx.Client | None = None,
        mtls: MutualTlsFiles | None = None,
    ):
        self.client = (
            client
            if client is not None
            else build_mtls_httpx_client(
                base_url, headers={"Authorization": f"Bearer {token}"} if token else None, mtls=mtls, label="cell-agent"
            )
        )

    @staticmethod
    def _cell(c: str, tail: str = "") -> str:
        return f"/api/v1/cells/{c}{tail}"

    @staticmethod
    def _wl(c: str, r: str, tail: str = "") -> str:
        return f"/api/v1/cells/{c}/workloads/{r}{tail}"

    @staticmethod
    def _gang(c: str, w: str, r: str, tail: str = "") -> str:
        return f"/api/v1/cells/{c}/workload-gangs/{w}/{r}{tail}"

    def _send(self, method: str, url: str, **kwargs: tp.Any) -> httpx.Response:
        if trace_headers := outgoing_trace_headers():
            headers = httpx.Headers(kwargs.get("headers"))
            headers.update(trace_headers)
            kwargs["headers"] = headers
        try:
            response = self.client.request(method, url, **kwargs)
        except HTTP_TRANSPORT_ERRORS as exc:
            raise CellAgentUnavailableError(f"the cell agent could not be reached: {exc}") from exc
        _raise_for_status(response)
        return response

    def _opt(self, method: str, url: str, *, allow_unsupported: bool = False, **kw: tp.Any) -> httpx.Response | None:
        try:
            return self._send(method, url, **kw)
        except CellAgentUnsupportedCapabilityError:
            if allow_unsupported:
                return None
            raise
        except HTTP_STATUS_ERRORS as exc:
            if exc.response.status_code == 404:
                return None
            raise

    def _model(self, method: str, url: str, model: type[_M], body: tp.Any = None, **kw: tp.Any) -> _M:
        if body is not None:
            kw["json"] = _wire(body)
        return model.model_validate(self._send(method, url, **kw).json())

    def _opt_model(
        self,
        method: str,
        url: str,
        model: type[_M],
        body: tp.Any = None,
        *,
        allow_unsupported: bool = False,
        **kw: tp.Any,
    ) -> _M | None:
        if body is not None:
            kw["json"] = _wire(body)
        r = self._opt(method, url, allow_unsupported=allow_unsupported, **kw)
        return None if r is None else model.model_validate(r.json())

    def _json_object(self, method: str, url: str, *, label: str, **kw: tp.Any) -> JsonObject:
        if not is_json_object(payload := self._send(method, url, **kw).json()):
            raise ValueError(f"cell agent {label} must be a JSON object")
        return payload

    def capabilities(self) -> _m.AgentCapabilities:
        return _m.AgentCapabilities.model_validate_json(self._send("GET", "/api/v1/capabilities").content)

    def build(self) -> _m.AgentBuild | None:
        r = self._opt("GET", "/api/v1/build")
        return None if r is None else _m.AgentBuild.model_validate_json(r.content)

    def worker_builds(self, cell_id: str) -> list[dict[str, object]] | None:
        r = self._opt("GET", self._cell(cell_id, "/worker-builds"))
        if r is None or (payload := r.json()) is None:
            return None
        if not isinstance(payload, list):
            raise ValueError("cell agent worker builds must be a JSON array")
        return payload

    def inventory(self) -> list[dict[str, object]]:
        if not isinstance(payload := self._send("GET", "/api/v1/cells").json(), list):
            raise ValueError("cell agent inventory must be a JSON array")
        return payload

    def observe(self, cell_id: str) -> _m.AgentObservation:
        return self._model("GET", self._cell(cell_id), _m.AgentObservation)

    def reconcile(self, cell_id: str, request: _m.WorkloadMutationRequest) -> _m.AgentObservation:
        return self._model("POST", self._cell(cell_id, "/reconcile"), _m.AgentObservation, request, timeout=1800)

    def ensure_cell_ingress_ports(self, cell_id: str, ports: tp.Sequence[int]) -> _m.CellIngressPortsResponse | None:
        if not (unique := tuple(sorted({int(p) for p in ports}))):
            return None
        return self._opt_model(
            "POST",
            self._cell(cell_id, "/ingress-ports"),
            _m.CellIngressPortsResponse,
            _m.CellIngressPortsRequest(ports=unique),
            allow_unsupported=True,
            timeout=60.0,
        )

    def apply_capacity(self, cell_id: str, request: _m.CapacityRequest) -> _m.AgentObservation:
        return self._model("PUT", self._cell(cell_id, "/capacity"), _m.AgentObservation, request, timeout=1800)

    def submit(self, cell_id: str, request: _m.WorkloadRequest) -> _m.WorkloadObservation:
        return self._model("POST", self._cell(cell_id, "/workloads"), _m.WorkloadObservation, request, timeout=1800)

    def submit_gang(self, coordinator_cell_id: str, request: _m.GangWorkloadRequest) -> _m.WorkloadObservation:
        return self._model(
            "POST", self._cell(coordinator_cell_id, "/workload-gangs"), _m.WorkloadObservation, request, timeout=1800
        )

    def workload(self, cell_id: str, remote_id: str) -> _m.WorkloadObservation:
        return self._model("GET", self._wl(cell_id, remote_id), _m.WorkloadObservation)

    def device_metrics(self, cell_id: str, remote_id: str, scopes: list[DeviceScope]) -> list[DeviceSample]:
        request = DeviceProbeRequest.for_target(remote_id, scopes, cell_id=cell_id)
        response = self._opt(
            "POST",
            self._wl(cell_id, remote_id, "/device-metrics"),
            json=_wire(request),
            allow_unsupported=True,
            timeout=10.0,
        )
        if response is None or response.status_code != 200:
            return []
        return decode_samples(request.scopes, response.content)

    def gang_workload(self, coordinator_cell_id: str, workload_id: str, remote_id: str) -> _m.WorkloadObservation:
        return self._model("GET", self._gang(coordinator_cell_id, workload_id, remote_id), _m.WorkloadObservation)

    def stop(self, cell_id: str, remote_id: str, request: _m.WorkloadMutationRequest) -> _m.WorkloadObservation:
        return self._model("POST", self._wl(cell_id, remote_id, "/stop"), _m.WorkloadObservation, request)

    def stop_gang(
        self, coordinator_cell_id: str, workload_id: str, remote_id: str, request: _m.GangWorkloadMutationRequest
    ) -> _m.WorkloadObservation:
        return self._model(
            "POST", self._gang(coordinator_cell_id, workload_id, remote_id, "/stop"), _m.WorkloadObservation, request
        )

    def retire(self, cell_id: str, remote_id: str, request: _m.WorkloadMutationRequest) -> _m.WorkloadObservation:
        return self._model("POST", self._wl(cell_id, remote_id, "/retire"), _m.WorkloadObservation, request, timeout=600)

    def retire_gang(
        self, coordinator_cell_id: str, workload_id: str, remote_id: str, request: _m.GangWorkloadMutationRequest
    ) -> _m.WorkloadObservation:
        return self._model(
            "POST",
            self._gang(coordinator_cell_id, workload_id, remote_id, "/retire"),
            _m.WorkloadObservation,
            request,
            timeout=600,
        )

    def checkpoint(self, cell_id: str, remote_id: str, request: _m.CheckpointRequest) -> _m.WorkloadObservation:
        return self._model("POST", self._wl(cell_id, remote_id, "/checkpoint"), _m.WorkloadObservation, request)

    def reclaim_notice(
        self, cell_id: str, remote_id: str, request: _m.ReclaimNoticeRequest
    ) -> _m.WorkloadObservation | None:
        return self._opt_model(
            "POST",
            self._wl(cell_id, remote_id, "/reclaim-notice"),
            _m.WorkloadObservation,
            request,
            allow_unsupported=True,
        )

    def reclaim_notice_gang(
        self, coordinator_cell_id: str, workload_id: str, remote_id: str, request: _m.GangReclaimNoticeRequest
    ) -> _m.WorkloadObservation | None:
        return self._opt_model(
            "POST",
            self._gang(coordinator_cell_id, workload_id, remote_id, "/reclaim-notice"),
            _m.WorkloadObservation,
            request,
            allow_unsupported=True,
        )

    def logs(self, cell_id: str, remote_id: str) -> str:
        return self._send("GET", self._wl(cell_id, remote_id, "/logs")).text

    def gang_logs(self, coordinator_cell_id: str, workload_id: str, remote_id: str) -> str:
        return self._send("GET", self._gang(coordinator_cell_id, workload_id, remote_id, "/logs")).text

    def exec_in_workload(
        self,
        cell_id: str,
        remote_id: str,
        command: tp.Sequence[str],
        *,
        timeout_s: float = 30.0,
        runtime_rank: int | None = None,
    ) -> JsonObject:
        doc: JsonObject = {
            "command": list(command),
            "timeout_s": timeout_s,
            **({"runtime_rank": runtime_rank} if runtime_rank is not None else {}),
        }
        timeout = min(timeout_s + _EXEC_HTTP_TIMEOUT_MARGIN_S, _EXEC_HTTP_TIMEOUT_MAX_S)
        return self._json_object(
            "POST", self._wl(cell_id, remote_id, "/exec"), label="exec result", json=doc, timeout=timeout
        )

    def log_page(self, cell_id: str, remote_id: str, *, after: str = "", limit: int = 200) -> JsonObject:
        return self._json_object(
            "GET", self._wl(cell_id, remote_id, "/log-page"), label="log page", params={"after": after, "limit": limit}
        )

    def process_status(self, cell_id: str, remote_id: str) -> JsonObject:
        return self._json_object("GET", self._wl(cell_id, remote_id, "/process-status"), label="process status")

    def stage_asset(self, cell_id: str, request: _m.CellStageActionRequest) -> _m.CellStageActionResult:
        try:
            r = self._send(
                "POST",
                self._cell(cell_id, "/stage-actions"),
                json=_wire(request),
                timeout=_STAGE_TIMEOUTS[request.action],
            )
        except CellAgentUnsupportedCapabilityError as exc:
            raise CellAgentStagingUnsupportedError(str(exc)) from exc
        except HTTP_STATUS_ERRORS as exc:
            if exc.response.status_code == 404:
                raise CellAgentStagingUnsupportedError(
                    f"cell agent for {cell_id!r} does not implement managed staging"
                ) from exc
            raise
        return _m.CellStageActionResult.model_validate_json(r.content)

    def drain(self, cell_id: str, request: _m.WorkloadMutationRequest) -> _m.AgentObservation:
        return self._model("POST", self._cell(cell_id, "/drain"), _m.AgentObservation, request)

    def release(self, cell_id: str, request: _m.WorkloadMutationRequest) -> _m.AgentObservation:
        return self._model("DELETE", self._cell(cell_id), _m.AgentObservation, request, timeout=700)

    def close(self) -> None:
        self.client.close()
