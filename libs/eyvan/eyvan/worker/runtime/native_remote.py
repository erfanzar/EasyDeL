# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""HTTP execution and staging driver for one Eyvan native worker."""

from __future__ import annotations

import typing as tp

import httpx
from pydantic import BaseModel, ValidationError

from eyvan._internal.json_types import JsonObject, JsonValue, is_json_object, model_json
from eyvan._internal.trace_context import outgoing_trace_headers
from eyvan.capacity.drivers.base import (
    ExecutionWorkloadObservation,
    MutationContext,
    StaleMutationError,
    UnsupportedCapabilityError,
)
from eyvan.identity.mtls import MutualTlsFiles
from eyvan.worker.agent import models as _m
from eyvan.worker.device_metrics import DeviceSample, DeviceScope
from eyvan.worker.device_probe import DeviceProbeRequest, decode_samples
from eyvan.worker.runtime._runtime_common import HTTP_ERRORS, HTTP_PROTOCOL_ERRORS, build_mtls_httpx_client, env_float
from eyvan.worker.runtime.log_records import LogPage, log_page_from_json
from eyvan.worker.runtime.stage_executor import AssetStageResult, AssetStageVerdict

_STAGE_TIMEOUTS = {
    _m.CellStageAction.MEASURE: 45.0,
    _m.CellStageAction.STAGE: 1500.0,
    _m.CellStageAction.EVICT: 240.0,
}
_EXEC_HTTP_TIMEOUT_MARGIN_S = 30.0
_EXEC_HTTP_TIMEOUT_MAX_S = 660.0
_STAGE_VERDICTS = {
    _m.CellStageVerdict.OK: AssetStageVerdict.OK,
    _m.CellStageVerdict.REFUSED: AssetStageVerdict.REFUSED,
    _m.CellStageVerdict.INCONCLUSIVE: AssetStageVerdict.INCONCLUSIVE,
}


def _trimmed_str(mapping: tp.Mapping[str, JsonValue], key: str) -> str | None:
    return raw.strip() if isinstance(raw := mapping.get(key), str) and raw.strip() else None


class NativeRemoteExecutor:
    """Delegate fenced workload and staging operations to one native worker over HTTP."""

    def __init__(
        self,
        endpoint: str,
        *,
        secret: str | None = None,
        client: httpx.Client | None = None,
        mtls: MutualTlsFiles | None = None,
    ) -> None:
        if not endpoint or endpoint != endpoint.strip():
            raise ValueError("native worker endpoint must be non-empty and trimmed")
        if not isinstance(secret, str) or not secret.strip():
            raise ValueError("native worker requests require a non-empty bearer secret")
        self.endpoint = endpoint.rstrip("/")
        self._headers = {"Authorization": f"Bearer {secret}"}
        self._owns_client = client is None
        self.client = (
            client
            if client is not None
            else build_mtls_httpx_client(self.endpoint, mtls=mtls, label="native-worker", client_cls=httpx.Client)
        )
        self._retire_timeout_s = env_float("EYVAN_SUPERSEDE_WAIT_TIMEOUT_S", 300.0, minimum=0.1) + 15.0

    @staticmethod
    def _mutation(c: MutationContext) -> _m.MutationModel:
        return _m.MutationModel(
            idempotency_key=c.idempotency_key,
            generation=c.generation,
            fencing_token=c.fencing_token,
            correlation_id=c.correlation_id,
        )

    @staticmethod
    def _raise_for_status(response: httpx.Response) -> httpx.Response:
        if response.status_code == 400:
            try:
                payload = response.json()
            except ValueError:
                payload = None
            if isinstance(payload, dict) and payload.get("code") == "invalid_configuration":
                raise ValueError(str(payload.get("detail") or "the native worker refused the request as invalid"))
        if response.status_code == 409:
            try:
                conflict = _m.MutationConflict.model_validate_json(response.content)
            except (ValidationError, ValueError):
                response.raise_for_status()
                return response
            if conflict.code is _m.MutationConflictCode.STALE_MUTATION:
                raise StaleMutationError(conflict.detail)
        response.raise_for_status()
        return response

    def _send(
        self,
        method: str,
        path: str,
        *,
        json: JsonObject | None = None,
        params: tp.Mapping[str, str | int] | None = None,
        timeout: float | None = None,
    ) -> httpx.Response:
        kwargs: dict[str, tp.Any] = {"json": json, "params": dict(params) if params else None}
        if timeout is not None:
            kwargs["timeout"] = timeout
        trace_headers = outgoing_trace_headers()
        headers = {**self._headers, **trace_headers} if trace_headers else self._headers
        try:
            return self.client.request(method, path, headers=headers, **kwargs)
        except HTTP_PROTOCOL_ERRORS:
            if method != "GET":
                raise
            return self.client.request(method, path, headers=headers, **kwargs)

    def _ok(
        self, method: str, path: str, *, body: BaseModel | JsonObject | None = None, timeout: float | None = None
    ) -> httpx.Response:
        payload = model_json(body) if isinstance(body, BaseModel) else body
        return self._raise_for_status(self._send(method, path, json=payload, timeout=timeout))

    def _json_object(self, response: httpx.Response, label: str) -> JsonObject:
        payload = self._raise_for_status(response).json()
        if not is_json_object(payload):
            raise ValueError(f"native worker {label} must be a JSON object")
        return payload

    def worker_builds(self) -> list[dict[str, object]]:
        b = self.build()
        return [{"rank": 0, "endpoint": self.endpoint, "build": None if b is None else b.model_dump(mode="json")}]

    def build(self) -> _m.AgentBuild | None:
        try:
            r = self._send("GET", "/api/v1/build", timeout=5.0 if self._owns_client else None)
            return _m.AgentBuild.model_validate_json(r.content) if r.status_code == 200 else None
        except (*HTTP_ERRORS, ValidationError):
            return None

    def health(self) -> bool:
        try:
            r = self._send("GET", "/api/v1/health", timeout=5.0 if self._owns_client else None)
            if r.status_code != 200:
                return False
            _m.NativeWorkerHealth.model_validate_json(r.content)
            return True
        except (*HTTP_ERRORS, ValidationError, ValueError):
            return False

    def submit(self, spec: tp.Mapping[str, JsonValue], context: MutationContext) -> str:
        r = self._ok(
            "POST", "/api/v1/workloads", body=_m.WorkloadRequest(mutation=self._mutation(context), spec=dict(spec))
        )
        return _m.WorkloadReference.model_validate(r.json()).remote_id

    def status(self, remote_id: str) -> ExecutionWorkloadObservation:
        payload = self._ok("GET", f"/api/v1/workloads/{remote_id}").json()
        try:
            obs = _m.WorkloadObservation.model_validate(payload)
        except ValidationError as exc:
            detail = ""
            if is_json_object(payload):
                if isinstance(msg := payload.get("message"), str) and msg.strip():
                    detail = f"worker message {msg.strip()!r}; "
                if "status" not in payload:
                    detail = f"omitted status; {detail}"
            raise ValueError(f"{detail}invalid native worker observation: {exc}") from exc
        return ExecutionWorkloadObservation(obs.remote_id, obs.status, obs.message)

    def device_metrics(
        self, remote_id: str, scopes: list[DeviceScope], *, fencing_token: str, rank: int = 0
    ) -> list[DeviceSample]:
        request = DeviceProbeRequest.for_target(remote_id, scopes)
        if any(s.host_id != f"rank:{rank}" for s in request.scopes):
            return []
        try:
            response = self._send(
                "POST",
                f"/api/v1/workloads/{remote_id}/device-metrics",
                json={**model_json(request), "fencing_token": fencing_token},
                timeout=5.0 if self._owns_client else None,
            )
        except HTTP_ERRORS:
            return []
        return decode_samples(request.scopes, response.content) if response.status_code == 200 else []

    def stop(self, remote_id: str, context: MutationContext) -> None:
        self._ok(
            "POST",
            f"/api/v1/workloads/{remote_id}/stop",
            body=_m.WorkloadMutationRequest(mutation=self._mutation(context)),
        )

    def retire(self, remote_id: str, context: MutationContext) -> None:
        self._ok(
            "POST",
            f"/api/v1/workloads/{remote_id}/retire",
            body=_m.WorkloadMutationRequest(mutation=self._mutation(context)),
            timeout=self._retire_timeout_s if self._owns_client else None,
        )

    def checkpoint(self, remote_id: str, *, hook: str, output_uri: str | None, context: MutationContext) -> str:
        body = _m.CheckpointRequest(mutation=self._mutation(context), hook=hook, output_uri=output_uri)
        return _m.WorkloadReference.model_validate(
            self._ok("POST", f"/api/v1/workloads/{remote_id}/checkpoint", body=body).json()
        ).remote_id

    def notify_reclaim(
        self, remote_id: str, *, notice: tp.Mapping[str, JsonValue], grace_s: int, context: MutationContext
    ) -> None:
        raw_epoch = notice.get("deadline_epoch_s")
        payload = _m.ReclaimNoticeRequest(
            mutation=self._mutation(context),
            reason=(_trimmed_str(notice, "reason") or "reclaim requested")[:500],
            requested_by=_trimmed_str(notice, "requested_by"),
            deadline_at=_trimmed_str(notice, "deadline_at") or "",
            deadline_epoch_s=float(raw_epoch)
            if isinstance(raw_epoch, (int, float)) and not isinstance(raw_epoch, bool)
            else None,
            grace_seconds=max(int(grace_s), 1),
            policy="stop" if notice.get("policy") == "stop" else "requeue",
            checkpoint_uri=_trimmed_str(notice, "checkpoint_uri"),
            workload_id=_trimmed_str(notice, "workload_id"),
        )
        r = self._send("POST", f"/api/v1/workloads/{remote_id}/reclaim-notice", json=model_json(payload))
        if r.status_code in {404, 501}:
            raise UnsupportedCapabilityError(
                f"native worker {self.endpoint} does not support graceful reclaim notices: {r.text[:500]}"
            )
        self._raise_for_status(r)

    def read_checkpoint_uri(self, remote_id: str) -> str | None:
        try:
            r = self._send("GET", f"/api/v1/workloads/{remote_id}/checkpoint-uri")
            payload = r.json() if r.status_code < 400 else None
        except (*HTTP_ERRORS, ValueError):
            return None
        return _trimmed_str(payload, "checkpoint_uri") if is_json_object(payload) else None

    def logs(self, remote_id: str) -> str:
        return self._ok("GET", f"/api/v1/workloads/{remote_id}/logs").text

    def log_page(self, remote_id: str, *, after: str = "", limit: int = 200) -> LogPage:
        try:
            r = self._send("GET", f"/api/v1/workloads/{remote_id}/log-page", params={"after": after, "limit": limit})
        except HTTP_ERRORS as err:
            return LogPage(unavailable=True, detail=f"native worker was unreachable: {err}")
        if r.status_code == 501:
            return LogPage(unavailable=True, detail=r.text[:500])
        if r.status_code >= 400:
            return LogPage(unavailable=True, detail=f"native worker answered {r.status_code}")
        return log_page_from_json(r.json())

    def measure(self, cell_id: str, asset: str, *, max_bytes: int) -> AssetStageResult:
        return self._stage_action(cell_id, _m.CellStageAction.MEASURE, asset, max_bytes=max_bytes)

    def stage(self, cell_id: str, asset: str, *, max_bytes: int) -> AssetStageResult:
        return self._stage_action(cell_id, _m.CellStageAction.STAGE, asset, max_bytes=max_bytes)

    def evict(self, cell_id: str, asset: str) -> AssetStageResult:
        return self._stage_action(cell_id, _m.CellStageAction.EVICT, asset, max_bytes=0)

    def _stage_action(self, cell_id: str, action: _m.CellStageAction, asset: str, *, max_bytes: int) -> AssetStageResult:
        req = _m.NativeStageActionRequest(action=action, asset=asset, max_bytes=max_bytes)
        try:
            r = self._send(
                "POST",
                f"/api/v1/cells/{cell_id}/stage-actions",
                json=model_json(req),
                timeout=_STAGE_TIMEOUTS[action] if self._owns_client else None,
            )
        except HTTP_ERRORS as err:
            return AssetStageResult(AssetStageVerdict.INCONCLUSIVE, detail=f"native worker was unreachable: {err}")
        if r.status_code in {404, 501}:
            raise UnsupportedCapabilityError(
                f"the native worker holding cell {cell_id!r} has no staging executor: {r.text[:500]}"
            )
        if r.status_code in {400, 422}:
            return AssetStageResult(
                AssetStageVerdict.REFUSED,
                detail=f"the native worker rejected this staging request: HTTP {r.status_code}",
            )
        if r.status_code >= 400:
            return AssetStageResult(
                AssetStageVerdict.INCONCLUSIVE, detail=f"native worker answered HTTP {r.status_code}"
            )
        try:
            res = _m.CellStageActionResult.model_validate_json(r.content)
        except (ValidationError, ValueError) as err:
            return AssetStageResult(
                AssetStageVerdict.INCONCLUSIVE, detail=f"native worker returned an unreadable staging result: {err}"
            )
        return AssetStageResult(_STAGE_VERDICTS[res.verdict], res.size_bytes, res.digest, res.detail, res.path)

    def process_status(self, remote_id: str) -> JsonObject:
        return self._json_object(self._send("GET", f"/api/v1/workloads/{remote_id}/process-status"), "process status")

    def exec_in_workload(self, remote_id: str, command: tp.Sequence[str], *, timeout_s: float = 30.0) -> JsonObject:
        timeout = min(timeout_s + _EXEC_HTTP_TIMEOUT_MARGIN_S, _EXEC_HTTP_TIMEOUT_MAX_S) if self._owns_client else None
        return self._json_object(
            self._send(
                "POST",
                f"/api/v1/workloads/{remote_id}/exec",
                json={"command": list(command), "timeout_s": timeout_s},
                timeout=timeout,
            ),
            "exec result",
        )

    def close(self) -> None:
        if self._owns_client:
            self.client.close()
        self._headers.clear()


__all__ = ("NativeRemoteExecutor",)
