# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""In-cluster Kubernetes API client and Indexed Job status interpretation."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass
from pathlib import Path

import httpx

from eyvan._internal.json_types import JsonObject, is_json_object
from eyvan.capacity import CapacityStatus
from eyvan.capacity.drivers.base import CapacityProviderError, CapacityProviderFailureCode
from eyvan.capacity.providers.kubernetes.workers import (
    CELL_ID_ANNOTATION,
    CELL_LABEL,
    FENCE_ANNOTATION,
    GENERATION_LABEL,
)

_MAX_REASON = 300
DEFAULT_TOKEN_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/token"
DEFAULT_CA_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/ca.crt"
KUEUE_API = "/apis/kueue.x-k8s.io/v1beta1"
QUEUE_NAME_LABEL = "kueue.x-k8s.io/queue-name"
MAX_OBSERVED_NODES = 500


@dataclass(frozen=True, slots=True)
class ApiObservation:
    payload: JsonObject | None
    readable: bool
    reason: str = ""

    @property
    def unreadable(self) -> bool:
        return not self.readable


@dataclass(frozen=True, slots=True)
class JobStatus:
    exists: bool
    ready: int = 0
    active: int = 0
    failed: int = 0
    parallelism: int = 0
    suspended: bool = False
    kueue_reason: str = ""
    queue_label: str = ""
    resource_requests: tuple[tuple[str, str], ...] = ()
    api_version: str = ""
    kind: str = ""
    name: str = ""
    namespace: str = ""
    uid: str = ""
    cell_label: str = ""
    cell_id_annotation: str = ""
    generation_label: str = ""
    fence_fingerprint: str = ""
    resource_version: str = ""


def _dict_field(mapping: tp.Mapping[str, object], key: str) -> JsonObject:
    val = mapping.get(key)
    return val if is_json_object(val) else {}


def _count(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def read_token(path: str = DEFAULT_TOKEN_PATH) -> str:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise CapacityProviderError(
            f"Kubernetes service-account token is unreadable at {path}: {exc}",
            code=CapacityProviderFailureCode.CONFIGURATION,
            retryable=False,
        ) from exc


def interpret_job(payload: JsonObject | None) -> JobStatus:
    if payload is None:
        return JobStatus(exists=False)
    meta = _dict_field(payload, "metadata")
    spec = _dict_field(payload, "spec")
    status = _dict_field(payload, "status")
    labels = _dict_field(meta, "labels")
    anns = _dict_field(meta, "annotations")
    containers = _dict_field(_dict_field(spec, "template"), "spec").get("containers")
    reqs: tuple[tuple[str, str], ...] = ()
    if isinstance(containers, list) and containers and is_json_object(containers[0]):
        resources = _dict_field(containers[0], "resources")
        for key in ("requests", "limits"):
            if is_json_object(declared := resources.get(key)):
                pairs = tuple(
                    (str(k), str(v))
                    for k, v in sorted(declared.items())
                    if isinstance(v, (str, int, float)) and not isinstance(v, bool)
                )
                if pairs:
                    reqs = pairs
                    break
    kueue_reason = next(
        (
            str(c.get("reason", ""))
            for c in (status.get("conditions") if isinstance(status.get("conditions"), list) else ())
            if is_json_object(c)
            and str(c.get("reason", "")) in {"Inadmissible", "Evicted", "Preempted"}
            and c.get("status") == "True"
        ),
        "",
    )
    return JobStatus(
        exists=True,
        api_version=str(payload.get("apiVersion", "")),
        kind=str(payload.get("kind", "")),
        name=str(meta.get("name", "")),
        namespace=str(meta.get("namespace", "")),
        uid=str(meta.get("uid", "")),
        cell_label=str(labels.get(CELL_LABEL, "")),
        cell_id_annotation=str(anns.get(CELL_ID_ANNOTATION, "")),
        ready=_count(status.get("ready")),
        active=_count(status.get("active")),
        failed=_count(status.get("failed")),
        parallelism=_count(spec.get("parallelism")),
        suspended=spec.get("suspend") is True,
        kueue_reason=kueue_reason,
        queue_label=str(labels.get(QUEUE_NAME_LABEL, "")),
        resource_requests=reqs,
        generation_label=str(labels.get(GENERATION_LABEL, "")),
        fence_fingerprint=str(anns.get(FENCE_ANNOTATION, "")),
        resource_version=str(meta.get("resourceVersion", "")),
    )


def local_queue_cluster_queue(observation: ApiObservation) -> str | None:
    if (
        observation.unreadable
        or observation.payload is None
        or not is_json_object(spec := observation.payload.get("spec"))
    ):
        return None
    cq = spec.get("clusterQueue")
    return cq.strip() if isinstance(cq, str) and cq.strip() else None


def capacity_state(status: JobStatus, *, provisioning: bool = True) -> tuple[CapacityStatus, str]:
    del provisioning
    if not status.exists:
        return CapacityStatus.ABSENT, "job does not exist"
    if status.kueue_reason == "Inadmissible":
        return CapacityStatus.WAITING, "kueue reports the workload is inadmissible"
    if status.kueue_reason in {"Evicted", "Preempted"}:
        return CapacityStatus.UNAVAILABLE, f"kueue {status.kueue_reason.lower()} the workload"
    if status.suspended:
        return CapacityStatus.WAITING, "job is suspended pending kueue admission"
    if status.failed > 0:
        return CapacityStatus.NEEDS_RECREATE, f"{status.failed} pod(s) failed with backoffLimit 0"
    if status.parallelism and status.ready >= status.parallelism:
        return CapacityStatus.HEALTHY, f"{status.ready}/{status.parallelism} workers ready"
    return CapacityStatus.PROVISIONING, f"{status.ready}/{status.parallelism or '?'} workers ready"


class KubernetesCreateRejected(CapacityProviderError):
    """Completed POST response proving Kubernetes refused the create (403/422)."""


class KubernetesApi:
    """Thin request wrapper over the in-cluster Kubernetes API."""

    def __init__(
        self,
        base_url: str = "https://kubernetes.default.svc",
        *,
        token_path: str = DEFAULT_TOKEN_PATH,
        ca_path: str = DEFAULT_CA_PATH,
        client: httpx.Client | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.token_path = token_path
        self._client = client or httpx.Client(verify=ca_path if Path(ca_path).exists() else True, timeout=30.0)

    def request(
        self,
        method: str,
        path: str,
        *,
        json: JsonObject | None = None,
        params: tp.Mapping[str, str] | None = None,
        content_type: str | None = None,
    ) -> httpx.Response:
        headers = {"Authorization": f"Bearer {read_token(self.token_path)}"}
        if content_type:
            headers["Content-Type"] = content_type
        try:
            return self._client.request(
                method, f"{self.base_url}{path}", json=json, params=dict(params or {}), headers=headers
            )
        except httpx.HTTPError as exc:
            raise CapacityProviderError(
                f"Kubernetes API request failed: {exc}",
                code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE,
                retryable=True,
            ) from exc

    def get(self, path: str) -> JsonObject | None:
        resp = self.request("GET", path)
        if resp.status_code == 404:
            return None
        if not is_json_object(payload := self._decode(resp)):
            raise CapacityProviderError(
                "Kubernetes API returned a malformed object",
                code=CapacityProviderFailureCode.CONFIGURATION,
                retryable=False,
            )
        return payload

    def get_job(self, namespace: str, name: str) -> JsonObject | None:
        return self.get(f"/apis/batch/v1/namespaces/{namespace}/jobs/{name}")

    def observe(self, path: str, *, params: tp.Mapping[str, str] | None = None) -> ApiObservation:
        try:
            resp = self.request("GET", path, params=params)
        except CapacityProviderError as exc:
            return ApiObservation(None, False, str(exc)[:_MAX_REASON])
        if resp.status_code == 404:
            return ApiObservation(None, True)
        if resp.status_code >= 400:
            return ApiObservation(None, False, f"HTTP {resp.status_code}: Kubernetes API request failed")
        try:
            payload = resp.json()
        except ValueError:
            return ApiObservation(None, False, "response body is not JSON")
        if not is_json_object(payload):
            return ApiObservation(None, False, "response body is not a JSON object")
        return ApiObservation(payload, True)

    def observe_cluster_queue(self, name: str) -> ApiObservation:
        return self.observe(f"{KUEUE_API}/clusterqueues/{name}")

    def observe_local_queue(self, namespace: str, name: str) -> ApiObservation:
        return self.observe(f"{KUEUE_API}/namespaces/{namespace}/localqueues/{name}")

    def observe_resource_flavor(self, name: str) -> ApiObservation:
        return self.observe(f"{KUEUE_API}/resourceflavors/{name}")

    def observe_nodes(self, *, label_selector: str = "", limit: int = MAX_OBSERVED_NODES) -> ApiObservation:
        params = {"limit": str(max(1, min(limit, MAX_OBSERVED_NODES)))}
        if label_selector:
            params["labelSelector"] = label_selector
        return self.observe("/api/v1/nodes", params=params)

    def create(self, path: str, manifest: JsonObject) -> bool:
        resp = self.request("POST", path, json=manifest)
        if resp.status_code == 409:
            return False
        try:
            self._decode(resp)
        except CapacityProviderError as exc:
            if resp.status_code not in {403, 422}:
                raise
            raise KubernetesCreateRejected(str(exc), code=exc.code, retryable=exc.retryable) from exc
        return True

    def delete(self, path: str, *, uid: str | None = None, resource_version: str | None = None) -> None:
        body: JsonObject = {"propagationPolicy": "Foreground"}
        if uid is not None or resource_version is not None:
            if not uid or not resource_version:
                raise ValueError("fenced Kubernetes delete requires both uid and resource_version")
            body["preconditions"] = {"uid": uid, "resourceVersion": resource_version}
        resp = self.request("DELETE", path, json=body)
        if resp.status_code == 404:
            return
        if resp.status_code == 409 and uid is not None:
            raise CapacityProviderError(
                "Kubernetes object changed before its fenced delete",
                code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE,
                retryable=True,
            )
        self._decode(resp)

    @staticmethod
    def _decode(response: httpx.Response) -> object:
        if response.status_code >= 400:
            retryable = response.status_code >= 500 or response.status_code == 429
            raise CapacityProviderError(
                f"Kubernetes API returned HTTP {response.status_code}",
                code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE
                if retryable
                else CapacityProviderFailureCode.CONFIGURATION,
                retryable=retryable,
            )
        try:
            return response.json()
        except ValueError:
            return {}


__all__ = (
    "DEFAULT_CA_PATH",
    "DEFAULT_TOKEN_PATH",
    "KUEUE_API",
    "MAX_OBSERVED_NODES",
    "QUEUE_NAME_LABEL",
    "ApiObservation",
    "JobStatus",
    "KubernetesApi",
    "KubernetesCreateRejected",
    "capacity_state",
    "interpret_job",
    "local_queue_cluster_queue",
    "read_token",
)
