# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Kubernetes-backed capacity: one fenced Indexed Job per Eyvan cell."""

from __future__ import annotations

import base64
import copy
import logging
import os
import time
import typing as tp
from dataclasses import dataclass
from datetime import datetime
from threading import RLock

from eyvan._internal.compat import UTC
from eyvan._internal.identifiers import stable_id
from eyvan._internal.json_types import JsonObject, JsonValue, is_json_object
from eyvan.capacity import CapacityStatus
from eyvan.capacity.drivers._common import (
    FencedCapacityDriverBase,
    absent_observation,
    is_positive_int,
    status_observation,
)
from eyvan.capacity.drivers.base import (
    CapacityProviderError,
    CapacityProviderFailureCode,
    CellCapabilities,
    CellObservation,
    MutationContext,
    StaleMutationError,
)
from eyvan.capacity.fleet_state import (
    FleetCellNotRegisteredError,
    FleetCellRecord,
    FleetStateStore,
    StaleFenceError,
)
from eyvan.capacity.providers.kubernetes.api import (
    QUEUE_NAME_LABEL,
    JobStatus,
    KubernetesApi,
    KubernetesCreateRejected,
    capacity_state,
    interpret_job,
    local_queue_cluster_queue,
)
from eyvan.capacity.providers.kubernetes.kueue import (
    ClusterCapacityExplanation,
    ClusterCapacityReading,
    cell_capacity_state,
    explain_cluster_capacity,
    inspect_cluster_queue,
    observe_cluster_capacity,
)
from eyvan.capacity.providers.kubernetes.workers import (
    API_CLIENT_LABEL,
    CELL_ID_ANNOTATION,
    CELL_LABEL,
    FENCE_ANNOTATION,
    GENERATION_LABEL,
    MAX_INDEXED_JOB_WORKERS,
    cell_label_value,
    fence_fingerprint,
    headless_service_manifest,
    indexed_job_name,
    job_manifest,
    object_name,
    secret_manifest,
    worker_endpoints,
)

_KUEUE_API = "/apis/kueue.x-k8s.io/v1beta1"
MAX_WORKERS = MAX_INDEXED_JOB_WORKERS
_Revalidate = tp.Callable[[str], None]
_PENDING_CREATES_KEY = "kubernetes_pending_creates"
_TOMBSTONE_CLEANUP_KEY = "kubernetes_cleanup"
CLUSTER_CAPACITY_TTL_S = 5.0
_MAX_CACHED_QUEUES = 64
_MAX_DETAIL = 512
CLUSTER_CAPACITY_DETAIL_ENV = "EYVAN_KUBERNETES_CLUSTER_CAPACITY_DETAIL"
_FALSE = frozenset({"0", "false", "no", "off"})
_HEX_CHARS = frozenset("0123456789abcdef")
_DRAIN_STATES = frozenset({CapacityStatus.HEALTHY, CapacityStatus.PROVISIONING, CapacityStatus.WAITING})
_POD_DISALLOWED = (
    (("initContainers", "ephemeralContainers"), (None, [])),
    (("hostNetwork", "hostPID", "hostIPC", "shareProcessNamespace"), (None, False)),
    (("nodeSelector", "affinity", "tolerations", "volumes", "imagePullSecrets", "runtimeClassName"), (None, [], {})),
)
_CONTAINER_DISALLOWED = (
    "command",
    "args",
    "workingDir",
    "envFrom",
    "securityContext",
    "lifecycle",
    "volumeMounts",
    "volumeDevices",
)
_SVC_DISALLOWED = ("externalIPs", "loadBalancerIP", "loadBalancerSourceRanges", "externalName")

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _CreateOwnership:
    cell_id: str
    generation: int
    fencing_token: str
    provider_generation: int


def _is_hex_fingerprint(value: object) -> tp.TypeGuard[str]:
    return isinstance(value, str) and len(value) == 32 and all(ch in _HEX_CHARS for ch in value)


def _fence_fields(payload: JsonObject) -> tuple[JsonObject, JsonObject, JsonObject] | None:
    if not is_json_object(meta := payload.get("metadata")):
        return None
    labels = meta.get("labels")
    annotations = meta.get("annotations")
    return (meta, labels, annotations) if is_json_object(labels) and is_json_object(annotations) else None


class KubernetesCapacityDriver(FencedCapacityDriverBase):
    """Provision one fenced Indexed Job per Eyvan capacity cell."""

    provider_name = "kubernetes"
    execution_backend = "eyvan-native"
    accelerator_types = ("cpu", "gpu", "tpu")
    capacity_classes = ("on-demand", "reserved", "spot")

    def __init__(
        self,
        state: FleetStateStore | None = None,
        *,
        api: KubernetesApi | None = None,
        namespace: str = "eyvan",
        image: str = "",
        shared_secret: str | None = None,
        cluster_capacity_detail: bool | None = None,
        cluster_capacity_ttl_s: float = CLUSTER_CAPACITY_TTL_S,
    ):
        super().__init__(state)
        self.api = api or KubernetesApi()
        self.namespace = namespace
        self.image = image
        self.shared_secret = shared_secret
        self.cluster_capacity_detail = (
            os.getenv(CLUSTER_CAPACITY_DETAIL_ENV, "").strip().lower() not in _FALSE
            if cluster_capacity_detail is None
            else cluster_capacity_detail
        )
        self.cluster_capacity_ttl_s = max(float(cluster_capacity_ttl_s), 0.0)
        self._capacity_lock = RLock()
        self._local_queue_cache: dict[tuple[str, str], tuple[float, str | None]] = {}
        self._reading_cache: dict[str, tuple[float, ClusterCapacityReading | None]] = {}

    def capabilities(self) -> CellCapabilities:
        return CellCapabilities(
            provider=self.provider_name,
            executor=self.execution_backend,
            accelerator_types=self.accelerator_types,
            capacity_classes=self.capacity_classes,
            capacity_backends=("kubernetes",),
            supports_callables=True,
            supports_checkpoint=True,
            supports_exec=True,
            resource_enforcement="backend",
        )

    def _validate_desired(self, desired: tp.Mapping[str, JsonValue]) -> tuple[str, str, int, JsonObject]:
        cap_class = self._validate_contract(desired, allowed_backends=("kubernetes", "k8s"), check_provider=False)
        options = self._nested_options(desired)
        raw = desired.get("worker_count", options.get("worker_count", options.get("node_count", 1)))
        if not is_positive_int(raw):
            raise ValueError("kubernetes capacity worker_count must be a positive integer")
        if raw > MAX_WORKERS:
            raise ValueError(f"kubernetes capacity supports at most {MAX_WORKERS} workers per cell")
        return self._required_string(desired, "accelerator_type"), cap_class, raw, options

    def _resource_paths(self, cell_id: str) -> dict[str, tuple[str, str]]:
        ns = self.namespace
        return {
            "Service": (
                f"/api/v1/namespaces/{ns}/services",
                f"/api/v1/namespaces/{ns}/services/{object_name('eyvan', cell_id)}",
            ),
            "Secret": (
                f"/api/v1/namespaces/{ns}/secrets",
                f"/api/v1/namespaces/{ns}/secrets/{object_name('eyvan-token', cell_id)}",
            ),
            "Job": (
                f"/apis/batch/v1/namespaces/{ns}/jobs",
                f"/apis/batch/v1/namespaces/{ns}/jobs/{indexed_job_name(cell_id)}",
            ),
        }

    # ---- observation & cluster-capacity diagnostics ------------------------

    def observe(self, cell_id: str) -> CellObservation:
        if (record := self.state.get(cell_id)) is None:
            return absent_observation(cell_id)
        status = interpret_job(self.api.get_job(self.namespace, indexed_job_name(cell_id)))
        if (err := self._job_ownership_error(record, status)) is not None:
            return self._observation(
                record, CapacityStatus.NEEDS_RECREATE, err, worker_count=status.parallelism, ready=0
            )
        state, detail = capacity_state(status)
        if record.desired_state != "up" and state in _DRAIN_STATES:
            state = CapacityStatus.DRAINING
            detail = f"cell is draining; {detail}"
        if state is CapacityStatus.WAITING:
            detail = self._explained_waiting_detail(status, detail)
        return self._observation(record, state, detail, worker_count=status.parallelism, ready=status.ready)

    def _explained_waiting_detail(self, status: JobStatus, detail: str) -> str:
        try:
            if (explanation := self._cluster_capacity_explanation(status)) is None:
                return detail
            _, explained = cell_capacity_state(status, explanation)
        except Exception:
            logger.debug("cluster capacity diagnostic failed for a queued Kubernetes cell", exc_info=True)
            return detail
        return explained if len(explained) <= _MAX_DETAIL else f"{explained[: _MAX_DETAIL - 3]}..."

    def _cluster_capacity_explanation(self, status: JobStatus) -> ClusterCapacityExplanation | None:
        if not self.cluster_capacity_detail or not status.queue_label or not status.resource_requests:
            return None
        ns = status.namespace or self.namespace
        cq = self._ttl_get(
            self._local_queue_cache,
            (ns, status.queue_label),
            lambda: local_queue_cluster_queue(self.api.observe_local_queue(ns, status.queue_label)),
        )
        if not cq:
            return None
        reading = self._ttl_get(self._reading_cache, cq, lambda: observe_cluster_capacity(self.api, cq))
        return None if reading is None else explain_cluster_capacity(reading, dict(status.resource_requests))

    def _ttl_get(
        self, cache: dict[tp.Any, tuple[float, tp.Any]], key: tp.Any, loader: tp.Callable[[], tp.Any]
    ) -> tp.Any:
        if self.cluster_capacity_ttl_s <= 0:
            return loader()
        now = time.monotonic()
        with self._capacity_lock:
            if (entry := cache.get(key)) is not None:
                if entry[0] > now:
                    return entry[1]
                cache.pop(key, None)
        value = loader()
        now = time.monotonic()
        with self._capacity_lock:
            for stale in [k for k, (exp, _) in cache.items() if exp <= now]:
                cache.pop(stale, None)
            if len(cache) >= _MAX_CACHED_QUEUES and key not in cache:
                cache.pop(next(iter(cache)), None)
            cache[key] = (now + self.cluster_capacity_ttl_s, value)
        return value

    def _job_ownership_error(self, record: FleetCellRecord, status: JobStatus) -> str | None:
        if not status.exists:
            return None
        expected_fp = fence_fingerprint(record.fencing_token) if isinstance(record.fencing_token, str) else ""
        ok = (
            status.api_version == "batch/v1"
            and status.kind == "Job"
            and status.name == indexed_job_name(record.name)
            and status.namespace == self.namespace
            and bool(status.uid)
            and bool(status.resource_version)
            and status.cell_label == cell_label_value(record.name)
            and status.cell_id_annotation == record.name
            and status.generation_label == str(record.provider_generation)
            and bool(expected_fp)
            and status.fence_fingerprint == expected_fp
        )
        return None if ok else "job ownership metadata is missing or does not match the durable cell fence"

    def _observation(
        self, record: FleetCellRecord, state: CapacityStatus, detail: str, *, worker_count: int, ready: int
    ) -> CellObservation:
        declared = worker_count or int(record.metadata.get("worker_count", 1) or 1)
        endpoints = (
            worker_endpoints(record.name, self.namespace, declared)
            if record.desired_state == "up" and declared and ready >= declared
            else ()
        )
        return CellObservation(
            cell_id=record.name,
            state=state,
            generation=record.generation,
            execution_endpoint=endpoints[0] if len(endpoints) == 1 else None,
            detail=detail,
            observed_at=datetime.now(UTC),
            metadata={
                **self._base_metadata(record),
                "resource_id": f"kubernetes:{self.namespace}/{indexed_job_name(record.name)}",
                "native_worker_endpoints": list(endpoints),
            },
            observed_tpu_vms=declared if endpoints else None,
            runtime_process_count=len(endpoints) if endpoints else None,
        )

    # ---- fenced resource verification & create-intent protocol -------------

    @staticmethod
    def _conflict(kind: str, detail: str) -> CapacityProviderError:
        return CapacityProviderError(
            f"Kubernetes {kind} conflict is not a verified Eyvan replay: {detail}",
            code=CapacityProviderFailureCode.CONFIGURATION,
            retryable=False,
        )

    @staticmethod
    def _retry_reconcile(kind: str, detail: str) -> CapacityProviderError:
        return CapacityProviderError(
            f"Kubernetes {kind} reconciliation must be retried: {detail}",
            code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE,
            retryable=True,
        )

    @staticmethod
    def _record_owns_create(record: FleetCellRecord, own: _CreateOwnership) -> bool:
        return (
            record.generation == own.generation
            and record.fencing_token == own.fencing_token
            and record.provider_generation == own.provider_generation
        )

    @staticmethod
    def _pending_creates(record: FleetCellRecord) -> JsonObject:
        if (value := record.metadata.get(_PENDING_CREATES_KEY)) is None:
            return {}
        if not is_json_object(value):
            raise CapacityProviderError(
                f"cell {record.name!r} has malformed Kubernetes create-intent state",
                code=CapacityProviderFailureCode.CONFIGURATION,
                retryable=False,
            )
        return value

    def _require_no_inflight_creates(self, record: FleetCellRecord, action: str) -> JsonObject:
        pending = self._pending_creates(record)
        for intent in pending.values():
            if not is_json_object(intent) or intent.get("status") not in {"inflight", "settled"}:
                raise self._conflict(action, "the durable Kubernetes create intent is malformed")
        if any(intent.get("status") == "inflight" for intent in pending.values()):
            raise self._retry_reconcile(
                action, "an older Kubernetes POST is still inflight; refusing to advance durable ownership"
            )
        return pending

    def _begin_create_intent(self, path: str, kind: str, own: _CreateOwnership) -> JsonObject:
        intent: JsonObject = {
            "path": path,
            "kind": kind,
            "generation": own.generation,
            "provider_generation": own.provider_generation,
            "fence_fingerprint": fence_fingerprint(own.fencing_token),
            "status": "inflight",
        }

        def mutate(record: FleetCellRecord) -> None:
            if not self._record_owns_create(record, own) or record.desired_state != "up":
                raise StaleMutationError(f"cell {own.cell_id!r} changed ownership before {kind} create intent")
            pending = self._pending_creates(record)
            if any(k != path for k in pending):
                raise self._retry_reconcile(kind, "another Kubernetes create request is still unresolved")
            if (cur := pending.get(path)) is not None:
                if not is_json_object(cur):
                    raise self._conflict(kind, "the durable create intent is malformed")
                if cur.get("status") == "inflight":
                    raise self._retry_reconcile(kind, "the previous Kubernetes create request is still unresolved")
                if cur.get("status") != "settled":
                    raise self._conflict(kind, "the durable create intent has an unknown status")
            pending[path] = intent
            record.metadata[_PENDING_CREATES_KEY] = pending

        try:
            self.state.mutate_record(own.cell_id, mutate, generation=own.generation)
        except StaleFenceError as exc:
            raise StaleMutationError(f"cell {own.cell_id!r} changed ownership before {kind} POST") from exc
        return intent

    def _transition_create_intent(self, own: _CreateOwnership, intent: JsonObject, *, status: str | None) -> bool:
        if not isinstance(path := intent.get("path"), str):
            return False
        changed = False
        intent_key = {k: v for k, v in intent.items() if k != "status"}

        def mutate(record: FleetCellRecord) -> None:
            nonlocal changed
            if not self._record_owns_create(record, own):
                return
            pending = self._pending_creates(record)
            if (
                not is_json_object(cur := pending.get(path))
                or {k: v for k, v in cur.items() if k != "status"} != intent_key
            ):
                return
            if status is None:
                pending.pop(path, None)
                if not pending:
                    record.metadata.pop(_PENDING_CREATES_KEY, None)
            else:
                cur["status"] = status
                record.metadata[_PENDING_CREATES_KEY] = pending
            changed = True

        try:
            self.state.mutate_record(own.cell_id, mutate, generation=own.generation)
        except (FleetCellNotRegisteredError, StaleFenceError):
            return False
        return changed

    @classmethod
    def _resource_matches(cls, observed: JsonObject, desired: JsonObject, kind: str) -> bool:
        fn = {"Service": cls._service_matches, "Secret": cls._secret_matches, "Job": cls._job_matches}.get(kind)
        return fn(observed, desired) if fn is not None else False

    def _cleanup_settled_create(self, path: str, desired: JsonObject, kind: str) -> bool:
        if (observed := self.api.get(path)) is None:
            return True
        try:
            _, uid, rv = self._resource_identity(observed, desired, kind)
        except CapacityProviderError:
            return True
        if not self._resource_matches(observed, desired, kind):
            return True
        self.api.delete(path, uid=uid, resource_version=rv)
        if (remaining := self.api.get(path)) is None:
            return True
        try:
            return self._resource_identity(remaining, desired, kind)[1] != uid
        except CapacityProviderError:
            return True

    def _create_revalidated(
        self, col_path: str, desired: JsonObject, kind: str, revalidate: _Revalidate, own: _CreateOwnership
    ) -> bool:
        if not is_json_object(meta := desired.get("metadata")) or not isinstance(meta.get("name"), str):
            raise self._conflict(kind, "create manifest omitted metadata.name")
        obj_path = f"{col_path}/{meta['name']}"
        revalidate(f"before {kind} create intent")
        intent = self._begin_create_intent(obj_path, kind, own)
        revalidate(f"before {kind} create")
        try:
            created = self.api.create(col_path, desired)
        except KubernetesCreateRejected:
            self._transition_create_intent(own, intent, status=None)
            raise
        settled = self._transition_create_intent(own, intent, status="settled")
        try:
            revalidate(f"after {kind} create")
        except StaleMutationError:
            if settled and self._cleanup_settled_create(obj_path, desired, kind):
                self._transition_create_intent(own, intent, status=None)
            raise
        if not settled or not self._transition_create_intent(own, intent, status=None):
            raise StaleMutationError(f"cell {own.cell_id!r} changed ownership after {kind} create")
        revalidate(f"after {kind} create intent resolution")
        return created

    @classmethod
    def _expected_subset(cls, observed: object, expected: object) -> bool:
        if isinstance(expected, dict):
            return isinstance(observed, dict) and all(
                k in observed and cls._expected_subset(observed[k], v) for k, v in expected.items()
            )
        if isinstance(expected, list):
            return (
                isinstance(observed, list)
                and len(observed) == len(expected)
                and all(cls._expected_subset(a, w) for a, w in zip(observed, expected, strict=True))
            )
        return observed == expected

    @classmethod
    def _resource_identity(cls, payload: object, desired: JsonObject, kind: str) -> tuple[JsonObject, str, str]:
        if not is_json_object(payload):
            raise cls._conflict(kind, "GET returned a non-object payload")
        exp_meta = desired.get("metadata")
        meta = payload.get("metadata")
        if not is_json_object(exp_meta) or not is_json_object(meta):
            raise cls._conflict(kind, "GET omitted object metadata")
        if payload.get("apiVersion") != desired.get("apiVersion") or payload.get("kind") != desired.get("kind"):
            raise cls._conflict(kind, "GET returned the wrong resource kind")
        for field in ("name", "namespace"):
            if not isinstance(exp := exp_meta.get(field), str) or not exp or meta.get(field) != exp:
                raise cls._conflict(kind, f"GET returned the wrong metadata.{field}")
        uid = meta.get("uid")
        rv = meta.get("resourceVersion")
        if not isinstance(uid, str) or not uid or not isinstance(rv, str) or not rv:
            raise cls._conflict(kind, "GET omitted uid/resourceVersion fencing metadata")
        return meta, uid, rv

    @classmethod
    def _metadata_matches(cls, observed: JsonObject, desired: JsonObject) -> bool:
        exp_meta = desired.get("metadata")
        act_meta = observed.get("metadata")
        return (
            is_json_object(exp_meta)
            and is_json_object(act_meta)
            and all(act_meta.get(f) == exp_meta.get(f) for f in ("name", "namespace"))
            and all(
                exp_meta.get(f) is None or cls._expected_subset(act_meta.get(f), exp_meta.get(f))
                for f in ("labels", "annotations")
            )
        )

    @classmethod
    def _service_matches(cls, observed: JsonObject, desired: JsonObject) -> bool:
        exp_spec = desired.get("spec")
        act_spec = observed.get("spec")
        return (
            cls._metadata_matches(observed, desired)
            and is_json_object(exp_spec)
            and is_json_object(act_spec)
            and cls._expected_subset(act_spec, exp_spec)
            and act_spec.get("selector") == exp_spec.get("selector")
            and act_spec.get("type") in (None, "ClusterIP")
            and all(act_spec.get(f) in (None, [], "") for f in _SVC_DISALLOWED)
        )

    @staticmethod
    def _secret_data(payload: JsonObject) -> JsonObject | None:
        if is_json_object(data := payload.get("data")):
            return data
        if not is_json_object(sdata := payload.get("stringData")) or not all(isinstance(v, str) for v in sdata.values()):
            return None
        return {k: base64.b64encode(str(v).encode()).decode() for k, v in sdata.items()}

    @classmethod
    def _secret_matches(cls, observed: JsonObject, desired: JsonObject) -> bool:
        return (
            cls._metadata_matches(observed, desired)
            and observed.get("type") == desired.get("type")
            and observed.get("immutable") in (None, False)
            and (expected := cls._secret_data(desired)) is not None
            and cls._secret_data(observed) == expected
        )

    @classmethod
    def _job_matches(cls, observed: JsonObject, desired: JsonObject) -> bool:
        exp_spec = desired.get("spec")
        act_spec = observed.get("spec")
        if not cls._metadata_matches(observed, desired) or not is_json_object(exp_spec) or not is_json_object(act_spec):
            return False
        queue = fields[1].get(QUEUE_NAME_LABEL) if (fields := _fence_fields(desired)) else None
        if isinstance(queue, str) and queue and exp_spec.get("suspend") is True and act_spec.get("suspend") is False:
            exp_spec = {**exp_spec, "suspend": False}
        if not cls._expected_subset(act_spec, exp_spec):
            return False
        exp_tpl = exp_spec.get("template")
        act_tpl = act_spec.get("template")
        if not is_json_object(exp_tpl) or not is_json_object(act_tpl):
            return False
        exp_pod = exp_tpl.get("spec")
        act_pod = act_tpl.get("spec")
        if not is_json_object(exp_pod) or not is_json_object(act_pod):
            return False
        if any(f not in exp_pod and act_pod.get(f) not in empty for group, empty in _POD_DISALLOWED for f in group):
            return False
        exp_cs = exp_pod.get("containers")
        act_cs = act_pod.get("containers")
        return (
            isinstance(exp_cs, list)
            and isinstance(act_cs, list)
            and len(exp_cs) == len(act_cs)
            and all(
                is_json_object(a)
                and is_json_object(e)
                and not any(f not in e and a.get(f) not in (None, [], {}) for f in _CONTAINER_DISALLOWED)
                for a, e in zip(act_cs, exp_cs, strict=True)
            )
        )

    def _read_conflict(self, path: str, desired: JsonObject, kind: str) -> tuple[JsonObject, str, str]:
        if (payload := self.api.get(path)) is None:
            raise self._retry_reconcile(kind, "the conflicting object disappeared before GET")
        _, uid, rv = self._resource_identity(payload, desired, kind)
        return payload, uid, rv

    def _delete_fenced(
        self, path: str, desired: JsonObject, kind: str, *, uid: str, resource_version: str, revalidate: _Revalidate
    ) -> None:
        revalidate(f"before {kind} delete")
        self.api.delete(path, uid=uid, resource_version=resource_version)
        revalidate(f"after {kind} delete")
        remaining = self.api.get(path)
        revalidate(f"after {kind} deletion observation")
        if remaining is None:
            return
        if self._resource_identity(remaining, desired, kind)[1] != uid:
            raise self._conflict(kind, "a replacement acquired the name during fenced deletion")
        raise self._retry_reconcile(kind, "foreground deletion is still in progress")

    @staticmethod
    def _release_ownership_manifest(
        kind: str, cell_id: str, namespace: str, *, provider_generation: int, fencing_fingerprint: str
    ) -> JsonObject:
        if kind == "Service":
            return headless_service_manifest(
                cell_id, namespace, provider_generation=provider_generation, fence=fencing_fingerprint
            )
        labels: JsonObject = {CELL_LABEL: cell_label_value(cell_id), GENERATION_LABEL: str(provider_generation)}
        if kind == "Job":
            api_version = "batch/v1"
            name = indexed_job_name(cell_id)
            labels[API_CLIENT_LABEL] = "true"
        elif kind == "Secret":
            api_version = "v1"
            name = object_name("eyvan-token", cell_id)
        else:
            raise ValueError(f"unsupported Kubernetes release kind {kind!r}")
        return tp.cast(
            JsonObject,
            {
                "apiVersion": api_version,
                "kind": kind,
                "metadata": {
                    "name": name,
                    "namespace": namespace,
                    "labels": labels,
                    "annotations": {CELL_ID_ANNOTATION: cell_id, FENCE_ANNOTATION: fencing_fingerprint},
                },
            },
        )

    def _read_release_resource(self, path: str, desired: JsonObject, kind: str) -> tuple[str, str] | None:
        if (observed := self.api.get(path)) is None:
            return None
        _, uid, rv = self._resource_identity(observed, desired, kind)
        ok = self._service_matches(observed, desired) if kind == "Service" else self._metadata_matches(observed, desired)
        if not ok:
            raise self._conflict(kind, "ownership metadata is missing or differs from the durable cell fence")
        return uid, rv

    @classmethod
    def _has_cell_ownership(cls, observed: JsonObject, desired: JsonObject) -> bool:
        act = _fence_fields(observed)
        exp = _fence_fields(desired)
        return (
            act is not None
            and exp is not None
            and isinstance(exp[1].get(CELL_LABEL), str)
            and isinstance(exp[2].get(CELL_ID_ANNOTATION), str)
            and act[1].get(CELL_LABEL) == exp[1].get(CELL_LABEL)
            and act[2].get(CELL_ID_ANNOTATION) == exp[2].get(CELL_ID_ANNOTATION)
        )

    @classmethod
    def _is_older_fenced(
        cls, observed: JsonObject, desired: JsonObject, *, allow_same_fence: bool = False
    ) -> tuple[bool, bool]:
        act = _fence_fields(observed)
        exp = _fence_fields(desired)
        if act is None or exp is None:
            return False, False
        act_gen = act[1].get(GENERATION_LABEL)
        exp_gen = exp[1].get(GENERATION_LABEL)
        act_fp = act[2].get(FENCE_ANNOTATION)
        exp_fp = exp[2].get(FENCE_ANNOTATION)
        if act_gen is None and act_fp is None:
            return True, False
        if not (
            isinstance(act_gen, str)
            and act_gen.isdecimal()
            and isinstance(exp_gen, str)
            and exp_gen.isdecimal()
            and _is_hex_fingerprint(act_fp)
        ):
            return False, False
        return False, int(act_gen) < int(exp_gen) or (allow_same_fence and act_gen == exp_gen and act_fp == exp_fp)

    @classmethod
    def _disposition(cls, kind: str, observed: JsonObject, desired: JsonObject) -> str:
        if cls._resource_matches(observed, desired, kind):
            return "exact"
        if not cls._has_cell_ownership(observed, desired):
            return "collision"
        if kind == "Service":
            is_legacy, is_stale = cls._is_older_fenced(observed, desired)
            if is_legacy:
                legacy = copy.deepcopy(desired)
                fields = _fence_fields(legacy)
                assert fields is not None
                fields[1].pop(GENERATION_LABEL, None)
                fields[2].pop(FENCE_ANNOTATION, None)
                return "stale" if cls._service_matches(observed, legacy) else "collision"
            return "stale" if is_stale else "collision"
        if kind == "Secret":
            data = cls._secret_data(observed)
            if (
                observed.get("type") != "Opaque"
                or observed.get("immutable") not in (None, False)
                or not is_json_object(data)
                or set(data) != {"token"}
                or not isinstance(data.get("token"), str)
            ):
                return "collision"
            is_legacy, is_stale = cls._is_older_fenced(observed, desired, allow_same_fence=True)
            return "stale" if (is_legacy or is_stale) else "collision"
        return "stale" if cls._is_older_fenced(observed, desired)[1] else "collision"

    def _remove_job_before_owned_rotation(self, path: str, desired: JsonObject, revalidate: _Revalidate) -> None:
        existing = self.api.get(path)
        revalidate("after Job rotation preflight")
        if existing is None:
            return
        _, uid, rv = self._resource_identity(existing, desired, "Job")
        if self._disposition("Job", existing, desired) == "collision":
            raise self._conflict("Job", "a colliding Job prevents safe dependency rotation")
        self._delete_fenced(path, desired, "Job", uid=uid, resource_version=rv, revalidate=revalidate)

    def _ensure_resource(
        self,
        *,
        kind: str,
        collection_path: str,
        object_path: str,
        desired: JsonObject,
        revalidate: _Revalidate,
        ownership: _CreateOwnership,
        conflict_detail: str,
        rotate_job: tuple[str, JsonObject] | None = None,
    ) -> None:
        if self._create_revalidated(collection_path, desired, kind, revalidate, ownership):
            return
        existing, uid, rv = self._read_conflict(object_path, desired, kind)
        revalidate(f"after {kind} conflict observation")
        if (disp := self._disposition(kind, existing, desired)) == "exact":
            return
        if disp != "stale":
            raise self._conflict(kind, conflict_detail)
        if rotate_job is not None:
            self._remove_job_before_owned_rotation(rotate_job[0], rotate_job[1], revalidate)
        self._delete_fenced(object_path, desired, kind, uid=uid, resource_version=rv, revalidate=revalidate)
        if self._create_revalidated(collection_path, desired, kind, revalidate, ownership):
            return
        replacement, _, _ = self._read_conflict(object_path, desired, kind)
        revalidate(f"after {kind} replacement observation")
        if not self._resource_matches(replacement, desired, kind):
            raise self._retry_reconcile(kind, "the fenced replacement did not converge")

    def apply_capacity(
        self, cell_id: str, desired: tp.Mapping[str, JsonValue], context: MutationContext
    ) -> CellObservation:
        accelerator_type, capacity_class, worker_count, options = self._validate_desired(desired)
        with self._exclusive_lease(cell_id, "apply"):
            captured_gen: int | None = None

            def mutate(record: FleetCellRecord) -> None:
                nonlocal captured_gen
                self._require_no_inflight_creates(record, "apply")
                if not self._accept_mutation(record, context):
                    captured_gen = record.provider_generation
                    return
                record.accelerator_type = accelerator_type
                record.capacity_class = capacity_class
                record.desired_state = "up"
                record.state = CapacityStatus.PROVISIONING
                record.provider_generation += 1
                record.metadata.update(
                    {
                        "capacity_backend": self.provider_name,
                        "worker_count": worker_count,
                        "namespace": self.namespace,
                        "management_uid": stable_id("kubernetes", self.namespace, cell_id),
                    }
                )
                self._stamp(record, context)
                captured_gen = record.provider_generation

            record = self._mutate_or_create_locked(cell_id, mutate, context)
            gen = record.provider_generation if captured_gen is None else captured_gen
            own = _CreateOwnership(cell_id, context.generation, context.fencing_token, gen)
            revalidate = self._owner_revalidator(
                cell_id,
                generation=context.generation,
                fencing_token=context.fencing_token,
                provider_generation=gen,
                desired_state="up",
            )
            ns = self.namespace
            queue_name = self._opt_str(options, "queue_name")
            revalidate("before ClusterQueue validation")
            self._require_safe_queue(queue_name, ns)
            revalidate("after ClusterQueue validation")
            fp = fence_fingerprint(context.fencing_token)
            service = headless_service_manifest(cell_id, ns, provider_generation=gen, fence=fp)
            secret = None
            secret_name = None
            if (token := self._worker_token(record, gen)) is not None:
                secret = secret_manifest(cell_id, ns, token=token)
                fields = _fence_fields(secret)
                assert fields is not None
                fields[1][GENERATION_LABEL] = str(gen)
                fields[2][FENCE_ANNOTATION] = fp
                secret_name = str(fields[0]["name"])
            job = job_manifest(
                cell_id=cell_id,
                namespace=ns,
                image=str(options.get("image", self.image)),
                worker_count=worker_count,
                provider_generation=gen,
                fencing_token=context.fencing_token,
                resources={str(k): str(v) for k, v in raw.items()}
                if is_json_object(raw := options.get("resources"))
                else {},
                secret_name=secret_name,
                queue_name=queue_name,
                priority_class=self._opt_str(options, "priority_class"),
                node_selector={str(k): str(v) for k, v in raw_ns.items()}
                if is_json_object(raw_ns := options.get("node_selector"))
                else {},
                tolerations=tuple(i for i in raw_t if is_json_object(i))
                if isinstance(raw_t := options.get("tolerations"), list)
                else (),
            )
            paths = self._resource_paths(cell_id)
            job_ref = (paths["Job"][1], job)
            specs: list[tuple[str, JsonObject, str, tuple[str, JsonObject] | None]] = [
                ("Service", service, "ownership, generation fence, or security-critical spec differs", job_ref),
            ]
            if secret is not None:
                specs.append(("Secret", secret, "ownership, type, or data shape differs", job_ref))
            specs.append(("Job", job, "cell, generation, fence, or security-critical spec differs", None))
            for kind, manifest, conflict_detail, rotate_job in specs:
                col, obj = paths[kind]
                self._ensure_resource(
                    kind=kind,
                    collection_path=col,
                    object_path=obj,
                    desired=manifest,
                    revalidate=revalidate,
                    ownership=own,
                    conflict_detail=conflict_detail,
                    rotate_job=rotate_job,
                )
            revalidate("before final observation")
            obs = self.observe(cell_id)
            revalidate("after final observation")
            return obs

    def _require_safe_queue(self, queue_name: str | None, namespace: str) -> None:
        if not queue_name:
            return
        if (resolved := local_queue_cluster_queue(self.api.observe_local_queue(namespace, queue_name))) is None:
            raise CapacityProviderError(
                f"could not resolve LocalQueue {queue_name!r} in namespace {namespace!r} to a ClusterQueue "
                "to verify it cannot evict Eyvan's work",
                code=CapacityProviderFailureCode.CONFIGURATION,
            )
        response = self.api.request("GET", f"{_KUEUE_API}/clusterqueues/{resolved}")
        if response.status_code == 404:
            payload = None
        elif response.status_code >= 400:
            raise CapacityProviderError(
                f"could not read ClusterQueue {resolved!r} to verify it cannot evict Eyvan's work "
                f"(HTTP {response.status_code})",
                code=CapacityProviderFailureCode.CONFIGURATION,
            )
        else:
            payload = decoded if is_json_object(decoded := response.json()) else None
        if findings := inspect_cluster_queue(payload, resolved):
            detail = "; ".join(f"{f.problem} -- {f.remedy}" for f in findings)
            raise CapacityProviderError(
                f"ClusterQueue {resolved!r} is unsafe for Eyvan: {detail}",
                code=CapacityProviderFailureCode.CONFIGURATION,
            )

    def _worker_token(self, record: FleetCellRecord, generation: int) -> str | None:
        from eyvan.worker.runtime.native_bootstrap import derive_native_worker_token

        return derive_native_worker_token(
            self.shared_secret, str(record.metadata.get("management_uid", record.name)), provider_generation=generation
        )

    @staticmethod
    def _opt_str(options: tp.Mapping[str, JsonValue], name: str) -> str | None:
        return value.strip() if isinstance(value := options.get(name), str) and value.strip() else None

    def reconcile(self, cell_id: str, context: MutationContext) -> CellObservation:
        def mutate(record: FleetCellRecord) -> None:
            self._require_no_inflight_creates(record, "reconcile")
            if self._accept_mutation(record, context):
                record.desired_state = "up"
                self._stamp(record, context)

        self._fenced_mutate(cell_id, mutate, context)
        return self.observe(cell_id)

    def drain(self, cell_id: str, context: MutationContext) -> CellObservation:
        record = self._fenced_drain(
            cell_id, context, check_accept=True, before_drain=lambda r: self._require_no_inflight_creates(r, "drain")
        )
        return (
            status_observation(cell_id, CapacityStatus.DRAINING, context.generation)
            if record is None
            else self._observation(record, CapacityStatus.DRAINING, "draining", worker_count=0, ready=0)
        )

    def _tombstone_cleanup(
        self, cell_id: str, context: MutationContext, tombstone: JsonObject | None
    ) -> tuple[int, str] | None:
        cleanup = self._validate_tombstone_replay(
            cell_id,
            context,
            tombstone,
            cleanup_key=_TOMBSTONE_CLEANUP_KEY,
            on_malformed=lambda field: self._conflict(
                "release",
                "the durable tombstone generation is malformed"
                if field == "generation"
                else "the durable Kubernetes cleanup identity is malformed",
            ),
        )
        if cleanup is None:
            return None
        ns = cleanup.get("namespace")
        prov_gen = cleanup.get("provider_generation")
        fp = cleanup.get("fence_fingerprint")
        if (
            ns != self.namespace
            or isinstance(prov_gen, bool)
            or not isinstance(prov_gen, int)
            or prov_gen < 0
            or not _is_hex_fingerprint(fp)
        ):
            raise self._conflict("release", "the durable Kubernetes cleanup identity is incomplete or out of scope")
        return prov_gen, fp

    def _reconcile_tombstone_release(
        self, cell_id: str, context: MutationContext, cleanup_id: tuple[int, str], final_phase: str
    ) -> None:
        def rev(phase: str) -> None:
            try:
                self.state.require_lease()
                record = self.state.get(cell_id)
                current = self._tombstone_cleanup(cell_id, context, self.state.cell_tombstone(cell_id))
                self.state.require_lease()
            except StaleFenceError as exc:
                raise StaleMutationError(f"cell {cell_id!r} lost its fleet mutation lease {phase}") from exc
            if record is not None or current != cleanup_id:
                raise StaleMutationError(f"cell {cell_id!r} changed durable release ownership {phase}")

        self._reconcile_release_resources(
            cell_id, provider_generation=cleanup_id[0], fencing_fingerprint=cleanup_id[1], revalidate=rev
        )
        rev(final_phase)

    def _reconcile_release_resources(
        self, cell_id: str, *, provider_generation: int, fencing_fingerprint: str, revalidate: _Revalidate
    ) -> None:
        paths = self._resource_paths(cell_id)
        preflight: list[tuple[str, str, JsonObject, tuple[str, str] | None]] = []
        for kind in ("Job", "Secret", "Service"):
            path = paths[kind][1]
            revalidate(f"before {kind} release preflight")
            desired = self._release_ownership_manifest(
                kind,
                cell_id,
                self.namespace,
                provider_generation=provider_generation,
                fencing_fingerprint=fencing_fingerprint,
            )
            identity = self._read_release_resource(path, desired, kind)
            revalidate(f"after {kind} release preflight")
            preflight.append((kind, path, desired, identity))
        for kind, path, desired, identity in preflight:
            if identity is not None:
                self._delete_fenced(
                    path, desired, kind, uid=identity[0], resource_version=identity[1], revalidate=revalidate
                )

    def release(self, cell_id: str, context: MutationContext) -> CellObservation:
        with self._exclusive_lease(cell_id, "release"):
            if self.state.get(cell_id) is None:
                if (
                    cleanup_id := self._tombstone_cleanup(cell_id, context, self.state.cell_tombstone(cell_id))
                ) is not None:
                    self._reconcile_tombstone_release(
                        cell_id, context, cleanup_id, "after release replay reconciliation"
                    )
                self.state.require_lease()
                return status_observation(cell_id, CapacityStatus.RELEASED, context.generation)
            captured: dict[str, tp.Any] = {}

            def validate_owner(cur: FleetCellRecord) -> None:
                self._accept_mutation(cur, context)
                if not isinstance(cur.fencing_token, str) or not cur.fencing_token:
                    raise StaleMutationError(f"cell {cell_id!r} has no durable Kubernetes ownership fence")
                self._require_no_inflight_creates(cur, "release")
                captured.update(
                    generation=cur.generation,
                    provider_generation=cur.provider_generation,
                    fencing_token=cur.fencing_token,
                )

            if self._mutate_locked(cell_id, validate_owner, context) is None:
                raise StaleMutationError(f"cell {cell_id!r} disappeared before Kubernetes release preflight")
            prov_gen = int(captured["provider_generation"])
            res_fp = fence_fingerprint(str(captured["fencing_token"]))
            revalidate = self._owner_revalidator(
                cell_id,
                generation=int(captured["generation"]),
                fencing_token=str(captured["fencing_token"]),
                provider_generation=prov_gen,
            )
            self._reconcile_release_resources(
                cell_id, provider_generation=prov_gen, fencing_fingerprint=res_fp, revalidate=revalidate
            )
            revalidate("before durable release tombstone")
            self._tombstone_locked(
                cell_id,
                context,
                release_label="kubernetes release",
                metadata={
                    _TOMBSTONE_CLEANUP_KEY: {
                        "namespace": self.namespace,
                        "provider_generation": prov_gen,
                        "fence_fingerprint": res_fp,
                    }
                },
                always_stamp=True,
            )
            self._reconcile_tombstone_release(
                cell_id, context, (prov_gen, res_fp), "after durable release reconciliation"
            )
            return status_observation(cell_id, CapacityStatus.RELEASED, context.generation)


__all__ = ("MAX_WORKERS", "KubernetesCapacityDriver")
