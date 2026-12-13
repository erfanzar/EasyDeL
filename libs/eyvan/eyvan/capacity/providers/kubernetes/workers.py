# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Manifest builders for Kubernetes Indexed Job capacity cells."""

from __future__ import annotations

import hashlib
import re
import typing as tp

from eyvan._internal.json_types import JsonObject

MAX_OBJECT_NAME = 63
MAX_INDEXED_JOB_WORKERS = 512
MAX_INDEXED_JOB_NAME = MAX_OBJECT_NAME - len(f"-{MAX_INDEXED_JOB_WORKERS - 1}")
_DNS_1123 = frozenset("abcdefghijklmnopqrstuvwxyz0123456789-")

API_CLIENT_LABEL = "eyvan.dev/api-client"
CELL_LABEL = "eyvan.dev/cell-id"
CELL_ID_ANNOTATION = "eyvan.dev/full-cell-id"
GENERATION_LABEL = "eyvan.dev/provider-generation"
FENCE_ANNOTATION = "eyvan.dev/fence-fingerprint"
_IMMUTABLE_IMAGE = re.compile(r"^[^\s@]+@sha256:[0-9a-f]{64}$")


def _is_dns_1123_label(value: str) -> bool:
    return (
        0 < len(value) <= MAX_OBJECT_NAME and value[0] != "-" and value[-1] != "-" and all(c in _DNS_1123 for c in value)
    )


def _validate_worker_count(worker_count: int) -> None:
    if isinstance(worker_count, bool) or not isinstance(worker_count, int) or worker_count < 1:
        raise ValueError("a Kubernetes capacity cell needs at least one worker")
    if worker_count > MAX_INDEXED_JOB_WORKERS:
        raise ValueError(f"a Kubernetes capacity cell supports at most {MAX_INDEXED_JOB_WORKERS} workers")


def cell_label_value(cell_id: str) -> str:
    if not isinstance(cell_id, str) or not cell_id:
        raise ValueError("Kubernetes capacity cell_id must be a non-empty string")
    return cell_id if _is_dns_1123_label(cell_id) else f"cell-{hashlib.sha256(cell_id.encode()).hexdigest()[:58]}"


def require_immutable_worker_image(image: str) -> str:
    if not isinstance(image, str) or _IMMUTABLE_IMAGE.fullmatch(image) is None:
        raise ValueError("Kubernetes native worker image must be repository@sha256:<64 lowercase hex characters>")
    return image


def object_name(prefix: str, cell_id: str, *, max_length: int = MAX_OBJECT_NAME) -> str:
    if not isinstance(prefix, str) or not _is_dns_1123_label(prefix):
        raise ValueError("Kubernetes capacity object prefix must be a lowercase ASCII DNS-1123 label")
    if isinstance(max_length, bool) or not isinstance(max_length, int) or not 1 <= max_length <= MAX_OBJECT_NAME:
        raise ValueError(f"Kubernetes capacity object max_length must be between 1 and {MAX_OBJECT_NAME}")
    if not isinstance(cell_id, str) or not cell_id:
        raise ValueError("Kubernetes capacity cell_id must be a non-empty string")
    raw = f"{prefix}-{cell_id}"
    if len(raw) <= max_length and _is_dns_1123_label(raw):
        return raw
    base = "".join(c if c in _DNS_1123 else "-" for c in raw.lower()).strip("-")
    suffix = f"-{hashlib.sha256(cell_id.encode()).hexdigest()[:8]}"
    if max_length <= len(suffix):
        raise ValueError("Kubernetes capacity object max_length is too short for its collision hash")
    stem = base[: max_length - len(suffix)].rstrip("-") or prefix[: max_length - len(suffix)].rstrip("-")
    if not stem:
        raise ValueError("Kubernetes capacity object max_length is too short for its prefix")
    return f"{stem}{suffix}"


def indexed_job_name(cell_id: str) -> str:
    return object_name("eyvan", cell_id, max_length=MAX_INDEXED_JOB_NAME)


def _indexed_pod_hostname(job_name: str, completion_index: int) -> str:
    hostname = f"{job_name}-{completion_index}"
    if not _is_dns_1123_label(hostname):
        raise ValueError(f"Indexed Job Pod hostname {hostname!r} is not a DNS-1123 label")
    return hostname


def fence_fingerprint(fencing_token: str) -> str:
    return hashlib.sha256(fencing_token.encode()).hexdigest()[:32]


def headless_service_manifest(
    cell_id: str, namespace: str, *, provider_generation: int | None = None, fence: str | None = None
) -> JsonObject:
    if (provider_generation is None) != (fence is None):
        raise ValueError("a fenced Kubernetes Service requires both provider_generation and fence")
    label_val = cell_label_value(cell_id)
    labels = {
        CELL_LABEL: label_val,
        **({GENERATION_LABEL: str(provider_generation)} if provider_generation is not None else {}),
    }
    anns = {CELL_ID_ANNOTATION: cell_id, **({FENCE_ANNOTATION: fence} if fence is not None else {})}
    return tp.cast(
        JsonObject,
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {
                "name": object_name("eyvan", cell_id),
                "namespace": namespace,
                "labels": labels,
                "annotations": anns,
            },
            "spec": {
                "clusterIP": "None",
                "publishNotReadyAddresses": True,
                "selector": {CELL_LABEL: label_val},
                "ports": [{"name": "native-worker", "port": 8100, "targetPort": 8100}],
            },
        },
    )


def worker_endpoints(cell_id: str, namespace: str, worker_count: int, *, port: int = 8100) -> tuple[str, ...]:
    _validate_worker_count(worker_count)
    job_name = indexed_job_name(cell_id)
    svc_name = object_name("eyvan", cell_id)
    return tuple(
        f"http://{_indexed_pod_hostname(job_name, i)}.{svc_name}.{namespace}.svc:{port}" for i in range(worker_count)
    )


def job_manifest(
    *,
    cell_id: str,
    namespace: str,
    image: str,
    worker_count: int,
    provider_generation: int,
    fencing_token: str,
    resources: tp.Mapping[str, str],
    service_account: str = "eyvan-native-worker",
    secret_name: str | None = None,
    queue_name: str | None = None,
    priority_class: str | None = None,
    node_selector: tp.Mapping[str, str] | None = None,
    tolerations: tp.Sequence[JsonObject] = (),
) -> JsonObject:
    _validate_worker_count(worker_count)
    image = require_immutable_worker_image(image)
    name = indexed_job_name(cell_id)
    svc_name = object_name("eyvan", cell_id)
    _indexed_pod_hostname(name, worker_count - 1)
    labels = {
        API_CLIENT_LABEL: "true",
        CELL_LABEL: cell_label_value(cell_id),
        GENERATION_LABEL: str(provider_generation),
        **({"kueue.x-k8s.io/queue-name": queue_name} if queue_name else {}),
        **({"kueue.x-k8s.io/priority-class": priority_class} if priority_class else {}),
    }
    anns = {CELL_ID_ANNOTATION: cell_id, FENCE_ANNOTATION: fence_fingerprint(fencing_token)}
    container: JsonObject = {
        "name": "native-worker",
        "image": image,
        "imagePullPolicy": "IfNotPresent",
        "ports": [{"name": "native-worker", "containerPort": 8100}],
        "env": [
            {"name": "EYVAN_CELL_ID", "value": cell_id},
            {"name": "EYVAN_PROVIDER_GENERATION", "value": str(provider_generation)},
            {
                "name": "EYVAN_WORKER_INDEX",
                "valueFrom": {
                    "fieldRef": {"fieldPath": "metadata.annotations['batch.kubernetes.io/job-completion-index']"}
                },
            },
        ],
        "resources": {"limits": dict(resources), "requests": dict(resources)},
    }
    pod_spec: JsonObject = {
        "restartPolicy": "Never",
        "serviceAccountName": service_account,
        "automountServiceAccountToken": False,
        "subdomain": svc_name,
        "containers": [container],
    }
    if secret_name:
        pod_spec["volumes"] = [{"name": "eyvan-worker-token", "secret": {"secretName": secret_name}}]
        container["volumeMounts"] = [{"name": "eyvan-worker-token", "mountPath": "/var/run/eyvan", "readOnly": True}]
    if node_selector:
        pod_spec["nodeSelector"] = dict(node_selector)
    if tolerations:
        pod_spec["tolerations"] = [dict(t) for t in tolerations]
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": name, "namespace": namespace, "labels": labels, "annotations": anns},
        "spec": {
            "completionMode": "Indexed",
            "completions": worker_count,
            "parallelism": worker_count,
            "backoffLimit": 0,
            **({"suspend": True} if queue_name else {}),
            "template": {"metadata": {"labels": labels, "annotations": {CELL_ID_ANNOTATION: cell_id}}, "spec": pod_spec},
        },
    }


def secret_manifest(cell_id: str, namespace: str, token: str) -> JsonObject:
    return {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {
            "name": object_name("eyvan-token", cell_id),
            "namespace": namespace,
            "labels": {CELL_LABEL: cell_label_value(cell_id)},
            "annotations": {CELL_ID_ANNOTATION: cell_id},
        },
        "type": "Opaque",
        "stringData": {"token": token},
    }


__all__ = (
    "API_CLIENT_LABEL",
    "CELL_ID_ANNOTATION",
    "CELL_LABEL",
    "FENCE_ANNOTATION",
    "GENERATION_LABEL",
    "MAX_INDEXED_JOB_NAME",
    "MAX_INDEXED_JOB_WORKERS",
    "MAX_OBJECT_NAME",
    "cell_label_value",
    "fence_fingerprint",
    "headless_service_manifest",
    "indexed_job_name",
    "job_manifest",
    "object_name",
    "require_immutable_worker_image",
    "secret_manifest",
    "worker_endpoints",
)
