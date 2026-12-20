# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Direct gcloud integration for CPU, GPU, and TPU Compute Engine capacity."""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import tempfile
import threading
import time
import typing as tp
import urllib.error
import urllib.request
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from eyvan._internal.compat import StrEnum
from eyvan._internal.json_types import JsonObject, is_json_object
from eyvan._internal.network import format_http_ip_endpoint, normalize_ip_address
from eyvan.capacity import CapacityStatus
from eyvan.capacity.drivers.base import CapacityProviderFailureCode, provider_failure_from_diagnostic
from eyvan.capacity.fleet_state import FleetCellRecord
from eyvan.capacity.providers._common import (
    GcloudProviderBase,
    append_gcloud_flags,
    extract_provider_options,
    gcloud_failed_detail,
    gcloud_list_json,
    gcloud_mapping_flag,
    parse_gcs_uri,
    parse_native_worker_port,
    run_gcloud_subprocess,
    run_with_startup_script,
    sanitized_gcp_name,
    short_sha256,
    validate_str_list,
    validate_str_map,
    validate_trimmed_str,
)
from eyvan.capacity.providers.gcp.native_worker_ingress import NativeWorkerEndpointMode, endpoint_mode_from_metadata
from eyvan.capacity.providers.gcp.queued_resources import (
    BOOTSTRAP_EGRESS_MODES,
    GcloudCapacityProvider,
    GcloudError,
    ProviderObservation,
    ProviderOptionValue,
    Runner,
    bootstrap_egress_choices,
    decode_gcloud_object,
)

_DEFAULT_CPU_IMAGE = ("ubuntu-2404-lts-amd64", "ubuntu-os-cloud")
_DEFAULT_GPU_IMAGE = ("ubuntu-accelerator-2404-amd64-with-nvidia-580", "ubuntu-os-accelerator-images")
_DEFAULT_TPU_IMAGE = ("ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e", "ubuntu-os-accelerator-images")
_INTEGRATED_PREFIXES = ("a2-", "a3-", "a4-", "a4x-", "g2-", "g4-", "ct5lp-", "ct5p-", "ct6e-")
_COMPUTE_OPTION_KEYS = frozenset(
    {
        "bootstrap_egress",
        "boot_disk_size_gb",
        "boot_disk_type",
        "gpu_count",
        "gpu_type",
        "image",
        "image_family",
        "image_project",
        "internal_ip_only",
        "machine_type",
        "maintenance_policy",
        "metadata",
        "network",
        "reservation",
        "scopes",
        "service_account",
        "startup_script",
        "subnetwork",
        "tags",
        "tpu_count",
        "tpu_type",
    }
)
_SLUG_RE = re.compile(r"[^a-z0-9-]+")
_PROJECT_NUMBER_RE = re.compile(r"^[1-9][0-9]*$")
_PROVISIONING_STATUSES = frozenset({"PROVISIONING", "STAGING", "REPAIRING"})
_MAX_PREFLIGHT_PROJECTS = 128


class GcpComputeInstanceStatus(StrEnum):
    PROVISIONING = "PROVISIONING"
    STAGING = "STAGING"
    RUNNING = "RUNNING"
    STOPPING = "STOPPING"
    SUSPENDING = "SUSPENDING"
    SUSPENDED = "SUSPENDED"
    REPAIRING = "REPAIRING"
    TERMINATED = "TERMINATED"


class ComputeProviderConfig(tp.TypedDict):
    bootstrap_egress: str | None
    machine_type: str
    gpu_type: str | None
    gpu_count: int
    tpu_type: str | None
    tpu_count: int
    image: str | None
    image_family: str | None
    image_project: str | None
    boot_disk_size_gb: int
    boot_disk_type: str
    network: str | None
    subnetwork: str | None
    service_account: str | None
    scopes: list[str]
    tags: list[str]
    metadata: dict[str, str]
    startup_script: str | None
    internal_ip_only: bool
    maintenance_policy: str | None
    reservation: str | None


@dataclass(frozen=True, slots=True)
class GcsArtifactBucket:
    name: str

    @property
    def uri(self) -> str:
        return f"gs://{self.name}"

    @classmethod
    def from_artifact_root_uri(cls, artifact_root_uri: str) -> GcsArtifactBucket:
        try:
            bucket, _ = parse_gcs_uri(
                artifact_root_uri,
                field_name="native worker artifact root",
                error_cls=ValueError,
                strict_bucket_dots=False,
            )
        except ValueError as exc:
            raise ValueError("native worker artifact root must be a concrete gs://bucket[/prefix] URI") from exc
        return cls(name=bucket)


def compute_instance_name(cell_id: str, provider_generation: int) -> str:
    return sanitized_gcp_name(
        cell_id, suffix=f"-{short_sha256(cell_id)}-r{provider_generation}", default="cell", require_alpha=True
    )


def _cell_label(cell_id: str) -> str:
    norm = _SLUG_RE.sub("-", cell_id.strip().lower()).strip("-") or "cell"
    if len(norm) <= 63:
        return norm
    suffix = f"-{short_sha256(cell_id)}"
    return f"{norm[: 63 - len(suffix)].rstrip('-')}{suffix}"


def native_worker_secret_id(management_uid: str) -> str:
    if not isinstance(management_uid, str) or not management_uid.strip():
        raise ValueError("native worker management UID must be a non-empty string")
    if not _SLUG_RE.sub("-", management_uid.lower()).strip("-"):
        raise ValueError("native worker management UID cannot produce a secret identifier")
    return sanitized_gcp_name(
        management_uid, prefix="eyvan-native-", suffix=f"-{short_sha256(management_uid)}", default="x"
    )


def _runner(args: tp.Sequence[str]) -> subprocess.CompletedProcess[str]:
    return run_gcloud_subprocess(args, timeout_env="EYVAN_GCLOUD_COMPUTE_TIMEOUT_S", default_timeout_s=600.0)


class _ComputeGcloudBase(GcloudProviderBase):
    _error_cls = GcloudError
    _default_runner = staticmethod(_runner)


class GcloudDefaultComputeServiceAccountResolver(_ComputeGcloudBase):
    """Resolve the service account GCP attaches when a VM omits one explicitly."""

    def resolve(self, *, project: str) -> str:
        if not isinstance(project, str) or not project.strip() or project != project.strip():
            raise ValueError("GCP project must be a non-empty trimmed string")
        res = self._run(("projects", "describe", project, "--format=value(projectNumber)"))
        if res.returncode != 0:
            raise GcloudError(
                gcloud_failed_detail(
                    res, f"could not resolve the default Compute Engine service account for project {project!r}"
                )
            )
        if _PROJECT_NUMBER_RE.fullmatch(num := res.stdout.strip()) is None:
            raise GcloudError(
                f"could not resolve the default Compute Engine service account for project {project!r}: "
                "gcloud did not return a numeric project number"
            )
        return f"{num}-compute@developer.gserviceaccount.com"


def _validate_accelerator_pair(gpu_type: str | None, gpu_count: int, tpu_type: str | None, tpu_count: int) -> None:
    if (gpu_type is not None or gpu_count > 0) and (tpu_type is not None or tpu_count > 0):
        raise ValueError("GPU and TPU Compute options are mutually exclusive")
    if (gpu_type is None) != (gpu_count == 0):
        raise ValueError("gpu_type and a positive gpu_count must be provided together")
    if (tpu_type is None) != (tpu_count == 0):
        raise ValueError("tpu_type and a positive tpu_count must be provided together")


def normalize_compute_config(desired: tp.Mapping[str, ProviderOptionValue]) -> ComputeProviderConfig:
    opts = extract_provider_options(
        desired, allowed_keys=_COMPUTE_OPTION_KEYS, label="Compute", merge_top_level=True, unknown_style="unknown"
    )

    def opt_s(k: str) -> str | None:
        return validate_trimmed_str(opts.get(k), k, prefix="Compute", optional=True)

    machine_type = tp.cast(str, validate_trimmed_str(opts.get("machine_type"), "machine_type", prefix="Compute"))
    gpu_type = opt_s("gpu_type")
    tpu_type = opt_s("tpu_type")
    counts: dict[str, int] = {}
    for k in ("gpu_count", "tpu_count"):
        if isinstance(v := opts.get(k, 0), bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f"Compute option {k!r} must be a non-negative integer")
        counts[k] = v
    _validate_accelerator_pair(gpu_type, counts["gpu_count"], tpu_type, counts["tpu_count"])
    image = opt_s("image")
    image_family = opt_s("image_family")
    image_project = opt_s("image_project")
    if image and image_family:
        raise ValueError("Compute options image and image_family are mutually exclusive")
    if image and image_project:
        raise ValueError("image_project applies only to image_family")
    if image is None and image_family is None:
        image_family, image_project = (
            _DEFAULT_TPU_IMAGE if tpu_type else (_DEFAULT_GPU_IMAGE if gpu_type else _DEFAULT_CPU_IMAGE)
        )
    elif image_family and image_project is None:
        raise ValueError("image_family requires image_project")
    disk_gb = opts.get("boot_disk_size_gb", 100)
    min_disk = 40 if gpu_type or tpu_type else 10
    if isinstance(disk_gb, bool) or not isinstance(disk_gb, int) or disk_gb < min_disk:
        raise ValueError(f"Compute option 'boot_disk_size_gb' must be an integer of at least {min_disk}")
    if not isinstance(internal_ip_only := opts.get("internal_ip_only", False), bool):
        raise ValueError("Compute option 'internal_ip_only' must be a boolean")
    if (maint := opt_s("maintenance_policy")) is not None:
        maint = maint.upper()
        if maint not in {"MIGRATE", "TERMINATE"}:
            raise ValueError("maintenance_policy must be MIGRATE or TERMINATE")
        if gpu_type and maint != "TERMINATE":
            raise ValueError("GPU instances require maintenance_policy TERMINATE")
        if tpu_type and maint != "TERMINATE":
            raise ValueError("TPU instances require maintenance_policy TERMINATE")
    metadata = validate_str_map(opts.get("metadata"), "metadata", prefix="Compute")
    if reserved := sorted(k for k in metadata if k.startswith("eyvan-")):
        raise ValueError(f"Compute metadata key {reserved[0]!r} is reserved by Eyvan")
    if (startup := opts.get("startup_script")) is not None and (not isinstance(startup, str) or not startup.strip()):
        raise ValueError("Compute option 'startup_script' must be a non-empty string")
    if (egress := opt_s("bootstrap_egress")) is not None:
        if (egress := egress.lower().replace("_", "-")) not in BOOTSTRAP_EGRESS_MODES:
            raise ValueError(f"Compute option 'bootstrap_egress' must be one of: {bootstrap_egress_choices()}")
    return {
        "bootstrap_egress": egress,
        "machine_type": machine_type,
        "gpu_type": gpu_type,
        "gpu_count": counts["gpu_count"],
        "tpu_type": tpu_type,
        "tpu_count": counts["tpu_count"],
        "image": image,
        "image_family": image_family,
        "image_project": image_project,
        "boot_disk_size_gb": disk_gb,
        "boot_disk_type": tp.cast(
            str, validate_trimmed_str(opts.get("boot_disk_type", "pd-balanced"), "boot_disk_type", prefix="Compute")
        ),
        "network": opt_s("network"),
        "subnetwork": opt_s("subnetwork"),
        "service_account": opt_s("service_account"),
        "scopes": validate_str_list(opts.get("scopes"), "scopes", prefix="Compute"),
        "tags": validate_str_list(opts.get("tags"), "tags", prefix="Compute"),
        "metadata": metadata,
        "startup_script": startup,
        "internal_ip_only": internal_ip_only,
        "maintenance_policy": maint,
        "reservation": opt_s("reservation"),
    }


@dataclass(frozen=True, slots=True)
class ComputeInstanceSpec:
    name: str
    project: str
    zone: str
    machine_type: str
    capacity_class: str = "on-demand"
    gpu_type: str | None = None
    gpu_count: int = 0
    tpu_type: str | None = None
    tpu_count: int = 0
    image: str | None = None
    image_family: str | None = None
    image_project: str | None = None
    boot_disk_size_gb: int = 100
    boot_disk_type: str = "pd-balanced"
    network: str | None = None
    subnetwork: str | None = None
    service_account: str | None = None
    scopes: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    labels: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, str] = field(default_factory=dict)
    startup_script: str | None = None
    internal_ip_only: bool = False
    maintenance_policy: str | None = None
    reservation: str | None = None

    def __post_init__(self) -> None:
        _validate_accelerator_pair(self.gpu_type, self.gpu_count, self.tpu_type, self.tpu_count)
        if (self.tpu_type is not None or self.tpu_count > 0) and not self.machine_type.startswith(_INTEGRATED_PREFIXES):
            raise ValueError(
                "TPU Compute capacity requires an integrated TPU machine type (ct5lp-*, ct5p-*, or ct6e-*); "
                "--accelerator is the guest-attached GPU path"
            )

    def create_args(self, *, startup_script_path: str | None = None) -> list[str]:
        args = [
            "compute",
            "instances",
            "create",
            self.name,
            "--zone",
            self.zone,
            "--project",
            self.project,
            "--machine-type",
            self.machine_type,
            "--boot-disk-size",
            f"{self.boot_disk_size_gb}GB",
            "--boot-disk-type",
            self.boot_disk_type,
        ]
        if self.image:
            args.extend(("--image", self.image))
        elif self.image_family:
            args.extend(("--image-family", self.image_family, "--image-project", self.image_project or ""))
        if self.gpu_type and not self.machine_type.startswith(_INTEGRATED_PREFIXES):
            args.extend(("--accelerator", f"type={self.gpu_type},count={self.gpu_count}"))
        if maint := (
            "TERMINATE" if (self.gpu_type or self.tpu_type or self.capacity_class == "spot") else self.maintenance_policy
        ):
            args.extend(("--maintenance-policy", maint))
        if self.capacity_class == "spot":
            args.extend(("--provisioning-model", "SPOT", "--instance-termination-action", "DELETE"))
        elif self.capacity_class == "reserved":
            if not self.reservation:
                raise ValueError("reserved Compute capacity requires a reservation")
            args.extend(("--reservation-affinity", "specific", "--reservation", self.reservation))
        elif self.capacity_class != "on-demand":
            raise ValueError(f"unsupported Compute capacity class {self.capacity_class!r}")
        append_gcloud_flags(
            args,
            (
                ("--labels", gcloud_mapping_flag(self.labels, label="Compute") if self.labels else None),
                ("--metadata", gcloud_mapping_flag(self.metadata, label="Compute") if self.metadata else None),
                ("--metadata-from-file", f"startup-script={startup_script_path}" if startup_script_path else None),
                ("--network", self.network),
                ("--subnet", self.subnetwork),
                ("--service-account", self.service_account),
                ("--scopes", ",".join(self.scopes) if self.scopes else None),
                ("--tags", ",".join(self.tags) if self.tags else None),
            ),
        )
        if self.internal_ip_only:
            args.append("--no-address")
        return args


@dataclass(frozen=True, slots=True)
class ComputeInstance:
    name: str
    status: GcpComputeInstanceStatus
    machine_type: str | None
    accelerators: tuple[tuple[str, int], ...]
    raw: JsonObject = field(repr=False)


class GcloudNativeWorkerSecretStore(_ComputeGcloudBase):
    """Create, rotate, and delete cell-scoped native-worker Secret Manager values."""

    _BIND_PERMISSIONS = ("secretmanager.secrets.create", "secretmanager.secrets.setIamPolicy")

    def __init__(self, *, runner: Runner = _runner):
        super().__init__(runner=runner)
        self._preflight_ok: OrderedDict[str, None] = OrderedDict()

    def _describe(self, secret_id: str, *, project: str) -> JsonObject | None:
        return self._describe_json(
            ("secrets", "describe", secret_id, "--project", project, "--format=json"),
            f"secret {secret_id!r}",
            f"could not describe secret {secret_id!r}",
            lambda out: decode_gcloud_object(out, resource=f"secret {secret_id!r}"),
        )

    @staticmethod
    def _validate_ownership(secret_id: str, value: JsonObject, management_uid: str) -> None:
        labels = value.get("labels")
        if (
            not is_json_object(labels)
            or labels.get("eyvan-managed") != "true"
            or labels.get("eyvan-uid") != management_uid
        ):
            raise GcloudError(f"secret {secret_id!r} is not owned by this Eyvan cell")

    def caller_bind_state(self, *, project: str) -> tuple[bool, str | None]:
        if project in self._preflight_ok:
            return True, None
        token_res = self._run(("auth", "print-access-token"))
        if token_res.returncode != 0 or not (token := (token_res.stdout or "").strip()):
            return False, None
        req = urllib.request.Request(
            f"https://cloudresourcemanager.googleapis.com/v1/projects/{project}:testIamPermissions",
            data=json.dumps({"permissions": list(self._BIND_PERMISSIONS)}).encode("utf-8"),
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                decoded = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            return False, None
        allowed = decoded.get("permissions") if is_json_object(decoded) else None
        if missing := [p for p in self._BIND_PERMISSIONS if not (allowed and p in allowed)]:
            return False, (
                "the active gcloud account cannot bind native-worker secrets in project "
                f"{project!r} (missing: {', '.join(missing)}). Eyvan-native bootstrap needs a one-time "
                "grant; ask a project owner to run: gcloud projects add-iam-policy-binding "
                f"{project} --member=user:<your-account> --role=roles/secretmanager.admin — "
                "or authenticate as a principal that already holds it (for example a project "
                "owner). Non-native executors are unaffected."
            )
        self._preflight_ok[project] = None
        if len(self._preflight_ok) > _MAX_PREFLIGHT_PROJECTS:
            self._preflight_ok.popitem(last=False)
        return True, None

    def ensure_caller_can_bind(self, *, project: str) -> None:
        if (denial := self.caller_bind_state(project=project)[1]) is not None:
            raise GcloudError(denial, code=CapacityProviderFailureCode.CONFIGURATION)

    def ensure(self, *, project: str, management_uid: str, value: str, reader_service_account: str) -> str:
        self.ensure_caller_can_bind(project=project)
        secret_id = native_worker_secret_id(management_uid)
        if (existing := self._describe(secret_id, project=project)) is None:
            res = self._run(
                (
                    "secrets",
                    "create",
                    secret_id,
                    "--project",
                    project,
                    "--replication-policy=automatic",
                    "--labels",
                    f"eyvan-managed=true,eyvan-uid={management_uid}",
                )
            )
            if res.returncode != 0 and (existing := self._describe(secret_id, project=project)) is None:
                raise GcloudError(gcloud_failed_detail(res, f"could not create native worker secret {secret_id!r}"))
        if existing is not None:
            self._validate_ownership(secret_id, existing, management_uid)
        fd, path = tempfile.mkstemp(prefix=".eyvan-native-secret-")
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(value)
                stream.flush()
                os.fsync(stream.fileno())
            ver = self._run(("secrets", "versions", "add", secret_id, "--project", project, "--data-file", path))
            if ver.returncode != 0:
                raise GcloudError(gcloud_failed_detail(ver, f"could not rotate native worker secret {secret_id!r}"))
        finally:
            Path(path).unlink(missing_ok=True)
        bind = self._run(
            (
                "secrets",
                "add-iam-policy-binding",
                secret_id,
                "--project",
                project,
                "--member",
                f"serviceAccount:{reader_service_account}",
                "--role",
                "roles/secretmanager.secretAccessor",
                "--quiet",
            )
        )
        if bind.returncode != 0:
            raise GcloudError(
                gcloud_failed_detail(bind, f"could not grant native worker access to secret {secret_id!r}")
            )
        return f"projects/{project}/secrets/{secret_id}/versions/latest"

    def delete(self, *, project: str, management_uid: str) -> None:
        secret_id = native_worker_secret_id(management_uid)
        if (existing := self._describe(secret_id, project=project)) is None:
            return
        self._validate_ownership(secret_id, existing, management_uid)
        deleted = self._run(("secrets", "delete", secret_id, "--project", project, "--quiet"))
        if deleted.returncode != 0 and self._describe(secret_id, project=project) is not None:
            raise GcloudError(gcloud_failed_detail(deleted, f"could not delete secret {secret_id!r}"))

    def list_managed(self, *, project: str) -> tuple[tuple[str, str], ...]:
        decoded = gcloud_list_json(
            self._run,
            ("secrets", "list", "--project", project, "--filter=labels.eyvan-managed=true", "--format=json"),
            error_cls=GcloudError,
            label="native worker secret listing",
        )
        return tuple(
            (uid, name.rsplit("/", 1)[-1])
            for e in decoded
            if isinstance(e, dict)
            and isinstance(name := e.get("name"), str)
            and isinstance(lbl := e.get("labels"), dict)
            and isinstance(uid := lbl.get("eyvan-uid"), str)
            and uid
        )


class GcloudNativeWorkerArtifactAccessStore(_ComputeGcloudBase):
    """Grant native workers the minimum bucket access needed for Eyvan artifacts."""

    _ROLES: tp.ClassVar[tuple[str, str]] = ("roles/storage.objectViewer", "roles/storage.objectCreator")
    _PRECONDITION_ATTEMPTS: tp.ClassVar[int] = 6
    _PRECONDITION_BACKOFF_S: tp.ClassVar[float] = 0.5
    _MAX_BUCKET_LOCKS: tp.ClassVar[int] = 256
    _BUCKET_LOCKS: tp.ClassVar[OrderedDict[str, threading.Lock]] = OrderedDict()
    _BUCKET_LOCKS_GUARD: tp.ClassVar[threading.Lock] = threading.Lock()

    def __init__(self, *, runner: Runner = _runner, sleep: tp.Callable[[float], None] = time.sleep):
        super().__init__(runner=runner)
        self._sleep = sleep

    @classmethod
    def _bucket_lock(cls, bucket_uri: str) -> threading.Lock:
        with cls._BUCKET_LOCKS_GUARD:
            if (lock := cls._BUCKET_LOCKS.get(bucket_uri)) is not None:
                cls._BUCKET_LOCKS.move_to_end(bucket_uri)
                return lock
            lock = cls._BUCKET_LOCKS[bucket_uri] = threading.Lock()
            while len(cls._BUCKET_LOCKS) > cls._MAX_BUCKET_LOCKS:
                evicted = next((k for k, v in cls._BUCKET_LOCKS.items() if k != bucket_uri and not v.locked()), None)
                if evicted is None:
                    break
                cls._BUCKET_LOCKS.pop(evicted, None)
            return lock

    @staticmethod
    def _lost_precondition(res: subprocess.CompletedProcess[str]) -> bool:
        d = f"{res.stdout}\n{res.stderr}".casefold()
        return "httperror 412" in d or "precondition" in d

    def ensure(self, *, project: str, artifact_bucket: GcsArtifactBucket, reader_service_account: str) -> None:
        member = f"serviceAccount:{reader_service_account}"
        with self._bucket_lock(artifact_bucket.uri):
            for role in self._ROLES:
                self._grant(project=project, bucket_uri=artifact_bucket.uri, member=member, role=role)

    def _grant(self, *, project: str, bucket_uri: str, member: str, role: str) -> None:
        args = (
            "storage",
            "buckets",
            "add-iam-policy-binding",
            bucket_uri,
            "--member",
            member,
            "--role",
            role,
            "--condition=None",
            f"--project={project}",
            "--quiet",
        )
        for attempt in range(1, self._PRECONDITION_ATTEMPTS + 1):
            if (res := self._run(args)).returncode == 0:
                return
            if not self._lost_precondition(res) or attempt == self._PRECONDITION_ATTEMPTS:
                break
            self._sleep(self._PRECONDITION_BACKOFF_S * attempt * (1 + random.random()))
        diag = gcloud_failed_detail(res, "")
        if self._lost_precondition(res):
            raise GcloudError(
                f"could not configure native worker artifact access on {bucket_uri}: the bucket's IAM policy kept "
                f"changing underneath {self._PRECONDITION_ATTEMPTS} attempts to grant {role} (concurrent "
                f"modification, not a permission problem): {diag}",
                code=CapacityProviderFailureCode.PROVIDER_ERROR,
            )
        raise GcloudError(
            f"could not configure native worker artifact access on {bucket_uri}; Eyvan needs permission to grant "
            f"{role} to the worker identity before provisioning: {diag or 'gcloud gave no diagnostic'}"
        )


class GcloudComputeProvider(GcloudCapacityProvider):
    """Idempotent, ownership-checked Compute Engine instance lifecycle."""

    _default_runner = staticmethod(_runner)
    _transient_delete_errors = (GcloudError, subprocess.TimeoutExpired)

    def __init__(self, *, runner: Runner = _runner, delete_wait_timeout_s: float = 600):
        super().__init__(runner=runner, delete_wait_timeout_s=delete_wait_timeout_s)

    @staticmethod
    def _parse_instance(raw: JsonObject) -> ComputeInstance:
        accels: list[tuple[str, int]] = []
        for item in raw.get("guestAccelerators") if isinstance(raw.get("guestAccelerators"), list) else ():
            if not is_json_object(item):
                continue
            if atype := (
                item["acceleratorType"].rsplit("/", 1)[-1] if isinstance(item.get("acceleratorType"), str) else ""
            ):
                cnt = item.get("acceleratorCount", 0)
                if isinstance(cnt, bool) or not isinstance(cnt, (str, int, float)):
                    raise GcloudError("Compute instance returned an invalid accelerator count")
                try:
                    accels.append((atype, int(cnt)))
                except ValueError as exc:
                    raise GcloudError("Compute instance returned an invalid accelerator count") from exc
        if not isinstance(st := raw.get("status"), str) or not st:
            raise GcloudError("Compute instance did not report a status")
        try:
            status = GcpComputeInstanceStatus(st.upper())
        except ValueError as exc:
            raise GcloudError(f"Compute instance reported unsupported status {st!r}") from exc
        mt = raw.get("machineType")
        nm = raw.get("name")
        return ComputeInstance(
            name=(nm if isinstance(nm, str) and nm else "?").rsplit("/", 1)[-1],
            status=status,
            machine_type=mt.rsplit("/", 1)[-1] if isinstance(mt, str) and mt else None,
            accelerators=tuple(sorted(accels)),
            raw=raw.copy(),
        )

    def describe(self, name: str, *, project: str, zone: str) -> ComputeInstance | None:
        doc = self._describe_json(
            ("compute", "instances", "describe", name, "--zone", zone, "--project", project, "--format=json"),
            f"Compute instance {name!r}",
            f"could not describe Compute instance {name}",
            lambda out: decode_gcloud_object(out, resource=f"Compute instance {name!r}"),
        )
        return None if doc is None else self._parse_instance(doc)

    def absence_cause(
        self, name: str, *, project: str, zone: str
    ) -> tuple[str, CapacityProviderFailureCode | None] | None:
        try:
            res = self._run(
                (
                    "compute",
                    "operations",
                    "list",
                    "--project",
                    project,
                    "--zones",
                    zone,
                    f"--filter=targetLink ~ /instances/{name}$",
                    "--sort-by=~insertTime",
                    "--limit=5",
                    "--format=json",
                )
            )
            ops = json.loads(res.stdout or "[]") if res.returncode == 0 else None
        except (GcloudError, json.JSONDecodeError):
            return None
        for op in ops if isinstance(ops, list) else ():
            if not is_json_object(op):
                continue
            if op.get("operationType") == "compute.instances.preempted":
                return (
                    "Compute instance was reclaimed by the provider (Spot preemption)",
                    CapacityProviderFailureCode.PREEMPTED,
                )
            if op.get("operationType") != "insert":
                continue
            errs = err.get("errors") if is_json_object(err := op.get("error")) else None
            msgs = [
                " ".join(p for p in (i.get("code"), i.get("message")) if isinstance(p, str) and p)
                for i in (errs if isinstance(errs, list) else ())
                if is_json_object(i)
            ]
            if diag := "; ".join(m for m in msgs if m):
                return f"Compute instance creation failed: {diag}", provider_failure_from_diagnostic(diag)
            return None
        return None

    @staticmethod
    def _validate_instance(instance: ComputeInstance, spec: ComputeInstanceSpec) -> None:
        labels = instance.raw.get("labels") if is_json_object(instance.raw.get("labels")) else {}
        if not (expected_uid := spec.labels.get("eyvan-uid")) or labels.get("eyvan-uid") != expected_uid:
            raise GcloudError(f"Compute instance {instance.name!r} is not owned by this Eyvan cell")
        if labels.get("eyvan-cell") != spec.labels.get("eyvan-cell"):
            raise GcloudError(f"Compute instance {instance.name!r} has a different Eyvan cell identity")
        if instance.machine_type is not None and instance.machine_type != spec.machine_type:
            raise GcloudError(
                f"Compute instance {instance.name!r} uses {instance.machine_type!r}, expected {spec.machine_type!r}"
            )
        atype = spec.gpu_type or spec.tpu_type
        expected = () if atype is None else ((atype, spec.gpu_count if spec.gpu_type else spec.tpu_count),)
        if instance.accelerators != expected:
            raise GcloudError(
                f"Compute instance {instance.name!r} has accelerators {instance.accelerators!r}, expected {expected!r}"
            )
        if spec.capacity_class == "spot":
            sched = instance.raw.get("scheduling") if is_json_object(instance.raw.get("scheduling")) else {}
            obs = tuple(
                v.upper() if isinstance(v, str) else ""
                for v in (
                    sched.get("provisioningModel"),
                    sched.get("instanceTerminationAction"),
                    sched.get("onHostMaintenance"),
                )
            )
            if obs != ("SPOT", "DELETE", "TERMINATE"):
                raise GcloudError(
                    f"Compute instance {instance.name!r} has scheduling {obs!r}, "
                    "expected Spot ('SPOT', 'DELETE', 'TERMINATE')"
                )

    def create(
        self, spec: ComputeInstanceSpec, *, before_create: tp.Callable[[], None] | None = None
    ) -> ComputeInstance:
        def describe_validated() -> ComputeInstance | None:
            if (found := self.describe(spec.name, project=spec.project, zone=spec.zone)) is not None:
                self._validate_instance(found, spec)
            return found

        return self._idempotent_create(
            describe_validated,
            lambda: run_with_startup_script(
                self._run,
                lambda p: spec.create_args(startup_script_path=p),
                spec.startup_script,
                before_run=before_create,
            ),
            f"Compute instance {spec.name!r}",
            f"could not create Compute instance {spec.name}",
        )

    def delete(self, name: str, *, project: str, zone: str, management_uid: str | None = None) -> bool:
        existing = self.describe(name, project=project, zone=zone)
        if existing is None:
            return False
        labels = existing.raw.get("labels")
        if (
            existing.name != name
            or not isinstance(management_uid, str)
            or not management_uid.strip()
            or not is_json_object(labels)
            or labels.get("eyvan-uid") != management_uid
        ):
            raise GcloudError(f"refusing to delete Compute instance {name!r} without its Eyvan ownership UID")

        return self._delete_owned(
            ("compute", "instances", "delete", name, "--zone", zone, "--project", project, "--quiet"),
            lambda: self.describe(name, project=project, zone=zone) is not None,
            f"Compute instance {name!r}",
            f"could not delete Compute instance {name}",
        )

    @staticmethod
    def _head_ip(instance: ComputeInstance, *, endpoint_mode: NativeWorkerEndpointMode) -> str | None:
        for iface in (
            instance.raw.get("networkInterfaces") if isinstance(instance.raw.get("networkInterfaces"), list) else ()
        ):
            if not is_json_object(iface):
                continue
            if (
                endpoint_mode is NativeWorkerEndpointMode.PRIVATE
                and isinstance(ip := iface.get("networkIP"), str)
                and ip
            ):
                try:
                    return normalize_ip_address(ip)
                except ValueError as exc:
                    raise GcloudError("Compute instance returned an invalid network IP address") from exc
            for ac in iface.get("accessConfigs") if isinstance(iface.get("accessConfigs"), list) else ():
                if is_json_object(ac) and isinstance(nat := ac.get("natIP"), str) and nat:
                    try:
                        return normalize_ip_address(nat)
                    except ValueError as exc:
                        raise GcloudError("Compute instance returned an invalid NAT IP address") from exc
        return None

    @staticmethod
    def _spec(record: FleetCellRecord) -> ComputeInstanceSpec:
        if not isinstance(cfg := record.metadata.get("compute_config"), dict):
            raise GcloudError(f"cell {record.name!r} has no Compute provider configuration")
        if not isinstance(uid := record.metadata.get("management_uid"), str) or not uid:
            raise GcloudError(f"cell {record.name!r} has no Eyvan management UID")
        if not (record.project and record.zone and record.qr_id):
            raise ValueError(f"cell {record.name!r} is missing project, zone, or Compute instance ID")
        norm = normalize_compute_config(cfg)
        return ComputeInstanceSpec(
            name=record.qr_id,
            project=record.project,
            zone=record.zone,
            capacity_class=record.capacity_class,
            labels={"eyvan-cell": _cell_label(record.name), "eyvan-uid": uid},
            metadata={**norm["metadata"], "eyvan-uid": uid},
            scopes=tuple(norm["scopes"]),
            tags=tuple(norm["tags"]),
            **{k: v for k, v in norm.items() if k not in {"bootstrap_egress", "scopes", "tags", "metadata"}},
        )

    def ensure(
        self, record: FleetCellRecord, *, before_create: tp.Callable[[], None] | None = None
    ) -> ProviderObservation:
        if record.desired_state != "up":
            return ProviderObservation(CapacityStatus.DOWN, "desired state is down")
        try:
            endpoint_mode = endpoint_mode_from_metadata(record.metadata)
        except ValueError as exc:
            raise GcloudError(f"cell {record.name!r} has an invalid native worker endpoint mode") from exc
        spec = self._spec(record)
        if (instance := self.describe(spec.name, project=spec.project, zone=spec.zone)) is None:
            if record.state not in {CapacityStatus.UNOBSERVED, CapacityStatus.RECREATING}:
                cause = self.absence_cause(spec.name, project=spec.project, zone=spec.zone)
                return (
                    ProviderObservation(CapacityStatus.NEEDS_RECREATE, "Compute instance is absent")
                    if cause is None
                    else ProviderObservation(CapacityStatus.NEEDS_RECREATE, cause[0], failure_code=cause[1])
                )
            created = self.create(spec, before_create=before_create)
            return ProviderObservation(CapacityStatus.WAITING, f"Compute instance created ({created.status})")
        self._validate_instance(instance, spec)
        head_ip = self._head_ip(instance, endpoint_mode=endpoint_mode)
        st = instance.status
        if st is GcpComputeInstanceStatus.RUNNING:
            if not head_ip:
                return ProviderObservation(
                    CapacityStatus.ACTIVE, "Compute instance is running without an observed IP address"
                )
            ep = (
                format_http_ip_endpoint(
                    head_ip, parse_native_worker_port(record.metadata, cell_name=record.name, error_cls=GcloudError)
                )
                if record.metadata.get("execution_backend") == "eyvan-native"
                else None
            )
            return ProviderObservation(
                CapacityStatus.HEALTHY,
                "Compute instance is running",
                head_ip=head_ip,
                execution_endpoint=ep,
                runtime_process_count=1,
            )
        if st.value in _PROVISIONING_STATUSES:
            return ProviderObservation(CapacityStatus.PROVISIONING, f"Compute instance is {st.lower()}", head_ip=head_ip)
        if st in {GcpComputeInstanceStatus.STOPPING, GcpComputeInstanceStatus.SUSPENDING}:
            return ProviderObservation(CapacityStatus.DRAINING, f"Compute instance is {st.lower()}", head_ip=head_ip)
        if st in {GcpComputeInstanceStatus.TERMINATED, GcpComputeInstanceStatus.SUSPENDED}:
            preempted = spec.capacity_class == "spot" and st is GcpComputeInstanceStatus.TERMINATED
            return ProviderObservation(
                CapacityStatus.NEEDS_RECREATE,
                f"Compute instance is terminal ({st})",
                failure_code=CapacityProviderFailureCode.PREEMPTED if preempted else None,
            )
        return ProviderObservation(CapacityStatus.UNAVAILABLE, f"Compute instance is {st}", head_ip=head_ip)


__all__ = (
    "ComputeInstance",
    "ComputeInstanceSpec",
    "ComputeProviderConfig",
    "GcloudComputeProvider",
    "GcloudDefaultComputeServiceAccountResolver",
    "GcloudNativeWorkerArtifactAccessStore",
    "GcloudNativeWorkerSecretStore",
    "GcpComputeInstanceStatus",
    "GcsArtifactBucket",
    "compute_instance_name",
    "native_worker_secret_id",
    "normalize_compute_config",
)
