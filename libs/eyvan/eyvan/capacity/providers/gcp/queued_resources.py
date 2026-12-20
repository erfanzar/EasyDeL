# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Direct gcloud integration for TPU queued-resource capacity."""

from __future__ import annotations

import json
import subprocess
import typing as tp
from dataclasses import dataclass, field
from datetime import UTC, datetime

from eyvan._internal.compat import StrEnum
from eyvan._internal.json_types import JsonObject, JsonValue, is_json_object, is_json_value
from eyvan._internal.network import format_http_ip_endpoint, normalize_ip_address
from eyvan.capacity import CapacityStatus
from eyvan.capacity.drivers.base import (
    CapacityProviderError,
    CapacityProviderFailureCode,
    provider_failure_from_diagnostic,
)
from eyvan.capacity.fleet_state import FleetCellRecord
from eyvan.capacity.hardware_catalog import shape_for
from eyvan.capacity.providers._common import (
    GcloudProviderBase,
    append_gcloud_flags,
    extract_provider_options,
    gcloud_failed_detail,
    gcloud_mapping_flag,
    gcloud_not_found,
    parse_native_worker_port,
    run_gcloud_subprocess,
    run_with_startup_script,
    validate_script_str,
    validate_str_list,
    validate_str_map,
    validate_trimmed_str,
    wait_for_deletion,
)
from eyvan.capacity.providers.gcp.native_worker_ingress import NativeWorkerEndpointMode, endpoint_mode_from_metadata

RUNTIME_VERSION_BY_FAMILY = {
    "v4": "tpu-ubuntu2204-base",
    "v5e": "v2-alpha-tpuv5-lite",
    "v5litepod": "v2-alpha-tpuv5-lite",
    "v5p": "v2-alpha-tpuv5",
    "v6e": "v2-alpha-tpuv6e",
    "tpu7x": "v2-alpha-tpuv7x",
}
BOOTSTRAP_EGRESS_MODES: tuple[str, ...] = ("cloud-nat", "private-google-access", "public-internet")


def bootstrap_egress_choices() -> str:
    return ", ".join(BOOTSTRAP_EGRESS_MODES)


class GcpQueuedResourceState(StrEnum):
    STATE_UNSPECIFIED = "STATE_UNSPECIFIED"
    CREATING = "CREATING"
    ACCEPTED = "ACCEPTED"
    PROVISIONING = "PROVISIONING"
    FAILED = "FAILED"
    DELETING = "DELETING"
    ACTIVE = "ACTIVE"
    SUSPENDING = "SUSPENDING"
    SUSPENDED = "SUSPENDED"
    WAITING_FOR_RESOURCES = "WAITING_FOR_RESOURCES"


class GcpTpuNodeState(StrEnum):
    STATE_UNSPECIFIED = "STATE_UNSPECIFIED"
    CREATING = "CREATING"
    READY = "READY"
    RESTARTING = "RESTARTING"
    REIMAGING = "REIMAGING"
    DELETING = "DELETING"
    REPAIRING = "REPAIRING"
    STOPPED = "STOPPED"
    STOPPING = "STOPPING"
    STARTING = "STARTING"
    PREEMPTED = "PREEMPTED"
    TERMINATED = "TERMINATED"
    HIDING = "HIDING"
    HIDDEN = "HIDDEN"
    UNHIDING = "UNHIDING"
    UNKNOWN = "UNKNOWN"


TERMINAL_STATES = frozenset(
    {
        GcpQueuedResourceState.FAILED,
        GcpQueuedResourceState.DELETING,
        GcpQueuedResourceState.SUSPENDING,
        GcpQueuedResourceState.SUSPENDED,
    }
)
PENDING_STATES = frozenset(
    {GcpQueuedResourceState.ACCEPTED, GcpQueuedResourceState.CREATING, GcpQueuedResourceState.WAITING_FOR_RESOURCES}
)
TERMINAL_NODE_STATES = frozenset(
    {
        GcpTpuNodeState.DELETING,
        GcpTpuNodeState.STOPPED,
        GcpTpuNodeState.STOPPING,
        GcpTpuNodeState.PREEMPTED,
        GcpTpuNodeState.TERMINATED,
        GcpTpuNodeState.HIDING,
        GcpTpuNodeState.HIDDEN,
    }
)
SPOT_RECLAMATION_NODE_STATES = frozenset({GcpTpuNodeState.PREEMPTED, GcpTpuNodeState.DELETING})
_AMBIGUOUS_NODE_STATES = frozenset({GcpTpuNodeState.STATE_UNSPECIFIED, GcpTpuNodeState.UNKNOWN})
_TPU_OPTION_KEYS = frozenset(
    {
        "bootstrap_egress",
        "internal_ips",
        "metadata",
        "network",
        "node_count",
        "node_prefix",
        "runtime_version",
        "scopes",
        "service_account",
        "startup_script",
        "subnetwork",
        "tags",
    }
)
_CAPACITY_CLASS_FLAGS = {"spot": "--spot", "reserved": "--reserved", "guaranteed": "--guaranteed"}


class TpuProviderConfig(tp.TypedDict):
    runtime_version: str | None
    network: str | None
    subnetwork: str | None
    internal_ips: bool
    service_account: str | None
    scopes: list[str]
    tags: list[str]
    metadata: dict[str, str]
    node_count: tp.NotRequired[int]
    node_prefix: tp.NotRequired[str]
    startup_script: tp.NotRequired[str]
    bootstrap_egress: tp.NotRequired[str]


ProviderOptionValue: tp.TypeAlias = JsonValue


class GcloudError(CapacityProviderError):
    """A gcloud command failed with its diagnostic preserved."""


class GcloudQueueAdmissionDeniedError(GcloudError):
    def __init__(self, diagnostic: str) -> None:
        super().__init__(diagnostic, code=CapacityProviderFailureCode.QUEUE_ADMISSION_DENIED)


def default_runtime_version(accelerator_type: str) -> str:
    if (family := accelerator_type.split("-", 1)[0].lower()) in RUNTIME_VERSION_BY_FAMILY:
        return RUNTIME_VERSION_BY_FAMILY[family]
    raise ValueError(f"no default TPU runtime is known for {accelerator_type!r}; set runtime_version explicitly")


def normalize_tpu_config(desired: tp.Mapping[str, ProviderOptionValue]) -> TpuProviderConfig:
    opts = extract_provider_options(
        desired, allowed_keys=_TPU_OPTION_KEYS, label="TPU", merge_top_level=True, unknown_style="unknown"
    )

    def opt_s(k: str) -> str | None:
        return validate_trimmed_str(opts.get(k), k, prefix="TPU", optional=True)

    if not isinstance(internal_ips := opts.get("internal_ips", False), bool):
        raise ValueError("TPU option 'internal_ips' must be a boolean")
    if isinstance(node_count := opts.get("node_count", 1), bool) or not isinstance(node_count, int) or node_count < 1:
        raise ValueError("TPU option 'node_count' must be a positive integer")
    node_prefix = opt_s("node_prefix")
    if node_count == 1 and node_prefix is not None:
        raise ValueError("TPU option 'node_prefix' requires node_count greater than one")
    metadata = validate_str_map(opts.get("metadata"), "metadata", prefix="TPU")
    if reserved := sorted(k for k in metadata if k.lower().startswith("eyvan-")):
        raise ValueError(f"TPU metadata key {reserved[0]!r} is reserved by Eyvan")
    norm: TpuProviderConfig = {
        "runtime_version": opt_s("runtime_version"),
        "network": opt_s("network"),
        "subnetwork": opt_s("subnetwork"),
        "internal_ips": internal_ips,
        "service_account": opt_s("service_account"),
        "scopes": validate_str_list(opts.get("scopes"), "scopes", prefix="TPU"),
        "tags": validate_str_list(opts.get("tags"), "tags", prefix="TPU"),
        "metadata": metadata,
    }
    if node_count != 1:
        norm["node_count"] = node_count
    if node_prefix is not None:
        norm["node_prefix"] = node_prefix
    if (
        script := validate_script_str(opts.get("startup_script"), "startup_script", prefix="TPU", optional=True)
    ) is not None:
        norm["startup_script"] = script
    if (egress := opt_s("bootstrap_egress")) is not None:
        if (egress := egress.lower().replace("_", "-")) not in BOOTSTRAP_EGRESS_MODES:
            raise ValueError(f"TPU option 'bootstrap_egress' must be one of: {bootstrap_egress_choices()}")
        norm["bootstrap_egress"] = egress
    return norm


@dataclass(frozen=True, slots=True)
class QueuedResourceSpec:
    name: str
    accelerator_type: str
    zone: str
    project: str
    runtime_version: str | None = None
    capacity_class: str = "spot"
    node_id: str | None = None
    node_count: int = 1
    node_prefix: str | None = None
    labels: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, str] = field(default_factory=dict)
    network: str | None = None
    subnetwork: str | None = None
    internal_ips: bool = False
    service_account: str | None = None
    scopes: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    startup_script: str | None = None
    bootstrap_egress: str | None = None

    def create_args(self, *, qr_id: str | None = None, startup_script_path: str | None = None) -> list[str]:
        if isinstance(self.node_count, bool) or not isinstance(self.node_count, int) or self.node_count < 1:
            raise ValueError("node_count must be a positive integer")
        if self.node_count == 1 and self.node_prefix is not None:
            raise ValueError("node_prefix requires node_count greater than one")
        args = [
            "compute",
            "tpus",
            "queued-resources",
            "create",
            qr_id or self.name,
            "--zone",
            self.zone,
            "--project",
            self.project,
            "--accelerator-type",
            self.accelerator_type,
            "--runtime-version",
            self.runtime_version or default_runtime_version(self.accelerator_type),
        ]
        if self.node_count == 1:
            args.extend(("--node-id", self.node_id or self.name))
        else:
            args.extend(("--node-count", str(self.node_count), "--node-prefix", self.node_prefix or qr_id or self.name))
        if self.capacity_class in _CAPACITY_CLASS_FLAGS:
            args.append(_CAPACITY_CLASS_FLAGS[self.capacity_class])
        elif self.capacity_class != "on-demand":
            raise ValueError(f"unsupported TPU capacity class {self.capacity_class!r}")
        append_gcloud_flags(
            args,
            (
                ("--labels", gcloud_mapping_flag(self.labels, label="TPU") if self.labels else None),
                ("--metadata", gcloud_mapping_flag(self.metadata, label="TPU") if self.metadata else None),
                ("--metadata-from-file", f"startup-script={startup_script_path}" if startup_script_path else None),
                ("--network", self.network),
                ("--subnetwork", self.subnetwork),
            ),
        )
        if self.internal_ips:
            args.append("--internal-ips")
        append_gcloud_flags(
            args,
            (
                ("--service-account", self.service_account),
                ("--scopes", ",".join(self.scopes) if self.scopes else None),
                ("--tags", ",".join(self.tags) if self.tags else None),
            ),
        )
        return args


def _queued_resource_failure(raw: JsonObject) -> str | None:
    st = raw.get("state")
    failed = st.get("failedData") if is_json_object(st) else None
    err = failed.get("error") if is_json_object(failed) else None
    msg = err.get("message") if is_json_object(err) else None
    if not isinstance(msg, str) or not msg.strip():
        return None
    code = err.get("code") if is_json_object(err) else None
    words = " ".join(msg.split())
    return f"{words} (code {code})" if isinstance(code, int) and not isinstance(code, bool) else words


@dataclass(frozen=True, slots=True)
class QueuedResource:
    qr_id: str
    state: GcpQueuedResourceState
    node_ids: tuple[str, ...]
    accelerator_type: str | None
    raw: JsonObject = field(repr=False)

    @property
    def terminal(self) -> bool:
        return self.state in TERMINAL_STATES


@dataclass(frozen=True, slots=True)
class ProviderObservation:
    state: CapacityStatus
    detail: str = ""
    failure_code: CapacityProviderFailureCode | None = None
    head_ip: str | None = None
    execution_endpoint: str | None = None
    worker_endpoints: tuple[str, ...] = ()
    observed_tpu_vms: int | None = None
    runtime_process_count: int | None = None
    interruption_notice: JsonObject | None = None


@dataclass(frozen=True, slots=True)
class TpuNodeObservation:
    node_id: str
    state: GcpTpuNodeState
    worker_ips: tuple[str, ...]
    health: str | None = None
    upcoming_maintenance: JsonObject | None = None
    symptoms: tuple[JsonObject, ...] = ()


Runner = tp.Callable[[tp.Sequence[str]], subprocess.CompletedProcess[str]]


def decode_gcloud_json(output: str, *, resource: str) -> JsonValue:
    try:
        value = json.loads(output or "{}")
    except json.JSONDecodeError as exc:
        raise GcloudError(f"{resource} returned invalid JSON: {exc.msg}") from exc
    if not is_json_value(value):
        raise GcloudError(f"{resource} returned a value outside the JSON data model")
    return value


def decode_gcloud_object(output: str, *, resource: str) -> JsonObject:
    value = decode_gcloud_json(output, resource=resource)
    if not is_json_object(value):
        raise GcloudError(f"{resource} did not return a JSON object")
    return value


def _runner(args: tp.Sequence[str]) -> subprocess.CompletedProcess[str]:
    return run_gcloud_subprocess(args, timeout_env="EYVAN_GCLOUD_TPU_TIMEOUT_S", default_timeout_s=600.0)


def _node_specs(raw: JsonObject) -> list[JsonObject]:
    specs = tpu.get("nodeSpec") if is_json_object(tpu := raw.get("tpu")) else None
    if specs is None:
        return []
    nodes = [s for s in specs if is_json_object(s)] if isinstance(specs, list) else []
    if not isinstance(specs, list) or len(nodes) != len(specs):
        raise GcloudError("queued resource returned an invalid TPU nodeSpec")
    return nodes


class GcloudCapacityProvider(GcloudProviderBase):
    """Capacity deletes distinguish acknowledged removal from idempotent absence."""

    _error_cls = GcloudError

    def _delete_owned(self, args: tp.Sequence[str], exists: tp.Callable[[], bool], label: str, fallback: str) -> bool:
        try:
            result = self._run(args)
        except GcloudError:
            if self._recover_on_error and not exists():
                return False
            raise
        if result.returncode != 0:
            if exists():
                raise GcloudError(gcloud_failed_detail(result, fallback))
            return False
        wait_for_deletion(
            exists,
            timeout_s=self.delete_wait_timeout_s,
            label=label,
            error_cls=GcloudError,
            transient_errors=self._transient_delete_errors,
        )
        return True


class GcloudTpuProvider(GcloudCapacityProvider):
    """Idempotent TPU queued-resource lifecycle without a Ray dependency."""

    _default_runner = staticmethod(_runner)
    _transient_delete_errors = (GcloudError,)
    _recover_on_error = True
    _not_found = staticmethod(gcloud_not_found)

    def __init__(self, *, runner: Runner = _runner, delete_wait_timeout_s: float = 600):
        super().__init__(runner=runner, delete_wait_timeout_s=delete_wait_timeout_s)

    @staticmethod
    def _parse_qr(raw: JsonObject) -> QueuedResource:
        name = raw["name"] if isinstance(raw.get("name"), str) and raw.get("name") else "?"
        sv = raw["state"].get("state") if is_json_object(raw.get("state")) else raw.get("state")
        if not isinstance(sv, str) or not sv:
            raise GcloudError(f"queued resource {name!r} did not report a state")
        try:
            state = GcpQueuedResourceState(sv.upper())
        except ValueError as exc:
            raise GcloudError(f"queued resource {name!r} reported unsupported state {sv!r}") from exc
        node_ids = []
        accel = None
        for spec in _node_specs(raw):
            if isinstance(nid := spec.get("nodeId"), str) and nid:
                node_ids.append(nid)
            if (
                accel is None
                and is_json_object(node := spec.get("node"))
                and isinstance(c := node.get("acceleratorType"), str)
                and c
            ):
                accel = c
        return QueuedResource(name.rsplit("/", 1)[-1], state, tuple(node_ids), accel, raw.copy())

    def describe_qr(self, qr_id: str, *, project: str, zone: str) -> QueuedResource | None:
        doc = self._describe_json(
            (
                "compute",
                "tpus",
                "queued-resources",
                "describe",
                qr_id,
                "--zone",
                zone,
                "--project",
                project,
                "--format=json",
            ),
            f"queued resource {qr_id!r}",
            f"could not describe {qr_id}",
            lambda out: decode_gcloud_object(out, resource=f"queued resource {qr_id!r}"),
        )
        return None if doc is None else self._parse_qr(doc)

    def list_qr_names(self, *, project: str, zone: str, prefix: str) -> tuple[str, ...]:
        res = self._run(
            (
                "compute",
                "tpus",
                "queued-resources",
                "list",
                "--zone",
                zone,
                "--project",
                project,
                f"--filter=name~{prefix}",
                "--format=value(name)",
            )
        )
        if res.returncode != 0:
            raise GcloudError(gcloud_failed_detail(res, f"could not list queued resources matching {prefix!r}"))
        return tuple(line.strip().rstrip("/").rsplit("/", 1)[-1] for line in res.stdout.splitlines() if line.strip())

    def list_cell_incarnations(self, *, project: str, zone: str, cell_id: str) -> tuple[str, ...]:
        return self.list_qr_names(project=project, zone=zone, prefix=f"{cell_id}-r")

    def describe_node(self, node_id: str, *, project: str, zone: str) -> JsonObject | None:
        return self._describe_json(
            ("compute", "tpus", "tpu-vm", "describe", node_id, "--zone", zone, "--project", project, "--format=json"),
            f"TPU node {node_id!r}",
            f"could not describe TPU node {node_id}",
            lambda out: decode_gcloud_object(out, resource=f"TPU node {node_id!r}"),
        )

    def create(
        self,
        spec: QueuedResourceSpec,
        *,
        qr_id: str,
        recorded_qr_id: str | None = None,
        before_create: tp.Callable[[], None] | None = None,
    ) -> QueuedResource:
        if recorded_qr_id is not None and recorded_qr_id != qr_id:
            raise GcloudError(f"queued resource {qr_id!r} does not match the recorded resource")

        def describe_validated() -> QueuedResource | None:
            if (found := self.describe_qr(qr_id, project=spec.project, zone=spec.zone)) is not None:
                self._validate_qr(found, spec, recorded_qr_id=qr_id)
            return found

        def check_queue_denied(diag: str) -> None:
            norm = " ".join(diag.casefold().split())
            if (
                "does not have permission to submit requests into this queue" in norm
                or "queueing is not supported for accelerator type" in norm
            ):
                raise GcloudQueueAdmissionDeniedError(diag)

        return self._idempotent_create(
            describe_validated,
            lambda: run_with_startup_script(
                self._run,
                lambda p: spec.create_args(qr_id=qr_id, startup_script_path=p),
                spec.startup_script,
                before_run=before_create,
            ),
            f"queued resource {qr_id!r}",
            f"could not create {qr_id}",
            on_failure=check_queue_denied,
        )

    @staticmethod
    def _validate_qr(qr: QueuedResource, spec: QueuedResourceSpec, *, recorded_qr_id: str | None = None) -> None:
        # A deterministic ID is persisted before create. It can rule out a
        # different incarnation, but cannot prove who owns this one.
        uid = spec.labels.get("eyvan-uid")
        if (recorded_qr_id is not None and recorded_qr_id != qr.qr_id) or not GcloudTpuProvider._has_ownership_labels(
            qr, management_uid=uid, cell_id=spec.labels.get("eyvan-cell")
        ):
            raise GcloudError(f"queued resource {qr.qr_id!r} is not owned by this Eyvan cell")
        if qr.accelerator_type is not None and qr.accelerator_type != spec.accelerator_type:
            raise GcloudError(
                f"queued resource {qr.qr_id!r} requests {qr.accelerator_type!r}, expected {spec.accelerator_type!r}"
            )
        if not qr.node_ids:
            return
        if len(qr.node_ids) != spec.node_count:
            raise GcloudError(
                f"queued resource {qr.qr_id!r} owns {len(qr.node_ids)} TPU nodes, expected {spec.node_count}"
            )
        if spec.node_count == 1:
            if qr.node_ids != (expected := spec.node_id or spec.name,):
                raise GcloudError(f"queued resource {qr.qr_id!r} does not own TPU node {expected!r}")
        elif spec.node_prefix is not None and any(not nid.startswith(spec.node_prefix) for nid in qr.node_ids):
            raise GcloudError(f"queued resource {qr.qr_id!r} does not own the expected TPU node prefix")

    @staticmethod
    def _has_ownership_labels(qr: QueuedResource, *, management_uid: str | None, cell_id: str | None = None) -> bool:
        if not isinstance(management_uid, str) or not management_uid.strip():
            return False

        def matches(resource: JsonObject, *, require_labels: bool) -> bool:
            metadata = resource.get("metadata")
            if metadata is not None and (
                not is_json_object(metadata)
                or metadata.get("eyvan-uid", management_uid) != management_uid
                or (cell_id is not None and metadata.get("eyvan-cell", cell_id) != cell_id)
            ):
                return False
            labels = resource.get("labels")
            if labels is None:
                return not require_labels
            return (
                is_json_object(labels)
                and labels.get("eyvan-uid") == management_uid
                and (cell_id is None or labels.get("eyvan-cell") == cell_id)
            )

        # gcloud may expose --labels on the QR or on each requested node.
        # Never discard an unmarked slice when checking the latter form.
        specs = _node_specs(qr.raw)
        if not matches(qr.raw, require_labels=not specs):
            return False
        require_node_labels = qr.raw.get("labels") is None
        for spec in specs:
            node = spec.get("node")
            if node is None and not require_node_labels:
                continue
            if not is_json_object(node) or not matches(node, require_labels=require_node_labels):
                return False
        return True

    def delete(self, qr_id: str, *, project: str, zone: str, management_uid: str | None = None) -> bool:
        existing = self.describe_qr(qr_id, project=project, zone=zone)
        if existing is None:
            return False
        if existing.qr_id != qr_id or not self._has_ownership_labels(existing, management_uid=management_uid):
            raise GcloudError(f"refusing to delete queued resource {qr_id!r} without its Eyvan ownership UID")

        return self._delete_owned(
            (
                "compute",
                "tpus",
                "queued-resources",
                "delete",
                qr_id,
                "--zone",
                zone,
                "--project",
                project,
                "--quiet",
                "--force",
            ),
            lambda: self.describe_qr(qr_id, project=project, zone=zone) is not None,
            f"queued resource {qr_id!r}",
            f"could not delete {qr_id}",
        )

    @staticmethod
    def _network_ips(node_id: str, node: JsonObject, *, endpoint_mode: NativeWorkerEndpointMode) -> tuple[str, ...]:
        if (eps := node.get("networkEndpoints")) is None:
            return ()
        if not isinstance(eps, list):
            raise GcloudError(f"TPU node {node_id!r} returned invalid network endpoints")
        addresses: list[str] = []
        incomplete = False
        public = endpoint_mode is NativeWorkerEndpointMode.PROFILE_MANAGED_PUBLIC
        label = "external IP address" if public else "IP address"
        for ep in eps:
            if not is_json_object(ep):
                raise GcloudError(f"TPU node {node_id!r} returned an invalid network endpoint")
            if public:
                if (ac := ep.get("accessConfig")) is None:
                    incomplete = True
                    continue
                if not is_json_object(ac):
                    raise GcloudError(f"TPU node {node_id!r} returned an invalid public network endpoint")
                ip = ac.get("externalIp")
            else:
                ip = ep.get("ipAddress")
            if ip is None:
                incomplete = True
                continue
            if not isinstance(ip, str) or not ip or ip != ip.strip():
                raise GcloudError(f"TPU node {node_id!r} returned a network endpoint without a valid {label}")
            try:
                addresses.append(normalize_ip_address(ip))
            except ValueError as exc:
                raise GcloudError(f"TPU node {node_id!r} returned a network endpoint without a valid {label}") from exc
        return () if incomplete else tuple(addresses)

    @classmethod
    def _observe_node(
        cls, node_id: str, node: JsonObject, record: FleetCellRecord, *, endpoint_mode: NativeWorkerEndpointMode
    ) -> TpuNodeObservation:
        if not isinstance(sv := node.get("state"), str) or not sv:
            raise GcloudError(f"TPU cell {record.name!r} contains a node without a state")
        try:
            state = GcpTpuNodeState(sv.upper())
        except ValueError as exc:
            raise GcloudError(f"TPU cell {record.name!r} contains a node with unsupported state {sv!r}") from exc
        h_raw = node.get("health")
        maint = node.get("upcomingMaintenance")
        syms = node.get("symptoms")
        return TpuNodeObservation(
            node_id=node_id,
            state=state,
            worker_ips=cls._network_ips(node_id, node, endpoint_mode=endpoint_mode),
            health=h_raw.strip().upper() if isinstance(h_raw, str) and h_raw.strip() else None,
            upcoming_maintenance=dict(maint) if is_json_object(maint) else None,
            symptoms=tuple(dict(e) for e in syms if is_json_object(e)) if isinstance(syms, list) else (),
        )

    @staticmethod
    def _extract_interruption_notice(qr: QueuedResource, nodes: tp.Sequence[TpuNodeObservation]) -> JsonObject | None:
        now = datetime.now(UTC)
        now_iso = now.isoformat()

        def notice(kind: str, detail: str, window_s: int | None = 0, deadline_at: str | None = None) -> JsonObject:
            payload: JsonObject = {"kind": kind, "source": "provider_poll", "detected_at": now_iso, "detail": detail}
            if deadline_at is not None:
                payload["deadline_at"] = deadline_at
            if window_s is not None:
                payload["notice_window_s"] = window_s
            return payload

        if qr.state in {GcpQueuedResourceState.SUSPENDING, GcpQueuedResourceState.SUSPENDED}:
            return notice("spot_preemption", f"TPU queued resource {qr.qr_id!r} entered {qr.state.value}")
        for node in nodes:
            if node.state in {GcpTpuNodeState.PREEMPTED, GcpTpuNodeState.STOPPING, GcpTpuNodeState.TERMINATED}:
                return notice("spot_preemption", f"TPU node {node.node_id!r} state={node.state.value}")
            if m := node.upcoming_maintenance:
                status = str(m.get("maintenanceStatus") or "").strip().upper()
                start_raw = m.get("windowStartTime")
                mtype = str(m.get("type") or "").strip().upper()
                if status in {"PENDING", "ONGOING"} or (isinstance(start_raw, str) and bool(start_raw.strip())):
                    deadline_at = None
                    window_s = None
                    if isinstance(start_raw, str) and (raw_ts := start_raw.strip()):
                        try:
                            parsed = datetime.fromisoformat(raw_ts[:-1] + "+00:00" if raw_ts.endswith("Z") else raw_ts)
                            parsed = parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
                            deadline_at = parsed.isoformat()
                            window_s = max(0, round((parsed - now).total_seconds()))
                        except ValueError:
                            pass
                    return notice(
                        "scheduled_maintenance",
                        f"TPU node {node.node_id!r} upcomingMaintenance "
                        f"status={status or 'UNKNOWN'} type={mtype or 'UNKNOWN'}",
                        window_s=window_s,
                        deadline_at=deadline_at,
                    )
            if node.health == "UNHEALTHY_MAINTENANCE":
                return notice("scheduled_maintenance", f"TPU node {node.node_id!r} health=UNHEALTHY_MAINTENANCE", 300)
            if node.health == "UNHEALTHY_TENSORFLOW":
                return notice("host_unhealthy", f"TPU node {node.node_id!r} health={node.health}", 0)
            for sym in node.symptoms:
                stype = str(sym.get("symptomType") or "").strip().upper()
                if stype in {"PREEMPTED", "TPU_PREEMPTED"}:
                    return notice("spot_preemption", f"TPU node {node.node_id!r} symptom={stype}", 0)
                if "MAINTENANCE" in stype:
                    return notice("scheduled_maintenance", f"TPU node {node.node_id!r} symptom={stype}", 300)
        return None

    @staticmethod
    def _spec(record: FleetCellRecord) -> QueuedResourceSpec:
        if not (record.project and record.zone and record.accelerator_type):
            raise ValueError(f"cell {record.name!r} is missing project, zone, or accelerator_type")
        if not isinstance(uid := record.metadata.get("management_uid"), str) or not uid:
            raise GcloudError(f"cell {record.name!r} has no Eyvan management UID")
        cfg = record.metadata.get("tpu_config")
        if cfg is None:
            cfg = normalize_tpu_config({"runtime_version": record.runtime_version})
        if not isinstance(cfg, dict):
            raise GcloudError(f"cell {record.name!r} has invalid TPU provider configuration")
        norm = normalize_tpu_config(cfg)
        if norm.get("node_count", 1) > 1 and norm.get("node_prefix") is None:
            norm["node_prefix"] = f"{record.qr_id or record.name}-node"
        return QueuedResourceSpec(
            name=record.name,
            accelerator_type=record.accelerator_type,
            zone=record.zone,
            project=record.project,
            capacity_class=record.capacity_class,
            labels={"eyvan-cell": record.name.replace("_", "-").lower(), "eyvan-uid": uid},
            metadata={**norm["metadata"], "eyvan-uid": uid},
            scopes=tuple(norm["scopes"]),
            tags=tuple(norm["tags"]),
            **{k: v for k, v in norm.items() if k not in {"scopes", "tags", "metadata"}},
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
        uid = spec.labels["eyvan-uid"]
        qr_id = record.qr_id or record.next_qr_id()
        if (qr := self.describe_qr(qr_id, project=spec.project, zone=spec.zone)) is not None:
            self._validate_qr(qr, spec, recorded_qr_id=qr_id)
        else:
            if record.state not in {CapacityStatus.UNOBSERVED, CapacityStatus.RECREATING}:
                return ProviderObservation(CapacityStatus.NEEDS_RECREATE, "queued resource is absent")
            if (
                spec.node_count == 1
                and self.describe_node(spec.node_id or spec.name, project=spec.project, zone=spec.zone) is not None
            ):
                raise GcloudError(f"TPU node {spec.node_id or spec.name!r} exists without its owned queued resource")
            return self._queued_resource_observation(
                self.create(spec, qr_id=qr_id, recorded_qr_id=record.qr_id, before_create=before_create), created=True
            )
        if qr.terminal:
            return self._queued_resource_observation(qr)
        node_ids = qr.node_ids or ((spec.node_id or spec.name,) if spec.node_count == 1 else ())
        nodes: list[TpuNodeObservation] = []
        for nid in node_ids:
            if (node := self.describe_node(nid, project=spec.project, zone=spec.zone)) is not None:
                self._validate_node(node, record, uid)
                nodes.append(self._observe_node(nid, node, record, endpoint_mode=endpoint_mode))
        if qr.state is GcpQueuedResourceState.ACTIVE and len(nodes) < spec.node_count:
            return ProviderObservation(
                CapacityStatus.NEEDS_RECREATE,
                f"active queued resource is missing TPU worker allocations ({len(nodes)}/{spec.node_count} visible)",
            )
        if not nodes:
            return self._queued_resource_observation(qr)
        node_states = tuple(n.state for n in nodes)
        worker_ips = tuple(ip for n in nodes for ip in n.worker_ips)
        if len(worker_ips) != len(set(worker_ips)):
            raise GcloudError(f"TPU cell {record.name!r} has duplicate worker network endpoints")
        if any(s in TERMINAL_NODE_STATES for s in node_states):
            term = ", ".join(sorted({s.value for s in node_states if s in TERMINAL_NODE_STATES}))
            preempted = any(s is GcpTpuNodeState.PREEMPTED for s in node_states) or (
                spec.capacity_class == "spot" and any(s in SPOT_RECLAMATION_NODE_STATES for s in node_states)
            )
            return ProviderObservation(
                CapacityStatus.NEEDS_RECREATE,
                f"TPU VM is terminal ({term})",
                failure_code=CapacityProviderFailureCode.PREEMPTED if preempted else None,
            )
        if any(s in _AMBIGUOUS_NODE_STATES for s in node_states):
            detail = ", ".join(sorted({s.value for s in node_states if s in _AMBIGUOUS_NODE_STATES}))
            return ProviderObservation(CapacityStatus.UNAVAILABLE, f"TPU VM state is not definitive ({detail})")
        ready_eps = sum(n.state is GcpTpuNodeState.READY and bool(n.worker_ips) for n in nodes)
        if (
            len(nodes) != spec.node_count
            or not all(s is GcpTpuNodeState.READY for s in node_states)
            or ready_eps != spec.node_count
        ):
            return ProviderObservation(
                CapacityStatus.PROVISIONING,
                f"TPU workers are provisioning ({len(nodes)}/{spec.node_count} worker allocations and "
                f"{len(worker_ips)} TPU VM endpoints visible across {ready_eps}/{spec.node_count} ready allocations)",
                head_ip=worker_ips[0] if worker_ips else None,
            )
        worker_port = parse_native_worker_port(record.metadata, cell_name=record.name, error_cls=GcloudError)
        endpoints = tuple(format_http_ip_endpoint(ip, worker_port) for ip in worker_ips)
        shape = shape_for(spec.accelerator_type)
        if shape is not None and shape.hosts is not None and len(endpoints) != spec.node_count * shape.hosts:
            return ProviderObservation(
                CapacityStatus.PROVISIONING,
                f"{len(endpoints)} TPU VM endpoints are visible but {spec.accelerator_type} has {shape.hosts} "
                f"hosts per slice, so {spec.node_count * shape.hosts} are expected across {spec.node_count} allocations",
                head_ip=worker_ips[0] if worker_ips else None,
            )
        native = record.metadata.get("execution_backend") == "eyvan-native"
        return ProviderObservation(
            CapacityStatus.HEALTHY,
            f"{len(nodes)} TPU worker allocations and {len(endpoints)} TPU VMs are ready",
            head_ip=worker_ips[0],
            execution_endpoint=endpoints[0] if native else None,
            worker_endpoints=endpoints if native else (),
            observed_tpu_vms=len(endpoints),
            runtime_process_count=len(endpoints),
            interruption_notice=self._extract_interruption_notice(qr, nodes),
        )

    @staticmethod
    def _queued_resource_observation(qr: QueuedResource, *, created: bool = False) -> ProviderObservation:
        prefix = "queued resource was created; " if created else ""
        if qr.state in PENDING_STATES:
            return ProviderObservation(CapacityStatus.WAITING, f"{prefix}GCP reports {qr.state}")
        if qr.state is GcpQueuedResourceState.PROVISIONING:
            return ProviderObservation(CapacityStatus.PROVISIONING, f"{prefix}GCP is provisioning the queued resource")
        if qr.state is GcpQueuedResourceState.ACTIVE:
            return ProviderObservation(CapacityStatus.ACTIVE, f"{prefix}GCP reports it active; TPU workers are starting")
        if qr.terminal:
            if (failure := _queued_resource_failure(qr.raw)) is None:
                return ProviderObservation(
                    CapacityStatus.NEEDS_RECREATE, f"{prefix}queued resource is terminal ({qr.state})"
                )
            return ProviderObservation(
                CapacityStatus.NEEDS_RECREATE,
                f"{prefix}queued resource is terminal ({qr.state}): {failure}",
                failure_code=provider_failure_from_diagnostic(failure),
            )
        return ProviderObservation(CapacityStatus.UNAVAILABLE, f"{prefix}GCP reports queued resource {qr.state}")

    @staticmethod
    def _validate_node(node: JsonObject, record: FleetCellRecord, management_uid: str) -> None:
        # A QR names the requested node, not necessarily the live VM now using
        # that name. _spec sends our UID in both labels and metadata; the VM
        # must expose at least one of those marks and no conflicting marks.
        owned = False
        expected_cell = record.name.replace("_", "-").lower()
        for marks in (node.get("labels"), node.get("metadata")):
            if marks is None:
                continue
            if not is_json_object(marks) or ("eyvan-cell" in marks and marks["eyvan-cell"] != expected_cell):
                raise GcloudError(f"TPU node {record.name!r} is not owned by this Eyvan cell")
            if "eyvan-uid" in marks:
                if marks["eyvan-uid"] != management_uid:
                    raise GcloudError(f"TPU node {record.name!r} is not owned by this Eyvan cell")
                owned = True
        accel = node.get("acceleratorType")
        if not owned:
            raise GcloudError(f"TPU node {record.name!r} is not owned by this Eyvan cell")
        if accel is not None and not isinstance(accel, str):
            raise GcloudError(f"TPU node {record.name!r} returned an invalid accelerator type")
        if accel is not None and accel != record.accelerator_type:
            raise GcloudError(f"TPU node {record.name!r} is {accel!r}, expected {record.accelerator_type!r}")
