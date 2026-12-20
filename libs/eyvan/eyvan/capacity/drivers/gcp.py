# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Fenced Eyvan capacity drivers for mixed Google Cloud fleets."""

from __future__ import annotations

import hashlib
import typing as tp
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from subprocess import TimeoutExpired
from threading import RLock

from eyvan._internal.compat import UTC
from eyvan._internal.json_types import JsonObject, JsonValue, is_json_object, model_json
from eyvan.capacity import READY_CAPACITY_STATUSES, CapacityStatus
from eyvan.capacity.drivers._common import (
    FencedCapacityDriverBase,
    absent_observation,
    is_positive_int,
    nested_options,
    status_observation,
)
from eyvan.capacity.drivers.base import (
    CELL_ACCELERATOR_METADATA_KEY,
    CapacityProviderError,
    CapacityProviderFailureCode,
    CellCapabilities,
    CellObservation,
    DriverBusyError,
    MutationContext,
    StaleMutationError,
    canonical_execution_backend,
    describe_cell_accelerator,
)
from eyvan.capacity.fleet_state import (
    FleetCellNotRegisteredError,
    FleetCellRecord,
    FleetLeaseBusyError,
    FleetStateStore,
    StaleFenceError,
    _holder_is_dead,
)
from eyvan.capacity.providers.gcp import (
    ComputeInstance,
    ComputeProviderConfig,
    GcloudComputeProvider,
    GcloudDefaultComputeServiceAccountResolver,
    GcloudNativeWorkerArtifactAccessStore,
    GcloudNativeWorkerSecretStore,
    GcloudTpuProvider,
    GcsArtifactBucket,
    NativeWorkerEndpointMode,
    NativeWorkerPublicIngress,
    ProviderObservation,
    QueuedResource,
    compute_instance_name,
    endpoint_mode_from_metadata,
    ensure_public_ingress_ports,
    normalize_compute_config,
    normalize_public_ingress_ports,
    public_ingress_ports_from_metadata,
)
from eyvan.capacity.providers.gcp.queued_resources import (
    TpuProviderConfig,
    bootstrap_egress_choices,
    normalize_tpu_config,
)
from eyvan.config import EyvanSettings
from eyvan.records import CapacityClass, NativeContainerConfig, NativeRuntimeConfig

if tp.TYPE_CHECKING:
    from eyvan.capacity.providers.gcp.native_worker_ingress import FirewallNetworkReference

_CELL_MUTATION_LOCKS: dict[tuple[str, str], RLock] = {}
_CELL_MUTATION_LOCK_USERS: dict[tuple[str, str], int] = {}
_CELL_MUTATION_LOCKS_GUARD = RLock()
PROVIDER_OPERATION_KEY = "provider_operation"
_PENDING_CREATE = "gcp_pending_create"
PROVIDER_OPERATION_TTL_S = 1800.0
_KNOWN_CAPACITY_CLASSES = frozenset(c.value.replace("_", "-") for c in CapacityClass)
_COMPUTE_DESIRED_KEYS = ("machine_type", "gpu_type", "gpu_count", "tpu_type", "tpu_count", "image", "image_family")
_NATIVE_RESET_KEYS = (
    "native_worker_secret_id",
    "native_worker_bootstrap_generation",
    "native_worker_bootstrap_key",
    "native_worker_endpoint_mode",
)
_NATIVE_CLEAR_KEYS = (
    "native_worker_port",
    "execution_backend",
    "native_worker_secret_id",
    "native_worker_setup_script",
    "native_runtime",
    "native_worker_endpoint_mode",
)
_BOOTSTRAP_ATTRS = (
    "native_worker_package",
    "native_worker_package_sha256",
    "native_worker_package_generation",
    "native_worker_wheelhouse",
    "native_worker_wheelhouse_sha256",
    "native_worker_wheelhouse_generation",
)


@contextmanager
def _cell_mutation_lock(scope: str, cell_id: str) -> tp.Iterator[None]:
    key = (scope, cell_id)
    with _CELL_MUTATION_LOCKS_GUARD:
        lock = _CELL_MUTATION_LOCKS.setdefault(key, RLock())
        _CELL_MUTATION_LOCK_USERS[key] = _CELL_MUTATION_LOCK_USERS.get(key, 0) + 1
    try:
        with lock:
            yield
    finally:
        with _CELL_MUTATION_LOCKS_GUARD:
            if remaining := _CELL_MUTATION_LOCK_USERS[key] - 1:
                _CELL_MUTATION_LOCK_USERS[key] = remaining
            else:
                _CELL_MUTATION_LOCK_USERS.pop(key)
                _CELL_MUTATION_LOCKS.pop(key)


def _forget_cell_mutation_lock(scope: str, cell_id: str) -> None:
    with _CELL_MUTATION_LOCKS_GUARD:
        if not _CELL_MUTATION_LOCK_USERS.get((scope, cell_id), 0):
            _CELL_MUTATION_LOCKS.pop((scope, cell_id), None)


def _provider_operation_lapsed(claim: JsonObject, now: datetime) -> bool:
    expires_at = claim.get("expires_at")
    try:
        if not isinstance(expires_at, str) or datetime.fromisoformat(expires_at) <= now:
            return True
    except ValueError:
        return True
    return isinstance(owner := claim.get("owner"), str) and _holder_is_dead(owner)


class CapacityProvider(tp.Protocol):
    def ensure(self, record: FleetCellRecord) -> ProviderObservation: ...
    # Only True certifies an acknowledged deletion; None includes absent-on-entry.
    def delete(self, resource_id: str, *, project: str, zone: str, management_uid: str | None = None) -> bool | None: ...


class NativeWorkerSecretStore(tp.Protocol):
    def ensure(self, *, project: str, management_uid: str, value: str, reader_service_account: str) -> str: ...
    def delete(self, *, project: str, management_uid: str) -> None: ...


class NativeWorkerArtifactAccessStore(tp.Protocol):
    def ensure(self, *, project: str, artifact_bucket: GcsArtifactBucket, reader_service_account: str) -> None: ...


class ServiceAccountResolver(tp.Protocol):
    def resolve(self, *, project: str) -> str: ...


@dataclass(frozen=True, slots=True)
class NormalizedCapacityRequest:
    document: JsonObject
    runtime: NativeRuntimeConfig
    tpu_config: TpuProviderConfig | None = None
    compute_config: ComputeProviderConfig | None = None


def _native_runtime(raw: object, *, label: str = "") -> NativeRuntimeConfig:
    if raw is None:
        return NativeRuntimeConfig()
    if label and not is_json_object(raw):
        raise ValueError(f"cell {label!r} has an invalid persisted native runtime")
    return NativeRuntimeConfig.model_validate(raw)


def _req_str(document: tp.Mapping[str, JsonValue], name: str) -> str:
    if not isinstance(value := document.get(name), str) or not value:
        raise ValueError(f"capacity field {name!r} must be a non-empty string")
    return value


def _opt_str(document: tp.Mapping[str, JsonValue], name: str) -> str | None:
    if (value := document.get(name)) is not None and not isinstance(value, str):
        raise ValueError(f"capacity field {name!r} must be a string when set")
    return value


def _need_str(value: object, message: str, *, strip: bool = True) -> str:
    if not isinstance(value, str) or not (value.strip() if strip else value):
        raise ValueError(message)
    return value


def _management_uid(record: FleetCellRecord) -> str | None:
    return val if isinstance(val := record.metadata.get("management_uid"), str) and val else None


class GcpTpuCapacityDriver(FencedCapacityDriverBase):
    """Reconcile GCP TPU queued resources behind Eyvan fences."""

    provider_name = "gcp-tpu"
    capacity_kind = "tpu"
    accelerator_types = ("tpu",)
    capacity_classes = ("spot", "on-demand", "reserved", "guaranteed")
    _capacity_backends: tuple[str, ...] = ("gcp", "gcp-tpu", "tpu")
    _config_key = "tpu_config"
    _internal_ip_key = "internal_ips"
    _kind_label = "TPU"
    _bootstrap_label = "native TPU"
    _default_provider_factory: tp.Callable[[], CapacityProvider] = GcloudTpuProvider

    def __init__(
        self,
        state: FleetStateStore | None = None,
        *,
        provider: CapacityProvider | None = None,
        execution_backend: str | None = None,
        native_worker_port: int | None = None,
        native_worker_package: str | None = None,
        native_worker_package_sha256: str | None = None,
        native_worker_package_generation: str | None = None,
        native_worker_wheelhouse: str | None = None,
        native_worker_wheelhouse_sha256: str | None = None,
        native_worker_wheelhouse_generation: str | None = None,
        native_worker_state_dir: str | None = None,
        native_worker_shared_secret: str | None = None,
        native_worker_secrets: NativeWorkerSecretStore | None = None,
        native_worker_service_account_resolver: ServiceAccountResolver | None = None,
        native_worker_artifact_root_uri: str | None = None,
        native_worker_artifact_access: NativeWorkerArtifactAccessStore | None = None,
        native_worker_public_ingress: NativeWorkerPublicIngress | None = None,
    ):
        settings = EyvanSettings.from_env()
        super().__init__(state or FleetStateStore.from_uri(settings.fleet_state_uri))
        self.provider: CapacityProvider = provider or type(self)._default_provider_factory()
        self.execution_backend = canonical_execution_backend(execution_backend or settings.execution_backend)
        self.supports_exec = settings.capacity_supports_exec
        self.native_worker_port = settings.native_worker_port if native_worker_port is None else native_worker_port
        self.native_worker_package = native_worker_package or settings.native_worker_package
        self.native_worker_package_sha256 = native_worker_package_sha256 or settings.native_worker_package_sha256
        self.native_worker_package_generation = (
            native_worker_package_generation or settings.native_worker_package_generation
        )
        self.native_worker_wheelhouse = native_worker_wheelhouse or settings.native_worker_wheelhouse
        self.native_worker_wheelhouse_sha256 = (
            native_worker_wheelhouse_sha256 or settings.native_worker_wheelhouse_sha256
        )
        self.native_worker_wheelhouse_generation = (
            native_worker_wheelhouse_generation or settings.native_worker_wheelhouse_generation
        )
        self.native_worker_state_dir = native_worker_state_dir or settings.native_worker_state_dir
        self.native_worker_shared_secret = (
            settings.native_worker_root_secret if native_worker_shared_secret is None else native_worker_shared_secret
        )
        self.native_worker_secrets = native_worker_secrets or GcloudNativeWorkerSecretStore()
        self.native_worker_service_account_resolver = (
            native_worker_service_account_resolver or GcloudDefaultComputeServiceAccountResolver()
        )
        self.native_worker_artifact_bucket = (
            GcsArtifactBucket.from_artifact_root_uri(native_worker_artifact_root_uri)
            if native_worker_artifact_root_uri is not None
            else None
        )
        self.native_worker_artifact_access = native_worker_artifact_access or GcloudNativeWorkerArtifactAccessStore()
        self.native_worker_public_ingress = native_worker_public_ingress

    def capabilities(self) -> CellCapabilities:
        native = self.execution_backend in {"native-local", "eyvan-native"}
        return CellCapabilities(
            provider=self.provider_name,
            executor=self.execution_backend,
            accelerator_types=self.accelerator_types,
            capacity_classes=self.capacity_classes,
            capacity_backends=self._capacity_backends,
            supports_callables=True,
            max_gang_replicas=1 if native else None,
            supports_exec=self.supports_exec,
            resource_enforcement="none" if native else "backend",
        )

    @contextmanager
    def _cell_mutation(self, cell_id: str) -> tp.Iterator[None]:
        with _cell_mutation_lock(self.state.backend.mutation_scope, cell_id):
            yield

    @contextmanager
    def _provider_op_scope(self, cell_id: str) -> tp.Iterator[dict[str, bool]]:
        claimed: dict[str, bool] = {}
        try:
            yield claimed
        finally:
            if claimed:
                self._release_provider_operation(cell_id)

    @staticmethod
    def _assert_same_owner(record: FleetCellRecord, context: MutationContext, message: str) -> None:
        if record.generation != context.generation or record.fencing_token != context.fencing_token:
            raise StaleMutationError(message)

    def _check_provider_operation(self, record: FleetCellRecord) -> None:
        claim = record.metadata.get(PROVIDER_OPERATION_KEY)
        if (
            isinstance(claim, dict)
            and claim.get("owner") != self.state.owner
            and not _provider_operation_lapsed(claim, datetime.now(UTC))
        ):
            raise DriverBusyError(
                f"cell {record.name!r} has a provider operation in flight in another agent process "
                f"({claim.get('owner')}); retry once it completes"
            )

    def _claim_provider_operation(self, record: FleetCellRecord) -> None:
        self._check_provider_operation(record)
        record.metadata[PROVIDER_OPERATION_KEY] = {
            "owner": self.state.owner,
            "expires_at": (datetime.now(UTC) + timedelta(seconds=PROVIDER_OPERATION_TTL_S)).isoformat(),
        }

    def _release_provider_operation(self, cell_id: str) -> None:
        def clear(record: FleetCellRecord) -> None:
            if (
                isinstance(claim := record.metadata.get(PROVIDER_OPERATION_KEY), dict)
                and claim.get("owner") == self.state.owner
            ):
                record.metadata.pop(PROVIDER_OPERATION_KEY, None)

        try:
            with self._mutation_lock, self.state.exclusive():
                if self.state.get(cell_id) is not None:
                    self.state.mutate_record(cell_id, clear)
        except (FleetCellNotRegisteredError, StaleFenceError, DriverBusyError, FleetLeaseBusyError):
            pass

    def observe(self, cell_id: str) -> CellObservation:
        if (record := self.state.get(cell_id)) is None:
            return absent_observation(cell_id)
        obs = self._observation(record)
        listing = getattr(self.provider, "list_cell_incarnations", None)
        if callable(listing) and record.project and record.zone and record.qr_id:
            prefix = f"{record.name}-r"
            disowned = tuple(
                inc
                for inc in listing(project=record.project, zone=record.zone, cell_id=record.name)
                if isinstance(inc, str)
                and inc != record.qr_id
                and inc.startswith(prefix)
                and inc[len(prefix) :].isdigit()
            )
            if disowned:
                return CellObservation(
                    cell_id=record.name,
                    state=CapacityStatus.NEEDS_RECREATE,
                    generation=record.generation,
                    execution_endpoint=None,
                    observed_at=datetime.now(UTC),
                    observed_tpu_vms=obs.observed_tpu_vms,
                    runtime_process_count=obs.runtime_process_count,
                    failure_code=obs.failure_code,
                    metadata={**obs.metadata, "disowned_incarnations": disowned},
                )
        return obs

    @staticmethod
    def _observation(record: FleetCellRecord, *, detail: str = "") -> CellObservation:
        metadata: JsonObject = {
            **{k: v for k, v in record.metadata.items() if k not in {PROVIDER_OPERATION_KEY, _PENDING_CREATE}},
            "provider": record.metadata.get("provider", record.metadata.get("capacity_backend", "gcp-tpu")),
            "project": record.project,
            "zone": record.zone,
            "accelerator_type": record.accelerator_type,
            "capacity_class": record.capacity_class,
            "capacity_backend": record.metadata.get("capacity_backend", "gcp-tpu"),
            "resource_id": record.qr_id,
            "qr_id": record.qr_id,
            "desired_state": record.desired_state,
            "provider_generation": record.provider_generation,
            "head_ip": record.head_ip,
        }
        cfg = record.metadata.get("compute_config")
        mt = cfg.get("machine_type") if is_json_object(cfg) and isinstance(cfg.get("machine_type"), str) else None
        gc = cfg.get("gpu_count") if is_json_object(cfg) and is_positive_int(cfg.get("gpu_count")) else None
        accel = describe_cell_accelerator(
            accelerator_type=record.accelerator_type, machine_type=mt, attached_device_count=gc
        )
        if accel is None:
            metadata.pop(CELL_ACCELERATOR_METADATA_KEY, None)
        else:
            metadata[CELL_ACCELERATOR_METADATA_KEY] = accel.as_metadata()
        obs_vms = v if is_positive_int(v := record.metadata.get("observed_tpu_vms")) else None
        procs = p if is_positive_int(p := record.metadata.get("runtime_process_count")) else obs_vms
        fc = None
        if isinstance(raw_fc := record.metadata.get("provider_failure_code"), str):
            try:
                fc = CapacityProviderFailureCode(raw_fc)
            except ValueError:
                pass
        return CellObservation(
            cell_id=record.name,
            state=record.state,
            generation=record.generation,
            execution_endpoint=record.execution_endpoint,
            detail=detail,
            observed_at=datetime.now(UTC),
            observed_tpu_vms=obs_vms,
            runtime_process_count=procs,
            failure_code=fc,
            metadata=metadata,
        )

    def _persist_provider_observation(
        self, cell_id: str, report: ProviderObservation, context: MutationContext, expected_record: FleetCellRecord
    ) -> CellObservation:
        def mutate(record: FleetCellRecord) -> None:
            self._assert_same_owner(
                record, context, f"cell {cell_id!r} changed ownership while its provider operation was running"
            )
            ready = report.state in READY_CAPACITY_STATUSES
            record.state = report.state
            if report.head_ip is not None or not ready:
                record.head_ip = report.head_ip
            if report.execution_endpoint is not None or not ready:
                record.execution_endpoint = report.execution_endpoint
            meta = record.metadata
            if report.state is not CapacityStatus.UNAVAILABLE and report.failure_code not in {
                CapacityProviderFailureCode.PROVIDER_ERROR,
                CapacityProviderFailureCode.PROVIDER_UNAVAILABLE,
            }:
                meta.pop(_PENDING_CREATE, None)
            if report.worker_endpoints:
                meta["native_worker_endpoints"] = list(report.worker_endpoints)
            elif not ready:
                meta.pop("native_worker_endpoints", None)
            if report.failure_code is not None and not ready:
                meta["provider_failure_code"] = report.failure_code.value
            else:
                meta.pop("provider_failure_code", None)
            if ready and report.observed_tpu_vms is not None:
                meta["observed_tpu_vms"] = report.observed_tpu_vms
            elif not ready:
                meta.pop("observed_tpu_vms", None)
            if report.runtime_process_count is not None:
                if not is_positive_int(report.runtime_process_count):
                    raise ValueError("provider reported an invalid runtime process count")
                meta["runtime_process_count"] = report.runtime_process_count
            if report.interruption_notice is not None:
                meta["interruption_notice"] = dict(report.interruption_notice)
            elif ready:
                meta.pop("interruption_notice", None)
            meta.pop("recreate_intent", None)

        rec = self._persist_owned_cell(
            cell_id,
            context,
            expected_record,
            phase="provider observation could be persisted",
            cleanup_capacity=True,
            mutate=mutate,
        )
        return self._observation(rec, detail=report.detail)

    def _persist_owned_cell(
        self,
        cell_id: str,
        context: MutationContext,
        expected_record: FleetCellRecord,
        *,
        phase: str,
        cleanup_capacity: bool,
        mutate: tp.Callable[[FleetCellRecord], None],
    ) -> FleetCellRecord:
        try:
            return self.state.mutate_record(cell_id, mutate, generation=context.generation)
        except FleetCellNotRegisteredError:
            self._fence_missing_cell(
                cell_id, context, phase=phase, expected_record=expected_record, cleanup_capacity=cleanup_capacity
            )
        except StaleFenceError as exc:
            raise StaleMutationError(str(exc)) from exc

    def _fence_missing_cell(
        self,
        cell_id: str,
        context: MutationContext,
        *,
        phase: str,
        expected_record: FleetCellRecord | None = None,
        cleanup_capacity: bool = False,
    ) -> tp.NoReturn:
        try:
            fenced = self.state.fence_missing_record(cell_id, context.generation, context.fencing_token)
        except StaleFenceError as exc:
            raise StaleMutationError(str(exc)) from exc
        if not fenced:
            raise StaleMutationError(f"cell {cell_id!r} no longer belongs to this generation before {phase}")
        if expected_record is not None:
            try:
                if cleanup_capacity:
                    self._delete_owned_capacity(expected_record)
                self._release_auxiliary_resources(expected_record)
            except Exception as exc:
                raise StaleMutationError(
                    f"cell {cell_id!r} was removed before {phase}; old generation was fenced but cleanup failed "
                    f"with {type(exc).__name__}"
                ) from exc
        raise StaleMutationError(f"cell {cell_id!r} was removed before {phase}; old generation was fenced")

    def _ensure_owned(
        self, cell_id: str, context: MutationContext, *, recreate_terminal: bool = False
    ) -> CellObservation:
        if (record := self.state.get(cell_id)) is None:
            self._fence_missing_cell(cell_id, context, phase="capacity reconciliation could begin")
        if record.desired_state != "up":
            return self._observation(record, detail=f"capacity desired state is {record.desired_state}")
        # Only reconcile may plan a replacement, but apply can replay a plan
        # interrupted before the old resource was deleted.
        if isinstance(record.metadata.get("recreate_intent"), dict):
            self._assert_same_owner(
                record, context, f"cell {record.name!r} recreate intent is owned by another generation"
            )
            self._delete_previous_capacity(record)
            if (resumed := self.state.get(cell_id)) is None:
                self._fence_missing_cell(
                    cell_id,
                    context,
                    phase="capacity recreation could resume",
                    expected_record=record,
                    cleanup_capacity=True,
                )
            record = resumed
        self._refresh_native_worker_public_ingress(record)
        self._finalize_provider_config(cell_id, context)
        if (finalized := self.state.get(cell_id)) is None:
            self._fence_missing_cell(
                cell_id, context, phase="native worker bootstrap could be persisted", expected_record=record
            )
        record = finalized
        report = self._ensure_provider(record, context)
        if recreate_terminal and report.state is CapacityStatus.NEEDS_RECREATE:
            if record.state is not CapacityStatus.NEEDS_RECREATE:
                return self._persist_provider_observation(cell_id, report, context, record)
            record = self._plan_recreate(record, context)
            self._delete_previous_capacity(record)
            report = self._ensure_provider(record, context)
        return self._persist_provider_observation(cell_id, report, context, record)

    def _set_create_pending(self, record: FleetCellRecord, context: MutationContext, *, pending: bool) -> None:
        def update(current: FleetCellRecord) -> None:
            message = f"cell {record.name!r} changed ownership during provider operation"
            self._assert_same_owner(current, context, message)
            if (
                current.provider_generation != record.provider_generation
                or current.qr_id != record.qr_id
                or current.project != record.project
                or current.zone != record.zone
                or _management_uid(current) != _management_uid(record)
                or current.desired_state != record.desired_state
            ):
                raise StaleMutationError(message)
            if pending:
                current.metadata[_PENDING_CREATE] = True
            else:
                current.metadata.pop(_PENDING_CREATE, None)

        if self._fenced_mutate(record.name, update, context) is None:
            raise StaleMutationError(f"cell {record.name!r} disappeared during provider operation")

    def _ensure_provider(self, record: FleetCellRecord, context: MutationContext) -> ProviderObservation:
        # Both gcloud providers only submit creates in these two states. A
        # failed bootstrap or a failed read of established capacity isn't one.
        if record.state not in {CapacityStatus.UNOBSERVED, CapacityStatus.RECREATING}:
            self._resolve_pending_create(record, context)
            return self.provider.ensure(record)
        already_pending = _PENDING_CREATE in record.metadata

        def before_create() -> None:
            self._set_create_pending(record, context, pending=True)

        try:
            if isinstance(self.provider, (GcloudTpuProvider, GcloudComputeProvider)):
                # Both providers perform read-only checks, including a final
                # ownership lookup inside create, before submitting the request.
                return self.provider.ensure(record, before_create=before_create)
            # An opaque provider may submit as soon as ensure is entered.
            if not already_pending:
                before_create()
            return self.provider.ensure(record)
        except CapacityProviderError as exc:
            # A definitive refusal of this request cannot settle an earlier lost reply.
            if not already_pending and exc.code in {
                CapacityProviderFailureCode.QUEUE_ADMISSION_DENIED,
                CapacityProviderFailureCode.QUOTA_EXCEEDED,
                CapacityProviderFailureCode.STOCKOUT,
            }:
                self._set_create_pending(record, context, pending=False)
            raise

    @staticmethod
    def _normalize_persisted_config(raw: tp.Mapping[str, JsonValue]) -> tp.Any:
        return normalize_tpu_config(raw)

    def _bootstrap_native_and_persist(
        self,
        record: FleetCellRecord,
        context: MutationContext,
        *,
        action_label: str,
        phase: str,
        cleanup_capacity: bool,
        set_bootstrap_key: bool,
    ) -> FleetCellRecord:
        if not isinstance(config := record.metadata.get(self._config_key), dict):
            raise ValueError(f"{action_label} requires a persisted {self._kind_label} provider configuration")
        if (setup_script := record.metadata.get("native_worker_setup_script")) is not None and not isinstance(
            setup_script, str
        ):
            raise ValueError(f"{action_label} has an invalid setup script")
        runtime = _native_runtime(record.metadata.get("native_runtime"), label=record.name)
        runtime_setup = None
        if not runtime.is_empty:
            from eyvan.worker.runtime.native_bootstrap import render_native_runtime_setup

            runtime_setup = render_native_runtime_setup(runtime)
        configured = self._normalize_persisted_config(config)
        endpoint_mode = self._configure_native_worker(
            record,
            configured,
            before_start=setup_script,
            runtime_setup=runtime_setup,
            runtime_env=runtime.env,
            runtime_container=runtime.container,
            container_artifact_mounts=tuple(a.destination for a in runtime.artifacts),
            runtime_python=runtime.python,
        )

        def persist(current: FleetCellRecord) -> None:
            self._assert_same_owner(current, context, f"cell {record.name!r} changed ownership before {action_label}")
            if current.provider_generation != record.provider_generation:
                raise StaleMutationError(f"cell {record.name!r} changed provider generation before {action_label}")
            current.metadata.update(
                {
                    self._config_key: configured,
                    "native_worker_port": self.native_worker_port,
                    "execution_backend": self.execution_backend,
                    "native_worker_secret_id": record.metadata["native_worker_secret_id"],
                    "native_worker_bootstrap_generation": record.provider_generation,
                }
            )
            if set_bootstrap_key:
                current.metadata["native_worker_bootstrap_key"] = self._bootstrap_key(record)
            else:
                current.metadata.pop("native_worker_bootstrap_key", None)
            if endpoint_mode is NativeWorkerEndpointMode.PROFILE_MANAGED_PUBLIC:
                current.metadata["native_worker_endpoint_mode"] = endpoint_mode.value
            else:
                current.metadata.pop("native_worker_endpoint_mode", None)

        return self._persist_owned_cell(
            record.name, context, record, phase=phase, cleanup_capacity=cleanup_capacity, mutate=persist
        )

    def _plan_recreate(self, record: FleetCellRecord, context: MutationContext) -> FleetCellRecord:
        previous_qr_id = record.qr_id

        def plan(cur: FleetCellRecord) -> None:
            self._assert_same_owner(cur, context, f"cell {record.name!r} changed ownership before capacity recreation")
            cur.provider_generation += 1
            cur.qr_id = self._resource_id(cur.name, cur.provider_generation)
            cur.state = CapacityStatus.RECREATING
            cur.head_ip = None
            cur.execution_endpoint = None
            cur.metadata.pop("native_worker_endpoints", None)
            cur.metadata.pop("observed_tpu_vms", None)
            cur.metadata["recreate_intent"] = {
                "previous_qr_id": previous_qr_id,
                "target_qr_id": cur.qr_id,
                "cell_generation": context.generation,
            }

        replacement = self._persist_owned_cell(
            record.name,
            context,
            record,
            phase="capacity recreation could be planned",
            cleanup_capacity=True,
            mutate=plan,
        )
        if self.execution_backend != "eyvan-native":
            return replacement
        return self._bootstrap_native_and_persist(
            replacement,
            context,
            action_label=f"{self._bootstrap_label} recreation",
            phase="native worker recreation could be persisted",
            cleanup_capacity=True,
            set_bootstrap_key=False,
        )

    def _delete_previous_capacity(self, record: FleetCellRecord) -> None:
        intent = record.metadata.get("recreate_intent")
        prev = intent.get("previous_qr_id") if isinstance(intent, dict) else None
        if isinstance(prev, str) and prev and record.project and record.zone:
            self.provider.delete(prev, project=record.project, zone=record.zone, management_uid=_management_uid(record))

    def _delete_owned_capacity(self, record: FleetCellRecord) -> None:
        if not record.project or not record.zone:
            return
        intent = record.metadata.get("recreate_intent")
        prev = intent.get("previous_qr_id") if isinstance(intent, dict) else None
        for rid in sorted({r for r in (prev, record.qr_id) if isinstance(r, str) and r}):
            self.provider.delete(rid, project=record.project, zone=record.zone, management_uid=_management_uid(record))

    def reconcile(self, cell_id: str, context: MutationContext) -> CellObservation:
        with self._cell_mutation(cell_id), self._provider_op_scope(cell_id) as claimed:

            def claim(record: FleetCellRecord) -> None:
                if self._accept_mutation(record, context):
                    self._stamp(record, context)
                self._claim_provider_operation(record)
                claimed["claim"] = True

            if self._fenced_mutate(cell_id, claim, context) is None:
                return self.observe(cell_id)
            return self._ensure_owned(cell_id, context, recreate_terminal=True)

    def apply_capacity(
        self, cell_id: str, desired: tp.Mapping[str, JsonValue], context: MutationContext
    ) -> CellObservation:
        normalized = self._normalize_desired(desired)
        doc = normalized.document
        project = _req_str(doc, "project")
        zone = _req_str(doc, "zone")
        accelerator_type = _req_str(doc, "accelerator_type")
        if not isinstance(raw_class := doc.get("capacity_class", "spot"), str):
            raise ValueError("capacity field 'capacity_class' must be a string")
        capacity_class = raw_class.replace("_", "-")
        if capacity_class not in self.capacity_classes:
            if capacity_class in _KNOWN_CAPACITY_CLASSES:
                raise ValueError(
                    f"{self.provider_name} does not yet provision {capacity_class!r} capacity. Eyvan models the "
                    "class and this backend has not implemented it, so the pool is refused rather than quietly "
                    f"provisioned as something else. Supported here: {', '.join(sorted(self.capacity_classes))}"
                )
            raise ValueError(f"unsupported {self.provider_name} capacity class {capacity_class!r}")
        if (
            requested_exec := canonical_execution_backend(_opt_str(doc, "executor") or self.execution_backend)
        ) != self.execution_backend:
            raise ValueError(
                f"cell requests executor {requested_exec!r}, but this agent provides {self.execution_backend!r}"
            )
        with self._cell_mutation(cell_id), self._provider_op_scope(cell_id) as claimed:

            def mutate(record: FleetCellRecord) -> None:
                accepted = self._accept_mutation(record, context)
                self._claim_provider_operation(record)
                claimed["claim"] = True
                if record.state is CapacityStatus.DELETING or (
                    _PENDING_CREATE in record.metadata
                    and (record.desired_state != "up" or record.project != project or record.zone != zone)
                ):
                    raise CapacityProviderError(
                        f"cell {cell_id!r} still has outstanding GCP cleanup",
                        code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE,
                    )
                if not accepted:
                    return
                if record.qr_id is not None and (record.project, record.zone) != (project, zone):
                    # The pending marker can clear while the owned resource is still live.
                    raise CapacityProviderError(
                        f"cell {cell_id!r} must be released before changing GCP project or zone",
                        code=CapacityProviderFailureCode.CONFIGURATION,
                    )
                if (kind := record.metadata.get("capacity_kind")) not in {None, self.capacity_kind}:
                    raise ValueError(
                        f"cell {cell_id!r} is already managed by {kind!r} capacity; delete it before changing"
                    )
                record.project = project
                record.zone = zone
                record.accelerator_type = accelerator_type
                record.capacity_class = capacity_class
                record.runtime_version = _opt_str(doc, "runtime_version")
                record.execution_endpoint = _opt_str(doc, "execution_endpoint")
                if (agent_ep := _opt_str(doc, "agent_endpoint")) is not None:
                    record.metadata["agent_endpoint"] = agent_ep
                record.metadata.update({"capacity_backend": self.provider_name, "capacity_kind": self.capacity_kind})
                record.metadata.setdefault("management_uid", uuid.uuid4().hex)
                if record.qr_id is None:
                    record.provider_generation += 1
                    record.qr_id = self._resource_id(cell_id, record.provider_generation)
                self._persist_provider_config(record, normalized)
                record.desired_state = "up"
                self._stamp(record, context)

            with self._mutation_lock, self.state.exclusive():
                self._check_pending_tombstone(cell_id)
                self._mutate_or_create_locked(cell_id, mutate, context)
            return self._ensure_owned(cell_id, context)

    def _validate_normalized_document(self, document: JsonObject, runtime: NativeRuntimeConfig) -> None:
        if not runtime.is_empty and self.execution_backend != "eyvan-native":
            raise ValueError("native runtime configuration requires execution backend eyvan-native")
        document["runtime"] = model_json(runtime)
        requested = (_opt_str(document, "capacity_backend") or self.provider_name).strip().lower().replace("_", "-")
        if requested not in {"gcp", self.provider_name, self.capacity_kind}:
            raise ValueError(f"{self.provider_name} driver cannot satisfy capacity backend {requested!r}")

    def _normalize_desired(self, desired: tp.Mapping[str, JsonValue]) -> NormalizedCapacityRequest:
        doc: JsonObject = dict(desired)
        runtime = _native_runtime(doc.get("runtime"))
        if runtime.vm_image is not None:
            raise ValueError("runtime.vm_image requires the gcp-compute capacity backend")
        self._validate_normalized_document(doc, runtime)
        config = normalize_tpu_config(doc)
        doc["runtime_version"] = config["runtime_version"]
        return NormalizedCapacityRequest(document=doc, runtime=runtime, tpu_config=config)

    def _extract_normalized_config(self, desired: NormalizedCapacityRequest) -> tp.Any:
        return desired.tpu_config

    def _persist_provider_config(self, record: FleetCellRecord, desired: NormalizedCapacityRequest) -> None:
        if (config := self._extract_normalized_config(desired)) is None:
            raise ValueError(f"normalized {self._kind_label} provider configuration is missing")
        persisted = config.copy()
        if self.execution_backend == "eyvan-native":
            setup_script = persisted.get("startup_script")
            if not desired.runtime.is_empty and setup_script is not None:
                raise ValueError("use runtime.init_commands instead of provider_options.startup_script")
            record.metadata.update(
                {
                    "native_worker_setup_script": setup_script,
                    "native_runtime": model_json(desired.runtime),
                    "native_worker_port": self.native_worker_port,
                    "execution_backend": self.execution_backend,
                }
            )
            for key in _NATIVE_RESET_KEYS:
                record.metadata.pop(key, None)
        else:
            for key in _NATIVE_CLEAR_KEYS:
                record.metadata.pop(key, None)
        if self.capacity_kind == "compute":
            record.runtime_version = None
        record.metadata[self._config_key] = persisted

    def _bootstrap_key(self, record: FleetCellRecord) -> str:
        from eyvan.worker.runtime.native_bootstrap import NATIVE_WORKER_BOOTSTRAP_REVISION

        identity = "|".join((NATIVE_WORKER_BOOTSTRAP_REVISION, *(getattr(self, a) or "" for a in _BOOTSTRAP_ATTRS)))
        return f"{record.provider_generation}:{hashlib.sha256(identity.encode()).hexdigest()[:16]}"

    def _finalize_provider_config(self, cell_id: str, context: MutationContext) -> None:
        if self.execution_backend != "eyvan-native":
            return
        if (record := self.state.get(cell_id)) is None:
            self._fence_missing_cell(cell_id, context, phase="native worker bootstrap could begin")
        self._assert_same_owner(
            record, context, f"cell {cell_id!r} changed ownership before {self._bootstrap_label} bootstrap"
        )
        if record.metadata.get("native_worker_bootstrap_key") != self._bootstrap_key(record):
            self._bootstrap_native_and_persist(
                record,
                context,
                action_label=f"{self._bootstrap_label} bootstrap",
                phase="native worker bootstrap could be persisted",
                cleanup_capacity=False,
                set_bootstrap_key=True,
            )

    def _native_worker_service_account(
        self, record: FleetCellRecord, config: TpuProviderConfig | ComputeProviderConfig
    ) -> str:
        if (configured := config.get("service_account")) is not None:
            return _need_str(
                configured, "native worker provider_options.service_account must be a non-empty string when set"
            )
        project = _need_str(record.project, "native worker bootstrap requires a GCP project", strip=False)
        return _need_str(
            self.native_worker_service_account_resolver.resolve(project=project),
            "native worker default service-account resolver returned an empty identity",
        )

    def _configure_native_worker_public_ingress(
        self, record: FleetCellRecord, config: TpuProviderConfig | ComputeProviderConfig, *, has_public_ip: bool
    ) -> NativeWorkerEndpointMode:
        if not has_public_ip or (ingress := self.native_worker_public_ingress) is None:
            return NativeWorkerEndpointMode.PRIVATE
        project = _need_str(record.project, "profile-managed native worker ingress requires a GCP project", strip=False)
        tag = ensure_public_ingress_ports(
            ingress,
            project=project,
            network=config["network"],
            ports=(self.native_worker_port, *public_ingress_ports_from_metadata(record.metadata)),
        )
        if not isinstance(tag, str) or not tag or tag != tag.strip():
            raise ValueError("profile-managed native worker ingress returned an invalid network tag")
        if tag not in config["tags"]:
            config["tags"] = [*config["tags"], tag]
        return NativeWorkerEndpointMode.PROFILE_MANAGED_PUBLIC

    def _public_ingress_network(self, record: FleetCellRecord) -> str | None:
        if not isinstance(raw_config := record.metadata.get(self._config_key), dict):
            raise ValueError(f"cell {record.name!r} has no {self._kind_label} provider configuration for public ingress")
        config = self._normalize_persisted_config(raw_config)
        if config[self._internal_ip_key]:
            target = "TPU" if self.capacity_kind == "tpu" else "Compute VM"
            raise ValueError(f"cell {record.name!r} marks a private {target} as profile-managed public")
        return tp.cast("str | None", config["network"])

    def _refresh_native_worker_public_ingress(self, record: FleetCellRecord) -> None:
        try:
            mode = endpoint_mode_from_metadata(record.metadata)
        except ValueError as exc:
            raise ValueError(f"cell {record.name!r} has an invalid native worker endpoint mode") from exc
        if mode is NativeWorkerEndpointMode.PRIVATE:
            return
        if self.execution_backend != "eyvan-native":
            raise ValueError(f"cell {record.name!r} has profile-managed public routing without eyvan-native execution")
        if self.native_worker_public_ingress is None:
            raise ValueError(
                f"cell {record.name!r} requires its profile-managed public ingress rule, "
                "but this agent has no runtime profile"
            )
        project = _need_str(
            record.project,
            f"cell {record.name!r} requires a GCP project for profile-managed public ingress",
            strip=False,
        )
        ensure_public_ingress_ports(
            self.native_worker_public_ingress,
            project=project,
            network=self._public_ingress_network(record),
            ports=(self.native_worker_port, *public_ingress_ports_from_metadata(record.metadata)),
        )

    def ensure_cell_public_ingress_ports(self, cell_id: str, ports: tp.Sequence[int]) -> tuple[int, ...]:
        requested = normalize_public_ingress_ports(ports)
        if (
            not requested
            or self.execution_backend != "eyvan-native"
            or (ingress := self.native_worker_public_ingress) is None
        ):
            return ()
        record = self.state.get(cell_id)
        if record is None or not isinstance(record.project, str) or not record.project:
            return ()
        try:
            if endpoint_mode_from_metadata(record.metadata) is NativeWorkerEndpointMode.PRIVATE:
                return ()
        except ValueError:
            return ()
        network = self._public_ingress_network(record)
        existing = public_ingress_ports_from_metadata(record.metadata)
        merged = tuple(sorted({*existing, *requested}))
        if merged != existing and not self._persist_public_ingress_ports(cell_id, requested):
            return ()
        ensure_public_ingress_ports(
            ingress, project=record.project, network=network, ports=(self.native_worker_port, *merged)
        )
        return merged

    def _configure_native_worker(
        self,
        record: FleetCellRecord,
        config: tp.Any,
        *,
        before_start: str | None,
        runtime_setup: str | None = None,
        runtime_env: tp.Mapping[str, str] | None = None,
        runtime_container: NativeContainerConfig | None = None,
        container_artifact_mounts: tp.Sequence[str] = (),
        runtime_python: str | None = None,
    ) -> NativeWorkerEndpointMode:
        from eyvan.worker.runtime.native_bootstrap import build_native_worker_startup_script, derive_native_worker_token

        kind = self._kind_label
        root_secret = _need_str(
            self.native_worker_shared_secret, f"eyvan-native {kind} capacity requires EYVAN_NATIVE_WORKER_ROOT_SECRET"
        )
        package = _need_str(
            self.native_worker_package,
            f"eyvan-native {kind} capacity requires EYVAN_NATIVE_WORKER_PACKAGE; "
            "use a gs:// wheel with its SHA-256 and object generation",
        )
        project = _need_str(record.project, f"{self._bootstrap_label} bootstrap requires a GCP project", strip=False)
        uid = _need_str(
            _management_uid(record), f"{self._bootstrap_label} bootstrap requires an Eyvan management UID", strip=False
        )
        service_account = self._native_worker_service_account(record, config)
        egress = _need_str(
            config.get("bootstrap_egress"),
            f"eyvan-native {kind} capacity requires provider_options.bootstrap_egress "
            f"(one of: {bootstrap_egress_choices()})",
            strip=False,
        )
        internal_only = bool(config.get(self._internal_ip_key, False))
        if internal_only and egress == "public-internet":
            raise ValueError(f"internal-only eyvan-native {kind} capacity cannot use bootstrap_egress=public-internet")
        endpoint_mode = self._configure_native_worker_public_ingress(record, config, has_public_ip=not internal_only)
        wheelhouse = None
        if egress == "private-google-access":
            if not package.startswith("gs://"):
                raise ValueError(
                    f"private-google-access {self._bootstrap_label} bootstrap requires "
                    "EYVAN_NATIVE_WORKER_PACKAGE to be a verified gs:// wheel"
                )
            wheelhouse = _need_str(
                self.native_worker_wheelhouse,
                f"private-google-access eyvan-native {kind} capacity requires EYVAN_NATIVE_WORKER_WHEELHOUSE "
                "with every worker dependency wheel",
            )
            if not wheelhouse.startswith("gs://"):
                raise ValueError("EYVAN_NATIVE_WORKER_WHEELHOUSE must be a gs:// zip archive")
        scopes = list(config["scopes"])
        if (cp := "https://www.googleapis.com/auth/cloud-platform") not in scopes:
            scopes.append(cp)
        config["scopes"] = scopes
        if self.native_worker_artifact_bucket is not None:
            self.native_worker_artifact_access.ensure(
                project=project,
                artifact_bucket=self.native_worker_artifact_bucket,
                reader_service_account=service_account,
            )
        if (
            worker_token := derive_native_worker_token(root_secret, uid, provider_generation=record.provider_generation)
        ) is None:
            raise ValueError(f"eyvan-native {kind} capacity requires EYVAN_NATIVE_WORKER_ROOT_SECRET")
        secret_res = self.native_worker_secrets.ensure(
            project=project, management_uid=uid, value=worker_token, reader_service_account=service_account
        )
        config["startup_script"] = build_native_worker_startup_script(
            package=package,
            package_sha256=self.native_worker_package_sha256,
            package_generation=self.native_worker_package_generation,
            port=self.native_worker_port,
            state_dir=self.native_worker_state_dir,
            worker_secret_resource=secret_res,
            wheelhouse=wheelhouse,
            wheelhouse_sha256=self.native_worker_wheelhouse_sha256,
            wheelhouse_generation=self.native_worker_wheelhouse_generation,
            before_start=before_start,
            runtime_setup=runtime_setup,
            runtime_env=runtime_env,
            runtime_container=runtime_container,
            container_artifact_mounts=container_artifact_mounts,
            runtime_python=runtime_python,
        )
        record.metadata.update(
            {
                "native_worker_port": self.native_worker_port,
                "execution_backend": self.execution_backend,
                "native_worker_secret_id": secret_res.rsplit("/versions/", 1)[0],
            }
        )
        return endpoint_mode

    _configure_native_tpu_worker = _configure_native_worker

    @staticmethod
    def _resource_id(cell_id: str, provider_generation: int) -> str:
        return f"{cell_id}-r{provider_generation}"

    def drain(self, cell_id: str, context: MutationContext) -> CellObservation:
        with self._cell_mutation(cell_id), self._mutation_lock, self.state.exclusive():
            self._check_pending_tombstone(cell_id)

            def mutate(record: FleetCellRecord) -> None:
                accepted = self._accept_mutation(record, context)
                self._check_provider_operation(record)
                if not accepted:
                    return
                record.desired_state = "down"
                record.state = CapacityStatus.DRAINING
                self._stamp(record, context)

            try:
                record = self.state.drain_record(cell_id, context.generation, context.fencing_token, mutate)
            except StaleFenceError as exc:
                raise StaleMutationError(str(exc)) from exc
            return (
                status_observation(cell_id, CapacityStatus.DRAINING, context.generation)
                if record is None
                else self._observation(record)
            )

    def release(self, cell_id: str, context: MutationContext) -> CellObservation:
        with self._cell_mutation(cell_id):
            result = self._release_claimed(cell_id, context)
        if self.state.get(cell_id) is None:
            _forget_cell_mutation_lock(self.state.backend.mutation_scope, cell_id)
        return result

    def _release_claimed(self, cell_id: str, context: MutationContext) -> CellObservation:
        released_project = None
        metadata: JsonObject = {}
        with self._provider_op_scope(cell_id) as claim_taken:
            record = self._claim_for_release(cell_id, context, claim_taken)
            if isinstance(record, CellObservation):
                if record.state is CapacityStatus.RELEASED:
                    self._retry_pending_create_cleanup(cell_id, context)
                return record
            if record is not None:
                if _PENDING_CREATE in record.metadata:
                    self._resolve_pending_create(record, context, release=True)
                    self._delete_previous_capacity(record)
                else:
                    self._delete_owned_capacity(record)
                self._release_auxiliary_resources(record)
                if isinstance(record.project, str) and (uid := _management_uid(record)):
                    released_project = record.project
                    metadata["management_uid"] = uid
            result = self._tombstone_after_release(
                cell_id,
                context,
                claimed=record is not None,
                extra_metadata=metadata or None,
            )
        if released_project is not None:
            self._sweep_orphaned_native_worker_secrets(released_project)
        return result

    def _require_visible_create(self, resource_id: str, project: str, zone: str, uid: str) -> None:
        # A recorded name alone cannot establish that the lost create landed.
        lookup = getattr(self.provider, "describe_qr" if self.capacity_kind == "tpu" else "describe", None)
        found = lookup(resource_id, project=project, zone=zone) if callable(lookup) else None
        if self.capacity_kind == "tpu" and isinstance(found, QueuedResource) and found.qr_id == resource_id:
            if GcloudTpuProvider._has_ownership_labels(found, management_uid=uid):
                return
        if self.capacity_kind == "compute" and isinstance(found, ComputeInstance) and found.name == resource_id:
            if is_json_object(labels := found.raw.get("labels")) and labels.get("eyvan-uid") == uid:
                return
        raise CapacityProviderError(
            f"GCP create for {resource_id!r} is unresolved; waiting for the owned resource to become visible",
            code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE,
        )

    def _delete_pending_create(self, resource_id: str, project: str, zone: str, uid: str) -> None:
        try:
            acknowledged = self.provider.delete(resource_id, project=project, zone=zone, management_uid=uid)
        except CapacityProviderError as exc:
            if not isinstance(exc.__cause__, TimeoutExpired):
                raise
            raise CapacityProviderError(exc.diagnostic, code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE) from exc
        if acknowledged is not True:
            raise CapacityProviderError(
                f"GCP delete for {resource_id!r} was not acknowledged; create remains unresolved",
                code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE,
            )

    def _resolve_pending_create(
        self, record: FleetCellRecord, context: MutationContext, *, release: bool = False
    ) -> None:
        if _PENDING_CREATE not in record.metadata:
            return
        uid = _management_uid(record)
        if not (
            record.project
            and record.zone
            and record.qr_id
            and uid
            and record.metadata.get("capacity_kind") == self.capacity_kind
        ):
            raise StaleMutationError(f"invalid GCP cleanup identity for {record.name!r}")
        self._require_visible_create(record.qr_id, record.project, record.zone, uid)
        if release:
            # Recheck the fence after lookup without clearing the durable marker.
            self._set_create_pending(record, context, pending=True)
            self._delete_pending_create(record.qr_id, record.project, record.zone, uid)
        self._set_create_pending(record, context, pending=False)

    def _check_pending_tombstone(self, cell_id: str) -> None:
        # Older agents stored an unresolved cleanup on the tombstone. Only
        # an exact replay can retire it, not a drain or a replacement apply.
        tomb = self.state.cell_tombstone(cell_id)
        if tomb is not None and _PENDING_CREATE in tomb:
            raise StaleMutationError(f"pending GCP cleanup for {cell_id!r} requires an exact replay")

    def _retry_pending_create_cleanup(self, cell_id: str, context: MutationContext) -> None:
        tomb = self.state.cell_tombstone(cell_id)
        if tomb is None or _PENDING_CREATE not in tomb:
            return
        cleanup = self._validate_tombstone_replay(
            cell_id,
            context,
            tomb,
            cleanup_key=_PENDING_CREATE,
            on_malformed=lambda field: StaleMutationError(f"invalid GCP release {field}"),
        )
        if not cleanup or tomb.get("capacity_kind") != self.capacity_kind or self.state.get(cell_id) is not None:
            raise StaleMutationError(f"GCP cleanup no longer owns cell {cell_id!r}")
        generation = cleanup.get("provider_generation")
        if not is_positive_int(generation):
            raise StaleMutationError(f"invalid GCP cleanup generation for {cell_id!r}")
        resource_id = self._resource_id(cell_id, generation)
        project, zone = _req_str(cleanup, "project"), _req_str(cleanup, "zone")
        uid = _req_str(tomb, "management_uid")
        self._require_visible_create(resource_id, project, zone, uid)
        if self.state.cell_tombstone(cell_id) != tomb or self.state.get(cell_id) is not None:
            raise StaleMutationError(f"GCP cleanup no longer owns cell {cell_id!r}")
        self._delete_pending_create(resource_id, project, zone, uid)
        self._tombstone_after_release(cell_id, context, claimed=False, extra_metadata={"management_uid": uid})

    def _claim_for_release(
        self, cell_id: str, context: MutationContext, claim_taken: dict[str, bool] | None = None
    ) -> FleetCellRecord | CellObservation | None:
        with self._mutation_lock, self.state.exclusive():
            owned: dict[str, FleetCellRecord] = {}

            def claim(record: FleetCellRecord) -> None:
                accepted = self._accept_mutation(record, context)
                self._claim_provider_operation(record)
                if claim_taken is not None:
                    claim_taken["claim"] = True
                if not (
                    not accepted
                    and record.state is CapacityStatus.DELETING
                    and record.generation == context.generation
                    and record.fencing_token == context.fencing_token
                ):
                    record.desired_state = "down"
                    record.state = CapacityStatus.DELETING
                    self._stamp(record, context)
                owned["record"] = record

            tomb = self.state.cell_tombstone(cell_id)
            if tomb is not None and _PENDING_CREATE in tomb:
                if self.state.get(cell_id) is not None or tomb.get("generation") != context.generation:
                    raise StaleMutationError(f"pending GCP cleanup for {cell_id!r} requires an exact replay")
            try:
                self.state.mutate_record(cell_id, claim, generation=context.generation)
            except FleetCellNotRegisteredError:
                pass
            except StaleFenceError as exc:
                tomb = self.state.cell_tombstone(cell_id)
                if (
                    self.state.get(cell_id) is None
                    and tomb is not None
                    and int(tomb["generation"]) == context.generation
                    and tomb.get("fencing_token") == context.fencing_token
                ):
                    return status_observation(cell_id, CapacityStatus.RELEASED, context.generation)
                raise StaleMutationError(str(exc)) from exc
            record = owned.get("record")
            if record is None and self.state.get(cell_id) is not None:
                raise StaleMutationError(f"cell {cell_id!r} changed ownership during release")
            return record

    def _tombstone_after_release(
        self,
        cell_id: str,
        context: MutationContext,
        *,
        claimed: bool,
        extra_metadata: tp.Mapping[str, JsonValue] | None = None,
    ) -> CellObservation:
        with self._mutation_lock, self.state.exclusive():
            if not claimed and self.state.get(cell_id) is not None:
                raise StaleMutationError(f"cell {cell_id!r} changed ownership during release")
            try:
                removed = self.state.tombstone_record(
                    cell_id,
                    context.generation,
                    context.fencing_token,
                    lambda cur: cur.generation == context.generation and cur.fencing_token == context.fencing_token,
                    metadata=extra_metadata,
                )
            except StaleFenceError as exc:
                raise StaleMutationError(str(exc)) from exc
            if not removed:
                raise StaleMutationError(f"cell {cell_id!r} changed ownership during release")
            return status_observation(cell_id, CapacityStatus.RELEASED, context.generation)

    def _release_auxiliary_resources(self, record: FleetCellRecord) -> None:
        if self.execution_backend != "eyvan-native" or not record.project:
            return
        uid = _need_str(
            _management_uid(record), f"{self._bootstrap_label} cleanup requires an Eyvan management UID", strip=False
        )
        self.native_worker_secrets.delete(project=record.project, management_uid=uid)
        tag = getattr(self.native_worker_public_ingress, "network_tag", None)
        if not isinstance(tag, str) or not tag:
            return
        from eyvan.capacity.providers.gcp.native_worker_ingress import (
            list_managed_ingress_rules,
            release_managed_ingress_rule,
        )

        try:
            for rule in list_managed_ingress_rules(project=record.project):
                if rule.network_tag == tag and not self._native_cell_remains_for_network(record, rule.network):
                    release_managed_ingress_rule(project=record.project, rule_name=rule.name)
        except (CapacityProviderError, OSError, ValueError):
            return

    def _sweep_orphaned_native_worker_secrets(self, project: str) -> None:
        if not project or not callable(sweep := getattr(self.native_worker_secrets, "list_managed", None)):
            return
        try:
            doc, _ = self.state.backend.read()
        except (CapacityProviderError, OSError, ValueError):
            return
        tombstones = doc.get("cell_tombstones")
        cells = doc.get("cells")
        if not isinstance(tombstones, dict) or not isinstance(cells, dict):
            return

        def uid_of(val: object) -> str | None:
            if not isinstance(val, dict):
                return None
            uid = (
                val["metadata"].get("management_uid")
                if isinstance(val.get("metadata"), dict)
                else val.get("management_uid")
            )
            return uid if isinstance(uid, str) and uid else None

        live = {u for v in cells.values() if (u := uid_of(v))}
        if not (candidates := {u for v in tombstones.values() if (u := uid_of(v)) and u not in live}):
            return
        try:
            for uid, _ in sweep(project=project):
                if uid in candidates:
                    self.native_worker_secrets.delete(project=project, management_uid=uid)
        except (CapacityProviderError, OSError):
            return

    def _native_cell_remains_for_network(self, released: FleetCellRecord, network: FirewallNetworkReference) -> bool:
        from eyvan.capacity.providers.gcp.native_worker_ingress import FirewallNetworkReference
        from eyvan.capacity.providers.gcp.tpu_nodes import OPTION_ENDPOINT_MODE, OPTION_SSH_ENTRY

        try:
            for other in self.state.load().values():
                if other.name == released.name or other.project != released.project:
                    continue
                kind = other.metadata.get("capacity_kind")
                if kind == "attach":
                    if other.metadata.get(OPTION_ENDPOINT_MODE) == "public" and not other.metadata.get(OPTION_SSH_ENTRY):
                        return True
                    continue
                if other.metadata.get("execution_backend") != "eyvan-native" or other.state in (
                    CapacityStatus.DELETING,
                    CapacityStatus.RELEASED,
                ):
                    continue
                cfg_key = (
                    "compute_config"
                    if kind == "compute" or (kind is None and "compute_config" in other.metadata)
                    else ("tpu_config" if kind in (None, "tpu") else None)
                )
                if cfg_key is None or not isinstance(cfg := other.metadata.get(cfg_key), dict):
                    return True
                if (net := cfg.get("network")) is not None and not isinstance(net, str):
                    return True
                if (
                    FirewallNetworkReference.from_config(capacity_project=other.project, network=net).canonical_name
                    == network.canonical_name
                ):
                    return True
        except (CapacityProviderError, OSError, ValueError):
            return True
        return False


class GcpComputeCapacityDriver(GcpTpuCapacityDriver):
    """Reconcile CPU, GPU, and integrated TPU Compute instances behind Eyvan fences."""

    provider_name = "gcp-compute"
    capacity_kind = "compute"
    accelerator_types = ("cpu", "gpu", "tpu")
    capacity_classes = ("spot", "on-demand", "reserved")
    _capacity_backends = ("gcp", "gcp-compute", "compute")
    _config_key = "compute_config"
    _internal_ip_key = "internal_ip_only"
    _kind_label = "Compute"
    _bootstrap_label = "native worker"
    _default_provider_factory = GcloudComputeProvider

    @staticmethod
    def _normalize_persisted_config(raw: tp.Mapping[str, JsonValue]) -> tp.Any:
        return normalize_compute_config(raw)

    def _extract_normalized_config(self, desired: NormalizedCapacityRequest) -> tp.Any:
        return desired.compute_config

    def _normalize_desired(self, desired: tp.Mapping[str, JsonValue]) -> NormalizedCapacityRequest:
        runtime = _native_runtime(desired.get("runtime"))
        doc = dict(desired)
        if runtime.vm_image is not None:
            nested = [n for n in ("provider_config", "provider_options") if doc.get(n) is not None]
            if len(nested) > 1:
                raise ValueError("set only one of provider_config or provider_options")
            opt_name = nested[0] if nested else "provider_options"
            if not is_json_object(raw_opts := doc.get(opt_name) or {}):
                raise ValueError("Compute provider options must be a mapping")
            options: JsonObject = dict(raw_opts)
            if (cfg_img := options.get("image")) is not None and cfg_img != runtime.vm_image:
                raise ValueError("runtime.vm_image conflicts with Compute provider option 'image'")
            if cfg_img is None and any(k in options for k in ("image_family", "image_project")):
                raise ValueError("runtime.vm_image conflicts with Compute image_family or image_project")
            options["image"] = runtime.vm_image
            doc[opt_name] = options
        config = normalize_compute_config(doc)
        if not isinstance(raw_class := desired.get("capacity_class", "on-demand"), str):
            raise ValueError("capacity field 'capacity_class' must be a string")
        capacity_class = raw_class.replace("_", "-")
        if capacity_class == "reserved" and config["reservation"] is None:
            raise ValueError("reserved Compute capacity requires provider option 'reservation'")
        accel = config["gpu_type"] or desired.get("accelerator_type") or config["tpu_type"]
        if accel is not None and not isinstance(accel, str):
            raise ValueError("capacity field 'accelerator_type' must be a string when set")
        doc["capacity_class"] = capacity_class
        doc["accelerator_type"] = accel or config["machine_type"]
        self._validate_normalized_document(doc, runtime)
        return NormalizedCapacityRequest(document=doc, runtime=runtime, compute_config=config)

    @staticmethod
    def _resource_id(cell_id: str, provider_generation: int) -> str:
        return compute_instance_name(cell_id, provider_generation)


class GcpCapacityDriver:
    """Route a mixed GCP fleet to TPU, Compute, or Attach capacity per desired cell."""

    _MODE_ALIASES: tp.ClassVar[dict[str, str]] = {
        "gcp": "auto",
        "auto": "auto",
        "gcp-tpu": "tpu",
        "tpu": "tpu",
        "gcp-compute": "compute",
        "compute": "compute",
        "gcp-attach": "attach",
        "attach": "attach",
    }

    def __init__(
        self,
        state: FleetStateStore | None = None,
        *,
        tpu_provider: CapacityProvider | None = None,
        compute_provider: CapacityProvider | None = None,
        execution_backend: str | None = None,
        mode: str = "auto",
        attach_api: tp.Any = None,
        **native_worker_kwargs: tp.Any,
    ) -> None:
        from eyvan.capacity.drivers.gcp_attach import GcpAttachCapacityDriver

        settings = EyvanSettings.from_env()
        self.state = state or FleetStateStore.from_uri(settings.fleet_state_uri)
        if (norm := mode.strip().lower().replace("_", "-")) not in self._MODE_ALIASES:
            choices = ", ".join(sorted(n for n in self._MODE_ALIASES if n.startswith("gcp")))
            raise ValueError(f"unknown GCP capacity mode {mode!r}; available modes: {choices}")
        self.mode = self._MODE_ALIASES[norm]
        common = {"execution_backend": execution_backend or settings.execution_backend, **native_worker_kwargs}
        self.tpu = GcpTpuCapacityDriver(self.state, provider=tpu_provider, **common)
        self.compute = GcpComputeCapacityDriver(self.state, provider=compute_provider, **common)
        nw_port = native_worker_kwargs.get("native_worker_port")
        self.attach = GcpAttachCapacityDriver(
            self.state,
            api=attach_api,
            native_worker_port=settings.native_worker_port if nw_port is None else nw_port,
            native_worker_public_ingress=native_worker_kwargs.get("native_worker_public_ingress"),
        )
        self.execution_backend = self.attach.execution_backend if self.mode == "attach" else self.tpu.execution_backend
        self.supports_exec = self.tpu.supports_exec

    def capabilities(self) -> CellCapabilities:
        if self.mode != "auto":
            return self._driver(self.mode).capabilities()
        native = self.execution_backend in {"native-local", "eyvan-native"}
        return CellCapabilities(
            provider="gcp",
            executor=self.execution_backend,
            accelerator_types=("cpu", "gpu", "tpu"),
            capacity_classes=("spot", "on-demand", "reserved", "guaranteed"),
            capacity_backends=("gcp", "gcp-tpu", "gcp-compute", "gcp-attach", "tpu", "compute"),
            supports_callables=True,
            max_gang_replicas=1 if native else None,
            supports_exec=self.supports_exec,
            resource_enforcement="none" if native else "backend",
        )

    def _desired_kind(self, desired: tp.Mapping[str, JsonValue]) -> str:
        requested = (_opt_str(desired, "capacity_backend") or "gcp").strip().lower().replace("_", "-")
        if (mapped := self._MODE_ALIASES.get(requested)) in {"tpu", "compute", "attach"}:
            selected = mapped
        elif requested != "gcp":
            raise ValueError(f"GCP driver cannot satisfy capacity backend {requested!r}")
        else:
            kind_val = desired.get("capacity_kind") or desired.get("kind")
            if kind_val is not None and not isinstance(kind_val, str):
                raise ValueError("capacity field 'capacity_kind' must be a string when set")
            req_kind = (kind_val or "").strip().lower()
            if req_kind in {"cpu", "gpu", "compute"}:
                selected = "compute"
            elif req_kind == "tpu":
                selected = "tpu"
            else:
                options = nested_options(desired)
                accel = (_opt_str(desired, "accelerator_type") or "").lower()
                selected = (
                    "compute"
                    if accel in {"cpu", "gpu"}
                    or accel.startswith("nvidia-")
                    or any(k in desired or k in options for k in _COMPUTE_DESIRED_KEYS)
                    else "tpu"
                )
        if self.mode != "auto" and selected != self.mode:
            raise ValueError(f"gcp-{self.mode} agent cannot satisfy {selected!r} capacity")
        return selected

    def _record_kind(self, cell_id: str) -> str:
        if self.mode != "auto":
            return self.mode
        if (record := self.state.get(cell_id)) is None:
            tomb = self.state.cell_tombstone(cell_id)
            kind = tomb.get("capacity_kind") if tomb is not None else None
            return str(kind) if kind in ("attach", "compute") else "tpu"
        if (kind := record.metadata.get("capacity_kind")) in {"tpu", "compute", "attach"}:
            return str(kind)
        if isinstance(backend := record.metadata.get("capacity_backend"), str) and backend.strip():
            if (mapped := self._MODE_ALIASES.get(backend.strip().lower().replace("_", "-"))) in {
                "tpu",
                "compute",
                "attach",
            }:
                return mapped
        return "compute" if "compute_config" in record.metadata else "tpu"

    def _driver(self, kind: str) -> tp.Any:
        return self.attach if kind == "attach" else (self.compute if kind == "compute" else self.tpu)

    def observe(self, cell_id: str) -> CellObservation:
        return self._driver(self._record_kind(cell_id)).observe(cell_id)

    def reconcile(self, cell_id: str, context: MutationContext) -> CellObservation:
        return self._driver(self._record_kind(cell_id)).reconcile(cell_id, context)

    def apply_capacity(
        self, cell_id: str, desired: tp.Mapping[str, JsonValue], context: MutationContext
    ) -> CellObservation:
        return self._driver(self._desired_kind(desired)).apply_capacity(cell_id, desired, context)

    def drain(self, cell_id: str, context: MutationContext) -> CellObservation:
        return self._driver(self._record_kind(cell_id)).drain(cell_id, context)

    def release(self, cell_id: str, context: MutationContext) -> CellObservation:
        return self._driver(self._record_kind(cell_id)).release(cell_id, context)

    def ensure_cell_public_ingress_ports(self, cell_id: str, ports: tp.Sequence[int]) -> tuple[int, ...]:
        return self._driver(self._record_kind(cell_id)).ensure_cell_public_ingress_ports(cell_id, ports)


__all__ = ("GcpCapacityDriver", "GcpComputeCapacityDriver", "GcpTpuCapacityDriver")
