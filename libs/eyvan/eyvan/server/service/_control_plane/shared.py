# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared imports, constants, and transactional primitives for control-plane subsystems."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import secrets
import typing as tp
import uuid
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime, timedelta

from pydantic import BaseModel, ValidationError

from eyvan._internal.identifiers import stable_id
from eyvan._internal.json_types import JsonObject, JsonValue, model_json
from eyvan.artifacts.managed import (
    CONTENT_ADDRESSED_KINDS,
    MAX_MANAGED_ARTIFACT_INVENTORY_PAGE_SIZE,
    InvalidManagedArtifactURI,
    ManagedArtifactConflictError,
    ManagedArtifactDeleteInconclusiveError,
    ManagedArtifactDeleteStatus,
    ManagedArtifactInventoryError,
    ManagedArtifactInventoryStore,
    ManagedArtifactKind,
    ManagedArtifactObjectMetadata,
    ManagedArtifactOperationInconclusiveError,
    ManagedArtifactRef,
    ManagedArtifactVersionedStore,
    ManagedArtifactVersionMismatchError,
    ManagedArtifactWriteInconclusiveError,
    is_managed_uri,
    parse_managed_uri,
)
from eyvan.artifacts.managed import result_uri as managed_result_uri
from eyvan.capacity.drivers.base import backend_capabilities, providers_hosting_multi_worker_cells
from eyvan.capacity.planning import (
    POOL_ALTERNATE_TEMPLATES_LABEL,
    POOL_ALTERNATES_LABEL,
    POOL_LABEL,
    POOL_TEMPLATE_LABEL,
    candidate_pool_templates,
    candidate_zone_report,
    cell_matches_template,
    cell_provides_pool_supply,
)
from eyvan.capacity.providers.gcp.tpu_types import parse_tpu_accelerator_type
from eyvan.domain import costing
from eyvan.domain.availability import p95_latency
from eyvan.domain.carbon import CarbonSource, CarbonUnavailable, NoCarbonSource, fresh_reading
from eyvan.domain.models import PlacementMode, SchedulingResult
from eyvan.domain.spend import spend_of
from eyvan.records import (
    BILLABLE_CELL_STATES,
    CALLABLE_SIGNING_KEY_ENV,
    DEFAULT_MAX_RETRIES,
    MAX_GCP_TPU_MULTISLICE_WORKERS,
    REMOTE_CALLABLE_SIGNATURE_ERROR,
    REMOTE_CALLABLE_SIGNING_KEY_ERROR,
    WORKER_COUNT_LABEL,
    ArtifactCollection,
    ArtifactHold,
    ArtifactInventoryEntry,
    ArtifactInventoryReport,
    ArtifactInventoryStatus,
    ArtifactReferenceRecord,
    ArtifactUsage,
    AuditEvent,
    AutoscaleBlockReason,
    BudgetRecord,
    BudgetStatus,
    CallableExecution,
    CandidateZone,
    CapacityClass,
    CapacityPoolRecord,
    CarbonReport,
    CellBillingAccrual,
    CellBillingReport,
    CellRecord,
    CellRejection,
    CellState,
    CommandExecution,
    CoordinationKind,
    EffectiveQuota,
    ExpansionAdmissionRecord,
    ExpansionAdmissionState,
    ExpansionMode,
    FederatedBudgetStatus,
    GcpQueueAdmissionDenialTarget,
    IdempotencyRecord,
    LaunchLatencyReport,
    LeaseRecord,
    LeaseState,
    ManagedArtifactRecord,
    ManagedArtifactState,
    OrganizationRecord,
    OutboxRecord,
    OutboxState,
    Permission,
    PolicyRecord,
    PoolEstimate,
    PoolLaunchLatency,
    PoolWarmth,
    Principal,
    PriorityBand,
    ProjectRecord,
    ProjectUsageReport,
    QueueTrend,
    QueueTrendPoint,
    QuotaRecord,
    RegionCarbon,
    ResourceGang,
    ResourceHours,
    ResourceLimits,
    Role,
    RoleGrant,
    RoleGrantRecord,
    ScopeQuota,
    ServiceDecisionKind,
    ServiceDecisionRecord,
    ServiceObservation,
    ServiceReplicaHealthState,
    SubjectUsageRecord,
    UserProgressReport,
    WarmthReport,
    WebhookRecord,
    WorkerResourceScope,
    WorkloadDefinition,
    WorkloadDispatchReservation,
    WorkloadEstimate,
    WorkloadExplanation,
    WorkloadRecord,
    WorkloadSpendRecord,
    WorkloadState,
    WorkspaceRef,
    artifact_reference_id,
    expansion_admission_id,
    resource_quantities,
    utcnow,
    validate_capacity_pool_quota_groups,
)
from eyvan.secrets import matching_secret_reference_root
from eyvan.server.persistence.base import ReadOnlyQueryResult, Repository, RepositorySession
from eyvan.server.service.authz import Authorizer
from eyvan.server.service.batch import (
    DEFAULT_MAX_FAN_OUT,
    BatchRequest,
    child_idempotency_key,
    expand,
    task_index,
)
from eyvan.server.service.callable_trust import CallableProjectTrustPolicy
from eyvan.server.service.dag import DagNode
from eyvan.server.service.dag import validate as dag_validate
from eyvan.server.service.errors import (
    AuthorizationError,
    CapacityClassUnavailableError,
    ConflictError,
    InputError,
    NoMatchingCapacityPoolError,
    NotFoundError,
    UnavailableError,
)
from eyvan.server.service.expansion import (
    AdmissionPlan,
    ExpansionLimits,
    plan_expansion,
    quota_headroom_children,
)
from eyvan.server.service.federation import (
    BudgetGrantRecord,
    GrantState,
    PlanePeerRecord,
    QuotaGrantRecord,
    exceeds_quota_headroom,
    federated_spend,
    issuable_amount,
    outstanding_total,
    quota_headroom,
)
from eyvan.server.service.groups import MAX_GROUP_MEMBERS, GroupRole
from eyvan.server.service.groups import member_names as group_member_names
from eyvan.server.service.groups import validate as group_validate
from eyvan.server.service.locality import build_index as locality_index
from eyvan.server.service.locality import preferred_cells_for
from eyvan.server.service.pricing_resolver import accelerator_unit_price
from eyvan.server.service.scheduling import SchedulingService
from eyvan.server.service.services import (
    CHILD_REVISION,
    ServicePolicy,
    replica_health_state,
    scaled_service_metadata,
    service_metadata,
    service_policy,
)
from eyvan.server.service.state import (
    ACTIVE_LEASE_STATES,
    TERMINAL_WORKLOAD_STATES,
    InvalidTransition,
    ensure_lease_transition,
    ensure_workload_transition,
)
from eyvan.server.service.subjobs import (
    MAX_JOB_TREE_DEPTH,
    MAX_LIVE_CHILDREN,
    JobTreeTooDeepError,
    JobTreeTooWideError,
    collect_descendants,
    parent_depth,
    validate_parent,
)
from eyvan.server.service.webhooks import validate_target as validate_webhook_target
from eyvan.worker.runtime.node_health import HostFaultProof, parse_host_fault_marker

logger = logging.getLogger("eyvan.server.service.control_plane")

_QUERY_AUDIT_STATEMENT_LIMIT = 4000
_POOL_LABEL = "eyvan_pool"
_EXPLAIN_MAX_CELLS = 32
_QUEUE_TREND_MAX_EVENTS = 5_000
QUEUE_TREND_MAX_BUCKETS = 48
QUEUE_TREND_MIN_WINDOW_S = 60.0
QUEUE_TREND_MAX_WINDOW_S = 31 * 86_400.0
DEFAULT_ARTIFACT_GRACE_PERIOD_S = 86_400.0
DEFAULT_ARTIFACT_RECOVERY_GRACE_S = 900.0
STUCK_CANCEL_AFTER_S = 900.0
_MANAGED_RESULT_PREFIX = f"eyvan://{ManagedArtifactKind.RESULTS.value}/"

_CELL_LIFECYCLE_TOPIC_BY_STATE: tp.Final[dict[CellState, str]] = {
    CellState.DRAINING: "capacity.drain",
    CellState.DELETING: "capacity.release",
}
_LIVE_OUTBOX_STATES: tp.Final[frozenset[OutboxState]] = frozenset({OutboxState.PENDING, OutboxState.PROCESSING})
_ACTIVE_CAPACITY_APPLY_STATES: tp.Final[frozenset[OutboxState]] = frozenset(
    {OutboxState.PENDING, OutboxState.PROCESSING, OutboxState.FAILED}
)

_CELL_IDENTITY_FIELDS: tp.Final[tuple[str, ...]] = (
    "provider",
    "capacity_backend",
    "provider_project",
    "region",
    "zone",
    "accelerator_type",
    "capacity_class",
    "executor",
    "pool_id",
    "provider_options",
    "runtime",
)

_T = tp.TypeVar("_T")
_M = tp.TypeVar("_M", bound=BaseModel)
_E = tp.TypeVar("_E")


# ---------------------------------------------------------------------------
# Reusable transactional primitives shared across _control_plane/* subsystems
# ---------------------------------------------------------------------------


def read_view(repository: Repository) -> tp.AsyncContextManager[RepositorySession]:
    """Return a lock-free committed snapshot when the store offers one."""

    snapshot = getattr(repository, "snapshot", None)
    return snapshot() if snapshot is not None else repository.transaction()


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def build_audit_event(
    *,
    actor: str,
    entity_type: str,
    entity_id: str,
    action: str,
    org_id: str | None = None,
    project_id: str | None = None,
    previous_state: str | None = None,
    new_state: str | None = None,
    payload: JsonObject | None = None,
    timestamp: datetime | None = None,
    prefix: str = "evt",
) -> AuditEvent:
    """Build an ``AuditEvent`` with a fresh identifier."""

    kwargs: dict[str, tp.Any] = {
        "id": _new_id(prefix),
        "actor": actor,
        "org_id": org_id,
        "project_id": project_id,
        "entity_type": entity_type,
        "entity_id": entity_id,
        "action": action,
        "previous_state": previous_state,
        "new_state": new_state,
        "payload": payload or {},
    }
    if timestamp is not None:
        kwargs["timestamp"] = timestamp
    return AuditEvent(**kwargs)


def require_record(record: _T | None, label: str, record_id: str, *, verb: str = "was not found") -> _T:
    """Return ``record`` or raise ``NotFoundError`` with consistent wording."""

    if record is None:
        raise NotFoundError(f"{label} {record_id!r} {verb}")
    return record


def check_expected_cas(
    record: tp.Any,
    label: str,
    *,
    expected_generation: int | None = None,
    expected_version: int | None = None,
    expected_state: tp.Any = None,
    record_id: str | None = None,
) -> None:
    """Verify optimistic-CAS expectations on a persisted record."""

    ident = record_id if record_id is not None else getattr(record, "id", "")
    if expected_generation is not None and record.generation != expected_generation:
        raise ConflictError(
            f"{label} {ident!r} is generation {record.generation}, not expected generation {expected_generation}"
        )
    if expected_version is not None and record.latest_version != expected_version:
        raise ConflictError(
            f"{label} {ident!r} is at version {record.latest_version}, not expected version {expected_version}"
        )
    if expected_state is not None and record.state != expected_state:
        cur = getattr(record.state, "value", record.state)
        exp = getattr(expected_state, "value", expected_state)
        raise ConflictError(f"{label} {ident!r} is {cur}, not expected state {exp}")


def validate_state_transition(
    current: _E,
    target: _E,
    *,
    allowed: Mapping[_E, tp.AbstractSet[_E]],
    label: str,
) -> None:
    """Ensure ``current -> target`` is allowed, raising ``ConflictError`` otherwise."""

    if target not in allowed.get(current, ()):
        cur = getattr(current, "value", current)
        tgt = getattr(target, "value", target)
        raise ConflictError(f"{label} cannot transition from {cur} to {tgt}")


def coerce_model(
    model_cls: type[_M],
    raw: _M | Mapping[str, tp.Any] | None,
    *,
    label: str,
    default_factory: tp.Callable[[], _M] | None = None,
    error_formatter: tp.Callable[[Exception], str] | None = None,
) -> _M:
    """Coerce an optional mapping or model instance into ``model_cls``."""

    if raw is None:
        return default_factory() if default_factory is not None else model_cls()
    if isinstance(raw, model_cls):
        return raw
    try:
        return model_cls.model_validate(dict(raw))
    except (ValidationError, ValueError) as exc:
        detail = error_formatter(exc) if error_formatter is not None else str(exc)
        raise InputError(f"invalid {label}: {detail}") from exc


def coerce_enum(
    enum_cls: type[_E],
    raw: _E | str | None,
    *,
    label: str,
    default: _E | None = None,
) -> _E:
    """Coerce an enum value or case-insensitive string into ``enum_cls``."""

    if raw is None:
        if default is not None:
            return default
        raise InputError(f"{label} is required")
    if isinstance(raw, enum_cls):
        return raw
    try:
        return tp.cast(tp.Any, enum_cls)(str(raw).strip().lower())
    except ValueError as exc:
        allowed = ", ".join(item.value for item in tp.cast(tp.Any, enum_cls))
        raise InputError(f"invalid {label} {raw!r}; expected one of: {allowed}") from exc


def coerce_string_dict(raw: Mapping[str, tp.Any] | None, *, label: str) -> dict[str, str]:
    """Validate and copy a string-to-string mapping."""

    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise InputError(f"{label} must be a mapping of string keys to string values")
    out: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise InputError(f"{label} entries must be string key/value pairs")
        out[key] = value
    return out


async def run_idempotent_tx(
    service: tp.Any,
    *,
    scope: str,
    operation: str,
    idempotency_key: str,
    fingerprint_payload: BaseModel | Mapping[str, JsonValue],
    load_existing: tp.Callable[[RepositorySession, str], tp.Awaitable[_T | None]],
    apply_fn: tp.Callable[[RepositorySession, str], tp.Awaitable[tuple[_T, str]]],
    resource_type: str,
    missing_label: str | None = None,
) -> tuple[_T, bool]:
    """Run one idempotent mutation inside a transaction, replaying identical keys."""

    key = _validate_idempotency_key(idempotency_key)
    fingerprint = _fingerprint(fingerprint_payload)
    async with service.repository.transaction() as tx:
        existing = await service._idempotent_resource(tx, scope, operation, key, fingerprint)
        if existing is not None:
            stored = await load_existing(tx, existing.resource_id)
            if stored is None:
                raise ConflictError(f"idempotency record points to a missing {missing_label or resource_type}")
            return stored, True
        record, resource_id = await apply_fn(tx, fingerprint)
        await tx.put_idempotency(
            IdempotencyRecord(
                scope=scope,
                operation=operation,
                key=key,
                fingerprint=fingerprint,
                resource_type=resource_type,
                resource_id=resource_id,
            )
        )
        return record, False


# ---------------------------------------------------------------------------
# Existing shared domain/record utilities used by _control_plane/* subsystems
# ---------------------------------------------------------------------------


def _reserved_resource_hours(reserved: tp.Mapping[str, tp.Any]) -> ResourceHours:
    values = {name: float(quantity) for name, quantity in reserved.items()}
    known = {name: values.pop(name, 0.0) for name in ("cpu", "memory_gib", "gpu", "tpu")}
    return ResourceHours(**known, custom=values)


class WorkloadTransitionUpdates(tp.TypedDict, total=False):
    """Fields that may change alongside a workload state transition."""

    remote_id: str | None
    checkpoint_uri: str | None
    failure_reason: str | None
    preemption_id: str | None
    scheduling_reason: str | None
    autoscale_block_reason: AutoscaleBlockReason | None
    queue_admission_denial: GcpQueueAdmissionDenialTarget | None


def _fingerprint(value: BaseModel | tp.Mapping[str, JsonValue]) -> str:
    payload = model_json(value) if isinstance(value, BaseModel) else dict(value)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def _flex_start_refusal(pool: CapacityPoolRecord, *, estimated_duration_seconds: int, checkpointable: bool) -> str:
    if pool.max_hold_s is None or estimated_duration_seconds <= pool.max_hold_s or checkpointable:
        return ""
    return (
        f"this pool holds capacity for {pool.max_hold_s}s and the job estimates {estimated_duration_seconds}s; "
        "it would be stopped before finishing. Make it checkpointable so it resumes on the next grant, "
        "shorten the estimate, or use a pool that holds capacity until you release it"
    )


def _multislice_refusal(pool: CapacityPoolRecord) -> str:
    if pool.executor != "eyvan-native":
        return "it does not run the eyvan-native executor"
    builds_gangs = (
        backend_capabilities(pool.capacity_backend).multi_worker_cells
        if pool.capacity_backend
        else pool.provider in providers_hosting_multi_worker_cells()
    )
    if not builds_gangs:
        named = pool.capacity_backend or pool.provider
        return f"its {named} capacity backend allocates one machine per cell"
    if pool.allocatable.tpu <= 0 or pool.allocatable.gpu > 0:
        return "it provides no TPU resource"
    return ""


def _declares_a_price(unit_prices: tp.Mapping[str, float]) -> bool:
    return any(value > 0 for value in unit_prices.values())


def _on_demand_price(
    shape: str | None,
    pools: tp.Sequence[CapacityPoolRecord],
    supplied: float | None,
) -> tuple[float | None, str]:
    if supplied is not None:
        return supplied, "from --on-demand-price"
    if shape is None:
        return None, "this run's shape is not recorded"
    for pool in pools:
        if pool.accelerator_type != shape or pool.capacity_class is not CapacityClass.ON_DEMAND:
            continue
        for dimension in ("tpu", "gpu"):
            value = pool.unit_prices.get(dimension)
            if value is not None and value > 0:
                return float(value), f"declared by pool {pool.id}"
    return None, f"no on-demand pool for {shape} declares a price; pass --on-demand-price to compare"


def storage_scope(org_id: str, project_id: str) -> str:
    payload = json.dumps((org_id, project_id), ensure_ascii=True, separators=(",", ":")).encode()
    return f"scope_{hashlib.sha256(payload).hexdigest()}"


_scope = storage_scope


def _validate_idempotency_key(key: str) -> str:
    key = key.strip()
    if not key:
        raise InputError("Idempotency-Key must not be empty")
    if len(key) > 200:
        raise InputError("Idempotency-Key must be at most 200 characters")
    return key


def _resource_quantities(resources) -> dict[str, float]:
    return {
        "cpu": float(resources.cpu),
        "memory_gib": float(resources.memory_gib),
        "gpu": float(resources.gpu),
        "tpu": float(resources.tpu),
        **{name: float(value) for name, value in resources.custom.items()},
    }


def _dump_limits(limits: ResourceLimits) -> JsonObject:
    return {name: quantity for name, quantity in sorted(resource_quantities(limits).items()) if quantity}


def _capacity_apply_payload(cell: CellRecord) -> JsonObject:
    return {
        "cell_id": cell.id,
        "provider": cell.provider,
        "capacity_backend": cell.capacity_backend,
        "project": cell.provider_project,
        "region": cell.region,
        "zone": cell.zone,
        "accelerator_type": cell.accelerator_type,
        "capacity_class": cell.capacity_class.value,
        "executor": cell.executor,
        "agent_endpoint": cell.endpoint,
        "pool_id": cell.pool_id,
        "provider_options": cell.provider_options,
        "runtime": cell.runtime.model_dump(mode="json"),
    }


def _changed_cell_capacity_identity(existing: CellRecord, requested: CellRecord) -> tuple[str, ...]:
    return tuple(name for name in _CELL_IDENTITY_FIELDS if getattr(existing, name) != getattr(requested, name))


def _is_active_capacity_apply(command: OutboxRecord, cell: CellRecord) -> bool:
    return (
        command.topic == "capacity.apply"
        and command.aggregate_type == "cell"
        and command.aggregate_id == cell.id
        and command.generation == cell.generation
        and command.state in _ACTIVE_CAPACITY_APPLY_STATES
    )


def _host_fault_proof(cell: CellRecord, workload: WorkloadRecord) -> HostFaultProof | None:
    proof = parse_host_fault_marker(cell.unavailable_reason, cell.unavailable_detail)
    if proof is None or proof.workload_id != workload.id or proof.generation != workload.generation:
        return None
    return proof


def _decimal_sum(*values: float) -> float:
    return costing.total(*values)


def _is_finite_nonnegative_number(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value >= 0
    return isinstance(value, float) and math.isfinite(value) and value >= 0


def _artifact_record_update(
    record: ManagedArtifactRecord,
    updates: tp.Mapping[str, tp.Any],
) -> ManagedArtifactRecord:
    return ManagedArtifactRecord.model_validate({**record.model_dump(mode="python"), **updates})


def _explain_base(workload: WorkloadRecord) -> dict[str, tp.Any]:
    return {
        "workload_id": workload.id,
        "state": workload.state,
        "scheduling_reason": workload.scheduling_reason,
        "autoscale_block_reason": workload.autoscale_block_reason,
        "queue_admission_denial": workload.queue_admission_denial,
    }


def _explain_from_scheduling_result(workload: WorkloadRecord, result: SchedulingResult) -> WorkloadExplanation:
    base = _explain_base(workload)
    placement = next((c for c in result.placements if c.workload_id == workload.id), None)
    if placement is not None:
        return WorkloadExplanation(
            **base,
            placeable=True,
            placement_cell_id=placement.lease.cell_id,
            message="the scheduler would place this workload now",
        )
    preemption = next((c for c in result.preemptions if c.workload_id == workload.id), None)
    if preemption is not None:
        victims = ", ".join(sorted({victim.workload_id for victim in preemption.victims}))
        return WorkloadExplanation(
            **base,
            placeable=True,
            placement_cell_id=preemption.cell_id,
            message=f"the scheduler would place this workload by preempting: {victims}",
        )
    infeasibility = next((c for c in result.infeasibilities if c.workload_id == workload.id), None)
    if infeasibility is None:
        return WorkloadExplanation(
            **base,
            placeable=False,
            message="the scheduler did not consider this workload in the current pass",
        )
    rejected = sorted(infeasibility.cells, key=lambda cell: cell.cell_id)
    return WorkloadExplanation(
        **base,
        placeable=False,
        code=infeasibility.code,
        message=infeasibility.message,
        cells=tuple(
            CellRejection(cell_id=cell.cell_id, code=cell.code, message=cell.message)
            for cell in rejected[:_EXPLAIN_MAX_CELLS]
        ),
        considered_cell_count=len(rejected),
    )


def _pool_declaration(pool: CapacityPoolRecord) -> JsonObject:
    return tp.cast(
        "JsonObject",
        pool.model_copy(
            update={
                "generation": 1,
                "created_at": datetime.min,
                "updated_at": datetime.min,
                "initialized_at": None,
                "enabled": True,
            }
        ).model_dump(mode="json"),
    )


# Silence unused-import lints for symbols intentionally re-exported to sibling mixins.
_REEXPORTED_MODULES = (asyncio, replace, secrets, timedelta, tp)
_REEXPORTED_SYMBOLS = (
    ACTIVE_LEASE_STATES,
    BILLABLE_CELL_STATES,
    CALLABLE_SIGNING_KEY_ENV,
    CHILD_REVISION,
    CONTENT_ADDRESSED_KINDS,
    DEFAULT_MAX_FAN_OUT,
    DEFAULT_MAX_RETRIES,
    MAX_GCP_TPU_MULTISLICE_WORKERS,
    MAX_GROUP_MEMBERS,
    MAX_JOB_TREE_DEPTH,
    MAX_LIVE_CHILDREN,
    MAX_MANAGED_ARTIFACT_INVENTORY_PAGE_SIZE,
    POOL_ALTERNATES_LABEL,
    POOL_ALTERNATE_TEMPLATES_LABEL,
    POOL_LABEL,
    POOL_TEMPLATE_LABEL,
    REMOTE_CALLABLE_SIGNATURE_ERROR,
    REMOTE_CALLABLE_SIGNING_KEY_ERROR,
    TERMINAL_WORKLOAD_STATES,
    WORKER_COUNT_LABEL,
    AdmissionPlan,
    ArtifactCollection,
    ArtifactHold,
    ArtifactInventoryEntry,
    ArtifactInventoryReport,
    ArtifactInventoryStatus,
    ArtifactReferenceRecord,
    ArtifactUsage,
    AuthorizationError,
    Authorizer,
    BatchRequest,
    BudgetGrantRecord,
    BudgetRecord,
    BudgetStatus,
    CallableExecution,
    CallableProjectTrustPolicy,
    CandidateZone,
    CapacityClassUnavailableError,
    CarbonReport,
    CarbonSource,
    CarbonUnavailable,
    CellBillingAccrual,
    CellBillingReport,
    CommandExecution,
    CoordinationKind,
    DagNode,
    EffectiveQuota,
    ExpansionAdmissionRecord,
    ExpansionAdmissionState,
    ExpansionLimits,
    ExpansionMode,
    FederatedBudgetStatus,
    GrantState,
    GroupRole,
    InvalidManagedArtifactURI,
    InvalidTransition,
    JobTreeTooDeepError,
    JobTreeTooWideError,
    LaunchLatencyReport,
    LeaseRecord,
    LeaseState,
    ManagedArtifactConflictError,
    ManagedArtifactDeleteInconclusiveError,
    ManagedArtifactDeleteStatus,
    ManagedArtifactInventoryError,
    ManagedArtifactInventoryStore,
    ManagedArtifactObjectMetadata,
    ManagedArtifactOperationInconclusiveError,
    ManagedArtifactRef,
    ManagedArtifactState,
    ManagedArtifactVersionMismatchError,
    ManagedArtifactVersionedStore,
    ManagedArtifactWriteInconclusiveError,
    NoCarbonSource,
    NoMatchingCapacityPoolError,
    OrganizationRecord,
    Permission,
    PlacementMode,
    PlanePeerRecord,
    PolicyRecord,
    PoolEstimate,
    PoolLaunchLatency,
    PoolWarmth,
    Principal,
    PriorityBand,
    ProjectRecord,
    ProjectUsageReport,
    QueueTrend,
    QueueTrendPoint,
    QuotaGrantRecord,
    QuotaRecord,
    ReadOnlyQueryResult,
    RegionCarbon,
    ResourceGang,
    Role,
    RoleGrant,
    RoleGrantRecord,
    SchedulingService,
    ScopeQuota,
    ServiceDecisionKind,
    ServiceDecisionRecord,
    ServiceObservation,
    ServicePolicy,
    ServiceReplicaHealthState,
    SubjectUsageRecord,
    UnavailableError,
    UserProgressReport,
    WarmthReport,
    WebhookRecord,
    WorkerResourceScope,
    WorkloadDefinition,
    WorkloadDispatchReservation,
    WorkloadEstimate,
    WorkloadSpendRecord,
    WorkloadState,
    WorkspaceRef,
    accelerator_unit_price,
    artifact_reference_id,
    candidate_pool_templates,
    candidate_zone_report,
    cell_matches_template,
    cell_provides_pool_supply,
    child_idempotency_key,
    collect_descendants,
    dag_validate,
    ensure_lease_transition,
    ensure_workload_transition,
    exceeds_quota_headroom,
    expand,
    expansion_admission_id,
    federated_spend,
    fresh_reading,
    group_member_names,
    group_validate,
    is_managed_uri,
    issuable_amount,
    locality_index,
    managed_result_uri,
    matching_secret_reference_root,
    outstanding_total,
    p95_latency,
    parent_depth,
    parse_managed_uri,
    parse_tpu_accelerator_type,
    plan_expansion,
    preferred_cells_for,
    quota_headroom,
    quota_headroom_children,
    replica_health_state,
    scaled_service_metadata,
    service_metadata,
    service_policy,
    spend_of,
    stable_id,
    task_index,
    utcnow,
    validate_capacity_pool_quota_groups,
    validate_parent,
    validate_webhook_target,
)
