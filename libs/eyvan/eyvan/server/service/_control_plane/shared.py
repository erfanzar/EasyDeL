# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared imports, constants, and transactional primitives for control-plane subsystems."""

# ruff: noqa: F401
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

from eyvan import records as rec
from eyvan._internal.identifiers import stable_id
from eyvan._internal.json_types import JsonObject, JsonValue, model_json
from eyvan.artifacts import managed as art
from eyvan.artifacts.managed import ManagedArtifactInventoryStore, ManagedArtifactVersionedStore
from eyvan.capacity import planning as cap_plan
from eyvan.capacity.drivers.base import backend_capabilities, providers_hosting_multi_worker_cells
from eyvan.capacity.providers.gcp.tpu_types import parse_tpu_accelerator_type
from eyvan.domain import costing
from eyvan.domain.availability import p95_latency
from eyvan.domain.carbon import CarbonSource, CarbonUnavailable, NoCarbonSource, fresh_reading
from eyvan.domain.models import PlacementMode, SchedulingResult
from eyvan.domain.spend import spend_of
from eyvan.records import (
    ArtifactCollection,
    AuditEvent,
    CellRecord,
    CellState,
    IdempotencyRecord,
    LeaseRecord,
    LeaseState,
    ManagedArtifactRecord,
    ManagedArtifactState,
    OutboxRecord,
    OutboxState,
    Permission,
    PolicyRecord,
    Principal,
    WorkloadDefinition,
    WorkloadRecord,
    WorkloadState,
    resource_quantities,
    utcnow,
)
from eyvan.secrets import matching_secret_reference_root
from eyvan.server.persistence.base import ReadOnlyQueryResult, Repository, RepositorySession
from eyvan.server.service import (
    batch as batch_svc,
)
from eyvan.server.service import (
    expansion as exp_svc,
)
from eyvan.server.service import (
    federation as fed,
)
from eyvan.server.service import (
    groups as groups_svc,
)
from eyvan.server.service import (
    services as svc_ops,
)
from eyvan.server.service import (
    subjobs as subjobs_svc,
)
from eyvan.server.service.authz import Authorizer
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
from eyvan.server.service.expansion import ExpansionLimits
from eyvan.server.service.locality import build_index as locality_index
from eyvan.server.service.locality import preferred_cells_for
from eyvan.server.service.pricing_resolver import accelerator_unit_price
from eyvan.server.service.scheduling import SchedulingService
from eyvan.server.service.services import service_policy
from eyvan.server.service.state import (
    ACTIVE_LEASE_STATES,
    TERMINAL_WORKLOAD_STATES,
    InvalidTransition,
    ensure_lease_transition,
    ensure_workload_transition,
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
_MANAGED_RESULT_PREFIX = f"eyvan://{art.ManagedArtifactKind.RESULTS.value}/"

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
    """Return a lock-free committed snapshot when the store defines one."""

    if hasattr(type(repository), "snapshot"):
        return repository.snapshot()
    return repository.transaction()


async def require_unreviewed_workload(tx: RepositorySession, workload: WorkloadRecord) -> None:
    """Fence generic mutations using deployment ownership, never caller-controlled spec metadata."""
    # Children outlive pruned replica history. Conversely, a replica link remains
    # authoritative even if the workload's parent link is absent or stale.
    coordinator_id = workload.parent_workload_id or workload.id
    if workload.coordination_kind is rec.CoordinationKind.SERVICE:
        coordinator_id = workload.id
    deployment = await tx.get_inference_deployment_by_coordinator_workload(coordinator_id)
    if deployment is None and (replica := await tx.get_inference_replica(workload.id)) is not None:
        deployment = await tx.get_inference_deployment(replica.deployment_id)
    if deployment is not None and deployment.reviewed_hourly_limit is not None:
        raise ConflictError("Use a dashboard lifecycle approval for this reviewed deployment")


def validate_secret_mounts_policy(secret_mounts: Mapping[str, str], policy: PolicyRecord | None) -> None:
    """Verify every declared secret reference matches the project policy's allowed roots."""
    if not secret_mounts:
        return
    allowed = () if policy is None else policy.allowed_secret_references
    for name, ref in sorted(secret_mounts.items()):
        if matching_secret_reference_root(ref, allowed) is None:
            raise AuthorizationError(
                f"secret reference {ref!r} for {name} is not permitted in this project; "
                "add a scheme-aware root to the project policy's allowed_secret_references"
            )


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
    extra = {"timestamp": timestamp} if timestamp is not None else {}
    return AuditEvent(
        id=_new_id(prefix),
        actor=actor,
        org_id=org_id,
        project_id=project_id,
        entity_type=entity_type,
        entity_id=entity_id,
        action=action,
        previous_state=previous_state,
        new_state=new_state,
        payload=payload or {},
        **extra,
    )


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


def _reserved_resource_hours(reserved: tp.Mapping[str, tp.Any]) -> rec.ResourceHours:
    values = {name: float(quantity) for name, quantity in reserved.items()}
    return rec.ResourceHours(
        **{name: values.pop(name, 0.0) for name in ("cpu", "memory_gib", "gpu", "tpu")}, custom=values
    )


def _fingerprint(value: BaseModel | tp.Mapping[str, JsonValue]) -> str:
    payload = model_json(value) if isinstance(value, BaseModel) else dict(value)
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    ).hexdigest()


def _flex_start_refusal(pool: rec.CapacityPoolRecord, *, estimated_duration_seconds: int, checkpointable: bool) -> str:
    if pool.max_hold_s is None or estimated_duration_seconds <= pool.max_hold_s or checkpointable:
        return ""
    return (
        f"this pool holds capacity for {pool.max_hold_s}s and the job estimates {estimated_duration_seconds}s; "
        "it would be stopped before finishing. Make it checkpointable so it resumes on the next grant, "
        "shorten the estimate, or use a pool that holds capacity until you release it"
    )


def _multislice_refusal(pool: rec.CapacityPoolRecord) -> str:
    if pool.executor != "eyvan-native":
        return "it does not run the eyvan-native executor"
    builds_gangs = (
        backend_capabilities(pool.capacity_backend).multi_worker_cells
        if pool.capacity_backend
        else pool.provider in providers_hosting_multi_worker_cells()
    )
    if not builds_gangs:
        return f"its {pool.capacity_backend or pool.provider} capacity backend allocates one machine per cell"
    return "it provides no TPU resource" if pool.allocatable.tpu <= 0 or pool.allocatable.gpu > 0 else ""


def _on_demand_price(
    shape: str | None, pools: tp.Sequence[rec.CapacityPoolRecord], supplied: float | None
) -> tuple[float | None, str]:
    if supplied is not None:
        return supplied, "from --on-demand-price"
    if shape is None:
        return None, "this run's shape is not recorded"
    for pool in pools:
        if pool.accelerator_type == shape and pool.capacity_class is rec.CapacityClass.ON_DEMAND:
            for dim in ("tpu", "gpu"):
                if (val := pool.unit_prices.get(dim)) is not None and val > 0:
                    return float(val), f"declared by pool {pool.id}"
    return None, f"no on-demand pool for {shape} declares a price; pass --on-demand-price to compare"


def storage_scope(org_id: str, project_id: str) -> str:
    payload = json.dumps((org_id, project_id), ensure_ascii=True, separators=(",", ":")).encode()
    return f"scope_{hashlib.sha256(payload).hexdigest()}"


_scope = storage_scope


def _validate_idempotency_key(key: str) -> str:
    if not (key := key.strip()):
        raise InputError("Idempotency-Key must not be empty")
    if len(key) > 200:
        raise InputError("Idempotency-Key must be at most 200 characters")
    return key


def _resource_quantities(resources) -> dict[str, float]:
    return {name: float(value) for name, value in resource_quantities(resources).items()}


def _dump_limits(limits: rec.ResourceLimits) -> JsonObject:
    return {name: qty for name, qty in sorted(resource_quantities(limits).items()) if qty}


def _capacity_apply_payload(cell: CellRecord) -> JsonObject:
    return {
        "cell_id": cell.id,
        "project": cell.provider_project,
        "capacity_class": cell.capacity_class.value,
        "agent_endpoint": cell.endpoint,
        "runtime": cell.runtime.model_dump(mode="json"),
        **{
            k: getattr(cell, k)
            for k in (
                "provider",
                "capacity_backend",
                "region",
                "zone",
                "accelerator_type",
                "executor",
                "pool_id",
                "provider_options",
            )
        },
    }


def _changed_cell_capacity_identity(existing: CellRecord, requested: CellRecord) -> tuple[str, ...]:
    return tuple(name for name in _CELL_IDENTITY_FIELDS if getattr(existing, name) != getattr(requested, name))


def _is_active_capacity_apply(command: OutboxRecord, cell: CellRecord) -> bool:
    return (command.topic, command.aggregate_type, command.aggregate_id, command.generation) == (
        "capacity.apply",
        "cell",
        cell.id,
        cell.generation,
    ) and command.state in _ACTIVE_CAPACITY_APPLY_STATES


def _host_fault_proof(cell: CellRecord, workload: WorkloadRecord) -> HostFaultProof | None:
    p = parse_host_fault_marker(cell.unavailable_reason, cell.unavailable_detail)
    return p if p is not None and (p.workload_id, p.generation) == (workload.id, workload.generation) else None


def _decimal_sum(*values: float) -> float:
    return costing.total(*values)


def _is_finite_nonnegative_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value >= 0


def _artifact_record_update(record: ManagedArtifactRecord, updates: tp.Mapping[str, tp.Any]) -> ManagedArtifactRecord:
    return ManagedArtifactRecord.model_validate({**record.model_dump(mode="python"), **updates})


def _explain_base(workload: WorkloadRecord) -> dict[str, tp.Any]:
    return {
        "workload_id": workload.id,
        **{
            k: getattr(workload, k)
            for k in ("state", "scheduling_reason", "autoscale_block_reason", "queue_admission_denial")
        },
    }


def _explain_from_scheduling_result(workload: WorkloadRecord, result: SchedulingResult) -> rec.WorkloadExplanation:
    base = _explain_base(workload)
    if (p := next((c for c in result.placements if c.workload_id == workload.id), None)) is not None:
        return rec.WorkloadExplanation(
            **base,
            placeable=True,
            placement_cell_id=p.lease.cell_id,
            message="the scheduler would place this workload now",
        )
    if (pr := next((c for c in result.preemptions if c.workload_id == workload.id), None)) is not None:
        victims = ", ".join(sorted({v.workload_id for v in pr.victims}))
        return rec.WorkloadExplanation(
            **base,
            placeable=True,
            placement_cell_id=pr.cell_id,
            message=f"the scheduler would place this workload by preempting: {victims}",
        )
    if (inf := next((c for c in result.infeasibilities if c.workload_id == workload.id), None)) is None:
        return rec.WorkloadExplanation(
            **base, placeable=False, message="the scheduler did not consider this workload in the current pass"
        )
    rejected = sorted(inf.cells, key=lambda cell: cell.cell_id)
    cells = tuple(
        rec.CellRejection(cell_id=c.cell_id, code=c.code, message=c.message) for c in rejected[:_EXPLAIN_MAX_CELLS]
    )
    return rec.WorkloadExplanation(
        **base, placeable=False, code=inf.code, message=inf.message, cells=cells, considered_cell_count=len(rejected)
    )


def _pool_declaration(pool: rec.CapacityPoolRecord) -> JsonObject:
    upd = {
        "generation": 1,
        "created_at": datetime.min,
        "updated_at": datetime.min,
        "initialized_at": None,
        "enabled": True,
    }
    return tp.cast("JsonObject", pool.model_copy(update=upd).model_dump(mode="json"))
