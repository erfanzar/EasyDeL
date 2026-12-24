# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Stable control-plane records shared by services and persistence adapters."""

from __future__ import annotations

import hashlib
import json
import re
import typing as tp
from datetime import datetime, timedelta
from pathlib import PurePosixPath
from typing import Annotated, ClassVar, Literal
from urllib.parse import urlsplit

from pydantic import (
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PrivateAttr,
    model_serializer,
    model_validator,
)
from pydantic import JsonValue as PydanticJsonValue

from eyvan._internal.compat import UTC, StrEnum
from eyvan._internal.correlation_ids import CORRELATION_ID_WIRE_PATTERN
from eyvan._internal.json_types import is_json_object
from eyvan.capacity import CapacityStatus
from eyvan.capacity.drivers.base import (
    CapacityProviderFailureCode,
    backend_capabilities,
    canonical_execution_backend,
    max_multi_worker_cell_width,
    providers_hosting_multi_worker_cells,
)
from eyvan.domain import costing
from eyvan.domain.models import InfeasibilityCode, PlacementMode, WorkerResourceScope
from eyvan.domain.reservations import ReservationStatus, ReservationWindow
from eyvan.identity.rotation import CredentialRotationState
from eyvan.worker.distributed_environment import (
    DISTRIBUTED_TOPOLOGY_ENVIRONMENT_NAMES,
    is_distributed_topology_environment_name,
    is_runtime_owned_environment_name,
    rank_checkpoint_uri,
)

JsonDocument: tp.TypeAlias = dict[str, PydanticJsonValue]
_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
_DOTTED = rf"{_IDENT}(?:\.{_IDENT})*"
_SAFE_FLEET_COMPONENT = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$")
_ENVIRONMENT_NAME = re.compile(rf"^{_IDENT}$")
_GCS_BUCKET_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$")
_OCI_IMAGE_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/@:+-]*")
_SETUP_SHA256 = re.compile(r"[0-9a-f]{64}")
_PYTHON_DOTTED_IDENTIFIER = re.compile(rf"^{_DOTTED}$")
_PYTHON_ENTRYPOINT = re.compile(rf"^{_DOTTED}:{_DOTTED}$")
_INFERENCE_SLUG = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
TEAM_SUBJECT_PATTERN = r"^[a-z0-9][a-z0-9._-]{0,63}$"
_EMAIL_PATTERN = r"^[^@\s]{1,64}@[^@\s]{1,190}\.[^@\s]{1,63}$"
ASSISTANT_MODEL_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:/@+\[\]-]{0,127}$"
CLAUDE_CODE_BASE_URL = "claude-code://local"
DEFAULT_MAX_RETRIES = 3
MAX_GCP_TPU_MULTISLICE_WORKERS = backend_capabilities("gcp-tpu").max_workers_per_cell
WORKER_COUNT_LABEL = "eyvan_worker_count"
POOL_ALTERNATES_LABEL = "eyvan_pool_alternates"
POOL_ALTERNATE_TEMPLATES_LABEL = "eyvan_pool_alternate_templates"
POOL_LABEL = "eyvan_pool"
POOL_TEMPLATE_LABEL = "eyvan_pool_template"
CALLABLE_SIGNING_KEY_ENV = "EYVAN_CALLABLE_SIGNING_KEY"
REMOTE_CALLABLE_SIGNATURE_ERROR = (
    "Eyvan remote callable signatures are not supported because no controller-managed verifier is available"
)
REMOTE_CALLABLE_SIGNING_KEY_ERROR = (
    "Eyvan remote callable signing keys are not supported because Eyvan never forwards caller secrets to workers. "
    "Remove signing_key or EYVAN_CALLABLE_SIGNING_KEY; controller-managed callable signing is not available yet."
)
ACQUISITION_EXHAUSTED_SCHEDULING_REASON = (
    "every zone this job accepts has failed to grant capacity five times running; "
    "choose another zone or shape, or wait for the provider to free some"
)
MAX_CONVERSATION_MESSAGES = 200
MAX_CONVERSATION_MESSAGE_CHARS = 32000
MAX_CONVERSATION_TRACE_ITEMS = 64
MAX_RESEARCH_JOBS = 64
MAX_RESEARCH_ROUNDS = 20
MAX_RESEARCH_NOTES = 200
MAX_RESEARCH_NOTE_CHARS = 2000
MAX_RESEARCH_GOAL_CHARS = 8000
MAX_RESEARCH_JOB_SPEC_BYTES = 64 * 1024
MAX_RESEARCH_WALL_SECONDS = 30 * 86_400
MAX_RESEARCH_LOSS_POINTS = 50
MAX_TPU_CHIPS_PER_REQUEST = 8
MAX_SETUP_SCRIPT_BYTES = 32 * 1024
MAX_SETUP_ARGS = 64
MAX_SETUP_ARG_LENGTH = 4096
MAX_ATTEMPT_RANK_COUNT = 4096
MAX_CREDENTIAL_NAME_LENGTH = 96
MAX_CELL_STAGE_ASSET_LENGTH = 512
ResearchPlanState: tp.TypeAlias = Literal[
    "proposed", "approved", "running", "stopping", "finished", "stopped", "failed", "over_budget"
]
RESEARCH_PLAN_TERMINAL_STATES: frozenset[str] = frozenset({"finished", "stopped", "failed", "over_budget"})
RESEARCH_PLAN_ACTIVE_STATES: frozenset[str] = frozenset({"approved", "running", "stopping"})
_RESERVED_RUNTIME_ENV = DISTRIBUTED_TOPOLOGY_ENVIRONMENT_NAMES | frozenset(
    "HOME LOGNAME PATH USER VIRTUAL_ENV XDG_CACHE_HOME "
    "EYVAN_WORKLOAD_ID EYVAN_ATTEMPT EYVAN_RESUME_CHECKPOINT_URI".split()
)
_PROTECTED_MOUNT_SOURCES = (PurePosixPath("/etc/eyvan-native"), PurePosixPath("/run/eyvan-native"))
_AUTO_MOUNT_TARGETS = ("/opt/eyvan-native/oci-callable-runner", "/opt/eyvan-native/multihost", "/var/lib/eyvan/workload")
_RESOURCE_FORBIDDEN_KEYS = frozenset({"cpu", "memory", "memory_gib", "gpu", "tpu"})
_CANONICAL_CAPACITY_CLASSES = frozenset({"reserved", "on_demand", "spot", "flex_start"})
_CANONICAL_EXECUTORS = frozenset({"eyvan-native", "native-local", "ray-jobs"})
_POOL_FINGERPRINT_FIELDS = frozenset(
    "provider capacity_backend provider_project region zone capacity accelerator_type capacity_class "
    "executor agent_endpoint provider_options runtime".split()
)
_FIELD_LABELS = {"org_id": "organization id", "project_id": "project id", "created_by": "creator id"}
_HOOK_TYPES: dict[str, tuple[type | tuple[type, ...], bool, str]] = {
    "str": (str, False, "a string"),
    "bool": (bool, False, "a boolean"),
    "int": (int, True, "an integer"),
    "float": ((int, float), True, "a number"),
}
_CFG_ATTRS = dict(
    p.split("=")
    for p in (
        "omit=_omit_if_none omit_false=_omit_if_false omit_eq=_omit_if_equal pre=_trim_prefix req=_trim_req "
        "opt=_trim_opt lst=_trim_lists mp=_trim_maps unq=_trim_uniq no_ctrl=_no_ctrl commit=_commit_field"
    ).split()
)
_CELL_OPT_FIELDS = tuple(
    "capacity_backend provider_project zone accelerator_type endpoint pool_id autoscale_request_workload_id".split()
)
_NonNegInt = Annotated[int, Field(ge=0)]
_PosInt = Annotated[int, Field(ge=1)]
_NonNegFloat = Annotated[float, Field(ge=0)]
_PosFloat = Annotated[float, Field(gt=0)]
_AwareDt = Annotated[datetime, AwareDatetime]
_OptAwareDt = _AwareDt | None
_Id32 = Annotated[str, Field(max_length=32)]
_Id64 = Annotated[str, Field(max_length=64)]
_Id96 = Annotated[str, Field(max_length=96)]
_ScopeId = Annotated[str, Field(max_length=128)]
_Str200 = Annotated[str, Field(max_length=200)]
_Str256 = Annotated[str, Field(max_length=256)]
_Str512 = Annotated[str, Field(max_length=512)]
_ReqId32 = Annotated[str, Field(min_length=1, max_length=32)]
_ReqId64 = Annotated[str, Field(min_length=1, max_length=64)]
_ReqId96 = Annotated[str, Field(min_length=1, max_length=96)]
_ReqScopeId = Annotated[str, Field(min_length=1, max_length=128)]
_ReqStr200 = Annotated[str, Field(min_length=1, max_length=200)]
_SubjectStr = Annotated[str, Field(min_length=1, max_length=256)]

CoordinationKind = StrEnum("CoordinationKind", "BATCH DAG SERVICE GROUP")
WorkloadState = StrEnum(
    "WorkloadState", "PENDING ADMITTED LEASED DISPATCHING RUNNING CHECKPOINTING SUCCEEDED FAILED CANCELLING CANCELLED"
)
AutoscaleBlockReason = StrEnum(
    "AutoscaleBlockReason", "SHARED_TPU_QUOTA QUEUE_ADMISSION_DENIED CAPACITY_ACQUISITION_EXHAUSTED"
)
CellState = StrEnum("CellState", "REGISTERING READY DRAINING DELETING UNAVAILABLE DELETED")
LeaseState = StrEnum("LeaseState", "PENDING ACTIVE REVOKING RELEASED EXPIRED QUARANTINED")
OutboxState = StrEnum("OutboxState", "PENDING PROCESSING SUCCEEDED FAILED DISCARDED")
Role = StrEnum("Role", "FLEET_ADMIN ORG_ADMIN PROJECT_ADMIN PROJECT_OPERATOR PROJECT_SUBMITTER PROJECT_VIEWER")
Permission = StrEnum("Permission", "READ SUBMIT OPERATE MANAGE_PROJECT MANAGE_OWN_CAPACITY MANAGE_FLEET")
TeamTier = StrEnum("TeamTier", "ADMIN TRUSTED USER")
CapacityClass = StrEnum("CapacityClass", "RESERVED ON_DEMAND SPOT FLEX_START")
PriorityBand = StrEnum("PriorityBand", "BATCH INTERACTIVE PRODUCTION")
CrossRegionTransferPolicy = StrEnum("CrossRegionTransferPolicy", "ALLOW WARN BAN")
ManagedArtifactState = StrEnum("ManagedArtifactState", "PENDING_UPLOAD ACTIVE DELETING DELETED QUARANTINED")
ArtifactInventoryStatus = StrEnum(
    "ArtifactInventoryStatus", "MATCHED PHYSICAL_ONLY INDEX_ONLY SIZE_MISMATCH VERSION_MISMATCH"
)
WorkloadProgressPhase = StrEnum(
    "WorkloadProgressPhase",
    "WAITING_FOR_AUTOSCALER REQUESTING_CAPACITY WAITING_FOR_CAPACITY PROVISIONING CAPACITY_ALLOCATED "
    "NATIVE_WORKERS_CONNECTING WAITING_FOR_SCHEDULER WAITING_FOR_DISPATCH READY_FOR_DISPATCH PROVIDER_FAILURE "
    "QUEUE_ADMISSION_DENIED QUOTA_BLOCKED PREEMPTED DISPATCHING RUNNING CHECKPOINTING CANCELLING TERMINAL",
)
CellStageState = StrEnum("CellStageState", "STAGING STAGED UNKNOWN EVICTING BLOCKED")
ExpansionMode = StrEnum("ExpansionMode", "IMMEDIATE WAVES")
ExpansionAdmissionState = StrEnum("ExpansionAdmissionState", "ADMITTING COMPLETE")
ServiceProbeOutcome = StrEnum("ServiceProbeOutcome", "SUCCESS FAILURE UNKNOWN")
ServiceReplicaHealthState = StrEnum("ServiceReplicaHealthState", "HEALTHY UNHEALTHY UNKNOWN")
ServiceDecisionKind = StrEnum("ServiceDecisionKind", "SCALE_OUT SCALE_IN REPLACE_REPLICA")
WorkflowVisibility = StrEnum("WorkflowVisibility", "PRIVATE SHARED TEAM")
EasyDeLWorkflowMode = StrEnum(
    "EasyDeLWorkflowMode", "SFT PREFERENCE ONLINE_RL AGENT_FLOW DISTILLATION REWARD EVAL SERVE CUSTOM"
)
WorkflowHookTarget = StrEnum(
    "WorkflowHookTarget",
    "PRE_INIT REGISTER_OPTIMIZER REWARD_FUNC ENV_FACTORY DATA_TRANSFORM PRE_ACTION POST_ACTION CUSTOM_STEP",
)
InferenceEngineKind = StrEnum("InferenceEngineKind", "ESURGE VLLM SGLANG CUSTOM")
InferenceDeploymentState = StrEnum("InferenceDeploymentState", "ACTIVE PAUSED SCALED_TO_ZERO DELETING DELETED")
InferenceReplicaState = StrEnum(
    "InferenceReplicaState", "PROVISIONING WARMING READY PREEMPTION_WARN DRAINING REPLACING TERMINATED"
)
InterruptionKind = StrEnum("InterruptionKind", "SPOT_PREEMPTION SCHEDULED_MAINTENANCE HOST_UNHEALTHY OPERATOR_DRAIN")
InterruptionSource = StrEnum("InterruptionSource", "WORKER_METADATA PROVIDER_POLL OPERATOR")
InferenceDecisionKind = StrEnum(
    "InferenceDecisionKind",
    "SCALE_OUT SCALE_IN SCALE_TO_ZERO WAKE_FROM_ZERO PROACTIVE_REPLACE DRAIN_START RETIRE_REPLICA HEALTH_REPLACE",
)
BILLABLE_CELL_STATES = frozenset({CellState.READY, CellState.DRAINING, CellState.UNAVAILABLE, CellState.DELETING})
CELL_STAGE_UNPROVEN_STATES = frozenset(s for s in CellStageState if s is not CellStageState.STAGED)
_ARTIFACT_SHA_STATES = frozenset(
    {ManagedArtifactState.PENDING_UPLOAD, ManagedArtifactState.ACTIVE, ManagedArtifactState.DELETING}
)


def _ok(cond: object, message: str) -> None:
    if not cond:
        raise ValueError(message)


def _pos_int(v: object) -> tp.TypeGuard[int]:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 1


def _req_ok(*vals: str) -> bool:
    for v in vals:
        if not v or v != v.strip():
            return False
    return True


def _opt_ok(*vals: str | None) -> bool:
    for v in vals:
        if v is not None and (not v or v != v.strip()):
            return False
    return True


def utcnow() -> datetime:
    """Return an aware UTC timestamp."""
    return datetime.now(UTC)


def _tpu_node_prefix(cell_id: str) -> str:
    """Return a deterministic GCP-safe node prefix for one physical cell."""
    normalized = re.sub(r"[^a-z0-9-]+", "-", cell_id.lower()).strip("-") or "eyvan-cell"
    if len(normalized) <= 58:
        return f"{normalized}-node"
    digest = hashlib.sha256(cell_id.encode()).hexdigest()[:8]
    return f"{normalized[:49].rstrip('-')}-{digest}-node"


def candidate_pool_templates(labels: tp.Mapping[str, str]) -> dict[str, str | None]:
    """Return each pool this workload may run in paired with its pinned template (or ``None``)."""
    if not (primary := labels.get(POOL_LABEL)):
        return {}
    candidates: dict[str, str | None] = {primary: labels.get(POOL_TEMPLATE_LABEL)}
    alts = [v.strip() for v in (labels.get(POOL_ALTERNATES_LABEL) or "").split(",") if v.strip()]
    tmps = [v.strip() for v in (labels.get(POOL_ALTERNATE_TEMPLATES_LABEL) or "").split(",") if v.strip()]
    if len(tmps) == len(alts):
        for pool_id, template in zip(alts, tmps, strict=True):
            candidates.setdefault(pool_id, template)
    return candidates


def native_container_mount_targets_overlap(left: str, right: str) -> bool:
    """Return whether two absolute container mount targets overlap or nest."""
    lp, rp = PurePosixPath(left), PurePosixPath(right)
    return lp == rp or lp in rp.parents or rp in lp.parents


def _check_overlaps(targets: tp.Sequence[str], against: tp.Sequence[str] | None, msg: str) -> None:
    for i, t in enumerate(targets):
        if any(native_container_mount_targets_overlap(t, p) for p in (targets[:i] if against is None else against)):
            raise ValueError(msg.format(t=t))


def _validate_str_dict(values: dict[str, str], field_name: str) -> None:
    for k, v in values.items():
        _ok(k and k == k.strip(), f"{field_name} keys must be non-empty and trimmed")
        _ok(v and v == v.strip(), f"{field_name} values must be non-empty and trimmed")


def _validate_string_map(
    vals: tp.Mapping[str, PydanticJsonValue],
    name: str,
    *,
    forbidden: frozenset[str] = frozenset(),
    check_str: bool = True,
    nonneg_msg: str | None = None,
) -> None:
    if not vals:
        return
    folded = frozenset(c.casefold() for c in forbidden) if forbidden else None
    for k, v in vals.items():
        _ok(k and k == k.strip(), f"{name} keys must be non-empty and trimmed")
        if folded is not None:
            _ok(k.casefold() not in folded, f"{name} key {k!r} collides with a built-in field")
        if nonneg_msg is not None and isinstance(v, int | float):
            _ok(v >= 0, nonneg_msg)
        if check_str and isinstance(v, str):
            _ok(v and v == v.strip(), f"{name} values must be non-empty and trimmed")


def _validate_strings(vals: tp.Iterable[str], name: str, *, unique: bool = False, dup_label: str | None = None) -> None:
    if isinstance(vals, (tuple, list, set, frozenset)) and not vals:
        return
    seq = vals if isinstance(vals, (tuple, list)) else list(vals)
    for v in seq:
        _ok(v and v == v.strip(), f"{name} values must be non-empty and trimmed")
    if unique and len(seq) > 1:
        _ok(len(set(seq)) == len(seq), f"{dup_label or name} must not contain duplicates")


def _check_fields(obj: BaseModel, req: tp.Sequence[str] = (), opt: tp.Sequence[str] = (), *, prefix: str = "") -> None:
    for opt_ok, names in ((False, req), (True, opt)):
        for name in names:
            v = getattr(obj, name)
            if not (opt_ok and v is None) and (not isinstance(v, str) or not v or v != v.strip()):
                raise ValueError(f"{prefix}{_FIELD_LABELS.get(name, name)} must be non-empty and trimmed")


def _validate_no_ctrl(value: str | None, field_name: str, *, no_ws: bool = False) -> None:
    if value is None:
        return
    if "\x00" in value or "\n" in value or "\r" in value:
        raise ValueError(f"{field_name} must not contain NUL bytes or newlines")
    if no_ws:
        _ok(not any(c.isspace() for c in value), f"{field_name} must not contain whitespace")


def _validate_abs_nonroot_posix(value: str, label: str) -> PurePosixPath:
    _ok(value == value.strip() and "\x00" not in value, f"{label} must be trimmed and NUL-free")
    p = PurePosixPath(value)
    _ok(p.is_absolute(), f"{label} must be an absolute path")
    if ".." in p.parts or str(p) == "/" or str(p).startswith("//"):
        raise ValueError(f"{label} must not be root, start with '//', or contain '..'")
    return p


def _validate_checkpoint_pair(chk: bool, hook: str | None, uri: str | None, *, workflow: bool = False) -> None:
    if not chk and (hook is not None or uri is not None):
        _ok(not workflow, "workflow hardware checkpoint_hook and checkpoint_output_uri require checkpointable=true")
        raise ValueError("checkpoint hook and output URI require checkpointable=true")
    if chk and not (hook and uri):
        _ok(not workflow, "checkpointable workflow hardware requires both checkpoint_hook and checkpoint_output_uri")
        raise ValueError("checkpointable workloads require a checkpoint hook and durable output URI")


def _validate_deps(deps: tp.Sequence[str], field_name: str, opt_label: str, ctrl_msg: str | None = None) -> None:
    for r in deps:
        _ok(r and r == r.strip(), f"{field_name} must be non-empty and trimmed")
        if r.startswith("-"):
            raise ValueError(f"{opt_label} {r!r} is an installer option, not a package; list the packages themselves")
        if ctrl_msg is not None:
            _ok("\x00" not in r and "\n" not in r and "\r" not in r, ctrl_msg)
        else:
            _validate_no_ctrl(r, field_name)


def validate_gcs_bucket_names(values: tp.Iterable[str], *, field_name: str = "cross-region allowed buckets") -> None:
    """Validate non-empty, trimmed GCS bucket names for policy allowlists."""
    if isinstance(values, (tuple, list, set, frozenset)) and not values:
        return
    _validate_strings(values, field_name)
    for b in values:
        if b.startswith("gs://") or "/" in b or not _GCS_BUCKET_NAME.fullmatch(b):
            raise ValueError(
                f"{field_name} entry {b!r} must be a valid lowercase GCS bucket name "
                "(3-63 characters, letters/digits/dots/underscores/hyphens, without 'gs://')"
            )


def validate_secret_mount_contract(environment: tp.Mapping[str, str], secret_mounts: tp.Mapping[str, str]) -> None:
    """Apply the ordinary workload-environment contract to secret mounts."""
    if not secret_mounts:
        return
    from eyvan.secrets import validate_secret_reference

    _validate_string_map(secret_mounts, "secret mounts")
    for n, ref in secret_mounts.items():
        _ok(_ENVIRONMENT_NAME.fullmatch(n), "secret mount names must be valid shell identifiers")
        _ok(not is_runtime_owned_environment_name(n), f"secret mount name {n!r} is reserved by Eyvan")
        _ok(n not in environment, f"secret mount name {n!r} collides with the workload environment")
        _validate_no_ctrl(ref, f"secret mount reference for {n!r}")
        validate_secret_reference(ref)


def _validate_env_and_secrets(
    env: dict[str, str],
    secrets: tp.Mapping[str, str],
    lbl: str,
    mf: str | None = None,
    *,
    singular: bool = False,
    vf: str | None = None,
) -> None:
    if env:
        _validate_str_dict(env, mf or f"{lbl} environment")
        is_topo = is_distributed_topology_environment_name
        for n, v in env.items():
            if not _ENVIRONMENT_NAME.fullmatch(n):
                end = f"key {n!r} must be a valid shell identifier"
                raise ValueError(f"{lbl} environment {end if singular else 'names must be valid shell identifiers'}")
            if n in _RESERVED_RUNTIME_ENV or n.startswith("EYVAN_SECRET_") or is_topo(n):
                raise ValueError(f"{lbl} environment variable {n!r} is reserved by Eyvan")
            _validate_no_ctrl(v, vf.format(name=n) if vf else f"{lbl} environment variable {n!r}")
    if secrets:
        validate_secret_mount_contract(env, secrets)


def strictest_cross_region_transfer_policy(
    project_policy: CrossRegionTransferPolicy, workload_policy: CrossRegionTransferPolicy | None = None
) -> CrossRegionTransferPolicy:
    """Return the stricter of project and per-workload cross-region transfer policies (ban > warn > allow)."""
    order = (CrossRegionTransferPolicy.ALLOW, CrossRegionTransferPolicy.WARN, CrossRegionTransferPolicy.BAN)
    if workload_policy is not None and order.index(workload_policy) > order.index(project_policy):
        return workload_policy
    return project_policy


def normalize_capacity_class(value: tp.Any) -> tp.Any:
    """Normalize accepted API aliases to one durable capacity-class spelling."""
    if isinstance(value, str):
        return value if value in _CANONICAL_CAPACITY_CLASSES else value.strip().lower().replace("-", "_")
    return value


CanonicalCapacityClass = Annotated[CapacityClass, BeforeValidator(normalize_capacity_class)]


def _norm_exec(value: tp.Any) -> tp.Any:
    return value if isinstance(value, str) and value in _CANONICAL_EXECUTORS else canonical_execution_backend(value)


def resource_quantities(r: ResourceVector) -> dict[str, float]:
    """Flatten a resource vector to ``{dimension: quantity}``, custom names included."""
    return {"cpu": r.cpu, "memory_gib": r.memory_gib, "gpu": r.gpu, "tpu": r.tpu, **r.custom}


def _has_positive_resource(v: ResourceVector) -> bool:
    if v.cpu > 0 or v.memory_gib > 0 or v.gpu > 0 or v.tpu > 0:
        return True
    return bool(v.custom) and any(x > 0 for x in v.custom.values())


def _validate_resource_fits(a: ResourceVector, b: ResourceVector, prefix: str, outer_label: str) -> None:
    if not a.custom and not b.custom:
        if a.cpu <= b.cpu and a.memory_gib <= b.memory_gib and a.gpu <= b.gpu and a.tpu <= b.tpu:
            return
    iq, oq = resource_quantities(a), resource_quantities(b)
    for res in iq.keys() | oq.keys():
        _ok(iq.get(res, 0) <= oq.get(res, 0), f"{prefix} {res} must fit within {outer_label}")


class EyvanModel(BaseModel):
    """Base model for persisted and API-facing control-plane data."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, defer_build=True)

    def __init_subclass__(cls, **kw: tp.Any) -> None:
        cfg = {k: kw.pop(k) for k in _CFG_ATTRS if k in kw}
        super().__init_subclass__(**kw)
        for k, v in cfg.items():
            setattr(cls, _CFG_ATTRS[k], v if k in {"pre", "commit", "omit_eq"} else tuple(v.split()))


_ModelT = tp.TypeVar("_ModelT", bound=type[EyvanModel])


def _cfg(*args: str, **kw: tp.Any) -> tp.Callable[[_ModelT], _ModelT]:
    def apply(cls: _ModelT) -> _ModelT:
        for k, v in zip(("pre", "req", "opt", "lst"), args, strict=False):
            if v:
                setattr(cls, _CFG_ATTRS[k], v if k == "pre" else tuple(v.split()))
        for k, v in kw.items():
            setattr(cls, _CFG_ATTRS[k], v if k in {"pre", "commit", "omit_eq"} else tuple(v.split()))
        return cls

    return apply


class _WireOmitModel(EyvanModel):
    _omit_if_none: ClassVar[tuple[str, ...]] = ()
    _omit_if_false: ClassVar[tuple[str, ...]] = ()
    _omit_if_equal: ClassVar[tuple[tuple[str, tp.Any], ...]] = ()

    @model_serializer(mode="wrap")
    def _wire_document(self, handler: tp.Any):
        doc = handler(self)
        if isinstance(doc, dict):
            for n in self._omit_if_none:
                if getattr(self, n) is None:
                    doc.pop(n, None)
            for n in self._omit_if_false:
                if not getattr(self, n):
                    doc.pop(n, None)
            for n, v in self._omit_if_equal:
                if getattr(self, n) == v:
                    doc.pop(n, None)
        return doc


class _CheckedModel(EyvanModel):
    _trim_prefix: ClassVar[str] = ""
    _trim_req: ClassVar[tuple[str, ...]] = ()
    _trim_opt: ClassVar[tuple[str, ...]] = ()
    _trim_lists: ClassVar[tuple[str, ...]] = ()
    _trim_maps: ClassVar[tuple[str, ...]] = ()
    _trim_uniq: ClassVar[tuple[str, ...]] = ()
    _no_ctrl: ClassVar[tuple[str, ...]] = ()
    _commit_field: ClassVar[str] = ""

    def _check(self) -> None:
        pass

    @model_validator(mode="after")
    def _validate_model(self) -> tp.Self:
        p = self._trim_prefix
        if self._trim_req or self._trim_opt:
            _check_fields(self, self._trim_req, self._trim_opt, prefix=p)
        for n in self._trim_lists:
            _validate_strings(getattr(self, n), f"{p}{n}".strip())
        for n in self._trim_uniq:
            _validate_strings(getattr(self, n), f"{p}{n.replace('_', ' ')}".strip(), unique=True)
        for n in self._trim_maps:
            _validate_str_dict(getattr(self, n), f"{p}{n}".strip())
        for n in self._no_ctrl:
            _validate_no_ctrl(getattr(self, n), f"{p}{n}".strip())
        if self._commit_field:
            _validate_no_ctrl(getattr(self, self._commit_field), f"{p}{self._commit_field}".strip(), no_ws=True)
        self._check()
        return self


class _TimestampedModel(EyvanModel):
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)


class _AwareCreatedModel(EyvanModel):
    created_at: _AwareDt = Field(default_factory=utcnow)


class _AwareTimestampedModel(_AwareCreatedModel):
    updated_at: _AwareDt = Field(default_factory=utcnow)


class _ObservedModel(EyvanModel):
    observed_at: datetime = Field(default_factory=utcnow)


class _ScopedModel(EyvanModel):
    org_id: _ScopeId
    project_id: _ScopeId


class _ReqScopedModel(EyvanModel):
    org_id: _ReqScopeId
    project_id: _ReqScopeId


class _PlainScopedModel(EyvanModel):
    org_id: str
    project_id: str


class _QuotaScopeModel(EyvanModel):
    org_id: _ScopeId
    project_id: _ScopeId | None = None
    principal_id: _ScopeId | None = None


class _RevisionedModel(EyvanModel):
    revision: int = 1
    updated_by: str
    updated_at: datetime = Field(default_factory=utcnow)


class _LlmTargetModel(EyvanModel):
    provider_id: _Id32 | None = None
    model: _ScopeId | None = None


class _WorkloadBlockModel(EyvanModel):
    autoscale_block_reason: AutoscaleBlockReason | None = None
    queue_admission_denial: GcpQueueAdmissionDenialTarget | None = None


class NativeRuntimeArtifact(_CheckedModel):
    source: str
    destination: str
    recursive: bool = False

    def _check(self) -> None:
        s, d = self.source, self.destination
        _ok(s.startswith("gs://") and s[5:].split("/", 1)[0], "native runtime artifact source must be a gs:// URI")
        _ok("\x00" not in s, "native runtime artifact source must not contain NUL bytes")
        dest = PurePosixPath(d)
        _ok(dest.is_absolute(), "native runtime artifact destination must be an absolute path")
        if "\x00" in d or ".." in dest.parts:
            raise ValueError("native runtime artifact destination must not contain NUL bytes or '..'")
        if str(dest) == "/" or str(dest).startswith("//"):
            raise ValueError("native runtime artifact destination must not be root or start with '//'")


class NativeContainerMount(_CheckedModel):
    source: str
    target: str
    read_only: bool = True

    def _check(self) -> None:
        src = _validate_abs_nonroot_posix(self.source, "native container mount source")
        if any(src == p or p in src.parents for p in _PROTECTED_MOUNT_SOURCES):
            raise ValueError(f"native container mount source {self.source!r} exposes Eyvan-native credentials")
        _validate_abs_nonroot_posix(self.target, "native container mount target")


class NativeContainerConfig(_CheckedModel):
    image: str
    pull_policy: Literal["always", "if-not-present", "never"] = "if-not-present"
    working_dir: str | None = None
    privileged: bool = False
    mounts: tuple[NativeContainerMount, ...] = ()

    def _check(self) -> None:
        img = self.image
        bad = img != img.strip() or "\x00" in img or any(c.isspace() for c in img) or img.startswith(("-", "/", "."))
        ok_img = not bad and "://" not in img and _OCI_IMAGE_PATTERN.fullmatch(img)
        _ok(ok_img, "native container image must be an OCI image reference")
        if self.working_dir is not None:
            _validate_abs_nonroot_posix(self.working_dir, "native container working_dir")
        if self.mounts:
            targets = [str(PurePosixPath(m.target)) for m in self.mounts]
            _ok(len(targets) == len(set(targets)), "native container mounts must not share a target")
            _check_overlaps(
                targets, None, "native container mount target {t!r} overlaps another configured mount target"
            )


class NativeRuntimeConfig(_CheckedModel):
    env: dict[str, str] = Field(default_factory=dict)
    init_commands: tuple[str, ...] = ()
    artifacts: tuple[NativeRuntimeArtifact, ...] = ()
    vm_image: str | None = None
    container: NativeContainerConfig | None = None
    python: str | None = None

    @property
    def is_empty(self) -> bool:
        return not (self.env or self.init_commands or self.artifacts or self.vm_image or self.container is not None)

    def merged(self, override: NativeRuntimeConfig | None) -> NativeRuntimeConfig:
        if (ov := override) is None:
            return self
        upd: dict[str, tp.Any] = {
            k: getattr(self if getattr(ov, k) is None else ov, k) for k in ("vm_image", "container", "python")
        }
        upd["env"] = {**self.env, **ov.env}
        upd["init_commands"] = (*self.init_commands, *ov.init_commands)
        upd["artifacts"] = (*self.artifacts, *ov.artifacts)
        return self.model_copy(update=upd)

    def _check(self) -> None:
        if self.python is not None:
            ps = self.python.split(".")
            if len(ps) != 2 or not all(p.isdigit() for p in ps):
                raise ValueError("runtime python must be a 'major.minor' version such as '3.11'")
        if self.is_empty:
            return
        for n, v in self.env.items():
            _ok(_ENVIRONMENT_NAME.fullmatch(n), "native runtime environment names must be valid shell identifiers")
            if n in _RESERVED_RUNTIME_ENV or n.startswith("EYVAN_"):
                raise ValueError(f"native runtime environment variable {n!r} is reserved by Eyvan")
            _ok("\x00" not in v, f"native runtime environment variable {n!r} must not contain NUL bytes")
        for c in self.init_commands:
            _ok(c.strip() and "\x00" not in c, "native runtime init command must be non-empty and contain no NUL bytes")
        dests = [a.destination for a in self.artifacts]
        _check_overlaps(dests, None, "native runtime artifact destination {t!r} overlaps another artifact destination")
        if self.container is not None:
            msg_a = "native runtime artifact destination {t!r} conflicts with an Eyvan automatic mount"
            msg_m = "native container mount target {t!r} conflicts with an Eyvan automatic mount"
            _check_overlaps(dests, _AUTO_MOUNT_TARGETS, msg_a)
            _check_overlaps([m.target for m in self.container.mounts], (*_AUTO_MOUNT_TARGETS, *dests), msg_m)
        if (vm := self.vm_image) is not None:
            _ok(vm.strip() and "\x00" not in vm, "native runtime vm_image must be non-empty and contain no NUL bytes")


class WarmWindow(_CheckedModel):
    min_cells: int = Field(ge=0, le=10_000)
    start_hour: int = Field(ge=0, le=23)
    end_hour: int = Field(ge=0, le=23)
    days: tuple[int, ...] = ()
    utc_offset_minutes: int = Field(default=0, ge=-1440, le=1440)

    def _check(self) -> None:
        if self.start_hour == self.end_hour:
            raise ValueError("warm window start_hour and end_hour must differ; a zero-length window never applies")
        if ds := self.days:
            _ok(all(1 <= d <= 7 for d in ds), "warm window days must be ISO weekdays from 1 (Monday) through 7 (Sunday)")
            _ok(len(set(ds)) == len(ds), "warm window days must not repeat")

    def covers(self, moment: datetime) -> bool:
        utc = moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)
        local = utc + timedelta(minutes=self.utc_offset_minutes)
        s, e, h = self.start_hour, self.end_hour, local.hour
        inside = s <= h < e if s < e else (h >= s or h < e)
        day = local - timedelta(days=1) if s >= e and h < e else local
        return inside and (not self.days or day.isoweekday() in self.days)


@_cfg("GCP queue-denial ", "provider_project zone accelerator_type", omit="occurred_at event_id")
class GcpQueueAdmissionDenialTarget(_WireOmitModel, _CheckedModel):
    provider_project: str
    zone: str
    accelerator_type: str
    capacity_class: CanonicalCapacityClass
    occurred_at: datetime | None = None
    event_id: Annotated[str, Field(min_length=1, max_length=192)] | None = None


class RoleGrant(_CheckedModel):
    role: Role
    org_id: _ScopeId | None = None
    project_id: _ScopeId | None = None

    def _check(self) -> None:
        if self.role == Role.FLEET_ADMIN:
            object.__setattr__(self, "org_id", None)
            object.__setattr__(self, "project_id", None)
        elif not self.org_id:
            raise ValueError(f"{self.role.value} requires an organization scope")
        elif self.role == Role.ORG_ADMIN:
            object.__setattr__(self, "project_id", None)
        elif not self.project_id:
            raise ValueError(f"{self.role.value} requires a project scope")


class RoleGrantRecord(_CheckedModel, pre="grant ", req="subject granted_by"):
    subject: _SubjectStr
    grant: RoleGrant
    expires_at: _OptAwareDt = None
    reason: _Str512 = ""
    granted_by: _SubjectStr
    granted_at: _AwareDt = Field(default_factory=utcnow)

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.subject, self.grant.role.value, self.grant.org_id or "", self.grant.project_id or "")

    def active_at(self, moment: datetime) -> bool:
        _ok(moment.utcoffset() is not None, "grant observation time must include a timezone")
        return self.expires_at is None or self.expires_at > moment

    def _check(self) -> None:
        e = self.expires_at
        _ok(e is None or e > self.granted_at, "grant expiry must be after the moment it was granted")


class LocalGrantRecord(
    _ReqScopedModel,
    _AwareCreatedModel,
    _CheckedModel,
    pre="local grant ",
    req="org_id project_id issuer fleet shape",
    opt="revoked_by",
):
    """Time-limited quota or priority exception for one team member and fleet shape."""

    id: str = Field(pattern=r"^local_[0-9a-f]{16}$")
    subject: str = Field(pattern=TEAM_SUBJECT_PATTERN)
    issuer: str
    fleet: str
    shape: str
    tpu_quota_delta: int = Field(default=0, ge=0, le=1_000_000, strict=True)
    priority_ceiling: int | None = Field(default=None, ge=0, le=1000, strict=True)
    reason: _Str256
    starts_at: _AwareDt
    expires_at: _AwareDt
    revoked_at: _OptAwareDt = None
    revoked_by: str | None = None
    revision: int = Field(default=1, ge=1, strict=True)

    def _check(self) -> None:
        _ok(self.reason.strip(), "local grant reason must not be blank")
        _ok(self.tpu_quota_delta > 0 or self.priority_ceiling is not None, "local grant requires quota or priority")
        duration = self.expires_at.astimezone(UTC) - self.starts_at.astimezone(UTC)
        _ok(timedelta(0) < duration <= timedelta(days=7), "local grant duration must be positive and at most seven days")
        _ok((self.revoked_at is None) == (self.revoked_by is None), "local grant revocation needs both time and actor")

    def active_at(self, now: datetime) -> bool:
        _ok(now.utcoffset() is not None, "local grant observation time must include a timezone")
        return self.revoked_at is None and self.starts_at <= now.astimezone(UTC) < self.expires_at


class CellReservationRecord(
    _ReqScopedModel,
    _AwareTimestampedModel,
    _CheckedModel,
    pre="cell reservation ",
    req="id org_id project_id owner workload_id pool_id template_fingerprint created_by",
    lst="cell_ids",
):
    """A whole-cell window bound to a workload generation and pool template."""

    id: _ReqId96
    owner: _SubjectStr
    workload_id: _ReqId96
    generation: int = Field(ge=1, strict=True)
    pool_id: str = Field(min_length=1, max_length=192)
    template_fingerprint: _ReqScopeId
    cell_ids: tuple[_ReqId96, ...] = Field(min_length=1)
    starts_at: _AwareDt
    ends_at: _AwareDt
    deadline: _AwareDt
    grace_seconds: int = Field(ge=1, strict=True)
    cold_start_seconds: int = Field(default=0, ge=0, strict=True)
    best_effort: bool = Field(default=False, strict=True)
    status: ReservationStatus = ReservationStatus.BOOKED
    revision: int = Field(default=1, ge=1, strict=True)
    created_by: _SubjectStr
    reason: _Str512 = ""

    def _check(self) -> None:
        self.to_window()

    def to_window(self) -> ReservationWindow:
        """Apply the same window invariants at rest and during scheduling."""
        return ReservationWindow(
            reservation_id=self.id,
            owner=self.owner,
            workload_id=self.workload_id,
            pool_id=self.pool_id,
            cell_ids=self.cell_ids,
            starts_at=self.starts_at,
            ends_at=self.ends_at,
            deadline=self.deadline,
            grace_seconds=self.grace_seconds,
            cold_start_seconds=self.cold_start_seconds,
            best_effort=self.best_effort,
            status=self.status,
            revision=self.revision,
        )


class Principal(EyvanModel):
    subject: str = Field(min_length=1)
    display_name: str | None = None
    grants: tuple[RoleGrant, ...] = ()
    # Server-only provenance survives grant merging via model_copy, never wire input/output.
    _team_token_id: str | None = PrivateAttr(default=None)


@_cfg(
    omit="allowed_fleets approval_tpu_threshold guaranteed_tpu_units "
    "max_tpu_units max_cpu_units max_gpu_units can_borrow"
)
class UserRecord(_WireOmitModel, _AwareTimestampedModel, _CheckedModel, omit_false="trusted"):
    subject: Annotated[str, Field(pattern=TEAM_SUBJECT_PATTERN)]
    email: Annotated[str, Field(max_length=320, pattern=_EMAIL_PATTERN)]
    display_name: _ScopeId = ""
    password_hash: str | None = Field(default=None, max_length=512, repr=False)
    disabled: bool = False
    created_by: _SubjectStr
    allowed_fleets: Annotated[tuple[str, ...], Field(max_length=64)] | None = None
    approval_tpu_threshold: int | None = Field(default=None, ge=0, le=1_000_000)
    guaranteed_tpu_units: int | None = Field(default=None, ge=0, le=1_000_000)
    trusted: bool = False
    max_tpu_units: int | None = Field(default=None, ge=0, le=1_000_000)
    max_gpu_units: int | None = Field(default=None, ge=0, le=1_000_000, strict=True)
    max_cpu_units: float | None = Field(default=None, ge=0, le=1_000_000, strict=True)
    can_borrow: bool | None = Field(default=None, strict=True)

    def _check(self) -> None:
        if self.allowed_fleets is not None:
            _validate_strings(self.allowed_fleets, "allowed fleets")
        _ok(self.email == self.email.lower(), "user email must be lower-case")


class InviteRecord(_WireOmitModel, _AwareCreatedModel, omit_false="trusted"):
    id: str = Field(pattern=r"^inv_[0-9a-f]{16}$")
    subject: Annotated[str, Field(pattern=TEAM_SUBJECT_PATTERN)]
    token_hash: str = Field(pattern=r"^[0-9a-f]{64}$", repr=False)
    email: Annotated[str, Field(max_length=320, pattern=_EMAIL_PATTERN)]
    grants: tuple[RoleGrant, ...] = ()
    created_by: _SubjectStr
    expires_at: _AwareDt
    accepted_at: _OptAwareDt = None
    revoked: bool = False
    trusted: bool = False

    def open_at(self, moment: datetime) -> bool:
        return not self.revoked and self.accepted_at is None and self.expires_at > moment


class ApiTokenRecord(_AwareCreatedModel):
    id: str = Field(pattern=r"^tok_[0-9a-f]{16}$")
    subject: Annotated[str, Field(pattern=TEAM_SUBJECT_PATTERN)]
    token_hash: str = Field(pattern=r"^[0-9a-f]{64}$", repr=False)
    name: _ReqId64
    kind: Literal["api", "session"] = "api"
    prefix: str = Field(min_length=4, max_length=16)
    expires_at: _OptAwareDt = None
    last_used_at: _OptAwareDt = None
    revoked_at: _OptAwareDt = None

    def active_at(self, moment: datetime) -> bool:
        return self.revoked_at is None and (self.expires_at is None or self.expires_at > moment)


WatchDestinationId = Annotated[str, Field(pattern=r"^(inbox|wh_[0-9a-f]{32})$")]


class WorkloadWatchRecord(_AwareCreatedModel):
    """One subscriber's position in the committed workload event stream."""

    id: str = Field(pattern=r"^watch_[0-9a-f]{32}$")
    subject: _SubjectStr
    org_id: _ScopeId
    project_id: _ScopeId
    workload_id: _ReqId96
    event_types: tuple[str, ...] = Field(default=(), max_length=32)
    destination_id: WatchDestinationId = "inbox"
    delivery_due_at: _OptAwareDt = None
    delivery_claim: _ReqId96 | None = None
    delivery_cursor: _ReqId96 | None = None
    delivered_sequence: _NonNegInt = 0
    delivery_attempts: _NonNegInt = 0
    delivery_error: _Str512 | None = None
    delivery_muted: bool = False
    source_sequence: _PosInt
    source_id: _ReqId96
    attempt: _NonNegInt
    expires_at: _AwareDt
    stopped_at: _OptAwareDt = None


class AlertAcknowledgmentRecord(_AwareCreatedModel):
    """Keyed by watch and immutable source event, not by project or delivery."""

    id: _ReqId96
    subject: _SubjectStr
    watch_id: _ReqId96
    source_sequence: _PosInt


class TeamRequestRecord(_AwareCreatedModel):
    id: str = Field(pattern=r"^req_[0-9a-f]{16}$")
    kind: Literal["capacity", "approval"]
    subject: _SubjectStr
    org_id: _ScopeId | None = None
    project_id: _ScopeId | None = None
    summary: str = Field(min_length=1, max_length=2000)
    details: dict[str, tp.Any] = Field(default_factory=dict)
    state: Literal["open", "approved", "declined", "withdrawn"] = "open"
    resolved_at: _OptAwareDt = None
    resolved_by: _Str256 | None = None
    resolution_note: str = Field(default="", max_length=2000)


class AssistantProviderRecord(_AwareTimestampedModel, _CheckedModel, pre="assistant provider ", req="name"):
    id: str = Field(pattern=r"^aprv_[0-9a-f]{16}$")
    name: _ReqId64
    preset: _Id64 | None = None
    base_url: str = Field(min_length=1, max_length=512)
    models: tuple[str, ...] = Field(min_length=1, max_length=32)
    default_model: str
    max_steps: int = Field(default=6, ge=1, le=20)
    enabled: bool = True
    api_key_ciphertext: str | None = Field(default=None, max_length=8192, repr=False)
    created_by: _SubjectStr

    def _check(self) -> None:
        cc = CLAUDE_CODE_BASE_URL
        if self.preset == "claude-code" or self.base_url == cc:
            if self.preset != "claude-code" or self.base_url != cc:
                raise ValueError(f"the claude-code preset and base_url {cc!r} go together")
            _ok(self.api_key_ciphertext is None, "a Claude Code provider uses the host's own sign-in and stores no key")
        else:
            p = urlsplit(self.base_url)
            bad = p.scheme not in {"http", "https"} or not p.hostname or p.username is not None or p.password is not None
            if bad or p.query or p.fragment:
                raise ValueError("base_url must be an http(s) URL without credentials, query or fragment")
        _ok(len(set(self.models)) == len(self.models), "assistant provider models must be unique")
        for m in self.models:
            _ok(re.fullmatch(ASSISTANT_MODEL_PATTERN, m), f"invalid model name {m!r}")
        _ok(self.default_model in self.models, "default_model must be one of the provider's models")


class AssistantMessageRecord(_WireOmitModel, _AwareCreatedModel, _LlmTargetModel, omit_false="plans"):
    id: str = Field(pattern=r"^msg_[0-9a-f]{16}$")
    role: Literal["user", "assistant"]
    content: str = Field(max_length=MAX_CONVERSATION_MESSAGE_CHARS)
    trace: tuple[dict[str, tp.Any], ...] = Field(default=(), max_length=MAX_CONVERSATION_TRACE_ITEMS)
    drafts: tuple[dict[str, tp.Any], ...] = Field(default=(), max_length=32)
    requests: tuple[dict[str, tp.Any], ...] = Field(default=(), max_length=32)
    error: str | None = Field(default=None, max_length=2000)
    plans: tuple[dict[str, tp.Any], ...] = Field(default=(), max_length=8)


@_cfg("assistant conversation ", "title")
class AssistantConversationRecord(_ReqScopedModel, _AwareTimestampedModel, _LlmTargetModel, _CheckedModel):
    id: str = Field(pattern=r"^conv_[0-9a-f]{16}$")
    subject: _SubjectStr
    title: _ReqStr200
    messages: tuple[AssistantMessageRecord, ...] = Field(default=(), max_length=MAX_CONVERSATION_MESSAGES)

    def _check(self) -> None:
        ms = self.messages
        _ok(len(ms) <= 1 or len({m.id for m in ms}) == len(ms), "assistant conversation messages must have unique IDs")


class ResearchJob(_CheckedModel, pre="research job ", req="name"):
    name: _ReqStr200
    spec: JsonDocument
    round: int = Field(default=0, ge=0, le=MAX_RESEARCH_ROUNDS)

    def _check(self) -> None:
        mx = MAX_RESEARCH_JOB_SPEC_BYTES
        sz = len(json.dumps(self.spec, separators=(",", ":"), default=str))
        _ok(sz <= mx, f"a research job spec must be at most {mx} bytes")


_ResearchLabel = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.+-]{0,95}$")]


class ResearchDataset(EyvanModel):
    """Owner-declared data provenance, not proof of what a training script read."""

    variant: _ResearchLabel
    revision: _ResearchLabel
    split: _ResearchLabel | None = None

    @model_validator(mode="after")
    def pinned(self) -> ResearchDataset:
        if self.revision.lower() in {"latest", "main", "head", "master"}:
            raise ValueError("a research dataset must name a version")
        return self


class ResearchObjective(EyvanModel):
    metric: Literal["loss", "accuracy", "eval_loss", "eval_accuracy"]
    direction: Literal["min", "max"]
    target: float | None = Field(default=None, strict=True)
    plateau_rounds: int | None = Field(default=None, ge=1, le=MAX_RESEARCH_ROUNDS, strict=True)
    min_delta: float = Field(default=0, ge=0, strict=True)


class ResearchScore(EyvanModel):
    job_index: int = Field(ge=0, lt=MAX_RESEARCH_JOBS)
    value: float
    source: Literal["progress_report", "training_log"]
    attempt: _NonNegInt
    step: _NonNegInt | None = None
    rank: _NonNegInt | None = None


class ResearchBudget(EyvanModel):
    max_jobs: int = Field(ge=1, le=MAX_RESEARCH_JOBS)
    max_chip_hours: float = Field(gt=0, le=10_000_000)
    max_cost_usd: float | None = Field(default=None, gt=0)
    max_wall_seconds: int = Field(gt=0, le=MAX_RESEARCH_WALL_SECONDS)
    max_rounds: int | None = Field(default=None, ge=1, le=MAX_RESEARCH_ROUNDS)


class ResearchLoss(_WireOmitModel, omit="attempt"):
    # Older snapshots lack attempt provenance; do not infer it from the latest workload.
    attempt: _NonNegInt | None = None
    final: float | None = None
    last_step: _NonNegInt | None = None
    total_steps: _NonNegInt | None = None
    points: tuple[tuple[int | None, float], ...] = Field(default=(), max_length=MAX_RESEARCH_LOSS_POINTS)


class ResearchSubmission(_WireOmitModel, _CheckedModel, omit="loss estimated_cost_usd"):
    job_index: int = Field(ge=0, lt=MAX_RESEARCH_JOBS)
    round: int = Field(ge=0, le=MAX_RESEARCH_ROUNDS)
    workload_id: _Id96 | None = None
    error: str | None = Field(default=None, max_length=500)
    submitted_at: _AwareDt
    loss: ResearchLoss | None = None
    # Freeze the admission quote. Chip-hours are derivable from the immutable job spec.
    estimated_cost_usd: _NonNegFloat | None = None

    def _check(self) -> None:
        wid = self.workload_id
        _ok((wid is None) != (self.error is None), "a research submission has exactly one of workload_id or error")
        _ok(self.loss is None or wid is not None, "only a submitted research job can record a loss")


class ResearchSpend(EyvanModel):
    chip_hours: _NonNegFloat = 0
    reserved_chip_hours: _NonNegFloat = 0
    reserved_cost_usd: _NonNegFloat = 0
    settled_cost_usd: _NonNegFloat = 0
    price_coverage_complete: bool = True
    jobs_submitted: _NonNegInt = 0
    rounds: _NonNegInt = 0


class ResearchNote(EyvanModel):
    t: _AwareDt
    kind: _ReqId32
    text: str = Field(max_length=MAX_RESEARCH_NOTE_CHARS)


@_cfg("research plan ", "title subject")
class ResearchPlanRecord(_ReqScopedModel, _AwareTimestampedModel, _LlmTargetModel, _CheckedModel):
    id: str = Field(pattern=r"^rp_[0-9a-f]{16}$")
    subject: _SubjectStr
    title: _ReqStr200
    goal: str = Field(default="", max_length=MAX_RESEARCH_GOAL_CHARS)
    jobs: tuple[ResearchJob, ...] = Field(min_length=1, max_length=MAX_RESEARCH_JOBS)
    budget: ResearchBudget
    objective: ResearchObjective | None = None
    scores: tuple[ResearchScore, ...] = Field(default=(), max_length=MAX_RESEARCH_JOBS)
    provider_updated_at: _OptAwareDt = None
    iterate: bool = False
    state: ResearchPlanState = "proposed"
    current_round: int = Field(default=0, ge=0, le=MAX_RESEARCH_ROUNDS)
    approved_at: _OptAwareDt = None
    approved_by: _Str256 | None = None
    approval_grants: tuple[RoleGrant, ...] = Field(default=(), max_length=2)
    started_at: _OptAwareDt = None
    finished_at: _OptAwareDt = None
    stop_reason: str | None = Field(default=None, max_length=2000)
    stop_target: Literal["stopped", "over_budget", "failed"] | None = None
    stop_requested_by: _Str256 | None = None
    submitted: tuple[ResearchSubmission, ...] = Field(default=(), max_length=MAX_RESEARCH_JOBS)
    spent: ResearchSpend = Field(default_factory=ResearchSpend)
    iteration_errors: int = Field(default=0, ge=0, le=100)
    notes: tuple[ResearchNote, ...] = Field(default=(), max_length=MAX_RESEARCH_NOTES)

    def _check(self) -> None:
        _ok(len(self.jobs) <= self.budget.max_jobs, "a research plan cannot plan more jobs than its max_jobs budget")
        if self.submitted:
            idx = [item.job_index for item in self.submitted]
            _ok(len(set(idx)) == len(idx), "a research plan submits each job at most once")
            _ok(all(i < len(self.jobs) for i in idx), "a research submission must name a planned job")
        if self.scores:
            submitted = {item.job_index for item in self.submitted if item.workload_id}
            indices = {score.job_index for score in self.scores}
            _ok(len(indices) == len(self.scores) and indices <= submitted, "scores require distinct submitted jobs")
        mr = max(j.round for j in self.jobs)
        _ok(self.current_round <= mr, "a research plan's current round must have planned jobs")


class ResourceVector(EyvanModel):
    cpu: _NonNegFloat = 1.0
    memory_gib: _NonNegFloat = 1.0
    gpu: _NonNegInt = 0
    tpu: _NonNegInt = 0
    custom: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_custom(self) -> ResourceVector:
        if self.custom:
            msg = "custom resource quantities must be non-negative"
            _validate_string_map(self.custom, "custom resources", forbidden=_RESOURCE_FORBIDDEN_KEYS, nonneg_msg=msg)
        return self


class ResourceLimits(ResourceVector):
    cpu: _NonNegFloat = 0
    memory_gib: _NonNegFloat = 0


ResourceVectorT = tp.TypeVar("ResourceVectorT", bound=ResourceVector)


def scale_resources(resources: ResourceVectorT, multiplier: int) -> ResourceVectorT:
    """Return a resource vector scaled by a positive worker count."""
    _ok(_pos_int(multiplier), "resource multiplier must be a positive integer")
    upd: dict[str, tp.Any] = {k: getattr(resources, k) * multiplier for k in ("cpu", "memory_gib", "gpu", "tpu")}
    upd["custom"] = {n: amt * multiplier for n, amt in resources.custom.items()}
    return resources.model_copy(update=upd)


class ResourceHours(ResourceLimits):
    gpu: _NonNegFloat = 0  # type: ignore[assignment]
    tpu: _NonNegFloat = 0  # type: ignore[assignment]


def normalize_resource_hours(value: tp.Any) -> tp.Any:
    if type(value) is dict:
        return value
    return value.model_dump() if isinstance(value, ResourceVector) and not isinstance(value, ResourceHours) else value


CanonicalResourceHours = Annotated[ResourceHours, BeforeValidator(normalize_resource_hours)]


def normalize_resource_limits(value: tp.Any) -> tp.Any:
    """Convert legacy resource vectors without carrying their workload defaults."""
    if type(value) is not dict and isinstance(value, ResourceVector) and not isinstance(value, ResourceLimits):
        return value.model_dump(exclude_unset=True)
    return value


CanonicalResourceLimits = Annotated[ResourceLimits, BeforeValidator(normalize_resource_limits)]
CanonicalExecutor = Annotated[str, BeforeValidator(_norm_exec)]
CanonicalOptionalExecutor = Annotated[str | None, BeforeValidator(lambda v: None if v is None else _norm_exec(v))]


class ResourceGang(EyvanModel):
    replicas: _PosInt = 1
    per_replica: ResourceVector = Field(default_factory=ResourceVector)
    required_topology: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_topology(self) -> ResourceGang:
        _ok(_has_positive_resource(self.per_replica), "gang per-replica resources must contain a positive quantity")
        if self.required_topology:
            _validate_str_dict(self.required_topology, "required topology")
        return self


class TpuChipRequest(_CheckedModel):
    count: int = Field(ge=1, le=MAX_TPU_CHIPS_PER_REQUEST, strict=True)
    indexes: tuple[Annotated[int, Field(strict=True)], ...] | None = None

    @model_validator(mode="before")
    @classmethod
    def _sorted_indexes(cls, value: tp.Any) -> tp.Any:
        if isinstance(value, dict) and isinstance(idx := value.get("indexes"), (list, tuple)):
            if all(isinstance(i, int) and not isinstance(i, bool) for i in idx):
                return {**value, "indexes": tuple(sorted(idx))}
        return value

    def _check(self) -> None:
        if (idx := self.indexes) is not None:
            _ok(all(not isinstance(i, bool) and i >= 0 for i in idx), "TPU chip indexes must be non-negative integers")
            _ok(len(set(idx)) == len(idx), "TPU chip indexes must not repeat")
            _ok(len(idx) == self.count, "TPU chip count must equal the number of chip indexes")


class WorkloadSetup(_WireOmitModel, _CheckedModel, omit="script url sha256", omit_false="args"):
    script: str | None = Field(default=None, max_length=MAX_SETUP_SCRIPT_BYTES)
    url: str | None = Field(default=None, max_length=2048)
    args: tuple[str, ...] = ()
    sha256: str | None = None

    def _check(self) -> None:
        sc, u, h = self.script, self.url, self.sha256
        _ok((sc is None) != (u is None), "a setup step needs exactly one of an inline script or an https:// URL")
        if sc is not None:
            _ok(sc.strip() and "\x00" not in sc, "a setup script must be non-empty and contain no null bytes")
            mx = MAX_SETUP_SCRIPT_BYTES
            _ok(len(sc.encode()) <= mx, f"a setup script must be at most {mx} bytes")
            _ok(h is None, "sha256 pins a fetched script; an inline script is already exact")
        if u is not None:
            ok_u = u.startswith("https://") and not any(c in u for c in " \t\r\n\x00")
            _ok(ok_u, "a setup URL must be an https:// URL without whitespace")
        if h is not None:
            _ok(_SETUP_SHA256.fullmatch(h), "setup sha256 must be 64 lowercase hex characters")
        _ok(len(self.args) <= MAX_SETUP_ARGS, f"a setup step takes at most {MAX_SETUP_ARGS} arguments")
        ma = MAX_SETUP_ARG_LENGTH
        ok_a = all(len(a) <= ma and "\x00" not in a for a in self.args)
        _ok(ok_a, f"setup arguments must be at most {ma} characters, no null bytes")


class CommandExecution(_CheckedModel, req="command"):
    kind: Literal["command"] = "command"
    command: str = Field(min_length=1)


class CallableExecution(_CheckedModel, pre="callable ", req="artifact_uri", opt="result_uri workspace_uri"):
    kind: Literal["callable"] = "callable"
    artifact_uri: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    python: str = Field(pattern=r"^\d+\.\d+$")
    format_version: _PosInt = 1
    signature: str | None = None
    result_uri: str | None = None
    workspace_uri: str | None = None
    workspace_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    workspace_signature: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    def _check(self) -> None:
        wu, ws, wh = self.workspace_uri, self.workspace_signature, self.workspace_sha256
        _ok((wu is None) == (wh is None), "callable workspace URI and digest must be provided together")
        _ok(ws is None or wu is not None, "callable workspace signature requires a workspace URI")
        if self.signature is not None and wu is not None and ws is None:
            raise ValueError("a signed callable with a workspace must also sign the workspace bundle")


WorkloadExecution = Annotated[CommandExecution | CallableExecution, Field(discriminator="kind")]


class WorkspaceRef(_CheckedModel, pre="workspace ", req="uri"):
    uri: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    signature: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


@_cfg(omit="tpu_chips setup cross_region_transfer_policy", omit_eq=(("reclaim_policy", "requeue"),))
class WorkloadDefinition(_WireOmitModel):
    name: _ReqStr200
    execution: WorkloadExecution
    workspace: WorkspaceRef | None = None
    gang: ResourceGang = Field(default_factory=ResourceGang)
    environment: dict[str, str] = Field(default_factory=dict)
    dependencies: tuple[str, ...] = ()
    backend_options: JsonDocument = Field(default_factory=dict)
    required_executor: CanonicalOptionalExecutor = None
    metadata: dict[str, str] = Field(default_factory=dict)
    provider: str | None = None
    region: str | None = None
    accelerator_type: str | None = None
    capacity_class: CanonicalCapacityClass = CapacityClass.ON_DEMAND
    priority_band: PriorityBand = PriorityBand.INTERACTIVE
    intra_band_priority: int = Field(default=0, ge=0, le=1000)
    required_labels: dict[str, str] = Field(default_factory=dict)
    preferred_labels: dict[str, str] = Field(default_factory=dict)
    preferred_cells: tuple[str, ...] = ()
    named_assets: tuple[str, ...] = ()
    additional_capacity_classes: tuple[CanonicalCapacityClass, ...] = ()
    allowed_regions: tuple[str, ...] = ()
    allowed_zones: tuple[str, ...] = ()
    allowed_accelerator_types: tuple[str, ...] = ()
    estimated_duration_seconds: _PosInt = 3600
    checkpointable: bool = False
    checkpoint_hook: str | None = None
    checkpoint_output_uri: str | None = None
    checkpoint_grace_seconds: _NonNegInt = 0
    reclaim_policy: Literal["requeue", "stop"] = "requeue"
    max_retries: int = Field(default=0, ge=0, le=100)
    max_failure_retries: int = Field(default=0, ge=0, le=100)
    max_preemption_retries: int = Field(default=10, ge=0, le=1000)
    can_submit_children: bool = False
    secret_mounts: dict[str, str] = Field(default_factory=dict)
    cell_group_count: int = Field(default=1, ge=1, le=10_000)
    worker_count: int = Field(default=1, ge=1, le=10_000, strict=True)
    worker_resource_scope: WorkerResourceScope = WorkerResourceScope.ATOMIC_CELL
    placement: PlacementMode = PlacementMode.ATOMIC
    tpu_chips: TpuChipRequest | None = None
    setup: WorkloadSetup | None = None
    cross_region_transfer_policy: CrossRegionTransferPolicy | None = None

    def resolved_workspace(self) -> WorkspaceRef | None:
        if self.workspace is not None:
            return self.workspace
        ex = self.execution
        if ex.kind != "callable" or ex.workspace_uri is None:
            return None
        return WorkspaceRef(uri=ex.workspace_uri, sha256=str(ex.workspace_sha256), signature=ex.workspace_signature)

    @model_validator(mode="after")
    def validate_definition(self) -> WorkloadDefinition:
        if (tc := self.tpu_chips) is not None:
            one = self.worker_count == 1 and self.cell_group_count == 1 and self.gang.replicas == 1
            _ok(one, "a TPU chip request runs on one host of one cell; pods and replicas must be 1")
            _ok(self.placement is PlacementMode.ATOMIC, "a TPU chip request requires atomic placement")
            _ok(self.gang.per_replica.tpu == tc.count, "a TPU chip request must reserve exactly its chip count of TPU")
        if self.placement is PlacementMode.ELASTIC:
            if self.worker_resource_scope is not WorkerResourceScope.PER_WORKER:
                raise ValueError("elastic placement requires worker_resource_scope=per_worker")
            _ok(self.cell_group_count == 1, "elastic placement and explicit cell groups are mutually exclusive")
        _ok(self.name and self.name == self.name.strip(), "workload name must be non-empty and trimmed")
        if not _opt_ok(self.provider, self.region, self.accelerator_type, self.required_executor):
            _check_fields(self, (), ("provider", "region", "accelerator_type", "required_executor"))
        if self.checkpointable or self.checkpoint_hook is not None or self.checkpoint_output_uri is not None:
            _validate_checkpoint_pair(self.checkpointable, self.checkpoint_hook, self.checkpoint_output_uri)
        if self.dependencies:
            msg = "dependencies must not contain newlines or null bytes"
            _validate_deps(self.dependencies, "dependency", "dependency", msg)
        if self.required_labels:
            _validate_str_dict(self.required_labels, "required labels")
            if (d := self.required_labels.get(WORKER_COUNT_LABEL)) is not None and d != str(self.worker_count):
                raise ValueError(f"required label {WORKER_COUNT_LABEL!r} must match worker_count")
        if self.preferred_labels:
            _validate_str_dict(self.preferred_labels, "preferred labels")
        if self.metadata:
            _validate_str_dict(self.metadata, "metadata")
        if self.environment or self.secret_mounts:
            _validate_env_and_secrets(self.environment, self.secret_mounts, "workload", "environment")
        if self.allowed_regions:
            _ok(not self.region, "a workload pins one region or lists several, never both")
            _validate_strings(self.allowed_regions, "allowed regions", unique=True)
        if self.allowed_accelerator_types:
            _ok(not self.accelerator_type, "a workload pins one accelerator type or lists several, never both")
            _validate_strings(self.allowed_accelerator_types, "allowed accelerator types", unique=True)
        if self.preferred_cells:
            _validate_strings(self.preferred_cells, "preferred cells", unique=True)
        if self.named_assets:
            _validate_strings(self.named_assets, "named assets", unique=True)
        if self.allowed_zones:
            _validate_strings(self.allowed_zones, "allowed zones", unique=True)
        if self.additional_capacity_classes:
            pf = self.capacity_class_portfolio
            _ok(len(set(pf)) == len(pf), "additional capacity classes must not repeat the primary class or each other")
        if self.worker_count > 1:
            _ok(self.cell_group_count == 1, "multi-worker capacity must use exactly one physical cell")
            if self.provider not in (provs := providers_hosting_multi_worker_cells()):
                sup = ", ".join(sorted(provs)) or "no known provider"
                raise ValueError(f"multi-worker capacity requires a provider that builds it: {sup}")
            _ok(self.required_executor == "eyvan-native", "multi-worker capacity requires the eyvan-native executor")
            pr = self.gang.per_replica
            _ok(pr.tpu > 0 and pr.gpu <= 0, "multi-worker capacity requires a TPU resource request")
            if self.worker_count > (mw := max_multi_worker_cell_width()):
                raise ValueError(f"multi-worker cells support at most {mw} workers across known capacity backends")
        return self

    @property
    def capacity_class_portfolio(self) -> tuple[CanonicalCapacityClass, ...]:
        return (self.capacity_class, *self.additional_capacity_classes)

    @property
    def resources_per_cell(self) -> ResourceVector:
        res = scale_resources(self.gang.per_replica, self.gang.replicas)
        if self.worker_resource_scope is WorkerResourceScope.PER_WORKER:
            return scale_resources(res, self.worker_count)
        return res


class CellRejection(EyvanModel):
    cell_id: _ScopeId
    code: InfeasibilityCode
    message: _Str512


class CandidateZone(EyvanModel):
    pool_id: _ScopeId
    zone: _ScopeId | None = None
    preferred: bool = False
    free_owned_cells: _NonNegInt = 0
    free_shared_cells: _NonNegInt = 0
    cooling_cells: _NonNegInt = 0
    consecutive_failures: _NonNegInt = 0


class WorkloadExplanation(_WorkloadBlockModel, _ObservedModel):
    workload_id: _Id96
    state: WorkloadState
    placeable: bool
    placement_cell_id: str | None = None
    code: InfeasibilityCode | None = None
    message: _Str512 | None = None
    cells: tuple[CellRejection, ...] = ()
    considered_cell_count: _NonNegInt = 0
    provisioning_cell_ids: tuple[str, ...] = ()
    scheduling_reason: str | None = None
    delivery_state: str | None = None
    delivery_attempts: _NonNegInt = 0
    delivery_error: str | None = Field(default=None, max_length=2000)
    candidate_zones: tuple[CandidateZone, ...] = ()

    @property
    def truncated_cell_count(self) -> int:
        return max(0, self.considered_cell_count - len(self.cells))


class WorkloadDispatchReservation(_CheckedModel, pre="dispatch reservation ", unq="lease_ids"):
    fence: _ReqId96
    outbox_id: _ReqId96
    outbox_attempt: _PosInt
    generation: _NonNegInt
    workload_attempt: _PosInt
    lease_ids: tuple[str, ...] = Field(min_length=1)
    reserved_at: datetime = Field(default_factory=utcnow)


class WorkloadTopologyCell(_CheckedModel, pre="topology ", req="cell_id", unq="worker_endpoints"):
    cell_id: _Id96
    generation: _PosInt
    runtime_process_count: int = Field(ge=1, le=10_000, strict=True)
    global_rank_offset: _NonNegInt
    worker_endpoints: tuple[str, ...] = ()

    def _check(self) -> None:
        ep = self.worker_endpoints
        if ep and len(ep) != self.runtime_process_count:
            raise ValueError("topology worker endpoints must match the cell runtime process count")


class WorkloadAttemptTopology(
    _WireOmitModel,
    _CheckedModel,
    pre="topology ",
    req="workload_id",
    omit_false="device_scope_hashes restore_uri_digests",
):
    workload_id: _Id96
    attempt: _PosInt
    generation: _PosInt
    cells: tuple[WorkloadTopologyCell, ...] = Field(min_length=1)
    total_rank_count: int = Field(ge=1, le=MAX_ATTEMPT_RANK_COUNT)
    digest: Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]
    frozen_at: datetime = Field(default_factory=utcnow)
    # Bind optional measurements without changing the rank digest used by existing log cursors.
    device_scope_hashes: tuple[Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")], ...] = Field(default=(), max_length=64)
    # Indexed by application rank, not physical host. Later saves replace the workload's URI.
    restore_uri_digests: tuple[Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")], ...] = Field(
        default=(), max_length=MAX_ATTEMPT_RANK_COUNT
    )

    def _check(self) -> None:
        ids = [c.cell_id for c in self.cells]
        _ok(len(set(ids)) == len(ids), "attempt topology cells must not repeat a cell id")
        _ok(ids == sorted(ids), "attempt topology cells must be ordered by cell id")
        offset = 0
        for cell in self.cells:
            _ok(cell.global_rank_offset == offset, "attempt topology rank offsets must be contiguous from zero")
            offset += cell.runtime_process_count
        _ok(offset == self.total_rank_count, "attempt topology total rank count must equal the sum of cell widths")
        _ok(len(self.restore_uri_digests) in {0, 1, offset}, "restore hints must cover the application rank space")
        exp = topology_digest(self.cells, total_rank_count=self.total_rank_count)
        _ok(self.digest == exp, "attempt topology digest does not describe its cells")

    @classmethod
    def freeze(
        cls,
        *,
        workload_id: str,
        attempt: int,
        generation: int,
        cells: tp.Sequence[WorkloadTopologyCell],
        frozen_at: datetime | None = None,
        resume_uri: str | None = None,
        chip_share: bool = False,
    ) -> WorkloadAttemptTopology:
        placed, off = [], 0
        for cell in sorted(cells, key=lambda c: c.cell_id):
            placed.append(cell.model_copy(update={"global_rank_offset": off}))
            off += cell.runtime_process_count
        mx = MAX_ATTEMPT_RANK_COUNT
        _ok(off <= mx, f"workload attempt declares {off} global ranks, above the {mx} rank ceiling")
        fr = tuple(placed)
        dig = topology_digest(fr, total_rank_count=off)
        kw: dict[str, tp.Any] = {"workload_id": workload_id, "attempt": attempt, "generation": generation, "cells": fr}
        if resume_uri and resume_uri.strip():
            # The native registry fans out whole slices and gangs only. Direct
            # launches and chip shares receive the base URI on one process.
            count = 1 if chip_share else off
            kw["restore_uri_digests"] = tuple(
                hashlib.sha256(rank_checkpoint_uri(resume_uri, rank if count > 1 else None).strip().encode()).hexdigest()
                for rank in range(count)
            )
        return cls(**kw, total_rank_count=off, digest=dig, frozen_at=frozen_at or utcnow())

    def matches_restore(self, rank: int, reported_digest: str) -> bool:
        """Check the dispatched address, not the contents of the checkpoint."""
        return (
            self.contains_rank(rank)
            and rank < len(self.restore_uri_digests)
            and reported_digest == self.restore_uri_digests[rank]
        )

    def cell_for_rank(self, rank: int) -> WorkloadTopologyCell | None:
        return next(
            (c for c in self.cells if c.global_rank_offset <= rank < c.global_rank_offset + c.runtime_process_count),
            None,
        )

    def contains_rank(self, rank: int) -> bool:
        return isinstance(rank, int) and not isinstance(rank, bool) and 0 <= rank < self.total_rank_count


def topology_digest(cells: tp.Sequence[WorkloadTopologyCell], *, total_rank_count: int) -> str:
    """Return the stable ``sha256:`` digest of one ordered attempt topology."""
    payload = {"total_rank_count": total_rank_count, "cells": [c.model_dump(mode="json") for c in cells]}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return f"sha256:{hashlib.sha256(raw).hexdigest()}"


class TrainingOutputApproval(BaseModel):
    """An exact output and aggregate Spot allowance. Set on records by admission, never via workload specs."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)
    workload_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$")
    generation: int = Field(ge=1, le=2**63 - 1)
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    max_estimated_cost_usd: float = Field(gt=0)
    max_retries: int = Field(ge=0, le=10)


class VerifiedTrainingOutput(TrainingOutputApproval):
    """The publisher, not the submitting client, sets the last permitted start time."""

    expires_at_epoch_s: int = Field(default=0, ge=0, le=253402300799)

    def expired(self, now: datetime) -> bool:
        return now.timestamp() >= self.expires_at_epoch_s


class QueuePriorityChange(_CheckedModel, req="actor reason", no_ctrl="actor reason"):
    """One generation's queue-only override. The submitted spec remains the source of execution rights."""

    revision: _PosInt
    generation: _PosInt
    actor: _Str256
    reason: _Str512
    band: Literal["batch", "interactive", "production", "debug", "short"]
    intra_band_priority: int = Field(strict=True, ge=0, le=1000)
    changed_at: _AwareDt
    expires_at: _OptAwareDt = None

    @property
    def scheduler_band(self) -> PriorityBand:
        return PriorityBand.INTERACTIVE if self.band in ("short", "debug") else PriorityBand(self.band)


@_cfg(
    omit="reclaim_deadline_at reclaim_requested_by training_output priority_change "
    "checkpoint_layout_digest resolved_pool_id"
)
class WorkloadRecord(_WireOmitModel, _ScopedModel, _TimestampedModel, _WorkloadBlockModel):
    id: _Id96
    spec: WorkloadDefinition
    # Admission evidence is not part of the user-supplied workload spec or labels.
    resolved_pool_id: str | None = Field(default=None, min_length=1, max_length=192)
    priority_change: QueuePriorityChange | None = None
    state: WorkloadState = WorkloadState.PENDING
    attempt: int = 1
    failure_count: _NonNegInt = 0
    capacity_loss_count: _NonNegInt = 0
    preemption_count: _NonNegInt = 0
    generation: int = 1
    lease_id: str | None = None
    lease_ids: tuple[str, ...] = ()
    dispatch_reservation: WorkloadDispatchReservation | None = None
    remote_id: str | None = None
    service_endpoint: _Str512 | None = None
    checkpoint_uri: str | None = None
    # Frozen before submit, so a later checkpoint receipt never needs live cell observations.
    checkpoint_layout_digest: Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")] | None = None
    failure_reason: str | None = None
    scheduling_reason: str | None = None
    preemption_id: _Id96 | None = None
    reclaim_deadline_at: datetime | None = None
    reclaim_requested_by: _Str256 | None = None
    training_output: VerifiedTrainingOutput | None = None
    parent_workload_id: _Id96 | None = None
    schedulable: bool = True
    coordination_kind: CoordinationKind | None = None
    depends_on: tuple[str, ...] = ()
    created_by: _Str256

    def queue_override(self, now: datetime, ceiling: int) -> QueuePriorityChange | None:
        change = self.priority_change
        if (
            change is None
            or self.state is not WorkloadState.PENDING
            or self.generation != change.generation
            or change.intra_band_priority > ceiling
            or (change.expires_at is not None and now >= change.expires_at)
        ):
            return None
        return change

    def loss_retry_budget(self, *, provider_preempted: bool) -> tuple[int, int]:
        """Return used and allowed retries. Approved evaluations share one budget across Spot loss causes."""
        if self.training_output is not None:
            return self.capacity_loss_count + self.preemption_count, self.training_output.max_retries
        if provider_preempted:
            return self.preemption_count, self.spec.max_preemption_retries
        return self.capacity_loss_count, self.spec.max_retries

    @model_validator(mode="after")
    def validate_identity(self) -> WorkloadRecord:
        if not _req_ok(self.id, self.org_id, self.project_id, self.created_by):
            _check_fields(self, ("id", "org_id", "project_id", "created_by"), prefix="workload ")
        if self.lease_ids:
            _validate_strings(self.lease_ids, "workload lease ids", unique=True, dup_label="workload lease_ids")
            _ok(self.lease_id is not None, "workload lease_ids require lease_id")
            _ok(self.lease_id == self.lease_ids[0], "workload lease_id must be the first workload lease_ids entry")
        if self.queue_admission_denial is not None:
            if self.autoscale_block_reason is not AutoscaleBlockReason.QUEUE_ADMISSION_DENIED:
                raise ValueError("queue_admission_denial requires autoscale_block_reason queue_admission_denied")
        return self


class AvailabilityPolicy(EyvanModel):
    evidence_decay: float = Field(default=0.98, gt=0, le=1)
    max_backoff_s: int = Field(default=3600, ge=1, le=86_400)
    backoff_base_s: dict[str, int] = Field(default_factory=lambda: {"stockout": 60, "host_fault": 300})
    default_backoff_s: int = Field(default=15, ge=1, le=86_400)

    @model_validator(mode="after")
    def validate_policy(self) -> AvailabilityPolicy:
        mx = self.max_backoff_s
        for k, s in self.backoff_base_s.items():
            _ok(k and k == k.strip(), "availability policy outcome names must be non-empty and trimmed")
            _ok(1 <= s <= mx, f"backoff base for {k!r} must be between 1 and max_backoff_s ({mx})")
        _ok(self.default_backoff_s <= mx, "default backoff must not exceed max_backoff_s")
        return self


class CapacityBeliefState(EyvanModel):
    success_evidence: _PosFloat = 1.0
    failure_evidence: _PosFloat = 1.0
    provision_latencies_s: tuple[float, ...] = ()
    interruptions: _NonNegFloat = 0
    successful_hours: _NonNegFloat = 0
    consecutive_failures: _NonNegInt = 0
    cooldown_until: datetime | None = None
    last_observed_at: datetime | None = None


class _CapacityTemplateModel(_WireOmitModel, _TimestampedModel):
    automatic_project_id: _ReqScopeId | None = None
    automatic_policy_id: _ReqScopeId | None = None
    provider: str
    capacity_backend: str | None = None
    provider_project: str | None = None
    region: str
    zone: str | None = None
    capacity: CanonicalResourceLimits
    allocatable: CanonicalResourceLimits
    unit_prices: dict[str, float] = Field(default_factory=dict)
    accelerator_type: str | None = None
    capacity_class: CanonicalCapacityClass = CapacityClass.ON_DEMAND
    executor: CanonicalExecutor = "eyvan-native"
    provider_options: JsonDocument = Field(default_factory=dict)
    runtime: NativeRuntimeConfig = Field(default_factory=NativeRuntimeConfig)
    labels: dict[str, str] = Field(default_factory=dict)
    topology: dict[str, str] = Field(default_factory=dict)
    max_replica_resources: CanonicalResourceLimits | None = None
    max_gang_replicas: _PosInt | None = None
    chip_sharing: bool = False
    availability_policy: AvailabilityPolicy = Field(default_factory=AvailabilityPolicy)
    max_hold_s: Annotated[int, Field(ge=60)] | None = None


_CAPACITY_TEMPLATE_KEYS = tuple(k for k in _CapacityTemplateModel.model_fields if k not in {"created_at", "updated_at"})


@_cfg(
    omit="provider_failure_occurred_at provider_failure_event_id provider_failure_generation "
    "allocated active_workloads active_projects automatic_project_id automatic_policy_id automatic_org_id"
)
class CellRecord(_CapacityTemplateModel, omit_false="chip_sharing"):
    id: _Id96
    automatic_org_id: _ReqScopeId | None = None
    state: CellState = CellState.REGISTERING
    endpoint: str | None = None
    pool_id: str | None = None
    autoscale_request_workload_id: _Id96 | None = None
    worker_count: int = Field(default=1, ge=1, le=10_000, strict=True)
    provider_phase: CapacityStatus | None = None
    provider_failure_code: CapacityProviderFailureCode | None = None
    provider_failure_occurred_at: datetime | None = None
    provider_failure_event_id: Annotated[str, Field(min_length=1, max_length=192)] | None = None
    provider_failure_generation: _PosInt | None = None
    observed_tpu_vms: _PosInt | None = None
    runtime_process_count: int = Field(default=1, ge=1, le=10_000, strict=True)
    materialized_assets: tuple[str, ...] = ()
    provider_phase_started_at: datetime | None = None
    unavailable_reason: str | None = None
    unavailable_detail: str | None = Field(default=None, max_length=2048)
    availability: CapacityBeliefState = Field(default_factory=CapacityBeliefState)
    generation: int = 1
    idle_since: datetime | None = None
    last_heartbeat_at: datetime | None = None
    billing_started_at: datetime | None = None
    billing_ticked_at: datetime | None = None
    billed_seconds: _NonNegFloat = 0.0
    idle_seconds: _NonNegFloat = 0.0
    allocated: CanonicalResourceLimits | None = None
    active_workloads: int | None = None
    active_projects: tuple[str, ...] | None = None

    def hourly_cost(self) -> float:
        q = resource_quantities(self.capacity)
        return costing.total(*(price * q.get(res, 0.0) for res, price in self.unit_prices.items()))

    @model_validator(mode="before")
    @classmethod
    def upgrade_legacy_runtime_widths(cls, value: tp.Any) -> tp.Any:
        if not isinstance(value, dict) or ("worker_count" in value and "runtime_process_count" in value):
            return value
        if not is_json_object(value):
            return value
        up, opts = dict(value), value.get("provider_options")
        if "worker_count" not in value and is_json_object(opts) and "node_count" in opts:
            nc = opts["node_count"]
            _ok(_pos_int(nc), "GCP TPU provider_options.node_count must be a positive integer")
            up["worker_count"] = nc
        if "runtime_process_count" not in value:
            if _pos_int(obs := value.get("observed_tpu_vms")):
                up["runtime_process_count"] = obs
            elif value.get("provider") == "manual" and is_json_object(opts):
                if isinstance(hosts := opts.get("hosts"), list) and hosts:
                    up["runtime_process_count"] = len(hosts)
        return up

    @model_validator(mode="after")
    def validate_provider_identity(self) -> CellRecord:
        ex, cb, pp, z, at = self.executor, self.capacity_backend, self.provider_project, self.zone, self.accelerator_type
        ep, pid, aw = self.endpoint, self.pool_id, self.autoscale_request_workload_id
        if not _req_ok(self.id, self.provider, self.region, ex):
            _check_fields(self, ("id", "provider", "region", "executor"), prefix="cell ")
        if not _opt_ok(cb, pp, z, at, ep, pid, aw):
            _check_fields(self, (), _CELL_OPT_FIELDS, prefix="cell ")
        _ok(aw is None or pid is not None, "autoscale request workload id requires a capacity pool")
        scope = (self.automatic_org_id, self.automatic_project_id, self.automatic_policy_id)
        if any(scope) and (not all(scope) or not pid):
            raise ValueError("automatic cells require a pool, organization, project and policy")
        if ex in {"native-local", "eyvan-native"} and self.max_gang_replicas not in {None, 1}:
            raise ValueError(f"{ex} cells support exactly one gang replica")
        rt_ne = not self.runtime.is_empty
        _ok(not rt_ne or ex == "eyvan-native", "native runtime configuration requires executor eyvan-native")
        _ok(self.provider != "gcp" or (pp and z), "GCP cells require provider_project and zone")
        _ok(cb not in {"gcp-tpu", "gcp-attach"} or at, "GCP TPU cells require accelerator_type")
        w, opts, tpu_be = self.worker_count, self.provider_options, cb in {"gcp-tpu", "tpu"}
        if tpu_be:
            nc = opts.get("node_count", 1) if opts else 1
            _ok(_pos_int(nc), "GCP TPU provider_options.node_count must be a positive integer")
            _ok(nc == w, "cell worker_count must match provider_options.node_count")
        np = opts.get("node_prefix") if opts else None
        _ok(w != 1 or np is None, "provider_options.node_prefix requires worker_count greater than one")
        if w > 1:
            caps = backend_capabilities(cb)
            _ok(caps.multi_worker_cells, f"capacity backend {cb!r} does not build cells spanning several machines")
            _ok(ex == "eyvan-native", "multi-worker cells require the eyvan-native executor")
            mw = caps.max_workers_per_cell
            _ok(w <= mw, f"capacity backend {cb!r} builds at most {mw} workers per cell")
            if tpu_be:
                ok_np = isinstance(np, str) and np.strip() and np == np.strip()
                _ok(ok_np, "multi-worker GCP TPU cells require provider_options.node_prefix")
        if self.labels:
            if (d := self.labels.get(WORKER_COUNT_LABEL)) is not None and d != str(w):
                raise ValueError(f"cell label {WORKER_COUNT_LABEL!r} must match worker_count")
            _validate_str_dict(self.labels, "cell labels")
        if self.unit_prices:
            _validate_string_map(self.unit_prices, "unit prices", nonneg_msg="cell unit prices must be non-negative")
        if opts:
            _validate_string_map(opts, "provider options", check_str=False)
            if rt_ne and opts.get("startup_script") is not None:
                raise ValueError("use runtime.init_commands instead of provider_options.startup_script")
        if self.topology:
            _validate_str_dict(self.topology, "cell topology")
        al = self.allocatable
        _ok(_has_positive_resource(self.capacity), "cell capacity must contain a positive resource quantity")
        _ok(_has_positive_resource(al), "cell allocatable capacity must contain a positive resource quantity")
        _validate_resource_fits(al, self.capacity, "allocatable", "cell capacity")
        if (mr := self.max_replica_resources) is not None:
            _ok(_has_positive_resource(mr), "max per-replica resources must contain a positive quantity")
            _validate_resource_fits(mr, al, "max per-replica", "allocatable capacity")
        return self


class CapacityPoolRecord(
    _CapacityTemplateModel,
    _CheckedModel,
    omit="provider_account automatic_project_id automatic_policy_id",
    omit_false="chip_sharing",
):
    id: str = Field(max_length=192)
    fleet_name: _Id96
    node_type: _Id96
    owner_org_id: _ScopeId | None = None
    provider_account: str | None = Field(default=None, max_length=320)
    agent_endpoint: str
    quota_group: str | None = Field(default=None, max_length=192)
    quota_limit: _NonNegInt | None = None
    quota_units_per_cell: _PosInt | None = None
    min_cells: _NonNegInt = 0
    warm_windows: tuple[WarmWindow, ...] = ()
    initial_cells: _NonNegInt | None = None
    max_cells: int = Field(default=1, ge=0, le=10_000)
    idle_timeout_s: _NonNegFloat = 3600
    queue_timeout_s: _PosFloat | None = None
    provisioning_timeout_s: _PosFloat = 1800
    upscaling_speed: _PosFloat = 1.0
    launch_batch: _PosInt = 5
    shrink_stabilization_s: _NonNegFloat = 300.0
    demand_below_supply_since: datetime | None = None
    enabled: bool = True
    initialized_at: datetime | None = None
    generation: _PosInt = 1

    def _cell_kwargs(self, **overrides: tp.Any) -> dict[str, tp.Any]:
        org = self.owner_org_id if self.automatic_project_id is not None else None
        return {**{k: getattr(self, k) for k in _CAPACITY_TEMPLATE_KEYS}, "automatic_org_id": org, **overrides}

    def _check(self) -> None:
        if self.capacity_class is CapacityClass.FLEX_START and self.max_hold_s is None:
            raise ValueError(
                "a flex_start pool must declare max_hold_s: the provider returns the capacity after a "
                "bounded window whether or not the job is finished, and a scheduler that does not know "
                "the window places work that cannot finish on it"
            )
        req_f = ("id", "fleet_name", "node_type", "provider", "region", "executor", "agent_endpoint")
        opt_f = ("provider_project", "capacity_backend", "zone", "accelerator_type")
        _check_fields(self, req_f, opt_f, prefix="capacity pool ")
        if not _SAFE_FLEET_COMPONENT.fullmatch(self.fleet_name):
            raise ValueError("fleet name must contain only lowercase letters, digits, and hyphens")
        if not _SAFE_FLEET_COMPONENT.fullmatch(self.node_type):
            raise ValueError("node type must contain only lowercase letters, digits, and hyphens")
        if (acct := self.provider_account) is not None:
            _ok(acct and acct == acct.strip(), "provider account must be non-empty and trimmed")
            _ok(re.fullmatch(_EMAIL_PATTERN, acct), "provider account must be a valid email or service account address")
        mn, mx, ic = self.min_cells, self.max_cells, self.initial_cells
        _ok(mn <= mx, "capacity pool min_cells must not exceed max_cells")
        _ok(ic is None or mn <= ic <= mx, "capacity pool initial_cells must be between min_cells and max_cells")
        if self.capacity_backend == "gcp-tpu":
            nc = self.provider_options.get("node_count", 1)
            if not (_pos_int(nc) and nc == 1):
                raise ValueError("GCP TPU capacity pool provider_options.node_count must be exactly one when set")
            np = self.provider_options.get("node_prefix")
            _ok(np is None, "GCP TPU capacity pool provider_options.node_prefix is autoscaler-owned")
        qg, ql, qu = self.quota_group, self.quota_limit, self.quota_units_per_cell
        if qg is not None or ql is not None or qu is not None:
            if qg is None or ql is None or qu is None:
                raise ValueError("quota_group, quota_limit, and quota_units_per_cell must be configured together")
            _ok(qg and qg == qg.strip(), "GCP TPU quota group must be non-empty and trimmed")
            is_tpu = self.provider == "gcp" and self.capacity_backend == "gcp-tpu"
            _ok(is_tpu, "shared TPU quota budgets require provider gcp with capacity_backend gcp-tpu")
            _ok(self.initial_target * qu <= ql, "capacity pool initial quota demand exceeds quota_limit")
        CellRecord(id="capacity-pool-template", endpoint=self.agent_endpoint, pool_id=self.id, **self._cell_kwargs())

    @property
    def initial_target(self) -> int:
        return self.min_cells if self.initial_cells is None else self.initial_cells

    def warm_floor(self, now: datetime) -> int:
        return max((self.min_cells, *(w.min_cells for w in self.warm_windows if w.covers(now))))

    @property
    def template_fingerprint(self) -> str:
        inc = set(_POOL_FINGERPRINT_FIELDS) | ({"provider_account"} if self.provider_account is not None else set())
        if self.automatic_project_id is not None:
            inc.update(("owner_org_id", "automatic_project_id", "automatic_policy_id"))
        raw = json.dumps(
            self.model_dump(mode="json", include=inc), sort_keys=True, separators=(",", ":"), ensure_ascii=True
        )
        return hashlib.sha256(raw.encode()).hexdigest()

    @property
    def hosts_multi_worker_cells(self) -> bool:
        return backend_capabilities(self.capacity_backend).multi_worker_cells and self.executor == "eyvan-native"

    def make_cell(
        self, cell_id: str, *, worker_count: int = 1, autoscale_request_workload_id: str | None = None
    ) -> CellRecord:
        w = worker_count
        _ok(_pos_int(w), "capacity cell worker_count must be a positive integer")
        opts = {k: v for k, v in self.provider_options.items() if k != "node_count"}
        if w > 1:
            if self.provider != "gcp" or self.capacity_backend != "gcp-tpu":
                raise ValueError("multi-worker cells require a GCP TPU capacity pool")
            _ok(self.executor == "eyvan-native", "multi-worker cells require the eyvan-native executor")
            mw = MAX_GCP_TPU_MULTISLICE_WORKERS
            _ok(w <= mw, f"GCP TPU multislice worker_count must not exceed {mw}")
            opts["node_count"] = w
            opts["node_prefix"] = _tpu_node_prefix(cell_id)
        mr = scale_resources(self.max_replica_resources, w) if self.max_replica_resources is not None else None
        lbls = {**self.labels, "eyvan_fleet": self.fleet_name, POOL_LABEL: self.id}
        lbls |= {POOL_TEMPLATE_LABEL: self.template_fingerprint, WORKER_COUNT_LABEL: str(w)}
        kw = self._cell_kwargs(
            capacity=scale_resources(self.capacity, w), allocatable=scale_resources(self.allocatable, w)
        )
        kw |= {"id": cell_id, "endpoint": self.agent_endpoint, "pool_id": self.id, "worker_count": w}
        kw |= {"provider_options": opts, "labels": lbls, "max_replica_resources": mr}
        return CellRecord(**kw, autoscale_request_workload_id=autoscale_request_workload_id)


def validate_capacity_pool_quota_groups(pools: tp.Iterable[CapacityPoolRecord]) -> None:
    """Validate finite GCP TPU budgets shared by multiple autoscaling pools."""
    grouped: dict[str, list[CapacityPoolRecord]] = {}
    for pool in pools:
        if pool.quota_group is not None:
            grouped.setdefault(pool.quota_group, []).append(pool)
    for g, members in grouped.items():
        limits = {p.quota_limit for p in members}
        _ok(len(limits) == 1, f"quota group {g!r} must use one quota_limit across every pool")
        scopes = {
            (p.provider, p.capacity_backend, p.provider_project, p.region, p.zone, p.capacity_class.value)
            for p in members
        }
        _ok(len(scopes) == 1, f"quota group {g!r} cannot span distinct GCP TPU quota scopes")
        ql = next(iter(limits))
        assert ql is not None
        u = sum(p.initial_target * (p.quota_units_per_cell or 0) for p in members)
        _ok(u <= ql, f"quota group {g!r} initial capacity requires {u} quota units, but quota_limit is {ql}")


class LeaseRecord(_WireOmitModel, _ScopedModel, _TimestampedModel, omit="settlement_budget_period_id tpu_chips"):
    id: _Id96
    workload_id: _Id96
    cell_id: _Id96
    cell_generation: _PosInt = 1
    state: LeaseState = LeaseState.PENDING
    resources: ResourceGang
    hourly_cost: _NonNegFloat = 0
    reserved_cost: _NonNegFloat = 0
    resource_hours_reserved: CanonicalResourceHours = Field(default_factory=ResourceHours)
    settled_cost: _NonNegFloat = 0
    accelerator_hours_settled: dict[str, float] = Field(default_factory=dict)
    settlement_reason: str | None = None
    settled_at: datetime | None = None
    settlement_budget_period_id: _ReqId64 | None = None
    run_started_at: datetime | None = None
    queued_seconds: _NonNegFloat = 0
    running_seconds: _NonNegFloat = 0
    generation: int = 1
    fencing_token: str
    group_id: _ScopeId | None = None
    group_index: _NonNegInt = 0
    revocation_reason: Literal["preemption"] | None = None
    tpu_chips: tuple[int, ...] | None = None
    expires_at: datetime

    @model_validator(mode="after")
    def validate_settlement(self) -> LeaseRecord:
        if not _req_ok(self.id, self.workload_id, self.cell_id, self.org_id, self.project_id, self.fencing_token):
            flds = ("id", "workload_id", "cell_id", "org_id", "project_id", "fencing_token")
            _check_fields(self, flds, prefix="lease ")
        if (gid := self.group_id) is not None:
            _ok(gid and gid == gid.strip(), "lease group id must be non-empty and trimmed")
        if ah := self.accelerator_hours_settled:
            _ok(all(v >= 0 for v in ah.values()), "settled accelerator hours must be non-negative")
        if self.settled_at is None:
            if self.settled_cost or ah or self.settlement_reason is not None:
                raise ValueError("lease settlement values require settled_at")
        else:
            _ok(self.settlement_reason is not None, "settled leases require a settlement reason")
        return self


@_cfg("policy ", "org_id project_id updated_by", "", "allowed_providers allowed_regions denied_accelerator_types")
class PolicyRecord(_ScopedModel, _RevisionedModel, _CheckedModel):
    allowed_providers: tuple[str, ...] = ()
    allowed_regions: tuple[str, ...] = ()
    allowed_capacity_classes: tuple[CanonicalCapacityClass, ...] = ()
    denied_accelerator_types: tuple[str, ...] = ()
    max_priority: int = Field(default=1000, ge=0, le=1000)
    allowed_secret_references: tuple[str, ...] = ()
    preemption_enabled: bool = True
    cross_region_transfer_policy: CrossRegionTransferPolicy = CrossRegionTransferPolicy.ALLOW
    cross_region_allowed_buckets: tuple[str, ...] = ()
    cross_region_allow_multiregion: bool = True

    def _check(self) -> None:
        validate_gcs_bucket_names(self.cross_region_allowed_buckets, field_name="cross-region allowed buckets")
        if self.allowed_secret_references:
            from eyvan.secrets import validate_secret_reference

            _validate_strings(self.allowed_secret_references, "allowed secret references")
            for reference in self.allowed_secret_references:
                validate_secret_reference(reference, policy_root=True)


class ScopeQuota(_QuotaScopeModel):
    scope: Literal["org", "project", "principal"]
    quota: QuotaRecord | None = None


class EffectiveQuota(_QuotaScopeModel, _CheckedModel):
    scopes: tuple[ScopeQuota, ...] = ()

    @property
    def unlimited(self) -> bool:
        return all(entry.quota is None for entry in self.scopes)

    def _check(self) -> None:
        order = [entry.scope for entry in self.scopes]
        if order != sorted(order, key=("org", "project", "principal").index):
            raise ValueError("effective quota scopes must be ordered org, project, principal")


@_cfg("quota ", "org_id updated_by", "project_id principal_id", "constrained_resources")
class QuotaRecord(_QuotaScopeModel, _RevisionedModel, _CheckedModel):
    limits: CanonicalResourceLimits
    constrained_resources: tuple[str, ...] = ()
    artifact_bytes_limit: _NonNegInt | None = None
    weight: _PosFloat = 1.0

    @model_validator(mode="before")
    @classmethod
    def infer_constrained_resources(cls, value: tp.Any) -> tp.Any:
        if not isinstance(value, tp.Mapping) or "constrained_resources" in value:
            return value
        lim, names = value.get("limits"), set[str]()
        if isinstance(lim, ResourceVector):
            names |= (lim.model_fields_set - {"custom"}) | (
                set(lim.custom) if "custom" in lim.model_fields_set else set()
            )
        elif isinstance(lim, tp.Mapping):
            names |= {str(n) for n in lim if n != "custom"}
            if isinstance(c := lim.get("custom"), tp.Mapping):
                names |= {str(n) for n in c}
        return {**value, "constrained_resources": tuple(sorted(names))}

    def _check(self) -> None:
        if self.constrained_resources:
            if unk := sorted(set(self.constrained_resources) - {"cpu", "memory_gib", "gpu", "tpu", *self.limits.custom}):
                raise ValueError(f"quota constrained resource {unk[0]!r} is missing from limits")
        _ok(self.principal_id is None or self.project_id is not None, "principal quota scope requires project_id")


class _TenantEntityModel(_TimestampedModel, _CheckedModel, mp="labels"):
    id: _ScopeId
    display_name: _Str200 = ""
    owner: _SubjectStr
    labels: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True
    created_by: _SubjectStr


class OrganizationRecord(_TenantEntityModel, pre="organization ", req="id owner created_by"):
    pass


class ProjectRecord(_TenantEntityModel, pre="project ", req="org_id id owner created_by"):
    org_id: _ScopeId
    trusted_for_callables: bool = False

    @property
    def key(self) -> tuple[str, str]:
        return self.org_id, self.id


class _BudgetBase(EyvanModel):
    limit: _NonNegFloat
    spent: _NonNegFloat = 0
    period: str = "monthly"
    period_started_at: datetime | None = None
    alert_thresholds: tuple[float, ...] = ()
    alerted_thresholds: tuple[float, ...] = ()
    hard_limit: bool = True

    @property
    def utilization(self) -> float:
        return 0.0 if self.limit <= 0 else self.spent / self.limit


@_cfg("budget ", "org_id project_id currency period updated_by", omit="settlement_period_id period_opening_spent")
class BudgetRecord(_WireOmitModel, _ScopedModel, _RevisionedModel, _BudgetBase, _CheckedModel):
    accelerator_hour_limits: dict[str, float] = Field(default_factory=dict)
    accelerator_hours_spent: dict[str, float] = Field(default_factory=dict)
    currency: str = Field(default="USD", min_length=3, max_length=3)
    settlement_period_id: _ReqId64 | None = None
    period_opening_spent: _NonNegFloat | None = None

    def _check(self) -> None:
        _ok(self.currency == "USD", "Eyvan v0 budgets support only USD")
        for m, lbl in (
            (self.accelerator_hour_limits, "accelerator-hour limits"),
            (self.accelerator_hours_spent, "accelerator-hour spend"),
        ):
            _validate_string_map(m, lbl, nonneg_msg=f"{lbl} must be non-negative")
        if ts := self.alert_thresholds:
            _ok(all(0 < t <= 1 for t in ts), "budget alert thresholds must be fractions in (0, 1]")
            _ok(len(set(ts)) == len(ts), "budget alert thresholds must not repeat")
        if self.alerted_thresholds and (unk := sorted(set(self.alerted_thresholds) - set(self.alert_thresholds))):
            raise ValueError(f"budget records an alert for undeclared threshold {unk[0]}")

    def thresholds_crossed_by(self, spent: float) -> tuple[float, ...]:
        if self.limit <= 0:
            return ()
        fraction, already = spent / self.limit, set(self.alerted_thresholds)
        return tuple(sorted(t for t in self.alert_thresholds if t <= fraction and t not in already))


class PoolEstimate(EyvanModel):
    pool_id: str
    accelerator_type: str | None = None
    capacity_class: str
    region: str
    zone: str | None = None
    cells: _PosInt
    hourly_cost: _NonNegFloat
    estimated_cost: _NonNegFloat
    price_source: str | None = None


class WorkloadEstimate(_PlainScopedModel):
    estimated_duration_seconds: _PosInt
    candidates: tuple[PoolEstimate, ...] = ()
    budget_limit: float | None = None
    budget_spent: float | None = None
    budget_hard_limit: bool = True
    budget_blocked_pool_ids: tuple[str, ...] = ()
    unpriced_pool_ids: tuple[str, ...] = ()

    @property
    def cheapest(self) -> PoolEstimate | None:
        return self.candidates[0] if self.candidates else None


class QueueTrendPoint(EyvanModel):
    started_at: datetime
    submitted: _NonNegInt
    admitted: _NonNegInt


class QueueTrend(EyvanModel):
    observed_at: datetime
    bucket_seconds: _PosFloat
    points: tuple[QueueTrendPoint, ...] = ()


class PoolFreeCells(EyvanModel):
    pool: str
    # Ready cells nobody holds, keyed by how many workers one cell has.
    free_cells: dict[int, int] = Field(default_factory=dict)


class WaitingHardware(EyvanModel):
    fleet: str
    accelerator_type: str
    workloads: _NonNegInt


class CapacityAvailability(EyvanModel):
    observed_at: datetime
    pools: tuple[PoolFreeCells, ...] = ()
    # This project's own queue, or None when the caller may submit to the project but not read it.
    waiting: tuple[WaitingHardware, ...] | None = None


class FederatedBudgetStatus(_PlainScopedModel):
    home_plane_id: str | None = None
    limit: _NonNegFloat
    local_spent: _NonNegFloat
    granted_away: _NonNegFloat
    reported_peer_spend: _NonNegFloat
    total_spent: _NonNegFloat
    active_grants: _NonNegInt
    stale_reports: _NonNegInt


class BudgetStatus(_PlainScopedModel, _BudgetBase):
    spent: _NonNegFloat
    currency: str = "USD"
    period_ends_at: datetime | None = None
    forecast: float | None = None

    @property
    def forecast_exceeds_limit(self) -> bool:
        return self.forecast is not None and self.limit > 0 and self.forecast > self.limit


class AuditEvent(EyvanModel):
    id: _Id96
    sequence: int = 0
    timestamp: datetime = Field(default_factory=utcnow)
    actor: str
    org_id: _ScopeId | None = None
    project_id: _ScopeId | None = None
    entity_type: _Id64
    entity_id: _Str256
    action: str
    previous_state: str | None = None
    new_state: str | None = None
    payload: JsonDocument = Field(default_factory=dict)


class PoolWarmth(EyvanModel):
    pool_id: str
    floor: _NonNegInt
    window_active: bool = False
    warm_cells: _NonNegInt
    provisioning_cells: _NonNegInt = 0
    warm_idle_cells: _NonNegInt
    hourly_cost: _NonNegFloat = 0.0

    @property
    def satisfied(self) -> bool:
        return self.warm_cells >= self.floor


class RegionCarbon(EyvanModel):
    region: str
    intensity: float | None = None
    source: str | None = None
    observed_at: datetime | None = None
    reason: str | None = None
    detail: str = ""


class CarbonReport(_ObservedModel):
    regions: tuple[RegionCarbon, ...] = ()

    @property
    def configured(self) -> bool:
        return any(region.intensity is not None for region in self.regions)


class PoolLaunchLatency(EyvanModel):
    pool_id: str
    accelerator_type: str | None = None
    p95_seconds: float | None = None
    median_seconds: float | None = None
    slowest_seconds: float | None = None
    samples: _NonNegInt = 0
    cells_in_cooldown: _NonNegInt = 0


class LaunchLatencyReport(_ObservedModel):
    pools: tuple[PoolLaunchLatency, ...] = ()

    @property
    def unmeasured(self) -> tuple[PoolLaunchLatency, ...]:
        return tuple(pool for pool in self.pools if pool.samples == 0)


class WarmthReport(_ObservedModel):
    pools: tuple[PoolWarmth, ...] = ()

    @property
    def unsatisfied(self) -> tuple[PoolWarmth, ...]:
        return tuple(pool for pool in self.pools if not pool.satisfied)

    @property
    def warm_hourly_cost(self) -> float:
        return costing.total(*(pool.hourly_cost for pool in self.pools))


class _BillingSummaryModel(EyvanModel):
    cells: _NonNegInt
    idle_seconds: _NonNegFloat
    accrued_cost: _NonNegFloat
    idle_cost: _NonNegFloat


class CellBillingAccrual(_BillingSummaryModel):
    accrued_seconds: _NonNegFloat


class CellBillingReport(_BillingSummaryModel):
    pool_id: str | None = None
    billed_seconds: _NonNegFloat
    unpriced_cells: _NonNegInt


class SubjectUsageRecord(_PlainScopedModel):
    subject: str
    workloads: _NonNegInt
    settled_workloads: _NonNegInt
    leases: _NonNegInt
    accelerator_hours: _NonNegFloat
    running_seconds: _NonNegFloat
    queued_seconds: _NonNegFloat
    settled_cost: _NonNegFloat
    unpriced_leases: _NonNegInt
    first_submitted_at: datetime | None = None
    last_submitted_at: datetime | None = None


class ProjectUsageReport(_PlainScopedModel):
    observed_at: datetime
    subjects: tuple[SubjectUsageRecord, ...] = ()

    @property
    def total_cost(self) -> float:
        return sum(subject.settled_cost for subject in self.subjects)


class WorkloadSpendRecord(EyvanModel):
    workload_id: str
    state: str
    accelerator_hours: dict[str, float] = Field(default_factory=dict)
    settled: _NonNegFloat = 0
    priced: bool = False
    reserved: _NonNegFloat = 0
    leases: _NonNegInt = 0
    shape: str | None = None
    capacity_class: str | None = None
    on_demand_hourly: _NonNegFloat | None = None
    on_demand_source: str = ""


@_cfg("webhook ", "id url", "", "entity_types actions")
class WebhookRecord(_ScopedModel, _TimestampedModel, _CheckedModel):
    id: _Id96
    url: str = Field(min_length=1, max_length=2048)
    secret: str = Field(min_length=16, max_length=256)
    # A dedicated personal receiver is never a project audit subscription.
    watch_subject: Annotated[str, Field(pattern=TEAM_SUBJECT_PATTERN)] | None = None
    entity_types: tuple[str, ...] = ()
    actions: tuple[str, ...] = ()
    enabled: bool = True
    delivered_sequence: _NonNegInt = 0
    consecutive_failures: _NonNegInt = 0
    disabled_reason: _Str512 | None = None
    created_by: _Str256

    def _check(self) -> None:
        _ok(not (self.enabled and self.disabled_reason is not None), "an enabled webhook has no disabled reason")

    def redacted(self) -> WebhookRecord:
        return self.model_copy(update={"secret": "*" * 16})


class ArtifactCollection(EyvanModel):
    collected_uris: tuple[str, ...] = ()
    reclaimed_bytes: _NonNegInt = 0
    held: _NonNegInt = 0
    referenced: _NonNegInt = 0
    within_grace: _NonNegInt = 0
    capped: bool = False
    dry_run: bool = True


class ArtifactUsage(EyvanModel):
    org_id: str
    project_id: str | None = None
    artifact_count: _NonNegInt
    stored_bytes: _NonNegInt
    quota_bytes: _NonNegInt | None = None


class ArtifactInventoryEntry(EyvanModel):
    uri: str = Field(min_length=1, max_length=512)
    status: ArtifactInventoryStatus
    indexed_size_bytes: _NonNegInt | None = None
    observed_size_bytes: _NonNegInt | None = None
    lifecycle_state: ManagedArtifactState | None = None
    indexed_object_version: _SubjectStr | None = None
    observed_object_version: _SubjectStr | None = None
    reindexed: bool = False


class ArtifactInventoryReport(_ReqScopedModel):
    entries: tuple[ArtifactInventoryEntry, ...] = ()
    next_cursor: _Str512 | None = None
    dry_run: bool = True
    reindexed_count: _NonNegInt = 0


class ArtifactHold(EyvanModel):
    reason: str = Field(min_length=1, max_length=512)
    held_by: _ReqScopeId
    created_at: datetime = Field(default_factory=utcnow)
    expires_at: datetime | None = None

    def active_at(self, moment: datetime) -> bool:
        return self.expires_at is None or moment < self.expires_at


@_cfg("managed artifact ", "uri kind org_id project_id", "sha256 object_version deletion_claim_id quarantine_reason")
class ManagedArtifactRecord(_ScopedModel, _TimestampedModel, _CheckedModel):
    uri: _Str512
    kind: _Id32
    state: ManagedArtifactState = ManagedArtifactState.QUARANTINED
    record_generation: _PosInt = 1
    size_bytes: _NonNegInt
    sha256: _Id64 | None = None
    object_version: _Str256 | None = None
    upload_started_at: datetime | None = None
    activated_at: datetime | None = None
    deletion_claim_id: _Id96 | None = None
    deletion_started_at: datetime | None = None
    deleted_at: datetime | None = None
    quarantine_reason: _Str512 | None = "legacy object version has not been verified"
    last_accessed_at: datetime | None = None
    hold: ArtifactHold | None = None
    superseded_at: datetime | None = None
    superseded_by_uri: _Str512 | None = None

    @property
    def charged_bytes(self) -> int:
        return 0 if self.state is ManagedArtifactState.DELETED else self.size_bytes

    def collectable_at(self, moment: datetime, *, has_live_reference: bool) -> bool:
        if self.state is not ManagedArtifactState.ACTIVE or has_live_reference:
            return False
        return self.hold is None or not self.hold.active_at(moment)

    def _check(self) -> None:
        s, m = self.state, ManagedArtifactState
        sh, ov, ua, aa = self.sha256, self.object_version, self.upload_started_at, self.activated_at
        dc, ds, da, qr = self.deletion_claim_id, self.deletion_started_at, self.deleted_at, self.quarantine_reason
        _ok(sh is None or _SETUP_SHA256.fullmatch(sh), "managed artifact digest must be a lowercase SHA-256")
        if s in _ARTIFACT_SHA_STATES and sh is None:
            raise ValueError("managed artifact lifecycle states require an expected SHA-256")
        if s is m.PENDING_UPLOAD and (ua is None or ov is not None):
            raise ValueError("pending managed artifacts require an upload start and no object version")
        if s is m.DELETED and (self.size_bytes != 0 or da is None):
            raise ValueError("deleted managed artifacts must be zero-byte tombstones with a deletion time")
        rules = (
            (s is m.ACTIVE and None in (ov, aa), "active", "require an object version and activation time"),
            (s is m.DELETING and None in (ov, dc, ds), "deleting", "require a versioned durable claim"),
            (s is m.QUARANTINED and qr is None, "quarantined", "require a reason"),
            (s is not m.QUARANTINED and qr is not None, "only quarantined", "may carry a quarantine reason"),
            (s is not m.DELETING and (dc is not None or ds is not None), "only deleting", "may retain a deletion claim"),
            (s is not m.DELETED and da is not None, "only deleted", "may carry a deletion time"),
        )
        for bad, pre, tail in rules:
            _ok(not bad, f"{pre} managed artifacts {tail}")


@_cfg("artifact reference ", "id uri workload_id org_id project_id")
class ArtifactReferenceRecord(_ScopedModel, _CheckedModel):
    id: _Str200
    uri: _Str512
    workload_id: _Id96
    created_at: datetime = Field(default_factory=utcnow)
    released_at: datetime | None = None


def artifact_reference_id(org_id: str, project_id: str, uri: str, workload_id: str) -> str:
    """Return the deterministic display id for one scoped artifact reference."""
    raw = f"{org_id}\n{project_id}\n{uri}\n{workload_id}".encode()
    return f"ref-{hashlib.sha256(raw).hexdigest()[:40]}"


class TeamReclaimReceipt(EyvanModel):
    """Immutable issuance data. A later workload state is not a replay of this decision."""

    preview_id: str
    victims: tuple[_Id96, ...]
    freed_tpu_units: _NonNegInt
    requester_usage: _NonNegInt
    requester_guarantee: _NonNegInt
    grace_seconds: tuple[int, ...]
    deadline_at: datetime


# The server-generated key for one approved output is a permanent uniqueness
# constraint, unlike the caller's short-lived evaluation.kickoff transport key.
TRAINING_EVALUATION_OPERATION: tp.Final = "evaluation.training"


class DeploymentCreationReceipt(EyvanModel):
    id: _ReqId64
    slug: _ReqId64
    state: InferenceDeploymentState
    revision: _PosInt


class DeploymentChangeReceipt(EyvanModel):
    state: InferenceDeploymentState
    previous_replicas: _NonNegInt
    desired_replicas: _NonNegInt


class IdempotencyRecord(
    _WireOmitModel,
    omit=(
        "request_subject team_reclaim deployment_creation deployment_change "
        "default_workload_name default_inference_version"
    ),
):
    scope: _Str256
    operation: _Id96
    key: _Str200
    fingerprint: str
    resource_type: str
    resource_id: str
    # A project-wide mutation can be performed by someone other than the resource owner.
    # Older rows without this evidence remain replayable but cannot identify the operator.
    request_subject: str | None = None
    team_reclaim: TeamReclaimReceipt | None = None
    deployment_creation: DeploymentCreationReceipt | None = None
    deployment_change: DeploymentChangeReceipt | None = None
    # Freeze only values resolved from mutable defaults, never explicit inputs.
    default_workload_name: _Str200 | None = None
    default_inference_version: _PosInt | None = None
    created_at: datetime = Field(default_factory=utcnow)


class OutboxRecord(_WireOmitModel, _TimestampedModel, omit="correlation_id traceparent"):
    id: _Id96
    topic: str
    aggregate_type: str
    aggregate_id: str
    idempotency_key: str
    generation: _NonNegInt
    payload: JsonDocument = Field(default_factory=dict)
    state: OutboxState = OutboxState.PENDING
    attempts: _NonNegInt = 0
    available_at: datetime = Field(default_factory=utcnow)
    claimed_by: str | None = None
    claimed_until: datetime | None = None
    last_error: str | None = None
    failure_code: CapacityProviderFailureCode | None = None
    correlation_id: str | None = Field(default=None, pattern=CORRELATION_ID_WIRE_PATTERN)
    traceparent: str | None = Field(default=None, max_length=55, pattern=r"^00-[0-9a-f]{32}-[0-9a-f]{16}-[0-9a-f]{2}$")


class WorkloadCapacityRequest(EyvanModel):
    cells: _PosInt
    workers_per_cell: _PosInt
    resources_per_cell: ResourceVector
    total_resources: ResourceVector


class WorkloadPoolProgress(EyvanModel):
    id: str
    fleet_name: str
    node_type: str
    provider: str
    provider_project: str | None = None
    region: str
    zone: str | None
    accelerator_type: str | None
    capacity_class: CanonicalCapacityClass


class WorkloadCapacityPhaseProgress(EyvanModel):
    state: CellState
    provider_phase: CapacityStatus | None
    cells: _NonNegInt
    workers: _NonNegInt


class WorkloadCapacitySummary(EyvanModel):
    active_cells: _NonNegInt
    active_workers: _NonNegInt
    ready_cells: _NonNegInt
    ready_workers: _NonNegInt
    requesting_cells: _NonNegInt = 0
    requesting_workers: _NonNegInt = 0
    waiting_cells: _NonNegInt
    waiting_workers: _NonNegInt
    provisioning_cells: _NonNegInt
    provisioning_workers: _NonNegInt
    lost_cells: _NonNegInt
    lost_workers: _NonNegInt
    observed_tpu_vms: _PosInt | None = None
    phases: tuple[WorkloadCapacityPhaseProgress, ...] = ()


class CapacityRetryProgress(EyvanModel):
    state: OutboxState
    attempts: _NonNegInt
    next_attempt_at: datetime | None
    diagnostic: str | None = Field(default=None, max_length=2000)
    failure_code: CapacityProviderFailureCode | None = None


class ApplicationRestoreState(EyvanModel):
    step: int = Field(strict=True, ge=0, lt=2**63)
    input_state_restored: Annotated[bool, Field(strict=True)] | None = None
    cache_restored: Annotated[bool, Field(strict=True)] | None = None


class ApplicationRestoreReport(ApplicationRestoreState):
    checkpoint_uri_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ApplicationRestoreReceipt(ApplicationRestoreState):
    generation: _PosInt
    reported_at: datetime


class UserProgressReport(_WireOmitModel, _CheckedModel, omit="restore"):
    rank: _NonNegInt
    attempt: _PosInt
    step: _NonNegInt | None = None
    total: _NonNegInt | None = None
    message: _Str512 = ""
    metrics: dict[str, float] = Field(default_factory=dict)
    reported_at: datetime = Field(default_factory=utcnow)
    # Optional for pre-detector rows. Latest report and latest advancement are distinct.
    high_water_step: _NonNegInt | None = None
    high_water_total: _NonNegInt | None = None
    advanced_at: datetime | None = None
    stall_notified_at: datetime | None = None
    restore: ApplicationRestoreReceipt | None = None

    @property
    def best_step(self) -> int | None:
        return self.step if self.high_water_step is None else self.high_water_step

    @property
    def best_total(self) -> int | None:
        return self.total if self.high_water_step is None else self.high_water_total

    def _check(self) -> None:
        _ok(self.total is None or self.step is None or self.step <= self.total, "progress step must not exceed total")
        if self.metrics:
            _validate_string_map(self.metrics, "metrics", check_str=False)

    @property
    def fraction(self) -> float | None:
        return None if self.step is None or not self.total else min(1.0, self.step / self.total)


class WorkloadProgress(_WorkloadBlockModel):
    workload_id: str
    workload_state: WorkloadState
    phase: WorkloadProgressPhase
    scheduling_reason: str | None
    failure_reason: str | None
    request: WorkloadCapacityRequest
    pool: WorkloadPoolProgress | None
    capacity: WorkloadCapacitySummary
    retry: CapacityRetryProgress | None
    user_progress: tuple[UserProgressReport, ...] = ()


class CredentialRotationRecord(_CheckedModel, pre="credential rotation ", req="id credential fence"):
    id: _Id32
    credential: str = Field(max_length=MAX_CREDENTIAL_NAME_LENGTH)
    generation: int = Field(ge=2)
    fence: _Id64
    state: CredentialRotationState
    overlap_s: _NonNegFloat
    started_at: datetime = Field(default_factory=utcnow)
    resolved_at: datetime | None = None
    previous_not_after: datetime | None = None
    detail: _Str512 = ""

    def _check(self) -> None:
        s, ra, pna = self.state, self.resolved_at, self.previous_not_after
        if s is CredentialRotationState.PENDING:
            _ok(ra is None and pna is None, "an in-flight credential rotation has no outcome yet")
        else:
            _ok(ra is not None, "a resolved credential rotation must record when its outcome was observed")
            if s is CredentialRotationState.COMMITTED:
                _ok(pna is not None, "a committed credential rotation must retire the previous generation at a point")
            else:
                _ok(pna is None, "only a committed credential rotation retires the previous generation")

    @property
    def is_in_flight(self) -> bool:
        return self.state is CredentialRotationState.PENDING

    @property
    def blocks_further_rotation(self) -> bool:
        return self.state in {CredentialRotationState.PENDING, CredentialRotationState.INCONCLUSIVE}


class CellStageRecord(_TimestampedModel, _CheckedModel, pre="cell stage ", req="cell_id asset"):
    cell_id: _Id96
    asset: str = Field(max_length=MAX_CELL_STAGE_ASSET_LENGTH)
    cell_generation: _PosInt
    state: CellStageState
    reserved_bytes: _NonNegInt
    observed_bytes: _NonNegInt | None = None
    digest: Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")] | None = None
    confirmed_at: datetime | None = None
    last_used_at: datetime | None = None
    attempts: _NonNegInt = 0
    detail: str | None = Field(default=None, max_length=2048)

    def _check(self) -> None:
        staged, ob = self.state is CellStageState.STAGED, self.observed_bytes
        _ok(staged == (self.confirmed_at is not None), "a cell stage is confirmed exactly when it is staged")
        if staged:
            _ok(ob is not None, "a staged cell stage must carry the size an executor observed")
            _ok(ob == self.reserved_bytes, "a staged cell stage must be charged exactly the bytes an executor observed")

    @property
    def presence_is_unproven(self) -> bool:
        return self.state in CELL_STAGE_UNPROVEN_STATES

    def is_confirmed_on(self, cell: CellRecord) -> bool:
        return not self.presence_is_unproven and self.cell_id == cell.id and self.cell_generation == cell.generation


@_cfg("expansion admission ", "id workload_id org_id project_id")
class ExpansionAdmissionRecord(_ScopedModel, _TimestampedModel, _CheckedModel):
    id: _Id32
    workload_id: _Id96
    kind: CoordinationKind
    total_children: _PosInt
    wave_size: _PosInt
    released_children: _NonNegInt = 0
    ceiling: _PosInt
    mode: ExpansionMode
    state: ExpansionAdmissionState = ExpansionAdmissionState.ADMITTING

    def _check(self) -> None:
        tc, ws = self.total_children, self.wave_size
        _ok(self.released_children <= tc, "expansion admission cannot release more children than it created")
        _ok(ws <= tc, "expansion admission wave cannot exceed the children it governs")
        if self.mode is ExpansionMode.IMMEDIATE and ws != tc:
            raise ValueError("an immediately admitted expansion has one wave holding every child")

    @property
    def deferred_children(self) -> int:
        return self.total_children - self.released_children

    def describe(self) -> str:
        if self.mode is ExpansionMode.IMMEDIATE:
            return f"admitted {self.total_children} children immediately (ceiling {self.ceiling})"
        return (
            f"admitted {self.total_children} children in waves of {self.wave_size}: "
            f"{self.released_children} released, {self.deferred_children} waiting (ceiling {self.ceiling})"
        )


def expansion_admission_id(workload_id: str) -> str:
    """Return the stable 32-character ledger id for one coordinator."""
    return f"exp_{hashlib.sha256(workload_id.encode()).hexdigest()[:28]}"


class ServiceReplicaHealthRecord(_ObservedModel, _CheckedModel, pre="service health ", req="service_id replica_id"):
    service_id: _Id96
    replica_id: _Id96
    replica_generation: _PosInt
    endpoint: _Str512 = ""
    last_outcome: ServiceProbeOutcome = ServiceProbeOutcome.UNKNOWN
    last_detail: _Str512 = ""
    consecutive_failures: _NonNegInt = 0
    consecutive_unknowns: _NonNegInt = 0
    last_success_at: datetime | None = None
    last_failure_at: datetime | None = None
    observed_load: float | None = Field(default=None, ge=0.0, le=1.0)
    load_observed_at: datetime | None = None

    def _check(self) -> None:
        o, P, ol, la = self.last_outcome, ServiceProbeOutcome, self.observed_load, self.load_observed_at
        ls, lf = self.last_success_at, self.last_failure_at
        _ok((ol is None) == (la is None), "a reported service replica load requires the moment it was reported")
        _ok(o is not P.SUCCESS or ls is not None, "a successful service probe requires its success timestamp")
        _ok(o is not P.FAILURE or lf is not None, "a failed service probe requires its failure timestamp")

    @property
    def key(self) -> tuple[str, str]:
        return (self.service_id, self.replica_id)


class ServiceObservation(_CheckedModel):
    live_replicas: _NonNegInt
    healthy_replicas: _NonNegInt
    unhealthy_replicas: _NonNegInt
    unknown_replicas: _NonNegInt
    loaded_replicas: _NonNegInt
    average_load: float | None = Field(default=None, ge=0.0, le=1.0)
    oldest_load_observed_at: datetime | None = None

    def _check(self) -> None:
        lr, ol = self.loaded_replicas, self.oldest_load_observed_at
        _ok((self.average_load is None) == (lr == 0), "an average service load requires at least one reporting replica")
        _ok(not lr or ol is not None, "counted service load observations require their oldest timestamp")


class _DecisionBaseModel(EyvanModel):
    sequence: _PosInt
    from_replicas: _NonNegInt
    to_replicas: _NonNegInt
    replica_id: _Id96 | None = None
    reason: str = Field(min_length=1, max_length=512)


@_cfg("service decision ", "service_id", "replica_id")
class ServiceDecisionRecord(_DecisionBaseModel, _CheckedModel):
    service_id: _Id96
    kind: ServiceDecisionKind
    replica_generation: _PosInt | None = None
    observed: ServiceObservation
    decided_at: datetime = Field(default_factory=utcnow)

    def _check(self) -> None:
        k, D, fr, to = self.kind, ServiceDecisionKind, self.from_replicas, self.to_replicas
        rid, rg = self.replica_id, self.replica_generation
        if k is D.REPLACE_REPLICA:
            if rid is None or rg is None:
                raise ValueError("a replacement decision must name the replica and the generation it was fenced at")
            _ok(fr == to, "a replacement decision does not change the declared replica count")
        else:
            _ok(rid is None and rg is None, "a scaling decision is about a count, not about one replica")
            _ok(k is not D.SCALE_OUT or to > fr, "a scale-out decision must raise the declared replica count")
            _ok(k is not D.SCALE_IN or to < fr, "a scale-in decision must lower the declared replica count")

    @property
    def key(self) -> tuple[str, int]:
        return (self.service_id, self.sequence)


@_cfg("workflow package ", "id", "repo ref resolved_commit subdirectory package_spec auth_secret_mount", "extras")
class WorkflowPackageSpec(_CheckedModel, commit="resolved_commit", no_ctrl="repo ref subdirectory package_spec"):
    id: _ReqId64
    kind: Literal["git", "pypi"] = "git"
    label: _ScopeId = ""
    repo: _Str256 | None = None
    ref: _ScopeId | None = None
    resolved_commit: _Id64 | None = None
    subdirectory: _Str256 | None = None
    extras: tuple[str, ...] = ()
    package_spec: _Str256 | None = None
    no_deps: bool = False
    editable: bool = False
    auth_secret_mount: _Id64 | None = None

    def _check(self) -> None:
        for extra in self.extras:
            _validate_no_ctrl(extra, "workflow package extras")
        if (sub := self.subdirectory) is not None and (sub.startswith("/") or ".." in PurePosixPath(sub).parts):
            raise ValueError("workflow package subdirectory must be a relative path without '..'")
        if (am := self.auth_secret_mount) is not None:
            _ok(_ENVIRONMENT_NAME.fullmatch(am), "workflow package auth_secret_mount must be a valid shell identifier")
        if self.kind == "git":
            _ok(self.repo is not None, "git workflow package requires repo")
        else:
            ps = self.package_spec
            _ok(ps is not None, "pypi workflow package requires package_spec")
            assert ps is not None
            if ps.startswith("-"):
                raise ValueError("pypi workflow package_spec must be a package requirement, not an installer option")


class HookInputField(_CheckedModel, pre="hook input field ", req="name"):
    name: _ReqId96
    value_type: Literal["str", "int", "float", "bool", "json"] = "str"
    default: PydanticJsonValue = None
    required: bool = False
    description: _Str512 = ""

    def _check(self) -> None:
        _ok(_ENVIRONMENT_NAME.fullmatch(self.name), "hook input field name must be a valid Python identifier")
        if (v := self.default) is not None and (spec := _HOOK_TYPES.get(self.value_type)) is not None:
            exp, no_bool, lbl = spec
            if not isinstance(v, exp) or (no_bool and isinstance(v, bool)):
                raise ValueError(f"hook input field default must be {lbl} when value_type={self.value_type!r}")


class WorkflowCallableHook(_CheckedModel, pre="workflow hook ", req="id label entrypoint", opt="source_package_id"):
    id: _ReqId64
    label: _ReqScopeId
    target: WorkflowHookTarget
    entrypoint: str = Field(min_length=3, max_length=256)
    invoke_mode: Literal["call", "factory", "pass_ref"] = "call"
    inputs: JsonDocument = Field(default_factory=dict)
    input_schema: tuple[HookInputField, ...] = ()
    source_package_id: _Id64 | None = None
    enabled: bool = True

    def _check(self) -> None:
        ep = self.entrypoint
        _ok(_PYTHON_ENTRYPOINT.fullmatch(ep), "workflow hook entrypoint must match 'module.path:callable_name'")
        for k in self.inputs:
            _ok(_ENVIRONMENT_NAME.fullmatch(k), f"workflow hook input key {k!r} must be a valid Python identifier")
        sc = self.input_schema
        if len(sc) > 1 and len({f.name for f in sc}) != len(sc):
            raise ValueError("workflow hook input_schema field names must be unique")


@_cfg("runtime ", "repo ref python_executable config_filename", "resolved_commit", "extra_elarge_args")
class EasyDeLRuntimeSpec(_CheckedModel, commit="resolved_commit", no_ctrl="repo ref python_executable config_filename"):
    install_mode: Literal["easydel_setup", "preinstalled", "custom_setup"] = "easydel_setup"
    repo: _Str256 = "erfanzar/EasyDeL"
    ref: _ScopeId = "main"
    resolved_commit: _Id64 | None = None
    pin_ref: bool = True
    accelerator: Literal["auto", "tpu", "cuda", "cpu"] = "auto"
    torch_cpu: bool = True
    extra_dependencies: tuple[str, ...] = ()
    extra_packages: tuple[WorkflowPackageSpec, ...] = ()
    python_imports: tuple[str, ...] = ()
    python_hooks: tuple[WorkflowCallableHook, ...] = ()
    python_executable: _ScopeId = "python"
    config_filename: _ScopeId = "easydel-workflow.yaml"
    extra_elarge_args: tuple[str, ...] = ()
    custom_setup_script: str | None = Field(default=None, max_length=16_384)
    setup_timeout_seconds: int = Field(default=1800, ge=60, le=7200)
    workspace: WorkspaceRef | None = None

    def _check(self) -> None:
        cf = self.config_filename
        if "/" in cf or "\\" in cf or cf in {".", ".."}:
            raise ValueError("runtime config_filename must be a plain filename without path separators")
        for arg in self.extra_elarge_args:
            _validate_no_ctrl(arg, "runtime extra_elarge_args")
        _validate_deps(self.extra_dependencies, "runtime extra_dependencies", "runtime extra dependency")
        for m in self.python_imports:
            if not _PYTHON_DOTTED_IDENTIFIER.fullmatch(m):
                raise ValueError(f"runtime python_imports entry {m!r} must be a dotted Python module path")
        pids, hids = [p.id for p in self.extra_packages], [h.id for h in self.python_hooks]
        _ok(len(set(pids)) == len(pids), "runtime extra_packages must have unique IDs")
        _ok(len(set(hids)) == len(hids), "runtime python_hooks must have unique IDs")
        known = set(pids)
        for h in self.python_hooks:
            sp = h.source_package_id
            _ok(sp is None or sp in known, f"workflow hook {h.id!r} references unknown source_package_id {sp!r}")
        if (sc := self.custom_setup_script) is not None and (not sc.strip() or "\x00" in sc):
            raise ValueError("runtime custom_setup_script must be non-empty and contain no NUL bytes")


@_cfg("workflow hardware ", "", "fleet shape zone checkpoint_hook checkpoint_output_uri", unq="named_assets")
class WorkflowHardwareTemplate(_CheckedModel):
    fleet: _ScopeId | None = None
    shape: _ScopeId | None = None
    pods: int = Field(default=1, ge=1, le=256)
    zone: _ScopeId | None = None
    tpu_chips: TpuChipRequest | None = None
    priority_band: PriorityBand = PriorityBand.INTERACTIVE
    estimated_duration_seconds: int = Field(default=28_800, ge=60)
    max_retries: int = Field(default=DEFAULT_MAX_RETRIES, ge=0, le=100)
    max_failure_retries: int = Field(default=0, ge=0, le=50)
    max_preemption_retries: int = Field(default=10, ge=0, le=100)
    checkpointable: bool = False
    checkpoint_hook: str | None = Field(default=None, max_length=4096)
    checkpoint_output_uri: str | None = Field(default=None, max_length=2048)
    checkpoint_grace_seconds: int = Field(default=0, ge=0, le=3600)
    reclaim_policy: Literal["requeue", "stop"] = "requeue"
    named_assets: tuple[str, ...] = ()
    cross_region_transfer_policy: CrossRegionTransferPolicy | None = None

    def _check(self) -> None:
        _ok(self.tpu_chips is None or self.pods == 1, "workflow hardware tpu_chips requires pods=1")
        _validate_checkpoint_pair(self.checkpointable, self.checkpoint_hook, self.checkpoint_output_uri, workflow=True)


class WorkflowTrackingTemplate(_CheckedModel, pre="workflow tracking ", opt="experiment_id run_group", lst="run_tags"):
    auto_link_eyvan_track: bool = True
    experiment_id: _ScopeId | None = None
    run_group: str | None = Field(default=None, max_length=160)
    run_tags: tuple[str, ...] = ()
    run_visibility: WorkflowVisibility | None = None
    report_progress: bool = True


@_cfg("workflow ", "id org_id project_id owner name", "trainer_type model_name forked_from_id last_workload_id")
class WorkflowRecord(_ReqScopedModel, _AwareTimestampedModel, _CheckedModel, lst="actions tags shared_with"):
    id: _ReqId32
    name: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=4000)
    owner: _SubjectStr
    kind: Literal["easydel_elarge"] = "easydel_elarge"
    mode: EasyDeLWorkflowMode
    trainer_type: _Id96 | None = None
    actions: tuple[str, ...] = ("train",)
    model_name: _Str256 | None = None
    tags: tuple[str, ...] = ()
    visibility: WorkflowVisibility = WorkflowVisibility.PRIVATE
    shared_with: tuple[str, ...] = ()
    forked_from_id: _Id32 | None = None
    forked_from_version: _PosInt | None = None
    latest_version: _PosInt = 1
    launch_count: _NonNegInt = 0
    fork_count: _NonNegInt = 0
    last_launched_at: _OptAwareDt = None
    last_workload_id: _Id96 | None = None
    archived: bool = False

    def _check(self) -> None:
        fid, fv = self.forked_from_id, self.forked_from_version
        _ok((fid is None) == (fv is None), "workflow forked_from_id and forked_from_version must be provided together")
        _ok(fid != self.id, "workflow cannot be forked from itself")


@_cfg("workflow revision ", "workflow_id author", mp="labels")
class WorkflowRevisionRecord(_AwareCreatedModel, _CheckedModel):
    workflow_id: _ReqId32
    version: _PosInt
    author: _SubjectStr
    change_note: _Str512 = ""
    elarge_config: JsonDocument
    elarge_yaml_raw: str | None = Field(default=None, max_length=262_144)
    runtime: EasyDeLRuntimeSpec = Field(default_factory=EasyDeLRuntimeSpec)
    hardware: WorkflowHardwareTemplate = Field(default_factory=WorkflowHardwareTemplate)
    tracking: WorkflowTrackingTemplate = Field(default_factory=WorkflowTrackingTemplate)
    environment: dict[str, str] = Field(default_factory=dict)
    secret_mounts: dict[str, str] = Field(default_factory=dict)
    labels: dict[str, str] = Field(default_factory=dict)
    content_sha256: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")

    def _check(self) -> None:
        _validate_env_and_secrets(self.environment, self.secret_mounts, "workflow revision")

    @property
    def key(self) -> tuple[str, int]:
        return (self.workflow_id, self.version)


@_cfg(
    "workflow launch ", "id workflow_id org_id project_id launched_by workload_id fleet shape", commit="resolved_commit"
)
class WorkflowLaunchRecord(_ReqScopedModel, _AwareCreatedModel, _CheckedModel, opt="zone resolved_commit experiment_id"):
    id: _ReqId32
    workflow_id: _ReqId32
    workflow_version: _PosInt
    launched_by: _SubjectStr
    workload_id: _ReqId96
    fleet: _ReqScopeId
    shape: _ReqScopeId
    pods: _PosInt
    zone: _ScopeId | None = None
    resolved_commit: _Id64 | None = None
    experiment_id: _ScopeId | None = None
    overrides_summary: JsonDocument = Field(default_factory=dict)


class HostInterruptionNotice(EyvanModel):
    kind: InterruptionKind
    source: InterruptionSource
    detected_at: _AwareDt = Field(default_factory=utcnow)
    deadline_at: _OptAwareDt = None
    notice_window_s: int | None = Field(default=None, ge=0, le=7 * 86_400)
    detail: _Str512 = ""


@_cfg("inference ", "dtype", "served_model_name reasoning_parser tool_parser compilation_cache_uri workflow_id")
class InferenceEngineSpec(_CheckedModel, lst="model_aliases extra_args dependencies"):
    engine: InferenceEngineKind = InferenceEngineKind.ESURGE
    model: _Str256 = ""
    served_model_name: _Str256 | None = None
    model_aliases: tuple[str, ...] = ()
    port: int = Field(default=8000, ge=1024, le=65535)
    metrics_port: int | None = Field(default=None, ge=1024, le=65535)
    metrics_path: _ReqScopeId = "/metrics"
    health_path: _ReqScopeId = "/health"
    max_model_len: int | None = Field(default=None, ge=128, le=2_097_152)
    max_num_seqs: int | None = Field(default=None, ge=1, le=4096)
    max_num_batched_tokens: int | None = Field(default=None, ge=16, le=262_144)
    hbm_utilization: float | None = Field(default=None, ge=0.1, le=0.98)
    tensor_parallel_size: int | None = Field(default=None, ge=1, le=512)
    dtype: _ReqId32 = "bfloat16"
    enable_prefix_caching: bool = True
    reasoning_parser: _Id64 | None = None
    tool_parser: _Id64 | None = None
    compilation_cache_uri: str | None = Field(default=None, max_length=1024)
    workflow_id: _Id32 | None = None
    workflow_version: _PosInt | None = None
    elarge_config: JsonDocument | None = None
    easydel_runtime: EasyDeLRuntimeSpec | None = None
    extra_args: tuple[str, ...] = ()
    command_override: str | None = Field(default=None, max_length=8192)
    environment: dict[str, str] = Field(default_factory=dict)
    secret_mounts: dict[str, str] = Field(default_factory=dict)
    dependencies: tuple[str, ...] = ()

    def _infer_from_elarge(self, ec: JsonDocument) -> None:
        _ok(self.engine is InferenceEngineKind.ESURGE, "elarge_config is only supported when engine is 'esurge'")
        _ok(isinstance(ec, dict) and ec, "elarge_config must be a non-empty mapping")
        cfg: tp.Mapping[str, tp.Any] = next(
            (x for k in ("config", "elarge_model", "elm") if isinstance(x := ec.get(k), tp.Mapping)), ec
        )
        mb = cfg.get("model")
        if not self.model and isinstance(mb, tp.Mapping) and isinstance(r := mb.get("name_or_path"), str) and r.strip():
            object.__setattr__(self, "model", r.strip()[:256])
        es = x if isinstance(x := cfg.get("esurge"), tp.Mapping) else {}
        rt, ca, pa = (x if isinstance(x := es.get(k), tp.Mapping) else {} for k in ("runtime", "cache", "parsing"))
        for a, b, k, lim in (
            ("served_model_name", rt, "esurge_name", 256),
            ("reasoning_parser", pa, "reasoning_parser", 64),
            ("tool_parser", pa, "tool_parser", 64),
        ):
            if getattr(self, a) is None:
                v = b.get(k) or es.get(k) if k == "esurge_name" else b.get(k, es.get(k))
                if isinstance(v, str) and v.strip():
                    object.__setattr__(self, a, v.strip()[:lim])
        for a, lo, hi in (
            ("max_model_len", 128, 2_097_152),
            ("max_num_seqs", 1, 4096),
            ("max_num_batched_tokens", 16, 262_144),
        ):
            if getattr(self, a) is None and _pos_int(v := rt.get(a, es.get(a))) and lo <= v <= hi:
                object.__setattr__(self, a, v)
        if self.hbm_utilization is None:
            v = ca.get("hbm_utilization", es.get("hbm_utilization"))
            if isinstance(v, int | float) and not isinstance(v, bool) and 0.1 <= float(v) <= 0.98:
                object.__setattr__(self, "hbm_utilization", float(v))

    def _check(self) -> None:
        if self.elarge_config is not None:
            self._infer_from_elarge(self.elarge_config)
        er, co, m, eng = self.easydel_runtime, self.command_override, self.model, self.engine
        _ok(er is None or eng is InferenceEngineKind.ESURGE, "easydel_runtime is only supported when engine is 'esurge'")
        _ok(self.workflow_version is None or self.workflow_id, "workflow_version requires workflow_id")
        if m or not self.workflow_id:
            _ok(m and m == m.strip(), "inference engine model must be non-empty and trimmed")
        _validate_env_and_secrets(
            self.environment, self.secret_mounts, "inference", singular=True, vf="inference environment {name!r}"
        )
        if not self.metrics_path.startswith("/") or not self.health_path.startswith("/"):
            raise ValueError("inference metrics_path and health_path must start with '/'")
        if eng is InferenceEngineKind.CUSTOM and not (co and co.strip()):
            raise ValueError("custom inference engine requires command_override")
        _ok(co is None or "\x00" not in co, "inference command_override must not contain NUL bytes")
        if self.served_model_name is None and m:
            object.__setattr__(self, "served_model_name", m)

    @property
    def effective_served_name(self) -> str:
        return self.served_model_name or self.model

    def matches_model(self, requested_model: str) -> bool:
        target = requested_model.strip()
        return target == self.effective_served_name or target == self.model or target in self.model_aliases


class InferenceCapacityPolicy(_CheckedModel, pre="inference capacity ", req="shape", opt="fleet", lst="zones"):
    fleet: _ScopeId | None = None
    shape: _ReqScopeId
    pods: int = Field(default=1, ge=1, le=256)
    zones: tuple[str, ...] = ()
    capacity_class: CapacityClass = CapacityClass.SPOT
    spot_strict: bool = True
    multi_zone_race_width: int = Field(default=3, ge=1, le=16)


class InferenceDrainPolicy(EyvanModel):
    soft_overlap_fraction: float = Field(default=0.5, ge=0.0, le=0.9)
    max_soft_overlap_s: int = Field(default=180, ge=0, le=3600)
    min_overlap_notice_s: int = Field(default=60, ge=0, le=3600)
    drain_timeout_s: int = Field(default=120, ge=5, le=3600)
    safety_margin_s: int = Field(default=10, ge=0, le=300)
    max_surge_replicas: int = Field(default=2, ge=0, le=32)
    hot_standby_replicas: int = Field(default=0, ge=0, le=16)
    unhealthy_failure_threshold: int = Field(default=3, ge=1, le=20)


class InferenceAutoscalePolicy(_CheckedModel):
    enabled: bool = True
    min_replicas: int = Field(default=1, ge=0, le=256)
    target_replicas: int = Field(default=1, ge=0, le=256)
    max_replicas: int = Field(default=8, ge=1, le=256)
    target_inflight_per_replica: float = Field(default=16.0, ge=1.0, le=4096.0)
    scale_up_queue_threshold: int = Field(default=4, ge=1, le=4096)
    scale_up_kv_utilization: float = Field(default=0.80, ge=0.1, le=0.99)
    scale_down_kv_utilization: float = Field(default=0.25, ge=0.0, le=0.95)
    scale_up_cooldown_s: int = Field(default=60, ge=5, le=3600)
    scale_down_cooldown_s: int = Field(default=300, ge=10, le=7200)
    idle_scale_to_zero_s: int = Field(default=900, ge=30, le=86_400)
    max_scale_up_step: int = Field(default=4, ge=1, le=64)
    max_scale_down_step: int = Field(default=2, ge=1, le=64)
    telemetry_staleness_s: int = Field(default=30, ge=5, le=600)
    cold_start_hold_timeout_s: int = Field(default=300, ge=5, le=1800)

    def _check(self) -> None:
        mn, tgt, mx = self.min_replicas, self.target_replicas, self.max_replicas
        _ok(mn <= mx, "inference autoscale min_replicas cannot exceed max_replicas")
        _ok(mn <= tgt <= mx, "inference autoscale target_replicas must be within [min_replicas, max_replicas]")
        sd, su = self.scale_down_kv_utilization, self.scale_up_kv_utilization
        _ok(sd < su, "inference autoscale scale_down_kv_utilization must be less than scale_up_kv_utilization")


class InferenceRouterPolicy(EyvanModel):
    prefix_chunk_chars: int = Field(default=256, ge=32, le=4096)
    prefix_ttl_s: int = Field(default=300, ge=10, le=86_400)
    prefix_max_entries: int = Field(default=50_000, ge=256, le=500_000)
    weight_prefix_hit: float = Field(default=0.45, ge=0.0, le=2.0)
    weight_load: float = Field(default=0.30, ge=0.0, le=2.0)
    weight_kv_pressure: float = Field(default=0.20, ge=0.0, le=2.0)
    weight_ttft: float = Field(default=0.05, ge=0.0, le=2.0)
    kv_soft_limit: float = Field(default=0.85, ge=0.2, le=0.99)
    preemption_warn_penalty: float = Field(default=0.35, ge=0.0, le=2.0)
    max_connect_retries: int = Field(default=2, ge=0, le=8)
    request_timeout_s: float = Field(default=600.0, ge=5.0, le=3600.0)


class InferenceReplicaTelemetry(EyvanModel):
    # Older serialized records cannot distinguish zero defaults or retained gauges from observations.
    observed_metrics: tuple[str, ...] = ()
    running_requests: _NonNegInt = 0
    waiting_requests: _NonNegInt = 0
    kv_cache_utilization: float | None = Field(default=None, ge=0.0, le=1.0)
    active_tokens: _NonNegInt = 0
    tokens_per_second: float | None = Field(default=None, ge=0.0)
    engine_cache_hit_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    ttft_ms_ewma: float | None = Field(default=None, ge=0.0)
    tpot_ms_ewma: float | None = Field(default=None, ge=0.0)
    max_generation_slots: _PosInt | None = None
    consecutive_health_failures: _NonNegInt = 0
    last_probe_error: _Str512 | None = None
    observed_at: _OptAwareDt = None


@_cfg("inference deployment ", "id name org_id project_id owner coordinator_workload_id")
class InferenceDeploymentRecord(
    _WireOmitModel, _ReqScopedModel, _AwareTimestampedModel, _CheckedModel, omit="reviewed_hourly_limit"
):
    id: _ReqId64
    name: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=4000)
    owner: _SubjectStr
    slug: _ReqId64
    coordinator_workload_id: _ReqId96
    state: InferenceDeploymentState = InferenceDeploymentState.ACTIVE
    reviewed_hourly_limit: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    desired_replicas: int = Field(default=1, ge=0, le=256)
    revision: _PosInt = 1
    engine_spec: InferenceEngineSpec
    capacity_policy: InferenceCapacityPolicy
    drain_policy: InferenceDrainPolicy = Field(default_factory=InferenceDrainPolicy)
    autoscale_policy: InferenceAutoscalePolicy = Field(default_factory=InferenceAutoscalePolicy)
    router_policy: InferenceRouterPolicy = Field(default_factory=InferenceRouterPolicy)
    api_key_sealed: str = Field(min_length=4, max_length=8192)
    api_key_sha256: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    api_key_prefix: str = Field(min_length=3, max_length=32)
    api_key_rotated_at: _AwareDt = Field(default_factory=utcnow)
    last_request_at: _OptAwareDt = None

    def _check(self) -> None:
        if not _INFERENCE_SLUG.fullmatch(self.slug):
            raise ValueError("inference deployment slug must be 1-63 lowercase letters, digits, or internal hyphens")


class InferenceReplicaRecord(_AwareTimestampedModel):
    deployment_id: _ReqId64
    replica_id: _ReqId96
    deployment_revision: _PosInt = 1
    workload_generation: _PosInt = 1
    cell_id: _Id96 | None = None
    zone: _ScopeId | None = None
    endpoint_url: _Str512 | None = None
    metrics_url: _Str512 | None = None
    state: InferenceReplicaState = InferenceReplicaState.PROVISIONING
    is_surge: bool = False
    replacing_replica_id: _Id96 | None = None
    replaced_by_replica_id: _Id96 | None = None
    interruption_notice: HostInterruptionNotice | None = None
    soft_overlap_until: _OptAwareDt = None
    drain_started_at: _OptAwareDt = None
    drain_deadline_at: _OptAwareDt = None
    telemetry: InferenceReplicaTelemetry = Field(default_factory=InferenceReplicaTelemetry)
    ready_at: _OptAwareDt = None

    @property
    def key(self) -> tuple[str, str]:
        return (self.deployment_id, self.replica_id)


class InferenceDecisionRecord(_DecisionBaseModel):
    deployment_id: _ReqId64
    kind: InferenceDecisionKind
    replacement_replica_id: _Id96 | None = None
    metrics_snapshot: JsonDocument = Field(default_factory=dict)
    decided_at: _AwareDt = Field(default_factory=utcnow)

    @property
    def key(self) -> tuple[str, int]:
        return (self.deployment_id, self.sequence)
