# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pydantic v2 request and response schemas for the Eyvan HTTP API."""

from __future__ import annotations

import collections
import ipaddress
import re
import socket
import typing as tp
from datetime import datetime
from typing import Annotated
from urllib.parse import urlparse

from pydantic import ConfigDict, Field, model_serializer, model_validator

from eyvan import records as _rec
from eyvan._internal.compat import StrEnum
from eyvan.capacity.intent import CapacityIntent
from eyvan.server.api._http import ApiModel, ScopedApiModel
from eyvan.server.api.server_startup import ServerControllerMode
from eyvan.server.service.batch import DEFAULT_MAX_FAN_OUT
from eyvan.server.service.errors import ServiceErrorCode
from eyvan.server.service.services import ServicePolicy

if tp.TYPE_CHECKING:
    from eyvan.capacity.providers.gcp.quota_discovery import TpuQuotaAvailability

_Id128 = Annotated[str, Field(min_length=1, max_length=128)]
_OptId128 = Annotated[str | None, Field(default=None, min_length=1, max_length=128)]
_Slug64 = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[a-z0-9][a-z0-9-]*$")]
_NonNegInt = Annotated[int, Field(ge=0)]
_OptNonNegInt = Annotated[int | None, Field(default=None, ge=0)]
_ZeroNonNegInt = Annotated[int, Field(default=0, ge=0)]


class PlatformAgentNotConfiguredError(ValueError):
    """Raised when a pool omits routing and the platform has no default agent."""


class CapacityResolveRequest(ScopedApiModel):
    capacity: CapacityIntent


class _CapacitySubmission(ScopedApiModel):
    capacity: CapacityIntent | None = None
    capacity_fingerprint: _OptId128 = None

    @model_validator(mode="after")
    def require_capacity_intent(self) -> tp.Self:
        if self.capacity_fingerprint is not None and self.capacity is None:
            raise ValueError("capacity_fingerprint requires a capacity intent")
        return self

    @model_serializer(mode="wrap")
    def _wire_document(self, handler: tp.Any) -> dict[str, tp.Any]:
        doc: dict[str, tp.Any] = handler(self)
        if self.capacity is None:
            doc.pop("capacity", None)
        if self.capacity_fingerprint is None:
            doc.pop("capacity_fingerprint", None)
        return doc


class WorkloadSubmitRequest(_CapacitySubmission):
    spec: _rec.WorkloadDefinition
    parent_workload_id: str | None = Field(default=None, max_length=96)


class BatchSubmitRequest(ScopedApiModel):
    template: _rec.WorkloadDefinition
    count: int = Field(ge=1)
    name_prefix: str = Field(default="", max_length=180)
    max_fan_out: int = Field(default=DEFAULT_MAX_FAN_OUT, ge=1, le=DEFAULT_MAX_FAN_OUT)


class GroupRoleRequest(ApiModel):
    name: _Slug64
    template: _rec.WorkloadDefinition
    count: int = Field(default=1, ge=1, le=DEFAULT_MAX_FAN_OUT)


class GroupSubmitRequest(ScopedApiModel):
    roles: tuple[GroupRoleRequest, ...] = Field(min_length=2)
    name_prefix: str = Field(default="", max_length=180)
    max_members: int = Field(default=DEFAULT_MAX_FAN_OUT, ge=2, le=DEFAULT_MAX_FAN_OUT)


class GroupSubmitResponse(ApiModel):
    parent: _rec.WorkloadRecord
    members: list[_rec.WorkloadRecord]


class RestoreReportRequest(ApiModel):
    rank: int = Field(strict=True, ge=0)
    attempt: int = Field(strict=True, ge=1)
    restore: _rec.ApplicationRestoreReport


class ProgressReportRequest(ApiModel):
    rank: _NonNegInt
    attempt: int = Field(ge=1)
    step: _OptNonNegInt = None
    total: _OptNonNegInt = None
    message: str = Field(default="", max_length=512)
    metrics: dict[str, float] = Field(default_factory=dict)


class ArtifactInventoryReindexRequest(ScopedApiModel):
    cursor: str | None = Field(default=None, min_length=1, max_length=512)
    limit: int = Field(default=100, ge=1, le=1000)
    acknowledge_scope: str = Field(min_length=3, max_length=257)


class ArtifactHoldRequest(ScopedApiModel):
    uri: str = Field(min_length=1, max_length=512)
    reason: str = Field(min_length=1, max_length=512)
    expires_at: datetime | None = None


class WorkloadEstimateRequest(ScopedApiModel):
    spec: _rec.WorkloadDefinition


class DagNodeRequest(ApiModel):
    name: _Slug64
    template: _rec.WorkloadDefinition
    depends_on: tuple[str, ...] = ()


class DagSubmitRequest(ScopedApiModel):
    nodes: tuple[DagNodeRequest, ...] = Field(min_length=1)
    name_prefix: str = Field(default="", max_length=180)
    max_fan_out: int = Field(default=DEFAULT_MAX_FAN_OUT, ge=1, le=DEFAULT_MAX_FAN_OUT)


class BatchSubmitResponse(ApiModel):
    parent: _rec.WorkloadRecord
    tasks: list[_rec.WorkloadRecord]


class DagSubmitResponse(ApiModel):
    parent: _rec.WorkloadRecord
    nodes: list[_rec.WorkloadRecord]


class _PoolSubmitBase(_CapacitySubmission):
    pods: int = Field(default=1, ge=1)
    name: str | None = Field(default=None, min_length=1, max_length=200)
    environment: dict[str, str] = Field(default_factory=dict)
    secret_mounts: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, str] = Field(default_factory=dict)
    dependencies: tuple[str, ...] = ()
    max_retries: int = Field(default=_rec.DEFAULT_MAX_RETRIES, ge=0)
    max_failure_retries: _ZeroNonNegInt = 0
    max_preemption_retries: int = Field(default=10, ge=0)
    checkpointable: bool = False
    checkpoint_hook: str | None = Field(default=None, max_length=4096)
    checkpoint_output_uri: str | None = Field(default=None, max_length=2048)
    can_submit_children: bool = False
    priority_band: _rec.PriorityBand = _rec.PriorityBand.INTERACTIVE
    intra_band_priority: _ZeroNonNegInt = 0
    checkpoint_grace_seconds: _ZeroNonNegInt = 0
    reclaim_policy: tp.Literal["requeue", "stop"] = "requeue"
    estimated_duration_seconds: int = Field(default=3600, ge=0)
    named_assets: tuple[str, ...] = ()
    tpu_chips: _rec.TpuChipRequest | None = None
    setup: _rec.WorkloadSetup | None = None
    cross_region_transfer_policy: _rec.CrossRegionTransferPolicy | None = None

    @model_validator(mode="after")
    def validate_secret_mounts(self) -> tp.Self:
        _rec.validate_secret_mount_contract(self.environment, self.secret_mounts)
        return self


class PoolWorkloadSubmitRequest(_PoolSubmitBase):
    command: str = Field(min_length=1)
    zone: _OptId128 = None
    workspace: _rec.WorkspaceRef | None = None

    @model_serializer(mode="wrap")
    def _wire_document(self, handler: tp.Any) -> dict[str, tp.Any]:
        doc = super()._wire_document(handler)
        if self.reclaim_policy == "requeue":
            doc.pop("reclaim_policy", None)
        for key in ("tpu_chips", "setup", "cross_region_transfer_policy"):
            if getattr(self, key) is None:
                doc.pop(key, None)
        return doc


class PoolCallableSubmitRequest(_PoolSubmitBase):
    accelerator_type: _Id128
    atomic: bool = False
    capacity_class: _rec.CanonicalCapacityClass = _rec.CapacityClass.SPOT
    execution: _rec.CallableExecution

    @model_serializer(mode="wrap")
    def _wire_document(self, handler: tp.Any) -> dict[str, tp.Any]:
        doc = super()._wire_document(handler)
        if self.cross_region_transfer_policy is None:
            doc.pop("cross_region_transfer_policy", None)
        return doc


class PreemptionForceFinalizeRequest(ApiModel):
    reason: str = Field(min_length=1, max_length=1000)


class _CapacityBase(ApiModel):
    provider: str = Field(min_length=1)
    capacity_backend: str | None = None
    provider_project: str | None = None
    region: str = Field(min_length=1)
    zone: str | None = None
    capacity: _rec.ResourceLimits
    allocatable: _rec.ResourceLimits
    unit_prices: dict[str, float] = Field(default_factory=dict)
    accelerator_type: str | None = None
    capacity_class: _rec.CanonicalCapacityClass = _rec.CapacityClass.ON_DEMAND
    executor: str = "eyvan-native"
    provider_options: _rec.JsonDocument = Field(default_factory=dict)
    runtime: _rec.NativeRuntimeConfig = Field(default_factory=_rec.NativeRuntimeConfig)
    availability_policy: _rec.AvailabilityPolicy = Field(default_factory=_rec.AvailabilityPolicy)
    max_hold_s: int | None = Field(default=None, ge=60)
    labels: dict[str, str] = Field(default_factory=dict)
    topology: dict[str, str] = Field(default_factory=dict)
    max_replica_resources: _rec.ResourceLimits | None = None
    max_gang_replicas: int | None = Field(default=None, ge=1)
    _accelerator_boundary: tp.ClassVar[str] = "accelerator cell"

    @model_validator(mode="after")
    def validate_accelerator_semantics(self) -> tp.Self:
        from eyvan.capacity.hardware_catalog import validate_accelerator_write_boundary

        validate_accelerator_write_boundary(
            provider=self.provider,
            capacity_backend=self.capacity_backend,
            accelerator_type=self.accelerator_type,
            capacity=self.capacity,
            allocatable=self.allocatable,
            boundary=self._accelerator_boundary,
        )
        return self


class CellUpsertRequest(_CapacityBase):
    _accelerator_boundary: tp.ClassVar[str] = "accelerator cell"
    id: str = Field(min_length=1, max_length=96)
    state: _rec.CellState = _rec.CellState.REGISTERING
    endpoint: str | None = None
    pool_id: str | None = None

    def to_record(self) -> _rec.CellRecord:
        return _rec.CellRecord(**self.model_dump())


class CapacityPoolUpsertRequest(_CapacityBase):
    _accelerator_boundary: tp.ClassVar[str] = "accelerator pool"
    id: str = Field(min_length=1, max_length=192)
    fleet_name: str = Field(min_length=1, max_length=96)
    node_type: str = Field(min_length=1, max_length=96)
    provider_account: str | None = Field(default=None, max_length=320)
    agent_endpoint: str | None = Field(default=None, min_length=1)
    chip_sharing: bool = False
    quota_group: str | None = Field(default=None, max_length=192)
    quota_limit: _OptNonNegInt = None
    quota_units_per_cell: int | None = Field(default=None, ge=1)
    min_cells: _ZeroNonNegInt = 0
    warm_windows: tuple[_rec.WarmWindow, ...] = ()
    initial_cells: _OptNonNegInt = None
    max_cells: int = Field(default=1, ge=0, le=10_000)
    idle_timeout_s: float = Field(default=3600, ge=0)
    queue_timeout_s: float | None = Field(default=None, gt=0)
    provisioning_timeout_s: float = Field(default=1800, gt=0)
    upscaling_speed: float = Field(default=1.0, gt=0)
    launch_batch: int = Field(default=5, ge=1)
    enabled: bool = True

    @model_serializer(mode="wrap")
    def _wire_document(self, handler: tp.Any) -> dict[str, tp.Any]:
        doc: dict[str, tp.Any] = handler(self)
        if not self.chip_sharing:
            doc.pop("chip_sharing", None)
        if self.provider_account is None:
            doc.pop("provider_account", None)
        return doc

    def to_record(self, *, default_agent_endpoint: str | None = None) -> _rec.CapacityPoolRecord:
        agent_endpoint = self.agent_endpoint or default_agent_endpoint
        if agent_endpoint is None:
            raise PlatformAgentNotConfiguredError("no default cell agent is configured by the Eyvan platform")
        return _rec.CapacityPoolRecord(**self.model_dump(exclude={"agent_endpoint"}), agent_endpoint=agent_endpoint)


class WebhookCreateRequest(ScopedApiModel):
    url: str = Field(min_length=1, max_length=2048)
    secret: str = Field(min_length=16, max_length=256)
    watch_subject: str | None = Field(default=None, pattern=_rec.TEAM_SUBJECT_PATTERN)
    entity_types: tuple[str, ...] = ()
    actions: tuple[str, ...] = ()


class WebhookTestResponse(ApiModel):
    delivered: bool
    error: str | None = None


class FleetApplyRequest(ApiModel):
    pools: tuple[CapacityPoolUpsertRequest, ...] = Field(min_length=1)

    def to_records(self, *, default_agent_endpoint: str | None = None) -> tuple[_rec.CapacityPoolRecord, ...]:
        return tuple(pool.to_record(default_agent_endpoint=default_agent_endpoint) for pool in self.pools)


class FleetStatusResponse(ApiModel):
    name: str
    pools: list[_rec.CapacityPoolRecord]
    cells: list[_rec.CellRecord]


class FleetInitScriptRequest(ApiModel):
    script: str = Field(default="", max_length=64 * 1024)


class CapacityPoolResponse(ApiModel):
    fleet: str
    pool: str
    accelerator_type: str
    capacity_class: _rec.CanonicalCapacityClass
    region: str
    zone: str | None
    min_cells: int
    max_cells: int
    enabled: bool


class CapacityResponse(ApiModel):
    pools: list[CapacityPoolResponse]


class TpuQuotaState(StrEnum):
    KNOWN = "known"
    USAGE_UNKNOWN = "usage_unknown"
    UNLIMITED = "unlimited"


class TpuQuotaStatus(StrEnum):
    OK = "ok"
    UNAVAILABLE = "unavailable"
    UNCONFIGURED = "unconfigured"


def _quota_region(zone: str) -> str:
    region, sep, suffix = zone.rpartition("-")
    return region if sep and region and suffix else zone


class TpuQuotaEntry(ApiModel):
    """One zone and accelerator type's quota ceiling, usage, and free balance."""

    zone: _Id128
    region: _Id128
    generation: str = Field(min_length=1, max_length=64)
    accelerator_type: _Id128
    capacity_class: _rec.CanonicalCapacityClass
    metric: str = Field(min_length=1, max_length=256)
    chips_per_slice: int = Field(ge=1)
    limit_chips: _OptNonNegInt = None
    in_use_chips: _OptNonNegInt = None
    free_chips: _OptNonNegInt = None
    free_slices: _OptNonNegInt = None
    state: TpuQuotaState
    usage_observed_at: datetime | None = None
    usage_age_s: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_state(self) -> TpuQuotaEntry:
        counted = (self.in_use_chips, self.free_chips, self.free_slices)
        has_usage = any(v is not None for v in counted) or self.usage_observed_at is not None
        if self.state is TpuQuotaState.UNLIMITED:
            if self.limit_chips is not None:
                raise ValueError("an unlimited quota row must not carry a limit")
            if has_usage:
                raise ValueError("an unlimited quota row must not carry a usage observation")
            return self
        if self.limit_chips is None:
            raise ValueError("a limited quota row requires a limit")
        if self.state is TpuQuotaState.USAGE_UNKNOWN:
            if has_usage:
                raise ValueError("an unknown-usage quota row must not carry a usage number")
            return self
        if any(v is None for v in counted):
            raise ValueError("a known quota row requires usage and free balances")
        assert self.free_chips is not None and self.in_use_chips is not None
        if max(self.free_chips, self.in_use_chips) > self.limit_chips:
            raise ValueError("a known quota row must not exceed its own limit")
        return self

    @classmethod
    def from_availability(
        cls, avail: TpuQuotaAvailability, *, capacity_class: _rec.CapacityClass, observed_at: datetime
    ) -> TpuQuotaEntry:
        from eyvan.capacity.providers.gcp.tpu_types import parse_tpu_accelerator_type

        parsed = parse_tpu_accelerator_type(avail.accelerator_type)
        chips = parsed.size if parsed is not None else 1
        common: dict[str, tp.Any] = dict(
            zone=avail.zone,
            region=_quota_region(avail.zone),
            generation=avail.generation,
            accelerator_type=avail.accelerator_type,
            capacity_class=capacity_class,
            metric=avail.metric,
            chips_per_slice=chips,
        )
        if avail.quota_tpus is None:
            return cls(**common, limit_chips=None, state=TpuQuotaState.UNLIMITED)
        if avail.available_tpus is None:
            return cls(**common, limit_chips=avail.quota_tpus, state=TpuQuotaState.USAGE_UNKNOWN)
        free, obs = avail.available_tpus, avail.usage_observed_at
        return cls(
            **common,
            limit_chips=avail.quota_tpus,
            in_use_chips=avail.quota_tpus - free,
            free_chips=free,
            free_slices=free // chips,
            state=TpuQuotaState.KNOWN,
            usage_observed_at=obs,
            usage_age_s=None if obs is None else max((observed_at - obs).total_seconds(), 0.0),
        )


TPU_QUOTA_FAILURE_REASON_MAX_LENGTH = 2048

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_QUOTA_PERM_RES = (
    re.compile(r"Permission\s+['\"]([a-z0-9_.-]+\.[a-z0-9_.-]+)['\"]\s+denied", re.I),
    re.compile(r"\bpermission\s*[:=]\s*['\"]?([a-z0-9_.-]+\.[a-z0-9_.-]+)['\"]?", re.I),
    re.compile(r"\bmissing\s+['\"]?([a-z0-9_.-]+\.[a-z0-9_.-]+)['\"]?", re.I),
)
_QUOTA_ACCT_RES = (
    re.compile(r"authenticated as\s+['\"]?([^\s,;)'\"]+@[^\s,;)'\"]+)['\"]?", re.I),
    re.compile(r"active account(?:\s+specified by[^\n]*?)?\s+['\"]?([^\s,;)'\"]+@[^\s,;)'\"]+)['\"]?", re.I),
    re.compile(r"\baccount\s+['\"]([^\s'\"]+@[^\s'\"]+)['\"]", re.I),
)
_QUOTA_PROJ_RES = (
    re.compile(r"projects/([a-z][a-z0-9-]{4,61}[a-z0-9])"),
    re.compile(r"--project[=\s]+['\"]?([a-z][a-z0-9-]{4,61}[a-z0-9])['\"]?"),
    re.compile(r"\bproject\s+['\"]([a-z][a-z0-9-]{4,61}[a-z0-9])['\"]", re.I),
)
_QUOTA_SERVICE_RE = re.compile(r"\b([a-z0-9-]+\.googleapis\.com)\b", re.I)
_NOISE_PREFIXES = tuple(
    (
        "- '@type':|'@type':|\"@type\":|error_info_id:|troubleshooter_url:|"
        "domain:|metadata:|reason:|detail:|details:|[original error]"
    ).split("|")
)
_INLINE_NOISE_RE = re.compile(
    r"(?:troubleshooter_url\S*|error_info_id\S*|type\.googleapis\.com/\S+|"
    r"https?://console\.cloud\.google\.com/iam-admin/troubleshooter\S*|[A-Za-z0-9+/=_-]{48,})",
    re.I,
)
_RE_GCLOUD_MISSING = re.compile(
    r"no such file or directory|executable file not found|filenotfounderror|winerror 2|gcloud: command not found", re.I
)
_RE_TIMEOUT = re.compile(
    r"did not answer within|timed out|timeoutexpired|deadline_exceeded|connecttimeout|readtimeout", re.I
)
_RE_API_DISABLED = re.compile(
    r"service_disabled|has not been used in project|is disabled|not enabled for project|enable it by visiting", re.I
)
_RE_AUTH_REQUIRED = re.compile(
    r"unauthenticated|no credentials|not logged in|reauthentication|invalid_grant|token lookup failed|"
    r"could not obtain|credentials were not found|refresherror|gcloud auth login|answered 401|status 401",
    re.I,
)
_RE_PERM_DENIED = re.compile(
    r"permission_denied|iam_permission_denied|does not have permission|caller does not have|is not authorized|"
    r"answered 403|status 403",
    re.I,
)
_RE_NOT_FOUND = re.compile(
    r"not_found|unknown project|invalid project|project not found|does not exist|answered 404|status 404", re.I
)


def _bound_text(value: str, limit: int) -> str:
    cleaned = " ".join(value.split()).strip()
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 3].rstrip() + "..."


def _first_match(patterns: tuple[re.Pattern[str], ...], text: str) -> str | None:
    return next((m.group(1) for p in patterns if (m := p.search(text)) is not None), None)


def _clean_quota_fallback_summary(text: str) -> str:
    plain, kept = _ANSI_ESCAPE_RE.sub("", text), []
    for raw_line in plain.splitlines():
        if not (s := raw_line.strip()):
            continue
        low = s.lower()
        if low.startswith(_NOISE_PREFIXES):
            break
        if any(m in low for m in ("type.googleapis.com/", "error_info_id", "troubleshooter_url")):
            continue
        kept.append(s)
        if len(" ".join(kept)) >= 240:
            break
    cand = _INLINE_NOISE_RE.sub("", " ".join(kept) if kept else plain.splitlines()[0])
    cand = re.sub(
        r"^(?:gcloud\s+beta\s+quotas\s+info\s+list\s+failed:\s*|ERROR:\s*(?:\([^)]+\)\s*)?)", "", cand, flags=re.I
    )
    cand = re.sub(r"^ERROR:\s*(?:\([^)]+\)\s*)?", "", cand, flags=re.I)
    if not (cand := " ".join(cand.split()).strip(" :-")):
        return "Provider TPU quota lookup failed."
    return _bound_text(cand if cand.endswith((".", "!", "?")) else cand + ".", 320)


def _diagnose_tpu_quota_failure(
    raw_reason: str, *, project: str | None = None
) -> tuple[str, str, str | None, str | None, str | None]:
    """Classify one provider quota failure into ``(code, summary, permission, account, remediation)``."""
    plain = _ANSI_ESCAPE_RE.sub("", raw_reason)
    low = plain.lower()
    perm = _bound_text(m, 128) if (m := _first_match(_QUOTA_PERM_RES, plain)) else None
    acct = _bound_text(m.rstrip("."), 256) if (m := _first_match(_QUOTA_ACCT_RES, plain)) else None
    proj = project.strip() if project and project.strip() else _first_match(_QUOTA_PROJ_RES, plain)
    pc = f" on project {proj}" if proj else ""

    def _out(
        code: str, summary: str, rem: str, *, bound_sum: bool = True
    ) -> tuple[str, str, str | None, str | None, str]:
        return (code, _bound_text(summary, 512) if bound_sum else summary, perm, acct, _bound_text(rem, 512))

    if _RE_GCLOUD_MISSING.search(plain) or (
        "gcloud" in low and "not found" in low and "project" not in low and "location" not in low
    ):
        return _out(
            "gcloud_missing",
            "The gcloud CLI is not installed or not on PATH on the control-plane host.",
            "Install the Google Cloud CLI on the control-plane host and authenticate with: gcloud auth login",
            bound_sum=False,
        )
    if _RE_TIMEOUT.search(plain):
        return _out(
            "timeout",
            f"TPU quota lookup{pc} timed out before GCP responded; a background read may still complete.",
            "Retry in a few seconds, or filter to a single zone to narrow the provider read.",
        )
    if _RE_API_DISABLED.search(plain):
        svc = m.group(1) if (m := _QUOTA_SERVICE_RE.search(plain)) else "cloudquotas.googleapis.com"
        flag = f" --project={proj}" if proj else ""
        return _out(
            "api_disabled",
            f"Required GCP API ({svc}) is disabled{pc}.",
            f"Enable the API: gcloud services enable {svc}{flag}",
        )
    if _RE_AUTH_REQUIRED.search(plain):
        ac = f" for {acct}" if acct else ""
        cmd = f"gcloud auth login {acct}" if acct else "gcloud auth login"
        return _out(
            "auth_required",
            f"GCP credentials{ac} are missing or expired, so Eyvan could not read TPU quotas{pc}.",
            f"Sign in on the control-plane host with: {cmd}",
        )
    if perm is not None or _RE_PERM_DENIED.search(plain):
        lp = (perm or "").lower()
        role = (
            "roles/monitoring.viewer"
            if lp.startswith("monitoring.")
            else ("roles/tpu.viewer" if lp.startswith("tpu.") else "roles/cloudquotas.viewer")
        )
        if acct and perm:
            summary = f"Account {acct} lacks '{perm}' permission to read TPU quotas{pc}."
        elif acct:
            summary = f"Account {acct} does not have permission to read TPU quotas{pc}."
        else:
            summary = (
                f"Missing '{perm}' permission to read TPU quotas{pc}."
                if perm
                else f"Permission denied while reading TPU quotas{pc}."
            )
        if proj:
            member = (
                f"{'serviceAccount' if acct.endswith('.gserviceaccount.com') else 'user'}:{acct}"
                if acct
                else "user:<EMAIL>"
            )
            pre = (
                f"Switch to an authorized project or account, or grant {role}"
                if acct
                else f"Switch to an authorized project or grant {role} on {proj}"
            )
            rem = f"{pre}: gcloud projects add-iam-policy-binding {proj} --member={member} --role={role}"
        else:
            rem = f"Switch to an authorized project or gcloud account, or grant {role} on the target project."
        return _out("permission_denied", summary, rem)
    if _RE_NOT_FOUND.search(plain):
        return _out(
            "project_not_found",
            f"GCP project {f'{proj!r}' if proj else 'requested'} was not found or is inaccessible.",
            "Verify available GCP projects with: gcloud projects list",
        )
    rem = (
        f"Verify access directly with: gcloud beta quotas info list --service=tpu.googleapis.com --project={proj}"
        if proj
        else "Verify gcloud authentication and network access to Cloud Quotas and Cloud Monitoring APIs."
    )
    return _out("quota_read_failed", _clean_quota_fallback_summary(plain), rem, bound_sum=False)


class TpuQuotaFailure(ApiModel):
    capacity_class: _rec.CanonicalCapacityClass
    reason: str = Field(min_length=1, max_length=TPU_QUOTA_FAILURE_REASON_MAX_LENGTH)
    code: str = Field(default="quota_read_failed", min_length=1, max_length=64)
    summary: str | None = Field(default=None, max_length=512)
    permission: str | None = Field(default=None, max_length=128)
    account: str | None = Field(default=None, max_length=256)
    remediation: str | None = Field(default=None, max_length=512)

    @classmethod
    def from_reason(
        cls, *, capacity_class: _rec.CapacityClass, reason: str, project: str | None = None
    ) -> TpuQuotaFailure:
        norm = reason.strip() or "provider quota discovery failed"
        if len(norm) > TPU_QUOTA_FAILURE_REASON_MAX_LENGTH:
            norm = norm[: TPU_QUOTA_FAILURE_REASON_MAX_LENGTH - 3].rstrip() + "..."
        code, summary, perm, acct, rem = _diagnose_tpu_quota_failure(norm, project=project)
        return cls(
            capacity_class=capacity_class,
            reason=norm,
            code=code,
            summary=summary,
            permission=perm,
            account=acct,
            remediation=rem,
        )


class TpuQuotaSnapshot(ApiModel):
    observed_at: datetime
    provider: str = Field(default="gcp", min_length=1, max_length=64)
    project: str | None = Field(default=None, max_length=128)
    available_projects: list[str] = Field(default_factory=list)
    status: TpuQuotaStatus
    refreshed_at: datetime | None = None
    age_s: float | None = Field(default=None, ge=0)
    cached: bool = False
    ttl_s: float = Field(default=0.0, ge=0)
    entries: list[TpuQuotaEntry] = Field(default_factory=list)
    failures: list[TpuQuotaFailure] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_snapshot(self) -> TpuQuotaSnapshot:
        if self.status is TpuQuotaStatus.UNAVAILABLE and not self.failures:
            raise ValueError("an unavailable quota snapshot must name at least one failure")
        if self.status is TpuQuotaStatus.UNCONFIGURED and (self.entries or self.project is not None):
            raise ValueError("an unconfigured quota snapshot describes no project")
        if self.entries and self.status is not TpuQuotaStatus.OK:
            raise ValueError("quota rows are only reported by an ok snapshot")
        return self


class PolicyPutRequest(ApiModel):
    allowed_providers: tuple[str, ...] = ()
    allowed_regions: tuple[str, ...] = ()
    allowed_capacity_classes: tuple[_rec.CanonicalCapacityClass, ...] = ()
    denied_accelerator_types: tuple[str, ...] = ()
    max_priority: int = Field(default=1000, ge=0, le=1000)
    allowed_secret_references: tuple[str, ...] = ()
    preemption_enabled: bool = True
    cross_region_transfer_policy: _rec.CrossRegionTransferPolicy = _rec.CrossRegionTransferPolicy.ALLOW
    cross_region_allowed_buckets: tuple[str, ...] = ()
    cross_region_allow_multiregion: bool = True

    @model_validator(mode="after")
    def validate_cross_region_buckets(self) -> PolicyPutRequest:
        _rec.validate_gcs_bucket_names(self.cross_region_allowed_buckets, field_name="cross-region allowed buckets")
        return self

    def to_record(self, org_id: str, project_id: str) -> _rec.PolicyRecord:
        return _rec.PolicyRecord(org_id=org_id, project_id=project_id, updated_by="api", **self.model_dump())


class WorkloadExecRequest(ApiModel):
    command: tuple[str, ...] = Field(min_length=1)
    timeout_s: float = Field(default=30.0, gt=0, le=600)
    rank: _OptNonNegInt = None


_ENDPOINT_FORBIDDEN_V4 = (ipaddress.ip_network("127.0.0.0/8"), ipaddress.ip_network("169.254.0.0/16"))
_ENDPOINT_FORBIDDEN_V6 = (
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("fc00::/7"),
)


class ServiceEndpointRequest(ApiModel):
    endpoint: str = Field(min_length=1, max_length=512)

    @model_validator(mode="after")
    def validate_endpoint(self) -> ServiceEndpointRequest:
        parsed = urlparse(self.endpoint)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("service endpoint must be an http(s) URL with a hostname")
        try:
            addrs = [ipaddress.ip_address(parsed.hostname)]
        except ValueError:
            try:
                addrs = [
                    ipaddress.ip_address(e[4][0])
                    for e in socket.getaddrinfo(parsed.hostname, None, type=socket.SOCK_STREAM)
                ]
            except OSError:
                return self
        for addr in addrs:
            if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
                addr = addr.ipv4_mapped
            if addr.is_unspecified:
                raise ValueError("service endpoint must not resolve to an unspecified address")
            if any(addr in net for net in (_ENDPOINT_FORBIDDEN_V4 if addr.version == 4 else _ENDPOINT_FORBIDDEN_V6)):
                raise ValueError("service endpoint must not resolve to a loopback, link-local, or unique-local address")
        return self


class ServiceReplicaHealth(ApiModel):
    workload_id: str
    generation: int = Field(ge=1)
    revision: str
    endpoint: str | None = None
    health: _rec.ServiceReplicaHealthState
    probed: bool
    last_outcome: _rec.ServiceProbeOutcome | None = None
    last_detail: str | None = None
    consecutive_failures: _ZeroNonNegInt = 0
    consecutive_unknowns: _ZeroNonNegInt = 0
    last_success_at: datetime | None = None
    observed_at: datetime | None = None
    observed_load: float | None = Field(default=None, ge=0.0, le=1.0)


class ServiceHealthResponse(ApiModel):
    service_id: str
    revision: str
    declared_replicas: _NonNegInt
    health_path: str = ""
    probing_enabled: bool = False
    healthy: _NonNegInt
    unhealthy: _NonNegInt
    unknown: _NonNegInt
    replicas: list[ServiceReplicaHealth] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_counts(self) -> ServiceHealthResponse:
        if self.healthy + self.unhealthy + self.unknown != len(self.replicas):
            raise ValueError("every reported service replica must be counted in exactly one health bucket")
        return self

    @classmethod
    def build(
        cls, *, service: _rec.WorkloadRecord, policy: ServicePolicy, replicas: tp.Sequence[tp.Mapping[str, object]]
    ) -> ServiceHealthResponse:
        views = [
            ServiceReplicaHealth.model_validate({**r, "probed": r.get("last_outcome") is not None}) for r in replicas
        ]
        c = collections.Counter(v.health for v in views)
        return cls(
            service_id=service.id,
            revision=policy.revision,
            declared_replicas=policy.replicas,
            health_path=policy.health_path,
            probing_enabled=bool(policy.health_path),
            healthy=c[_rec.ServiceReplicaHealthState.HEALTHY],
            unhealthy=c[_rec.ServiceReplicaHealthState.UNHEALTHY],
            unknown=c[_rec.ServiceReplicaHealthState.UNKNOWN],
            replicas=views,
        )


class ChildWorkloadSubmitRequest(ApiModel):
    spec: _rec.WorkloadDefinition


class RoleGrantIssueRequest(ApiModel):
    subject: str = Field(min_length=1, max_length=256)
    grant: _rec.RoleGrant
    expires_at: datetime | None = None
    reason: str = Field(default="", max_length=512)

    def to_record(self) -> _rec.RoleGrantRecord:
        return _rec.RoleGrantRecord(granted_by="api", **self.model_dump())


class _TenantRegisterBase(ApiModel):
    display_name: str = Field(default="", max_length=200)
    owner: str = Field(min_length=1, max_length=256)
    labels: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True


class OrganizationRegisterRequest(_TenantRegisterBase):
    def to_record(self, org_id: str, *, created_by: str) -> _rec.OrganizationRecord:
        return _rec.OrganizationRecord(id=org_id, created_by=created_by, **self.model_dump())


class ProjectRegisterRequest(_TenantRegisterBase):
    trusted_for_callables: bool | None = None

    def to_record(self, org_id: str, project_id: str, *, created_by: str) -> _rec.ProjectRecord:
        data = self.model_dump()
        data["trusted_for_callables"] = bool(data["trusted_for_callables"])
        return _rec.ProjectRecord(org_id=org_id, id=project_id, created_by=created_by, **data)


class PlanePeerPutRequest(ApiModel):
    endpoint: str = Field(min_length=1, max_length=512)
    description: str = Field(default="", max_length=512)
    enabled: bool = True


class _PeerGrantIssueBase(ScopedApiModel):
    grantee_plane_id: _Id128
    expires_at: datetime


class BudgetGrantIssueRequest(_PeerGrantIssueBase):
    amount: float = Field(ge=0)


class QuotaGrantIssueRequest(_PeerGrantIssueBase):
    limits: _rec.ResourceLimits


class BudgetPutRequest(ApiModel):
    limit: float = Field(ge=0)
    accelerator_hour_limits: dict[str, float] = Field(default_factory=dict)
    currency: tp.Literal["USD"] = "USD"
    period: str = "monthly"
    alert_thresholds: tuple[Annotated[float, Field(gt=0, le=1)], ...] = ()
    hard_limit: bool = True

    def to_record(self, org_id: str, project_id: str) -> _rec.BudgetRecord:
        return _rec.BudgetRecord(org_id=org_id, project_id=project_id, updated_by="api", **self.model_dump())


class QuotaPutRequest(ApiModel):
    org_id: _Id128
    project_id: str | None = Field(default=None, max_length=128)
    principal_id: str | None = Field(default=None, max_length=128)
    limits: _rec.ResourceLimits
    artifact_bytes_limit: _OptNonNegInt = None
    weight: float = Field(default=1.0, gt=0)

    def to_record(self) -> _rec.QuotaRecord:
        return _rec.QuotaRecord(updated_by="api", limits=self.limits, **self.model_dump(exclude={"limits"}))


class EffectiveProjectScope(ScopedApiModel):
    display_name: str = Field(default="", max_length=200)
    registered: bool = False
    enabled: bool = True
    accepts_new_work: bool = True
    roles: tuple[_rec.Role, ...] = ()
    permissions: tuple[_rec.Permission, ...] = ()


class SessionResponse(ApiModel):
    subject: str = Field(min_length=1, max_length=256)
    display_name: str | None = None
    grants: tuple[_rec.RoleGrant, ...] = ()
    global_permissions: tuple[_rec.Permission, ...] = ()
    scopes: tuple[EffectiveProjectScope, ...] = ()


class HealthResponse(ApiModel):
    status: str = "ok"
    service: str = "eyvan"
    controller: ServerControllerMode


class BuildResponse(ApiModel):
    version: str
    origin: str
    origin_detail: str = ""
    source_digest: str | None = None
    digest_detail: str = ""
    file_count: int = 0
    python: str
    platform: str
    controller: ServerControllerMode


class ReadOnlyQueryRequest(ApiModel):
    statement: str = Field(min_length=1, max_length=20_000)
    limit: int = Field(default=200, ge=1, le=10_000)


class ReadOnlyQueryResponse(ApiModel):
    columns: tuple[str, ...]
    rows: tuple[tuple[tp.Any, ...], ...]
    truncated: bool


class ErrorResponse(ApiModel):
    detail: str


class _TolerantApiModel(ApiModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)


class _TolerantErrorResponse(ErrorResponse):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)


class NoMatchingCapacityPoolErrorContext(_TolerantApiModel):
    fleet: str
    requested_accelerator_type: str
    available_enabled_accelerator_types: tuple[str, ...]
    fleets_providing_requested_type: tuple[str, ...] = ()
    available_fleets: tuple[str, ...] = ()


class NoMatchingCapacityPoolErrorResponse(_TolerantErrorResponse):
    code: tp.Literal[ServiceErrorCode.NO_MATCHING_CAPACITY_POOL] = ServiceErrorCode.NO_MATCHING_CAPACITY_POOL
    context: NoMatchingCapacityPoolErrorContext


class CapacityClassUnavailableErrorContext(_TolerantApiModel):
    fleet: str
    requested_accelerator_type: str
    requested_capacity_class: str
    available_capacity_classes: tuple[str, ...]
    existing_hardware_capacity_classes: tuple[str, ...] = ()


class CapacityClassUnavailableErrorResponse(_TolerantErrorResponse):
    code: tp.Literal[ServiceErrorCode.CAPACITY_CLASS_UNAVAILABLE] = ServiceErrorCode.CAPACITY_CLASS_UNAVAILABLE
    context: CapacityClassUnavailableErrorContext


class StorageContextResponse(ApiModel):
    on_gcp: bool = False
    project: str | None = None
    zone: str | None = None
    region: str | None = None
    accelerator_type: str | None = None
    source: str = "none"


class StorageRegionalBucketResponse(ApiModel):
    bucket: str
    uri: str
    location: str


class StorageMonitoringBucketResponse(StorageRegionalBucketResponse):
    prefix: str = "tracking"


class StorageStatusResponse(ApiModel):
    configured: bool
    auto_create: bool
    config_path: str
    project: str | None = None
    monitoring: StorageMonitoringBucketResponse | None = None
    regional: dict[str, StorageRegionalBucketResponse] = Field(default_factory=dict)
    context: StorageContextResponse


class StorageMonitoringUpdateRequest(ApiModel):
    bucket: str | None = Field(
        default=None,
        description="GCS bucket name without gs:// (required when no monitoring bucket is configured yet).",
    )
    location: str | None = Field(
        default=None,
        description="GCS bucket location, e.g. 'asia-northeast1', 'europe-west4', 'us-central1', or 'us'/'eu'.",
    )
    prefix: str | None = Field(
        default=None,
        description="Relative object prefix inside the monitoring bucket (e.g. 'eyvan-tracking' or '').",
    )

    @model_validator(mode="after")
    def _require_non_empty(self) -> tp.Self:
        if self.bucket is None and self.location is None and self.prefix is None:
            raise ValueError("monitoring must specify at least one of bucket, location, or prefix")
        return self


class StorageConfigUpdateRequest(ApiModel):
    project: str | None = Field(
        default=None,
        description="Default GCP project ID (6-30 lowercase chars), or null to clear back to auto-detection.",
    )
    clear_project: bool = Field(
        default=False,
        description="Clear the configured default GCP project ID back to auto-detection.",
    )
    auto_create: bool | None = Field(
        default=None,
        description="Whether non-interactive runs may auto-create missing regional GCS buckets.",
    )
    monitoring: StorageMonitoringUpdateRequest | None = Field(
        default=None,
        description="Update monitoring bucket/location/prefix, or pass null to clear monitoring configuration.",
    )
    clear_monitoring: bool = Field(
        default=False,
        description="Clear the configured monitoring bucket.",
    )
    regional: dict[str, str] | None = Field(
        default=None,
        description="Map of GCP region to GCS bucket name (without gs://) to add or update.",
    )
    remove_regions: list[str] | None = Field(
        default=None,
        description="GCP region names to remove from regional storage bucket mappings.",
    )
    replace_regional: bool = Field(
        default=False,
        description="Replace the entire regional bucket map with `regional` instead of merging.",
    )

    @model_validator(mode="after")
    def _validate_consistency(self) -> tp.Self:
        if not self.model_fields_set:
            raise ValueError("specify at least one storage setting to update")
        if self.clear_project and self.project is not None:
            raise ValueError("cannot specify both project and clear_project=true")
        if self.clear_monitoring and self.monitoring is not None:
            raise ValueError("cannot specify both monitoring and clear_monitoring=true")
        if self.replace_regional and self.regional is None:
            raise ValueError("replace_regional=true requires regional to be provided (use {} to clear all)")
        if self.replace_regional and self.remove_regions:
            raise ValueError("cannot combine replace_regional=true with remove_regions")
        if self.regional is not None and len(self.regional) > 64:
            raise ValueError("regional cannot contain more than 64 entries in one request")
        if self.remove_regions is not None and len(self.remove_regions) > 64:
            raise ValueError("remove_regions cannot contain more than 64 entries in one request")
        return self


class GovernanceSummaryUser(ApiModel):
    subject: str
    tier: str
    guaranteed_tpu_units: int | None = None
    max_tpu_units: int | None = None
    can_borrow: bool
    in_use_tpu_units: _ZeroNonNegInt = 0
    borrowed_tpu_units: _ZeroNonNegInt = 0


class GovernanceActiveReclaim(ApiModel):
    workload_id: str
    owner: str
    requested_by: str | None = None
    deadline_at: str | None = None
    policy: tp.Literal["requeue", "stop"] = "requeue"
    state: str


class GovernanceSummaryResponse(ApiModel):
    enabled: bool
    total_guaranteed_tpu_units: _ZeroNonNegInt = 0
    total_in_use_tpu_units: _ZeroNonNegInt = 0
    total_borrowed_tpu_units: _ZeroNonNegInt = 0
    users: list[GovernanceSummaryUser] = Field(default_factory=list)
    active_reclaims: list[GovernanceActiveReclaim] = Field(default_factory=list)
