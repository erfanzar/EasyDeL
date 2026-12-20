# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Process configuration loaded from environment variables."""

from __future__ import annotations

import math
import os
import typing as tp
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import ClassVar
from urllib.parse import urlsplit

from eyvan._internal.client_version import validate_minimum_client_version
from eyvan._internal.compat import StrEnum
from eyvan.capacity.providers.gcp.runtime.profile import (
    DEFAULT_GCP_NATIVE_FLEET_STATE_PATH,
    GcpNativeRuntimeProfile,
)
from eyvan.capacity.stage_policy import CellStagePolicy, StageEvictionPolicy
from eyvan.identity.mtls import MutualTlsFiles, MutualTlsMode, parse_mutual_tls_mode
from eyvan.soak_evidence import DEFAULT_EVIDENCE_MAX_AGE_S
from eyvan.worker.runtime._multihost_site import GangInitializationPolicy

DEFAULT_LOCAL_CONTROL_PLANE_PATH = Path("~/.eyvan/control-plane.json")
"""Where a loopback control plane keeps its durable document by default."""

DEFAULT_LOCAL_ARTIFACT_TOKEN_KEY_PATH = Path("~/.eyvan/artifact-token.key")
"""Where a loopback control plane keeps its artifact-token signing key."""


def _csv(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


class RepositoryBackend(StrEnum):
    """Supported control-plane persistence backends."""

    MEMORY = "memory"
    LOCAL = "local"
    POSTGRES = "postgres"


def _repository_backend(value: str) -> RepositoryBackend:
    try:
        return RepositoryBackend(value)
    except ValueError as exc:
        choices = ", ".join(backend.value for backend in RepositoryBackend)
        raise ValueError(f"EYVAN_REPOSITORY_BACKEND must be one of: {choices}") from exc


def _validate_tracker_url(url: str) -> None:
    parsed = urlsplit(url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("tracker_url must be an http(s) URL without credentials, query or fragment")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError("tracker_url must have a valid port") from exc


_POSITIVE_FIELDS: tp.Final[tuple[str, ...]] = tuple(
    (
        "outbox_dispatch_concurrency outbox_claim_ttl_s dashboard_session_ttl_s dashboard_auth_transaction_ttl_s "
        "retention_batch_limit service_health_concurrency service_decision_history max_expansion_children "
        "log_archive_chunk_lines log_archive_concurrency lease_ttl_s cell_reconcile_concurrency "
        "gang_init_deadline_s host_replacement_window_s cell_stage_max_attempts"
    ).split()
)
_NONNEG_INT_RULES: tp.Final[tuple[tuple[tuple[str, ...], str], ...]] = (
    (
        ("outbox_retention_s", "audit_retention_s", "idempotency_retention_s", "cell_retention_s"),
        "must not be negative; use 0 to disable pruning",
    ),
    (("expansion_wave_size",), "must not be negative; use 0 to disable waves"),
    (("artifact_retention_s", "log_retention_s"), "must not be negative; use 0 to disable collection"),
    (("cell_stage_budget_bytes", "cell_stage_max_bytes"), "must not be negative; use 0 to disable staging"),
)
_FINITE_POS_FIELDS: tp.Final[tuple[str, ...]] = (
    "provider_metadata_identity_timeout_s",
    "artifact_collection_interval_s",
)
_FINITE_NONNEG_DEFAULT_FIELDS: tp.Final[tuple[str, ...]] = tuple(
    (
        "credential_rotation_overlap_s artifact_recovery_grace_s scheduler_interval_s scheduler_idle_interval_s "
        "cell_reconcile_interval_s cell_heartbeat_persist_interval_s cell_agent_backoff_max_s "
        "service_reconcile_interval_s inference_reconcile_interval_s inference_telemetry_interval_s "
        "inference_autoscale_interval_s inference_telemetry_timeout_s retention_interval_s metrics_export_interval_s "
        "grant_expiry_interval_s cell_billing_interval_s webhook_delivery_interval_s soak_evidence_max_age_s "
        "checkpoint_grace_s preemption_stop_grace_s default_reclaim_grace_s indeterminate_execution_grace_s"
    ).split()
)
_FINITE_NONNEG_RULES: tp.Final[tuple[tuple[tuple[str, ...], str], ...]] = (
    (
        ("service_health_interval_s", "service_replica_lifecycle_interval_s", "service_autoscale_interval_s"),
        "must be finite and non-negative; use 0 to disable the phase",
    ),
    (("log_archive_interval_s", "progress_stall_threshold_s"), "must be finite and non-negative; use 0 to disable it"),
    (("cell_stage_interval_s",), "must be finite and non-negative; use 0 to disable staging"),
    (_FINITE_NONNEG_DEFAULT_FIELDS, "must be finite and non-negative"),
)
_PATH_ENV_FIELDS: tp.Final[frozenset[str]] = frozenset({"tls_cert_file", "tls_key_file"})
_NONEMPTY_ENV_FIELDS: tp.Final[frozenset[str]] = frozenset(
    (
        "tracker_url tracker_token tracking_store_uri min_client_version "
        "native_worker_package_sha256 native_worker_package_generation "
        "native_worker_wheelhouse_sha256 native_worker_wheelhouse_generation"
    ).split()
)


@dataclass(frozen=True, slots=True)
class EyvanSettings:
    """Runtime settings shared by the API, scheduler, and cell agent."""

    # Persistence, API bind, and tracker proxy
    database_url: str = "postgresql+asyncpg://eyvan@127.0.0.1:5432/eyvan"
    repository_backend: RepositoryBackend = RepositoryBackend.MEMORY
    local_state_path: Path = DEFAULT_LOCAL_CONTROL_PLANE_PATH
    auto_create_schema: bool = False
    controller_enabled: bool = True
    public_url: str = "http://127.0.0.1:8080"
    tracker_url: str | None = None
    tracker_token: str | None = field(default=None, repr=False)
    tracking_store_uri: str | None = None
    tls_cert_file: Path | None = None
    tls_key_file: Path | None = None
    allow_insecure_plaintext_bind: bool = False

    # Identity, OIDC, team mode, and audit flags
    oidc_issuer: str | None = None
    bootstrap_token: str | None = None
    oidc_audience: str = "eyvan"
    oidc_jwks_url: str | None = None
    oidc_dashboard_client_id: str | None = None
    dev_auth_enabled: bool = False
    team_mode: bool = False
    reservations_enabled: bool = False
    auth_audit_enabled: bool = False
    correlation_enabled: bool = False
    min_client_version: str | None = None
    trusted_callable_projects: tuple[str, ...] = ()

    # Managed artifacts and query limits
    artifact_store_uri: str = "~/.eyvan/managed-artifacts"
    artifact_token_key: str | None = None
    local_artifact_token_key_path: Path = DEFAULT_LOCAL_ARTIFACT_TOKEN_KEY_PATH
    artifact_token_ttl_s: int = 604800
    artifact_max_callable_bytes: int = 64 * 1024 * 1024
    artifact_max_result_bytes: int = 256 * 1024 * 1024
    artifact_max_workspace_bytes: int = 64 * 1024 * 1024
    secret_token_ttl_s: int = 3600
    readonly_query_timeout_ms: int = 15_000

    # Scheduler, cell reconciliation, leases, outbox, and retention
    scheduler_interval_s: float = 2.0
    scheduler_idle_interval_s: float = 15.0
    progress_stall_threshold_s: float = 900.0
    cell_reconcile_interval_s: float = 15.0
    cell_reconcile_concurrency: int = 8
    cell_heartbeat_persist_interval_s: float = 300.0
    cell_agent_backoff_max_s: float = 300.0
    lease_ttl_s: int = 120
    indeterminate_execution_grace_s: int = 900
    checkpoint_grace_s: int = 300
    preemption_stop_grace_s: int = 300
    default_reclaim_grace_s: int = 600
    outbox_claim_ttl_s: int = 90
    outbox_dispatch_concurrency: int = 16
    outbox_retention_s: int = 7 * 24 * 3600
    audit_retention_s: int = 90 * 24 * 3600
    idempotency_retention_s: int = 30 * 24 * 3600
    cell_retention_s: int = 7 * 24 * 3600
    dashboard_session_ttl_s: int = 8 * 3600
    dashboard_auth_transaction_ttl_s: int = 600
    soak_evidence_max_age_s: float = DEFAULT_EVIDENCE_MAX_AGE_S
    plane_id: str = ""
    kubernetes_namespace: str = "eyvan"
    kubernetes_worker_image: str = ""
    retention_interval_s: float = 3600.0
    artifact_collection_interval_s: float = 3600.0
    artifact_destructive_collection_enabled: bool = False
    artifact_recovery_grace_s: float = 900.0
    artifact_retention_s: int = 7 * 24 * 3600

    # Log archiving, racing, services, inference, and billing
    log_archive_interval_s: float = 60.0
    device_metrics_interval_s: float = 0.0
    log_archive_chunk_lines: int = 2000
    log_archive_concurrency: int = 8
    capacity_race_width: int = 1
    log_retention_s: int = 30 * 24 * 3600
    metrics_export_interval_s: float = 60.0
    service_reconcile_interval_s: float = 5.0
    service_health_interval_s: float = 0.0
    service_health_concurrency: int = 8
    service_replica_lifecycle_interval_s: float = 0.0
    service_autoscale_interval_s: float = 0.0
    inference_reconcile_interval_s: float = 5.0
    inference_telemetry_interval_s: float = 5.0
    inference_autoscale_interval_s: float = 10.0
    inference_telemetry_timeout_s: float = 4.0
    service_decision_history: int = 50
    grant_expiry_interval_s: float = 300.0
    cell_billing_interval_s: float = 300.0
    cell_stage_interval_s: float = 0.0

    # Multi-cloud credentials, webhooks, staging, and fan-out
    aws_region: str = ""
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_session_token: str = ""
    azure_subscription_id: str = ""
    azure_resource_group: str = ""
    azure_location: str = ""
    azure_access_token: str = ""
    webhook_delivery_interval_s: float = 30.0
    webhook_allow_private_targets: bool = False
    cell_stage_budget_bytes: int = 0
    cell_stage_max_bytes: int = 0
    cell_stage_eviction_policy: str = "least_recently_used"
    cell_stage_eviction_enabled: bool = False
    cell_stage_max_attempts: int = 3
    retention_batch_limit: int = 1000
    max_expansion_children: int = 1000
    expansion_wave_size: int = 0
    atomic_group_placement: bool = False

    # Secrets, backends, native worker, mTLS, and gang/host policies
    agent_shared_secret: str | None = field(default=None, repr=False)
    metrics_token: str | None = field(default=None, repr=False)
    gateway_internal_token: str | None = field(default=None, repr=False)
    native_worker_root_secret: str | None = field(default=None, repr=False)
    fleet_state_uri: str | None = None
    capacity_backend: str = "gcp"
    execution_backend: str = "eyvan-native"
    capacity_supports_exec: bool = False
    agent_state_dir: str = "~/.eyvan/agent"
    allow_insecure_artifact_http: bool = False
    native_worker_port: int = 8100
    native_worker_package: str | None = None
    native_worker_package_sha256: str | None = None
    native_worker_package_generation: str | None = None
    native_worker_artifact_root_uri: str | None = None
    native_worker_public_ingress_tag: str | None = None
    native_worker_wheelhouse: str | None = None
    native_worker_wheelhouse_sha256: str | None = None
    native_worker_wheelhouse_generation: str | None = None
    native_worker_state_dir: str = "/var/lib/eyvan/native-worker"
    platform_config_path: str = "/etc/eyvan/platform.yaml"
    provider_metadata_identity_enabled: bool = False
    provider_metadata_identity_timeout_s: float = 2.0
    mutual_tls_mode: str = "off"
    mutual_tls_client_enabled: bool = False
    mutual_tls_trust_bundle: str = ""
    mutual_tls_certificate: str = ""
    mutual_tls_private_key: str = ""
    credential_rotation_overlap_s: float = 300.0
    gang_init_deadline_s: int = 600
    gang_heartbeat_timeout_s: int = 900
    gang_init_fatal: bool = True
    host_replacement_budget: int = 0
    host_replacement_window_s: int = 3600
    cell_stage_sources: str = ""
    cell_stage_dir: str = ""

    # Declarative EYVAN_* bindings read by from_env(); kept verbatim in-class for doc grounding checks.
    _ENV_SPECS: ClassVar[tuple[tuple[str, ...], ...]] = (
        ("EYVAN_DATABASE_URL", "EYVAN_REPOSITORY_BACKEND", "EYVAN_AUTO_CREATE_SCHEMA", "EYVAN_CONTROLLER_ENABLED"),
        ("EYVAN_PUBLIC_URL", "EYVAN_TRACKER_URL", "EYVAN_TRACKER_TOKEN", "EYVAN_TRACKING_STORE_URI"),
        ("EYVAN_TLS_CERT_FILE", "EYVAN_TLS_KEY_FILE", "EYVAN_INSECURE_PLAINTEXT_BIND", "EYVAN_OIDC_ISSUER"),
        ("EYVAN_BOOTSTRAP_TOKEN", "EYVAN_OIDC_DASHBOARD_CLIENT_ID", "EYVAN_OIDC_AUDIENCE", "EYVAN_OIDC_JWKS_URL"),
        ("EYVAN_DEV_AUTH_ENABLED", "EYVAN_AUTH_AUDIT_ENABLED", "EYVAN_CORRELATION_ENABLED", "EYVAN_MIN_CLIENT_VERSION"),
        ("EYVAN_TRUSTED_CALLABLE_PROJECTS", "EYVAN_ARTIFACT_STORE_URI", "EYVAN_ARTIFACT_TOKEN_KEY"),
        ("EYVAN_ARTIFACT_TOKEN_TTL_S", "EYVAN_ARTIFACT_MAX_CALLABLE_BYTES", "EYVAN_ARTIFACT_MAX_RESULT_BYTES"),
        ("EYVAN_SECRET_TOKEN_TTL_S", "EYVAN_READONLY_QUERY_TIMEOUT_MS", "EYVAN_ARTIFACT_MAX_WORKSPACE_BYTES"),
        ("EYVAN_SCHEDULER_INTERVAL_S", "EYVAN_SCHEDULER_IDLE_INTERVAL_S", "EYVAN_CELL_RECONCILE_INTERVAL_S"),
        ("EYVAN_PROGRESS_STALL_THRESHOLD_S", "EYVAN_DEVICE_METRICS_INTERVAL_S", "EYVAN_RESERVATIONS_ENABLED"),
        ("EYVAN_CELL_RECONCILE_CONCURRENCY", "EYVAN_CELL_HEARTBEAT_PERSIST_INTERVAL_S"),
        ("EYVAN_CELL_AGENT_BACKOFF_MAX_S", "EYVAN_LEASE_TTL_S", "EYVAN_CHECKPOINT_GRACE_S"),
        ("EYVAN_PREEMPTION_STOP_GRACE_S", "EYVAN_DEFAULT_RECLAIM_GRACE_S", "EYVAN_OUTBOX_CLAIM_TTL_S"),
        ("EYVAN_OUTBOX_DISPATCH_CONCURRENCY", "EYVAN_OUTBOX_RETENTION_S", "EYVAN_AUDIT_RETENTION_S"),
        ("EYVAN_IDEMPOTENCY_RETENTION_S", "EYVAN_DASHBOARD_SESSION_TTL_S", "EYVAN_DASHBOARD_AUTH_TRANSACTION_TTL_S"),
        ("EYVAN_SOAK_EVIDENCE_MAX_AGE_S", "EYVAN_PLANE_ID", "EYVAN_KUBERNETES_NAMESPACE"),
        ("EYVAN_KUBERNETES_WORKER_IMAGE", "EYVAN_RETENTION_INTERVAL_S", "EYVAN_ARTIFACT_COLLECTION_INTERVAL_S"),
        ("EYVAN_ARTIFACT_DESTRUCTIVE_COLLECTION_ENABLED", "EYVAN_ARTIFACT_RECOVERY_GRACE_S"),
        ("EYVAN_ARTIFACT_RETENTION_S", "EYVAN_LOG_RETENTION_S", "EYVAN_LOG_ARCHIVE_INTERVAL_S"),
        ("EYVAN_LOG_ARCHIVE_CHUNK_LINES", "EYVAN_LOG_ARCHIVE_CONCURRENCY", "EYVAN_CAPACITY_RACE_WIDTH"),
        ("EYVAN_SERVICE_RECONCILE_INTERVAL_S", "EYVAN_SERVICE_HEALTH_INTERVAL_S", "EYVAN_SERVICE_HEALTH_CONCURRENCY"),
        ("EYVAN_SERVICE_REPLICA_LIFECYCLE_INTERVAL_S", "EYVAN_SERVICE_AUTOSCALE_INTERVAL_S"),
        ("EYVAN_SERVICE_DECISION_HISTORY", "EYVAN_METRICS_EXPORT_INTERVAL_S", "EYVAN_GRANT_EXPIRY_INTERVAL_S"),
        ("EYVAN_CELL_BILLING_INTERVAL_S", "EYVAN_CELL_STAGE_INTERVAL_S", "EYVAN_AZURE_SUBSCRIPTION_ID"),
        ("EYVAN_AZURE_RESOURCE_GROUP", "EYVAN_AZURE_LOCATION", "EYVAN_AZURE_ACCESS_TOKEN"),
        ("EYVAN_AWS_REGION", "EYVAN_AWS_ACCESS_KEY_ID", "EYVAN_AWS_SECRET_ACCESS_KEY", "EYVAN_AWS_SESSION_TOKEN"),
        ("EYVAN_WEBHOOK_DELIVERY_INTERVAL_S", "EYVAN_WEBHOOK_ALLOW_PRIVATE_TARGETS", "EYVAN_CELL_STAGE_BUDGET_BYTES"),
        ("EYVAN_CELL_STAGE_MAX_BYTES", "EYVAN_CELL_STAGE_EVICTION_POLICY", "EYVAN_CELL_STAGE_EVICTION_ENABLED"),
        ("EYVAN_CAPACITY_SUPPORTS_EXEC", "EYVAN_CELL_STAGE_MAX_ATTEMPTS", "EYVAN_RETENTION_BATCH_LIMIT"),
        ("EYVAN_MAX_EXPANSION_CHILDREN", "EYVAN_EXPANSION_WAVE_SIZE", "EYVAN_ATOMIC_GROUP_PLACEMENT"),
        ("EYVAN_AGENT_SHARED_SECRET", "EYVAN_METRICS_TOKEN", "EYVAN_NATIVE_WORKER_ROOT_SECRET", "EYVAN_FLEET_STATE_URI"),
        ("EYVAN_CAPACITY_BACKEND", "EYVAN_EXECUTION_BACKEND", "EYVAN_AGENT_STATE_DIR"),
        ("EYVAN_ALLOW_INSECURE_ARTIFACT_HTTP", "EYVAN_NATIVE_WORKER_PORT", "EYVAN_NATIVE_WORKER_PACKAGE"),
        ("EYVAN_NATIVE_WORKER_PACKAGE_SHA256", "EYVAN_NATIVE_WORKER_PACKAGE_GENERATION"),
        ("EYVAN_NATIVE_WORKER_WHEELHOUSE", "EYVAN_NATIVE_WORKER_WHEELHOUSE_SHA256"),
        ("EYVAN_NATIVE_WORKER_WHEELHOUSE_GENERATION", "EYVAN_NATIVE_WORKER_STATE_DIR"),
        ("EYVAN_NATIVE_WORKER_ARTIFACT_ROOT_URI", "EYVAN_NATIVE_WORKER_PUBLIC_INGRESS_TAG"),
        ("EYVAN_PLATFORM_CONFIG_PATH", "EYVAN_PROVIDER_METADATA_IDENTITY_ENABLED"),
        ("EYVAN_PROVIDER_METADATA_IDENTITY_TIMEOUT_S", "EYVAN_MUTUAL_TLS_MODE", "EYVAN_MUTUAL_TLS_CLIENT_ENABLED"),
        ("EYVAN_MUTUAL_TLS_TRUST_BUNDLE", "EYVAN_MUTUAL_TLS_CERTIFICATE", "EYVAN_MUTUAL_TLS_PRIVATE_KEY"),
        ("EYVAN_CREDENTIAL_ROTATION_OVERLAP_S", "EYVAN_GANG_INIT_DEADLINE_S", "EYVAN_GANG_HEARTBEAT_TIMEOUT_S"),
        ("EYVAN_GANG_INIT_FATAL", "EYVAN_HOST_REPLACEMENT_BUDGET", "EYVAN_HOST_REPLACEMENT_WINDOW_S"),
        ("EYVAN_CELL_STAGE_SOURCES", "EYVAN_CELL_STAGE_DIR"),
    )
    _ENV_FIELD_ALIASES: ClassVar[dict[str, str]] = {"EYVAN_INSECURE_PLAINTEXT_BIND": "allow_insecure_plaintext_bind"}

    @property
    def progress_stall_interval_s(self) -> float:
        return min(60.0, self.progress_stall_threshold_s)

    def mutual_tls_files(self) -> MutualTlsFiles:
        """Return this process's mutual-TLS paths, never its key material."""
        return MutualTlsFiles(
            trust_bundle=self.mutual_tls_trust_bundle,
            certificate=self.mutual_tls_certificate,
            private_key=self.mutual_tls_private_key,
        )

    def mutual_tls_server_mode(self) -> MutualTlsMode:
        """Return what this process requires of peers connecting to it."""
        return parse_mutual_tls_mode(self.mutual_tls_mode)

    def __post_init__(self) -> None:
        """Validate settings that participate in durable controller ownership."""
        if self.tracker_url is not None:
            _validate_tracker_url(self.tracker_url)
        if self.device_metrics_interval_s != 0 and not 15 <= self.device_metrics_interval_s <= 600:
            raise ValueError("device_metrics_interval_s must be 0 (disabled) or between 15 and 600 seconds")
        for name in _POSITIVE_FIELDS:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for names, msg in _NONNEG_INT_RULES:
            for name in names:
                if getattr(self, name) < 0:
                    raise ValueError(f"{name} {msg}")
        if self.capacity_race_width < 1:
            raise ValueError("capacity_race_width must be at least 1; 1 asks one zone at a time")
        for name in _FINITE_POS_FIELDS:
            val = getattr(self, name)
            if not math.isfinite(val) or val <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for names, msg in _FINITE_NONNEG_RULES:
            for name in names:
                val = getattr(self, name)
                if not math.isfinite(val) or val < 0:
                    raise ValueError(f"{name} {msg}")
        parse_mutual_tls_mode(self.mutual_tls_mode)
        if not 1 <= self.native_worker_port <= 65535:
            raise ValueError("native_worker_port must be between 1 and 65535")
        if self.cell_stage_max_bytes > self.cell_stage_budget_bytes:
            raise ValueError("cell_stage_max_bytes must not exceed cell_stage_budget_bytes")
        if self.cell_stage_eviction_policy not in {p.value for p in StageEvictionPolicy}:
            choices = ", ".join(sorted(p.value for p in StageEvictionPolicy))
            raise ValueError(f"cell_stage_eviction_policy must be one of: {choices}")
        validate_minimum_client_version(self.min_client_version)

    def cell_stage_policy(self) -> CellStagePolicy:
        """Return the validated staging bounds this deployment declared."""
        return CellStagePolicy(
            budget_bytes=self.cell_stage_budget_bytes,
            max_stage_bytes=self.cell_stage_max_bytes,
            eviction=StageEvictionPolicy(self.cell_stage_eviction_policy),
            max_attempts=self.cell_stage_max_attempts,
        )

    def gang_initialization_policy(self) -> GangInitializationPolicy:
        """Return the coordination deadlines Eyvan injects into every gang rank."""
        return GangInitializationPolicy(
            initialization_timeout_s=self.gang_init_deadline_s,
            heartbeat_timeout_s=self.gang_heartbeat_timeout_s,
            fatal=self.gang_init_fatal,
        )

    @classmethod
    def from_gcp_native_runtime_profile(cls, profile: GcpNativeRuntimeProfile) -> EyvanSettings:
        """Build local API and agent settings from one owner-only GCP runtime profile."""
        if not isinstance(profile, GcpNativeRuntimeProfile):
            raise TypeError("GCP native runtime settings require a GcpNativeRuntimeProfile")
        return replace(
            cls.from_env(),
            agent_shared_secret=profile.agent_shared_secret,
            native_worker_root_secret=profile.native_worker_root_secret,
            fleet_state_uri=os.getenv("EYVAN_FLEET_STATE_URI") or str(DEFAULT_GCP_NATIVE_FLEET_STATE_PATH),
            capacity_backend="gcp",
            execution_backend="eyvan-native",
            artifact_store_uri=profile.artifact_root_uri,
            native_worker_package=profile.native_worker_wheel_uri,
            native_worker_package_sha256=None,
            native_worker_package_generation=None,
            native_worker_artifact_root_uri=profile.artifact_root_uri,
            native_worker_public_ingress_tag=profile.native_worker_public_ingress_tag,
        )

    @property
    def tls_enabled(self) -> bool:
        """Return whether both TLS material pieces are configured."""
        return self.tls_cert_file is not None and self.tls_key_file is not None

    @classmethod
    def from_env(cls) -> EyvanSettings:
        """Load settings from ``EYVAN_*`` environment variables."""
        field_defaults = {f.name: f.default for f in fields(cls)}
        kwargs: dict[str, tp.Any] = {}
        for group in cls._ENV_SPECS:
            for env_name in group:
                raw = os.getenv(env_name)
                if raw is None:
                    continue
                fname = cls._ENV_FIELD_ALIASES.get(env_name) or env_name.removeprefix("EYVAN_").lower()
                default = field_defaults[fname]
                if fname in _PATH_ENV_FIELDS:
                    kwargs[fname] = Path(raw).expanduser() if raw else None
                elif fname in _NONEMPTY_ENV_FIELDS:
                    kwargs[fname] = raw or None
                elif isinstance(default, RepositoryBackend):
                    kwargs[fname] = _repository_backend(raw)
                elif isinstance(default, bool):
                    kwargs[fname] = raw.lower() in {"1", "true", "yes", "on"}
                elif isinstance(default, int):
                    kwargs[fname] = int(raw)
                elif isinstance(default, float):
                    kwargs[fname] = float(raw)
                elif isinstance(default, tuple):
                    kwargs[fname] = _csv(raw)
                else:
                    kwargs[fname] = raw
        return cls(**kwargs)
