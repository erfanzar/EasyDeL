# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Durable callable-job value types shared by execution and SDK adapters."""

from __future__ import annotations

import hashlib
import re
import typing as tp
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

from eyvan.capacity.providers.colab.types import (
    COLAB_AUTH_MODES,
    COLAB_GPUS,
    COLAB_TPUS,
    ColabAccelerator,
    ColabAuthMode,
    normalize_colab_accelerator,
    validate_colab_session_name,
)

if tp.TYPE_CHECKING:
    from eyvan.artifacts import StoredCallableArtifact
    from eyvan.capacity.intent import CapacityIntent
    from eyvan.records import (
        CapacityClass,
        CrossRegionTransferPolicy,
        TpuChipRequest,
        WorkloadRecord,
        WorkloadSetup,
        WorkloadState,
    )
    from eyvan.sdk.client.easydel_setup import EasyDeLSetup

R_co = tp.TypeVar("R_co", covariant=True)

_ACCELERATOR_TYPE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_DRIVER_580_UNSUPPORTED_GPU_TOKENS = re.compile(r"(?:^|[^a-z0-9])(?:k80|m60|p4|p100|v100)(?:[^a-z0-9]|$)", re.IGNORECASE)
_RECLAIM_FROM = re.compile(r"\bfrom\s+([A-Za-z0-9._@-]+)", re.IGNORECASE)
_DEFAULT_MAX_RETRIES = 3
_CALLABLE_SIGNING_KEY_ENV = "EYVAN_CALLABLE_SIGNING_KEY"
DEFAULT_RECLAIM_GRACE_SECONDS = 600
MAX_RECLAIM_GRACE_SECONDS = 86_400
ReclaimPolicy: tp.TypeAlias = tp.Literal["requeue", "stop"]
RECLAIM_POLICIES: tuple[str, ...] = ("requeue", "stop")
_UNSET_CAPACITY_CLASS: tp.Final[tp.Any] = object()


def _records() -> tp.Any:
    from eyvan import records

    return records


def reject_remote_callable_signing_key(signing_key: bytes | None) -> None:
    if signing_key:
        raise ValueError(_records().REMOTE_CALLABLE_SIGNING_KEY_ERROR)


def reject_remote_callable_signature(signature: str | None) -> None:
    if signature is not None:
        raise ValueError(_records().REMOTE_CALLABLE_SIGNATURE_ERROR)


def reject_remote_callable_signing_environment(environment: tp.Mapping[str, str] | None) -> None:
    if environment is not None and _CALLABLE_SIGNING_KEY_ENV in environment:
        raise ValueError(_records().REMOTE_CALLABLE_SIGNING_KEY_ERROR)


@tp.runtime_checkable
class AcceleratorConfig(tp.Protocol):
    """Hardware request contract shared by ``TpuConfig``, ``GpuConfig``, ``CpuConfig``, and ``ColabConfig``."""

    type: str
    pods: int
    max_retries: int
    max_failure_retries: int
    max_preemption_retries: int
    capacity_class: CapacityClass
    secret_mounts: tp.Mapping[str, str]
    checkpointable: bool
    checkpoint_hook: str | None
    checkpoint_output_uri: str | None
    can_submit_children: bool
    dependencies: tp.Sequence[str]
    reclaim_grace_seconds: int
    reclaim_policy: ReclaimPolicy
    cross_region_transfer_policy: CrossRegionTransferPolicy | None


def normalize_cross_region_transfer_policy(
    value: CrossRegionTransferPolicy | str | None, *, label: str = "workload"
) -> CrossRegionTransferPolicy | None:
    """Validate and normalize an optional cross-region transfer policy."""

    if value is None:
        return None
    policy_cls = _records().CrossRegionTransferPolicy
    if isinstance(value, policy_cls):
        return value
    if isinstance(value, str):
        try:
            return policy_cls(value.strip().lower())
        except ValueError as error:
            valid = ", ".join(item.value for item in policy_cls)
            raise ValueError(f"{label} cross_region_transfer_policy must be one of {valid}") from error
    raise ValueError(f"{label} cross_region_transfer_policy must be a CrossRegionTransferPolicy, string, or None")


def _check_int_range(value: object, *, label: str, name: str, lo: int, hi: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < lo or value > hi:
        raise ValueError(f"{label} {name} must be an integer from {lo} through {hi}")


def _validate_accelerator_request(config: AcceleratorConfig, *, label: str, multi_worker: bool) -> str:
    accelerator_type = config.type.strip() if isinstance(config.type, str) else ""
    if not accelerator_type or not _ACCELERATOR_TYPE.fullmatch(accelerator_type):
        raise ValueError(f"{label} type must contain only letters, digits, dots, underscores, or hyphens")
    if isinstance(config.pods, bool) or not isinstance(config.pods, int) or config.pods < 1:
        raise ValueError(f"{label} pods must be a positive integer")
    if not multi_worker and config.pods != 1:
        raise ValueError(f"{label} does not support multi-worker capacity; only TPU pods may exceed 1")
    if not isinstance(config.capacity_class, _records().CapacityClass):
        raise ValueError(f"{label} capacity_class must be a CapacityClass")
    for name, hi in (
        ("max_retries", 100),
        ("max_failure_retries", 100),
        ("max_preemption_retries", 1000),
        ("reclaim_grace_seconds", MAX_RECLAIM_GRACE_SECONDS),
    ):
        _check_int_range(getattr(config, name), label=label, name=name, lo=0, hi=hi)
    deps = config.dependencies
    if isinstance(deps, (str, bytes)) or not isinstance(deps, tp.Sequence):
        raise ValueError(f"{label} dependencies must be a sequence of package requirement strings")
    if any(not isinstance(item, str) for item in deps):
        raise ValueError(f"{label} dependencies must contain only strings")
    if config.reclaim_policy not in RECLAIM_POLICIES:
        raise ValueError(f"{label} reclaim_policy must be one of {', '.join(RECLAIM_POLICIES)}")
    return accelerator_type


@dataclass(frozen=True, slots=True)
class SetupScript:
    """Per-job bash setup step from an ``https://`` URL or local file path."""

    source: str
    args: tuple[str, ...] = ()
    sha256: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.args, (str, bytes)) or not isinstance(self.args, (list, tuple)):
            raise ValueError("SetupScript args must be a list of strings")
        if any(not isinstance(argument, str) for argument in self.args):
            raise ValueError("SetupScript args must be strings")
        object.__setattr__(self, "args", tuple(self.args))

    def to_workload_setup(self) -> WorkloadSetup:
        workload_setup_cls = _records().WorkloadSetup
        source = self.source.strip() if isinstance(self.source, str) else ""
        if not source:
            raise ValueError("SetupScript needs an https:// URL or a local file path")
        if source.startswith("https://"):
            return workload_setup_cls(url=source, args=self.args, sha256=self.sha256)
        if "://" in source:
            raise ValueError("a SetupScript URL must be https://; the script runs as the job")
        try:
            text = Path(source).expanduser().read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as error:
            raise ValueError(f"cannot read setup script {source!r}: {error}") from error
        if self.sha256 is not None and hashlib.sha256(text.encode("utf-8")).hexdigest() != self.sha256:
            raise ValueError(f"setup script {source!r} does not match its sha256")
        return workload_setup_cls(script=text, args=self.args)


SetupValue: tp.TypeAlias = "SetupScript | EasyDeLSetup | WorkloadSetup | str | None"


def workload_setup(setup: SetupValue) -> WorkloadSetup | EasyDeLSetup | None:
    """Normalize a config's ``setup`` value to its wire form."""

    if setup is None:
        return None
    if isinstance(setup, SetupScript):
        return setup.to_workload_setup()
    workload_setup_cls = _records().WorkloadSetup
    from eyvan.sdk.client.easydel_setup import EasyDeLSetup

    if isinstance(setup, (workload_setup_cls, EasyDeLSetup)):
        return setup
    if isinstance(setup, str):
        stripped = setup.strip()
        if stripped.startswith("https://") and not any(ch.isspace() for ch in stripped):
            return workload_setup_cls(url=stripped)
        return workload_setup_cls(script=setup)
    raise ValueError("setup must be a bash string, an https:// URL, a SetupScript or an EasyDeLSetup")


def setup_request_of(setup: WorkloadSetup | EasyDeLSetup | None) -> WorkloadSetup | None:
    if setup is None:
        return None
    from eyvan.sdk.client.easydel_setup import EasyDeLSetup

    return setup.to_workload_setup() if isinstance(setup, EasyDeLSetup) else setup


@dataclass(frozen=True, slots=True)
class _BaseAcceleratorConfig:
    """Shared hardware request fields for ``TpuConfig``, ``GpuConfig``, and ``CpuConfig``."""

    type: str
    pods: int = 1
    max_retries: int = _DEFAULT_MAX_RETRIES
    max_failure_retries: int = 0
    max_preemption_retries: int = 10
    capacity_class: CapacityClass = _UNSET_CAPACITY_CLASS
    secret_mounts: tp.Mapping[str, str] = field(default_factory=dict)
    checkpointable: bool = False
    checkpoint_hook: str | None = None
    checkpoint_output_uri: str | None = None
    can_submit_children: bool = False
    dependencies: tuple[str, ...] = ()
    setup: SetupValue = None
    reclaim_grace_seconds: int = DEFAULT_RECLAIM_GRACE_SECONDS
    reclaim_policy: ReclaimPolicy = "requeue"
    cross_region_transfer_policy: CrossRegionTransferPolicy | None = None

    _label: tp.ClassVar[str] = "TPU"
    _multi_worker: tp.ClassVar[bool] = False
    _default_class_name: tp.ClassVar[str] = "ON_DEMAND"

    def __post_init__(self) -> None:
        if self.capacity_class is _UNSET_CAPACITY_CLASS:
            object.__setattr__(self, "capacity_class", getattr(_records().CapacityClass, self._default_class_name))
        normalized = _validate_accelerator_request(self, label=self._label, multi_worker=self._multi_worker)
        object.__setattr__(self, "type", normalized)
        object.__setattr__(self, "dependencies", tuple(self.dependencies))
        object.__setattr__(self, "setup", workload_setup(self.setup))
        object.__setattr__(
            self,
            "cross_region_transfer_policy",
            normalize_cross_region_transfer_policy(self.cross_region_transfer_policy, label=self._label),
        )

    @property
    def setup_request(self) -> WorkloadSetup | None:
        return setup_request_of(tp.cast("WorkloadSetup | EasyDeLSetup | None", self.setup))


@dataclass(frozen=True, slots=True)
class TpuConfig(_BaseAcceleratorConfig):
    """TPU shape or fleet name and purchase class requested by an Eyvan callable."""

    atomic: bool = False
    chips: int | None = None
    chips_indexes: tuple[int, ...] | None = None
    zone: str | None = field(default=None, kw_only=True)
    capacity_class_explicit: bool = field(default=True, init=False, repr=False, compare=False)

    _label: tp.ClassVar[str] = "TPU"
    _multi_worker: tp.ClassVar[bool] = True
    _default_class_name: tp.ClassVar[str] = "SPOT"

    def __post_init__(self) -> None:
        if self.capacity_class is _UNSET_CAPACITY_CLASS:
            object.__setattr__(self, "capacity_class", _records().CapacityClass.SPOT)
            object.__setattr__(self, "capacity_class_explicit", False)
        _BaseAcceleratorConfig.__post_init__(self)
        if self.zone is not None:
            if not isinstance(self.zone, str) or not self.zone.strip():
                raise ValueError("TPU zone must be a non-empty string")
            object.__setattr__(self, "zone", self.zone.strip())
        self._validate_chips()

    def for_target(self, accelerator_type: str, capacity_class: CapacityClass) -> TpuConfig:
        """Bind a named target without relaxing any explicit placement constraint."""
        if self.capacity_class_explicit and self.capacity_class != capacity_class:
            raise ValueError(f"TPU {self.type!r} does not match the requested capacity_class")
        return replace(self, type=accelerator_type, capacity_class=capacity_class)

    def _validate_chips(self) -> None:
        indexes = self.chips_indexes
        if indexes is not None:
            if isinstance(indexes, (str, bytes)) or not isinstance(indexes, (list, tuple)):
                raise ValueError("TPU chips_indexes must be a list of chip indexes")
            if not indexes:
                raise ValueError("TPU chips_indexes must name at least one chip")
            if any(isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in indexes):
                raise ValueError("TPU chips_indexes must be non-negative integers")
            if len(set(indexes)) != len(indexes):
                raise ValueError("TPU chips_indexes must not repeat a chip")
            indexes = tuple(sorted(indexes))
            object.__setattr__(self, "chips_indexes", indexes)
            if self.chips is None:
                object.__setattr__(self, "chips", len(indexes))
        if self.chips is None:
            return
        if isinstance(self.chips, bool) or not isinstance(self.chips, int) or self.chips < 1:
            raise ValueError("TPU chips must be a positive integer")
        if indexes is not None and len(indexes) != self.chips:
            raise ValueError("TPU chips must equal len(chips_indexes) when both are given")
        if self.zone is not None:
            raise ValueError("TPU chips and chips_indexes cannot be combined with zone; request a full slice instead")
        if self.pods != 1:
            raise ValueError("TPU chips runs on one host of one slice; it cannot be combined with pods > 1")
        if self.atomic:
            raise ValueError("TPU chips already runs on one host; atomic=True does not apply")

    @property
    def chip_request(self) -> TpuChipRequest | None:
        return None if self.chips is None else _records().TpuChipRequest(count=self.chips, indexes=self.chips_indexes)


def is_driver_580_unsupported_gpu(accelerator_type: str) -> bool:
    """Return ``True`` for legacy Kepler/Maxwell/Pascal/Volta GPUs unsupported by NVIDIA driver 580."""

    return bool(_DRIVER_580_UNSUPPORTED_GPU_TOKENS.search(accelerator_type.strip()))


@dataclass(frozen=True, slots=True)
class GpuConfig(_BaseAcceleratorConfig):
    """GPU shape and purchase class requested by an Eyvan callable."""

    vm_image: str | None = None
    _label: tp.ClassVar[str] = "GPU"

    def __post_init__(self) -> None:
        _BaseAcceleratorConfig.__post_init__(self)
        if self.vm_image is not None:
            if not isinstance(self.vm_image, str):
                raise ValueError("GPU vm_image must be a non-empty string")
            normalized = self.vm_image.strip()
            if not normalized or any(ch in normalized for ch in ("\x00", "\n", "\r")):
                raise ValueError("GPU vm_image must be a single-line non-empty string without NUL bytes")
            object.__setattr__(self, "vm_image", normalized)


@dataclass(frozen=True, slots=True)
class CpuConfig(_BaseAcceleratorConfig):
    """CPU shape and purchase class requested by an Eyvan callable."""

    type: str = "cpu"
    _label: tp.ClassVar[str] = "CPU"


@dataclass(frozen=True, slots=True)
class ColabConfig(_BaseAcceleratorConfig):
    """Google Colab runtime request executed via ``google-colab-cli``."""

    type: str = ColabAccelerator.T4
    auth: ColabAuthMode = "oauth2"
    reuse_session: str | None = None
    teardown_on_exit: bool | None = None
    match_python_version: bool = True
    gcp_auth: bool = False
    colab_bin: str | None = None
    state_dir: str | None = None
    poll_interval_s: float = 1.0
    stream_logs: bool = False
    retry_backoff_s: float = 1.0

    _label: tp.ClassVar[str] = "Colab"
    _multi_worker: tp.ClassVar[bool] = False
    _default_class_name: tp.ClassVar[str] = "SPOT"

    def __post_init__(self) -> None:
        _BaseAcceleratorConfig.__post_init__(self)
        canonical, _ = normalize_colab_accelerator(self.type)
        object.__setattr__(self, "type", canonical)
        if self.auth not in COLAB_AUTH_MODES:
            raise ValueError(f"Colab auth must be one of {', '.join(COLAB_AUTH_MODES)}")
        if self.reuse_session is not None:
            if not isinstance(self.reuse_session, str):
                raise ValueError("Colab reuse_session must be a session name string")
            object.__setattr__(self, "reuse_session", validate_colab_session_name(self.reuse_session.strip()))
        if self.teardown_on_exit is None:
            object.__setattr__(self, "teardown_on_exit", self.reuse_session is None)
        elif not isinstance(self.teardown_on_exit, bool):
            raise ValueError("Colab teardown_on_exit must be a boolean or None")
        if not isinstance(self.match_python_version, bool):
            raise ValueError("Colab match_python_version must be a boolean")
        if not isinstance(self.gcp_auth, bool):
            raise ValueError("Colab gcp_auth must be a boolean")
        if self.colab_bin is not None:
            if not isinstance(self.colab_bin, str) or not self.colab_bin.strip():
                raise ValueError("Colab colab_bin must be a non-empty string when set")
            object.__setattr__(self, "colab_bin", self.colab_bin.strip())
        if self.state_dir is not None:
            if not isinstance(self.state_dir, (str, Path)) or not str(self.state_dir).strip():
                raise ValueError("Colab state_dir must be a non-empty path when set")
            object.__setattr__(self, "state_dir", str(self.state_dir).strip())
        if (
            isinstance(self.poll_interval_s, bool)
            or not isinstance(self.poll_interval_s, (int, float))
            or self.poll_interval_s <= 0
        ):
            raise ValueError("Colab poll_interval_s must be a positive number")
        if not isinstance(self.stream_logs, bool):
            raise ValueError("Colab stream_logs must be a boolean")
        if (
            isinstance(self.retry_backoff_s, bool)
            or not isinstance(self.retry_backoff_s, (int, float))
            or self.retry_backoff_s < 0
        ):
            raise ValueError("Colab retry_backoff_s must be a non-negative number")


@dataclass(frozen=True, slots=True)
class CallableSubmission:
    """Durable callable intent passed from the decorator to an SDK adapter."""

    invocation_id: str
    fleet: str
    org_id: str
    project_id: str
    callable_name: str
    tpu: AcceleratorConfig
    artifact: StoredCallableArtifact
    result_uri: str
    workspace_uri: str | None = None
    workspace_sha256: str | None = None
    workspace_signature: str | None = None
    capacity: CapacityIntent | None = None
    capacity_fingerprint: str | None = None


@dataclass(frozen=True, slots=True)
class JobCompletion:
    """Terminal state returned by an Eyvan job backend."""

    state: WorkloadState
    succeeded: bool
    message: str | None = None


JobProgressWaiter: tp.TypeAlias = tp.Callable[[str, float | None], JobCompletion]


class JobBackend(tp.Protocol):
    """Operations an SDK adapter supplies to a durable ``EyvanJob``."""

    def wait(self, job_id: str, timeout: float | None = None) -> JobCompletion: ...
    def status(self, job_id: str) -> WorkloadState: ...
    def logs(self, job_id: str) -> str: ...
    def cancel(self, job_id: str) -> WorkloadRecord: ...


class EyvanJobError(RuntimeError):
    """Raised when a durable callable job does not succeed."""

    def __init__(self, job_id: str, completion: JobCompletion):
        detail = f": {completion.message}" if completion.message else ""
        super().__init__(f"Eyvan job {job_id!r} finished in state {completion.state!r}{detail}")
        self.job_id = job_id
        self.completion = completion


def placement_error_labels(config: AcceleratorConfig | None) -> tuple[str, str]:
    if isinstance(config, ColabConfig):
        return "Colab", "ColabConfig"
    if isinstance(config, CpuConfig):
        return "CPU", "CpuConfig"
    if isinstance(config, GpuConfig):
        return "GPU", "GpuConfig"
    return "TPU", "TpuConfig"


class EyvanPlacementError(RuntimeError):
    """Raised when no enabled capacity pool can satisfy a callable's hardware request."""

    def __init__(
        self,
        *,
        requested_accelerator_type: str,
        available_accelerator_types: tp.Iterable[str],
        fleet: str | None = None,
        scope: str | None = None,
        fleets_providing_requested_type: tp.Iterable[str] = (),
        available_fleets: tp.Iterable[str] = (),
        accelerator_label: str = "TPU",
        config_name: str = "TpuConfig",
    ) -> None:
        from eyvan.domain.accelerators import sort_accelerator_types

        self.fleet = fleet
        self.scope = scope
        self.requested_accelerator_type = requested_accelerator_type
        self.available_accelerator_types = sort_accelerator_types(available_accelerator_types)
        self.fleets_providing_requested_type = tuple(sorted(set(fleets_providing_requested_type)))
        self.available_fleets = tuple(sorted(set(available_fleets)))
        self.accelerator_label = accelerator_label
        self.config_name = config_name
        location = (
            f"in selected fleet {fleet!r}"
            if fleet is not None
            else ("in any enabled fleet" if scope is None else f"in any enabled fleet for {scope}")
        )
        parts = [f"Eyvan cannot run {accelerator_label} {requested_accelerator_type!r} {location}."]
        if self.available_accelerator_types:
            parts.append(
                f"Compatible {accelerator_label} types for this request: {', '.join(self.available_accelerator_types)}."
            )
            parts.append(f"Change {config_name}(type=...) to one of those.")
        elif fleet is not None:
            parts.append(f"That fleet has no compatible enabled {accelerator_label} pools for this request.")
        else:
            parts.append(f"No enabled fleet exposes a compatible {accelerator_label} pool for this request.")
        if self.fleets_providing_requested_type:
            parts.append(
                f"Fleets providing {requested_accelerator_type!r}: {', '.join(self.fleets_providing_requested_type)}."
            )
        elif self.available_fleets:
            parts.append(f"No fleet provides it. Fleets in this project: {', '.join(self.available_fleets)}.")
        parts.append(
            "Select a fleet with `eyvan use FLEET`, list them with `eyvan capacity fleets`, "
            "or apply one with `eyvan up CONFIG`."
        )
        super().__init__(" ".join(parts))


def with_reclaim_options(
    config: AcceleratorConfig,
    *,
    reclaim_grace_seconds: int | None = None,
    reclaim_policy: ReclaimPolicy | None = None,
    cross_region_transfer_policy: CrossRegionTransferPolicy | None = None,
) -> AcceleratorConfig:
    """Return ``config`` with updated reclaim/locality overrides while preserving implicit capacity class."""

    updates = {
        k: v
        for k, v in (
            ("reclaim_grace_seconds", reclaim_grace_seconds),
            ("reclaim_policy", reclaim_policy),
            ("cross_region_transfer_policy", cross_region_transfer_policy),
        )
        if v is not None
    }
    if not updates:
        return config
    if isinstance(config, _BaseAcceleratorConfig):
        if isinstance(config, TpuConfig) and not config.capacity_class_explicit:
            updates["capacity_class"] = _UNSET_CAPACITY_CLASS
        return replace(config, **updates)
    raise TypeError("reclaim overrides require a TpuConfig, GpuConfig, CpuConfig, or ColabConfig instance")


def _parse_deadline(value: object) -> datetime | None:
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            value = datetime.fromisoformat(f"{text[:-1]}+00:00" if text.endswith("Z") else text)
        except ValueError:
            return None
    if isinstance(value, datetime):
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    return None


def format_countdown(seconds: float) -> str:
    """Format a remaining grace duration cleanly (e.g. ``9m 42s`` or ``45s``)."""

    hours, rem = divmod(max(0, round(seconds)), 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s" if secs else f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s" if secs else f"{minutes}m"
    return f"{secs}s"


def format_reclaim_status(workload: object, *, now: datetime | None = None) -> str | None:
    """Return a user-facing reclaim status line for ``workload``, or ``None`` when not reclaiming."""

    ws = _records().WorkloadState
    state = getattr(workload, "state", None)
    if state in {ws.SUCCEEDED, ws.FAILED, ws.CANCELLED}:
        return None
    deadline = _parse_deadline(getattr(workload, "reclaim_deadline_at", None))
    requested_by = getattr(workload, "reclaim_requested_by", None)
    policy = getattr(workload, "reclaim_policy", None) or getattr(
        getattr(workload, "spec", None), "reclaim_policy", None
    )
    raw_reason = getattr(workload, "scheduling_reason", None)
    reason_text = raw_reason.strip() if isinstance(raw_reason, str) else ""

    current = now if now is not None else datetime.now(UTC)
    current = current.replace(tzinfo=UTC) if current.tzinfo is None else current
    remaining = format_countdown((deadline - current).total_seconds()) if deadline is not None else None

    if state is ws.CHECKPOINTING or (requested_by and state in {ws.RUNNING, ws.DISPATCHING, ws.LEASED}):
        by_part = f" (requested by {requested_by})" if isinstance(requested_by, str) and requested_by.strip() else ""
        policy_part = {
            "requeue": " - will requeue automatically",
            "stop": " - will stop after checkpoint",
        }.get(policy, "")
        if remaining is not None:
            return f"Reclaiming borrowed capacity{by_part} - checkpoint deadline in {remaining}{policy_part}"
        if by_part or "reclaim" in reason_text.lower():
            return f"Reclaiming borrowed capacity{by_part} - checkpointing before releasing capacity{policy_part}"
        return None

    if state in {ws.PENDING, ws.ADMITTED} and (deadline is not None or "reclaim" in reason_text.lower()):
        from_match = _RECLAIM_FROM.search(reason_text)
        from_part = f" from {from_match.group(1)}" if from_match else ""
        if remaining is not None:
            return f"Reclaiming borrowed capacity{from_part} - checkpoint deadline in {remaining}"
        if reason_text.lower().startswith("reclaiming"):
            return reason_text
        return f"Reclaiming borrowed capacity - {reason_text}" if reason_text else "Reclaiming borrowed capacity"
    return None


@dataclass(frozen=True, slots=True)
class EyvanJob(tp.Generic[R_co]):
    """Durable handle returned by an Eyvan callable submission."""

    id: str
    result_uri: str
    backend: JobBackend = field(repr=False, compare=False)
    result_reader: tp.Callable[[str], R_co] = field(repr=False, compare=False)
    progress_waiter: JobProgressWaiter | None = field(default=None, repr=False, compare=False)

    def wait(self, timeout: float | None = None, *, progress: bool = False) -> JobCompletion:
        if progress and self.progress_waiter is not None:
            return self.progress_waiter(self.id, timeout)
        reclaim_wait = getattr(self.backend, "wait_with_reclaim_updates", None)
        if callable(reclaim_wait):
            return tp.cast(JobCompletion, reclaim_wait(self.id, timeout))
        return self.backend.wait(self.id, timeout)

    def status(self) -> WorkloadState:
        return self.backend.status(self.id)

    def logs(self) -> str:
        return self.backend.logs(self.id)

    def cancel(self) -> WorkloadRecord:
        return self.backend.cancel(self.id)

    def result(self, timeout: float | None = None) -> R_co:
        completion = self.wait(timeout, progress=True)
        if not completion.succeeded:
            raise EyvanJobError(self.id, completion)
        return self.result_reader(self.result_uri)


class CallableSubmitter(tp.Protocol[R_co]):
    """SDK integration boundary for native callable workloads."""

    def submit_callable(self, request: CallableSubmission) -> EyvanJob[R_co]: ...


__all__ = (
    "COLAB_GPUS",
    "COLAB_TPUS",
    "DEFAULT_RECLAIM_GRACE_SECONDS",
    "AcceleratorConfig",
    "CallableSubmission",
    "CallableSubmitter",
    "ColabAccelerator",
    "ColabAuthMode",
    "ColabConfig",
    "CpuConfig",
    "EyvanJob",
    "EyvanJobError",
    "EyvanPlacementError",
    "GpuConfig",
    "JobBackend",
    "JobCompletion",
    "JobProgressWaiter",
    "ReclaimPolicy",
    "TpuConfig",
    "format_countdown",
    "format_reclaim_status",
    "is_driver_580_unsupported_gpu",
    "reject_remote_callable_signature",
    "reject_remote_callable_signing_environment",
    "reject_remote_callable_signing_key",
    "with_reclaim_options",
)
