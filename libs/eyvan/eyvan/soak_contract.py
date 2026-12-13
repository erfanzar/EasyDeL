# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Closed, bounded identities shared by the P8 observer and control plane."""

from __future__ import annotations

import hashlib
import json
import re
import typing as tp
from dataclasses import asdict, dataclass, fields

SAFE_EXECUTION_KINDS: tp.Final[tuple[str, ...]] = ("callable", "command", "other")
SAFE_COORDINATION_KINDS: tp.Final[tuple[str, ...]] = ("none", "batch", "dag", "group", "service", "other")
SAFE_EXECUTORS: tp.Final[tuple[str, ...]] = ("any", "native-local", "eyvan-native", "ray-jobs", "other")
_BACKENDS = "local manual gcp gcp-attach gcp-compute gcp-tpu onprem-ssh aws-ec2 azure-vm kubernetes other"
SAFE_CAPACITY_BACKENDS: tp.Final[tuple[str, ...]] = tuple(_BACKENDS.split())
SAFE_PROVIDERS: tp.Final[tuple[str, ...]] = tuple("local manual gcp onprem-ssh aws azure kubernetes other".split())
SAFE_RESOURCE_CLASSES: tp.Final[tuple[str, ...]] = ("cpu", "gpu", "tpu", "other")
SAFE_CAPACITY_CLASSES: tp.Final[tuple[str, ...]] = ("reserved", "on_demand", "spot", "other")
_FAILURES = "authorization filesystem internal invalid_response request server timeout unreachable"
SAFE_FAILURE_CATEGORIES: tp.Final[tuple[str, ...]] = tuple(_FAILURES.split())
AVAILABILITY_BUDGET_CATEGORIES: tp.Final[frozenset[str]] = frozenset({"timeout", "unreachable"})
MAX_COVERAGE_ENTRIES: tp.Final[int] = 64
MAX_EXPECTED_IDENTITIES: tp.Final[int] = 32
MAX_PARTICIPANTS: tp.Final[int] = 64
MAX_SERVER_VIOLATIONS: tp.Final[int] = 128
MAX_BUDGET_SCOPES: tp.Final[int] = 2_048
MAX_SAFE_COUNTER: tp.Final[int] = 2**63 - 1
SOAK_PROOF_METADATA_KEY: tp.Final[str] = "eyvan.soak.proof_id"
SOAK_CONFIG_METADATA_KEY: tp.Final[str] = "eyvan.soak.config_sha256"

_OPAQUE_ID = re.compile(r"sha256:[0-9a-f]{64}")
_RECORD_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:@/+\-]{0,95}")
_CAMEL_BOUNDARY = re.compile(r"(?<!^)(?=[A-Z])")
_FIELD_ENUMS: tp.Final[dict[str, tuple[str, ...]]] = {
    "execution": SAFE_EXECUTION_KINDS,
    "coordination": SAFE_COORDINATION_KINDS,
    "required_executor": SAFE_EXECUTORS,
    "executor": SAFE_EXECUTORS,
    "capacity_backend": SAFE_CAPACITY_BACKENDS,
    "provider": SAFE_PROVIDERS,
    "resource_class": SAFE_RESOURCE_CLASSES,
    "capacity_class": SAFE_CAPACITY_CLASSES,
}
_IdentityT = tp.TypeVar("_IdentityT", bound="_ClosedIdentity")


def is_opaque_id(value: object) -> bool:
    """Return whether ``value`` is one canonical 256-bit opaque identifier."""
    return isinstance(value, str) and _OPAQUE_ID.fullmatch(value) is not None


def require_opaque_id(name: str, value: object) -> str:
    """Validate and return one canonical opaque identifier."""
    if not is_opaque_id(value):
        raise ValueError(f"{name} must be a lowercase sha256 opaque identifier")
    return tp.cast(str, value)


def opaque_id(domain: str, *parts: object) -> str:
    """Return a domain-separated, fixed-width, non-echoing identifier."""
    hasher = hashlib.sha256(domain.encode("ascii", errors="strict") + b"\0")
    for part in parts:
        encoded = str(part).encode("utf-8", errors="replace")
        hasher.update(len(encoded).to_bytes(8, "big") + encoded)
    return f"sha256:{hasher.hexdigest()}"


def safe_scope_id(*parts: object) -> str:
    """Return an opaque longitudinal budget-scope identifier."""
    return opaque_id("eyvan-soak-budget-scope-v1", *parts)


def safe_period_id(period_started_at: object) -> str:
    """Return a stable period identity without exporting its source text."""
    return opaque_id("eyvan-soak-budget-period-v1", "uninitialized" if period_started_at is None else period_started_at)


def safe_subject_id(invariant: object, subject: object) -> str:
    """Return an opaque receipt subject; raw diagnostic text is discarded."""
    return opaque_id("eyvan-soak-violation-subject-v1", invariant, subject)


def safe_enum(
    value: object, allowed: tuple[str, ...], *, aliases: tp.Mapping[str, str] | None = None, missing: str = "other"
) -> str:
    """Map a runtime value to a closed enum without retaining the input."""
    raw = getattr(value, "value", value)
    if not isinstance(raw := missing if raw is None else raw, str):
        return "other"
    norm = raw.strip().lower().replace("_", "-")
    norm = aliases.get(norm, norm).replace("_", "-") if aliases is not None else norm
    return {item.replace("_", "-"): item for item in allowed}.get(norm, "other")


class _ClosedIdentity:
    """Closed-schema validation, ``classified``, ``as_dict``, and ``from_dict`` mixin."""

    __slots__ = ()

    @staticmethod
    def _nested(type_ref: object) -> type[_ClosedIdentity] | None:
        ref = globals().get(type_ref) if isinstance(type_ref, str) else type_ref
        return ref if isinstance(ref, type) and issubclass(ref, _ClosedIdentity) else None

    def __post_init__(self) -> None:
        for f in fields(tp.cast(tp.Any, self)):
            val = getattr(self, f.name)
            if (nested := self._nested(f.type)) is not None:
                if not isinstance(val, nested):
                    raise ValueError(f"execution {f.name} must be a {nested.__name__}")
            elif (allowed := _FIELD_ENUMS.get(f.name)) is not None:
                if not isinstance(val, str) or val not in allowed:
                    raise ValueError(f"{f.name} is not a supported safe identity value")
            elif f.type == "bool" and not isinstance(val, bool):
                raise ValueError(f"{f.name} must be boolean")

    @property
    def classified(self) -> bool:
        """Return whether every component resolved outside the ``other`` sentinel."""
        return all(getattr(v, "classified", v != "other") for v in map(self.__getattribute__, self.__slots__))

    def as_dict(self) -> dict[str, tp.Any]:
        """Serialize this closed identity to a plain dictionary."""
        return asdict(tp.cast(tp.Any, self))

    @classmethod
    def from_dict(cls: type[_IdentityT], value: object) -> _IdentityT:
        """Parse one closed dictionary into a validated instance."""
        fs = fields(tp.cast(tp.Any, cls))
        if not isinstance(value, dict) or set(value) != {f.name for f in fs}:
            raise ValueError(f"{_CAMEL_BOUNDARY.sub(' ', cls.__name__).lower()} has unexpected fields")
        return cls(**{f.name: n.from_dict(value[f.name]) if (n := cls._nested(f.type)) else value[f.name] for f in fs})


@dataclass(frozen=True, order=True, slots=True)
class CapabilityIdentity(_ClosedIdentity):
    """Allowlisted workload capability attached to an executed lease."""

    execution: str
    checkpointable: bool
    coordination: str
    required_executor: str


@dataclass(frozen=True, order=True, slots=True)
class BackendIdentity(_ClosedIdentity):
    """Allowlisted capacity/execution backend pair."""

    capacity_backend: str
    executor: str


@dataclass(frozen=True, order=True, slots=True)
class ProviderIdentity(_ClosedIdentity):
    """Allowlisted provider class with no project, location, URI, or label."""

    provider: str
    resource_class: str
    capacity_class: str


@dataclass(frozen=True, order=True, slots=True)
class ExecutionIdentity(_ClosedIdentity):
    """One coherent workload/backend/provider execution path."""

    capability: CapabilityIdentity
    backend: BackendIdentity
    provider: ProviderIdentity


@dataclass(frozen=True, order=True, slots=True)
class ParticipantBinding:
    """Exact raw workload/lease/cell join, retained only inside the request."""

    workload_id: str
    lease_id: str
    cell_id: str

    def __post_init__(self) -> None:
        for name in ("workload_id", "lease_id", "cell_id"):
            if not isinstance(val := getattr(self, name), str) or _RECORD_ID.fullmatch(val) is None:
                raise ValueError(f"{name} is not a safe bounded record identifier")

    def as_request_dict(self) -> dict[str, str]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: object) -> ParticipantBinding:
        if not isinstance(value, dict) or set(value) != {"workload_id", "lease_id", "cell_id"}:
            raise ValueError("participant binding has unexpected fields")
        return cls(**value)

    def opaque_id(self, proof_id: str) -> str:
        require_opaque_id("proof_id", proof_id)
        return opaque_id("eyvan-soak-participant-v1", proof_id, self.workload_id, self.lease_id, self.cell_id)


@dataclass(frozen=True, order=True, slots=True)
class ExpectedExecution:
    """Expected joint identity for one exact participant join."""

    participant: ParticipantBinding
    identity: ExecutionIdentity

    def __post_init__(self) -> None:
        if not isinstance(self.participant, ParticipantBinding):
            raise ValueError("expected execution requires a participant binding")
        if not isinstance(self.identity, ExecutionIdentity):
            raise ValueError("expected execution requires a joint identity")
        validate_expected_identity(self.identity)

    def as_receipt_dict(self, proof_id: str) -> dict[str, object]:
        return {"participant_id": self.participant.opaque_id(proof_id), **self.identity.as_dict()}


@dataclass(frozen=True, order=True, slots=True)
class ParticipantExecutionIdentity:
    """Receipt-safe participant plus its coherent observed execution identity."""

    participant_id: str
    identity: ExecutionIdentity

    def __post_init__(self) -> None:
        require_opaque_id("participant_id", self.participant_id)
        if not isinstance(self.identity, ExecutionIdentity):
            raise ValueError("participant execution requires a joint identity")

    def as_dict(self) -> dict[str, object]:
        return {"participant_id": self.participant_id, **self.identity.as_dict()}


def participant_manifest_sha256(proof_id: str, participants: tp.Iterable[ParticipantBinding]) -> str:
    """Hash the exact sorted participant set without exporting its raw IDs."""
    require_opaque_id("proof_id", proof_id)
    unique = tuple(sorted(set(participants)))
    if not unique or len(unique) > MAX_PARTICIPANTS:
        raise ValueError("participant manifest must contain a bounded non-empty exact set")
    raw = json.dumps([p.as_request_dict() for p in unique], sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(b"eyvan-soak-participant-manifest-v1\0" + proof_id.encode("ascii") + raw).hexdigest()
    return f"sha256:{digest}"


def validate_expected_identity(identity: _ClosedIdentity) -> None:
    """Reject the runtime-only ``other`` sentinel from qualification inputs."""
    if not identity.classified:
        raise ValueError("qualification expectations cannot use the 'other' identity sentinel")


_IMPORTS = frozenset({"annotations", "asdict", "dataclass", "fields", "hashlib", "json", "re", "tp"})
__all__ = tuple(
    sorted((k for k in globals() if not k.startswith("_") and k not in _IMPORTS), key=lambda k: (not k.isupper(), k))
)
