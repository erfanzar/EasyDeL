# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Durable single-machine JSON repository for the local Eyvan control plane."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import stat
import tempfile
import time
import typing as tp
from contextlib import asynccontextmanager
from dataclasses import dataclass
from operator import attrgetter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model, model_validator

from eyvan import records as rec
from eyvan._internal.json_types import JsonObject, is_json_object
from eyvan.server.local.profile import DEFAULT_LOCAL_CONTROL_PLANE_PATH
from eyvan.server.persistence.base import ensure_private_dir
from eyvan.server.persistence.state import ControlPlaneState, StateRepository, StateSession
from eyvan.server.service.federation import BudgetGrantRecord, PlanePeerRecord, QuotaGrantRecord

LOCAL_CONTROL_PLANE_SCHEMA: Literal["eyvan.control-plane"] = "eyvan.control-plane"
LOCAL_CONTROL_PLANE_SCHEMA_VERSION = 2
LOCAL_CONTROL_PLANE_TOPOLOGY_SCHEMA_VERSION = 3
LOCAL_CONTROL_PLANE_V4_SCHEMA_VERSION = 4
LOCAL_CONTROL_PLANE_SERVICE_OPS_SCHEMA_VERSION = 5
LOCAL_CONTROL_PLANE_WEBHOOK_SCHEMA_VERSION = 6
LOCAL_CONTROL_PLANE_TEAM_SCHEMA_VERSION = 7
LOCAL_CONTROL_PLANE_REQUESTS_SCHEMA_VERSION = 8
LOCAL_CONTROL_PLANE_ASSISTANT_SCHEMA_VERSION = 9
LOCAL_CONTROL_PLANE_CONVERSATIONS_SCHEMA_VERSION = 10
LOCAL_CONTROL_PLANE_RESEARCH_SCHEMA_VERSION = 11
LOCAL_CONTROL_PLANE_WORKFLOWS_SCHEMA_VERSION = 12
LOCAL_CONTROL_PLANE_INFERENCE_SCHEMA_VERSION = 13
LOCAL_CONTROL_PLANE_WATCH_SCHEMA_VERSION = 14
LOCAL_CONTROL_PLANE_LOCAL_GRANT_SCHEMA_VERSION = 15
LOCAL_CONTROL_PLANE_RESERVATION_SCHEMA_VERSION = 16
LOCAL_CONTROL_PLANE_READABLE_SCHEMA_VERSIONS = tuple(range(1, LOCAL_CONTROL_PLANE_RESERVATION_SCHEMA_VERSION + 1))
LOCAL_CONTROL_PLANE_V1_BACKUP_SUFFIX = ".v1.bak"
LOCAL_CONTROL_PLANE_MAX_BYTES = 64 * 1024 * 1024
_MAX_INT_DIGITS = 128
_MAX_INT_BOUND = 10**_MAX_INT_DIGITS
_MAX_JSON_DEPTH = 100
LOCAL_CONTROL_PLANE_LEASE_TIMEOUT_S = 30.0
LOCAL_CONTROL_PLANE_LEASE_POLL_INTERVAL_S = 0.1


class LocalControlPlaneError(RuntimeError):
    """Base error raised by the owner-only local control-plane store."""


class LocalControlPlaneSchemaError(LocalControlPlaneError):
    """The local state document is malformed, foreign, or unsupported."""


class LocalControlPlaneAmbiguousCommitError(LocalControlPlaneError):
    """A state pathname was replaced but its directory entry could not be confirmed durable."""


class LocalControlPlaneInUseError(LocalControlPlaneError):
    """Another local Eyvan server already owns the configured state file."""


class LocalProgressReportDocument(BaseModel):
    """One workload/rank identity and its latest durable progress report."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, defer_build=True)
    workload_id: str = Field(min_length=1, max_length=96)
    report: rec.UserProgressReport


@dataclass(frozen=True, slots=True)
class _CollectionSpec:
    name: str
    version: int
    item_type: tp.Any
    state_key: tp.Callable[[tp.Any], tp.Any]
    unique_checks: tuple[tuple[tp.Callable[[tp.Any], tp.Any], str], ...]
    refusal_label: str = ""
    nested_progress: bool = False


def _by_quota_key(r: tp.Any) -> tuple[str, str, str]:
    return (r.org_id, r.project_id or "", r.principal_id or "")


def _as_key(key: str | tuple[str, ...] | tp.Callable[[tp.Any], tp.Any]) -> tp.Callable[[tp.Any], tp.Any]:
    return key if callable(key) else (attrgetter(*key) if isinstance(key, tuple) else attrgetter(key))


def _spec(
    name: str,
    version: int,
    item_type: tp.Any,
    key: str | tuple[str, ...] | tp.Callable[[tp.Any], tp.Any] = "id",
    unique: str = "IDs",
    *,
    label: str | None = None,
    extra: tuple[tuple[str | tuple[str, ...], str], ...] = (),
    refusal: str = "",
    nested: bool = False,
) -> _CollectionSpec:
    noun = label or name.replace("_", " ")
    primary = _as_key(key)
    checks = (
        (primary, f"local control-plane {noun} must have unique {unique}"),
        *((_as_key(k), f"local control-plane {noun} must have unique {desc}") for k, desc in extra),
    )
    return _CollectionSpec(name, version, item_type, primary, checks, refusal or noun, nested)


_TEAM_REF = "team users, invites and API tokens"
_SVC_REF = "durable service health and decisions"
_INF_REF = "managed inference deployments"
_INF_EXTRA: tuple[tuple[str | tuple[str, ...], str], ...] = (
    (("org_id", "project_id", "slug"), "org/project/slug identities"),
    ("coordinator_workload_id", "coordinator workload IDs"),
    ("api_key_sha256", "API key digests"),
)

_COLLECTION_SPECS: tp.Final[tuple[_CollectionSpec, ...]] = (
    _spec("workloads", 1, rec.WorkloadRecord),
    _spec("cells", 1, rec.CellRecord),
    _spec("capacity_pools", 1, rec.CapacityPoolRecord),
    _spec("leases", 1, rec.LeaseRecord),
    _spec("policies", 1, rec.PolicyRecord, ("org_id", "project_id"), "organization/project scopes"),
    _spec("quotas", 1, rec.QuotaRecord, _by_quota_key, "hierarchical scopes"),
    _spec("budgets", 1, rec.BudgetRecord, ("org_id", "project_id"), "organization/project scopes"),
    _spec("role_grants", 1, rec.RoleGrantRecord, "key", "subject/role/scope keys"),
    _spec("organizations", 1, rec.OrganizationRecord),
    _spec("projects", 1, rec.ProjectRecord, "key", "organization/project scopes"),
    _spec("idempotency", 1, rec.IdempotencyRecord, ("scope", "operation", "key"), "scopes", label="idempotency records"),
    _spec("outbox", 1, rec.OutboxRecord, label="outbox records"),
    _spec(
        "progress_reports",
        2,
        LocalProgressReportDocument,
        lambda r: (r.workload_id, r.report.rank),
        "workload/rank identities",
        nested=True,
    ),
    _spec("plane_peers", 2, PlanePeerRecord, "plane_id", "plane IDs"),
    _spec("budget_grants", 2, BudgetGrantRecord),
    _spec("quota_grants", 2, QuotaGrantRecord),
    _spec(
        "managed_artifacts",
        2,
        rec.ManagedArtifactRecord,
        ("org_id", "project_id", "uri"),
        "organization/project/URI identities",
    ),
    _spec(
        "artifact_references",
        2,
        rec.ArtifactReferenceRecord,
        ("org_id", "project_id", "uri", "workload_id"),
        "organization/project/URI/workload identities",
    ),
    _spec(
        "workload_topologies",
        3,
        rec.WorkloadAttemptTopology,
        ("workload_id", "attempt"),
        "workload/attempt identities",
        label="attempt topologies",
        refusal="frozen attempt topologies",
    ),
    _spec(
        "cell_stages",
        4,
        rec.CellStageRecord,
        ("cell_id", "asset"),
        "cell/asset identities",
        refusal="managed cell stages",
    ),
    _spec(
        "credential_rotations",
        4,
        rec.CredentialRotationRecord,
        ("credential", "generation"),
        "credential/generation keys",
    ),
    _spec(
        "expansion_admissions",
        4,
        rec.ExpansionAdmissionRecord,
        "workload_id",
        "workload identities",
        refusal="expansion admission ledgers",
    ),
    _spec(
        "service_replica_health",
        5,
        rec.ServiceReplicaHealthRecord,
        "key",
        "service/replica identities",
        label="service health rows",
        refusal=_SVC_REF,
    ),
    _spec("service_decisions", 5, rec.ServiceDecisionRecord, "key", "service/sequence identities", refusal=_SVC_REF),
    _spec("webhooks", 6, rec.WebhookRecord),
    _spec("users", 7, rec.UserRecord, "subject", "subjects", extra=(("email", "emails"),), refusal=_TEAM_REF),
    _spec("invites", 7, rec.InviteRecord, refusal=_TEAM_REF),
    _spec(
        "api_tokens",
        7,
        rec.ApiTokenRecord,
        label="API tokens",
        extra=(("token_hash", "token hashes"),),
        refusal=_TEAM_REF,
    ),
    _spec("team_requests", 8, rec.TeamRequestRecord),
    _spec("assistant_providers", 9, rec.AssistantProviderRecord),
    _spec("assistant_conversations", 10, rec.AssistantConversationRecord),
    _spec("research_plans", 11, rec.ResearchPlanRecord),
    _spec("workflows", 12, rec.WorkflowRecord),
    _spec(
        "workflow_revisions", 12, rec.WorkflowRevisionRecord, "key", "workflow/version identities", refusal="workflows"
    ),
    _spec(
        "workflow_launches", 12, rec.WorkflowLaunchRecord, extra=(("workload_id", "workload IDs"),), refusal="workflows"
    ),
    _spec("inference_deployments", 13, rec.InferenceDeploymentRecord, extra=_INF_EXTRA, refusal=_INF_REF),
    _spec("inference_replicas", 13, rec.InferenceReplicaRecord, "replica_id", "replica IDs", refusal=_INF_REF),
    _spec("inference_decisions", 13, rec.InferenceDecisionRecord, "key", "deployment/sequence keys", refusal=_INF_REF),
    _spec("workload_watches", 14, rec.WorkloadWatchRecord),
    _spec("alert_acks", 14, rec.AlertAcknowledgmentRecord),
    _spec("local_grants", 15, rec.LocalGrantRecord),
    _spec("cell_reservations", 16, rec.CellReservationRecord),
)

_SPECS_UP_TO: tp.Final[dict[int, tuple[_CollectionSpec, ...]]] = {
    v: tuple(s for s in _COLLECTION_SPECS if s.version <= v) for v in LOCAL_CONTROL_PLANE_READABLE_SCHEMA_VERSIONS
}
_SPECS_ABOVE: tp.Final[dict[int, tuple[_CollectionSpec, ...]]] = {
    v: tuple(s for s in _COLLECTION_SPECS if s.version > v) for v in LOCAL_CONTROL_PLANE_READABLE_SCHEMA_VERSIONS
}


class _LocalControlPlaneDocumentBase(BaseModel):
    """Schema-table-driven base for all versioned local control-plane JSON documents."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, populate_by_name=True, defer_build=True)
    _schema_version: tp.ClassVar[int] = 1

    document_schema: Literal["eyvan.control-plane"] = Field(
        default=LOCAL_CONTROL_PLANE_SCHEMA, alias="schema", serialization_alias="schema"
    )
    version: int
    revision: int = Field(default=0, ge=0)
    events: tuple[rec.AuditEvent, ...] = ()
    next_event_sequence: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _validate_document(self) -> _LocalControlPlaneDocumentBase:
        for spec in _SPECS_UP_TO[self._schema_version]:
            items: tuple[tp.Any, ...] = getattr(self, spec.name)
            if len(items) > 1:
                for key_fn, message in spec.unique_checks:
                    if len({key_fn(r) for r in items}) != len(items):
                        raise ValueError(message)
        if len({e.id for e in self.events}) != len(self.events):
            raise ValueError("local control-plane audit events must have unique IDs")
        seqs = [e.sequence for e in self.events]
        if any(s < 1 for s in seqs):
            raise ValueError("local control-plane audit event sequences must be positive")
        if seqs != sorted(seqs) or len(set(seqs)) != len(seqs):
            raise ValueError("local control-plane audit event sequences must be strictly increasing")
        if self.next_event_sequence <= (seqs[-1] if seqs else 0):
            raise ValueError("local control-plane next_event_sequence must exceed the final audit event")
        return self

    @classmethod
    def from_state(cls, state: ControlPlaneState) -> tp.Self:
        """Encode one in-process snapshot in deterministic identity order."""

        for spec in _SPECS_ABOVE[cls._schema_version]:
            if getattr(state, spec.name):
                raise ValueError(f"{spec.refusal_label} require the v{spec.version} local control-plane document")
        data: dict[str, tp.Any] = {
            "revision": state.revision,
            "events": tuple(sorted(state.events, key=attrgetter("sequence"))),
            "next_event_sequence": state.next_event_sequence,
        }
        for spec in _SPECS_UP_TO[cls._schema_version]:
            if spec.nested_progress:
                data[spec.name] = tuple(
                    sorted(
                        (
                            LocalProgressReportDocument(workload_id=wid, report=rpt)
                            for wid, reports in state.progress_reports.items()
                            for rpt in reports.values()
                        ),
                        key=spec.state_key,
                    )
                )
            else:
                coll: dict[tp.Any, tp.Any] = getattr(state, spec.name)
                data[spec.name] = tuple(coll[k] for k in sorted(coll))
        return cls(**data)

    def to_state(self) -> ControlPlaneState:
        """Restore the typed mutable state used by transactional sessions."""

        kwargs: dict[str, tp.Any] = {
            "revision": self.revision,
            "events": list(self.events),
            "next_event_sequence": self.next_event_sequence,
        }
        for spec in _SPECS_UP_TO[self._schema_version]:
            items: tuple[tp.Any, ...] = getattr(self, spec.name)
            if spec.nested_progress:
                progress: dict[str, dict[int, rec.UserProgressReport]] = {}
                for item in items:
                    progress.setdefault(item.workload_id, {})[item.report.rank] = item.report
                kwargs[spec.name] = progress
            else:
                kwargs[spec.name] = {spec.state_key(r): r for r in items}
        return ControlPlaneState(**kwargs)


def _build_version_models() -> dict[int, type[_LocalControlPlaneDocumentBase]]:
    models: dict[int, type[_LocalControlPlaneDocumentBase]] = {}

    def _mk(
        name: str, v: int, base: type[_LocalControlPlaneDocumentBase], *, inc_v1: bool = False
    ) -> type[_LocalControlPlaneDocumentBase]:
        fields: dict[str, tp.Any] = {"version": (tp.cast(tp.Any, Literal)[v], v)}
        for s in _COLLECTION_SPECS:
            if s.version == v or (inc_v1 and s.version == 1):
                fields[s.name] = (tp.cast(tp.Any, tuple)[s.item_type, ...], ())
        cls = create_model(name, __base__=base, __module__=__name__, **fields)
        cls._schema_version = v
        globals()[name] = cls
        models[v] = cls
        return cls

    _mk("_LocalControlPlaneV1Document", 1, _LocalControlPlaneDocumentBase)
    prev = _mk("LocalControlPlaneDocument", 2, _LocalControlPlaneDocumentBase, inc_v1=True)
    for ver in LOCAL_CONTROL_PLANE_READABLE_SCHEMA_VERSIONS[2:]:
        prev = _mk(f"LocalControlPlaneV{ver}Document", ver, prev)
    return models


_DOCUMENT_MODELS: tp.Final[dict[int, type[_LocalControlPlaneDocumentBase]]] = _build_version_models()


def local_control_plane_document(state: ControlPlaneState) -> _LocalControlPlaneDocumentBase:
    """Return the lowest document version that can carry one whole state."""

    version = LOCAL_CONTROL_PLANE_SCHEMA_VERSION
    for spec in _COLLECTION_SPECS:
        if spec.version > version and getattr(state, spec.name):
            version = spec.version
    return _DOCUMENT_MODELS[version].from_state(state)


_LocalFileIdentity: tp.TypeAlias = tuple[int, int, int, int, int]


class _LocalFileSnapshot(tp.NamedTuple):
    payload: bytes
    identity: _LocalFileIdentity


class LocalControlPlaneStore:
    """Read and atomically replace one owner-only local JSON control-plane document."""

    def __init__(self, path: Path | str = DEFAULT_LOCAL_CONTROL_PLANE_PATH):
        self.path = Path(path).expanduser()
        self._commit_status_ambiguous = False
        self._own_identity: _LocalFileIdentity | None = None

    @property
    def v1_backup_path(self) -> Path:
        return self.path.with_name(self.path.name + LOCAL_CONTROL_PLANE_V1_BACKUP_SUFFIX)

    @property
    def commit_status_ambiguous(self) -> bool:
        return self._commit_status_ambiguous

    def load(self) -> ControlPlaneState:
        """Load persisted local state, returning an empty state before first use."""

        self._own_identity = None
        if self._existing_metadata() is None:
            state = ControlPlaneState()
        else:
            document, snapshot = self._read_document()
            state = document.to_state()
            if document.version != 1:
                self._own_identity = snapshot.identity
        self._commit_status_ambiguous = False
        return state

    def save(self, state: ControlPlaneState) -> None:
        """Durably write local JSON, preserving exact v1 bytes before the first upgrade write."""

        self._raise_if_ambiguous_commit()
        temporary_path: Path | None = None
        replaced = False
        own_identity, self._own_identity = self._own_identity, None
        try:
            ensure_private_dir(self.path.parent)
            existing_doc: _LocalControlPlaneDocumentBase | None = None
            existing_snap: _LocalFileSnapshot | None = None
            existing_meta = self._existing_metadata()
            if existing_meta is not None and (own_identity is None or self._meta_id(existing_meta) != own_identity):
                existing_doc, existing_snap = self._read_document()

            document = local_control_plane_document(state).model_dump(mode="json", by_alias=True)
            self._validate_json_depth(document, validate_integers=True)
            if not is_json_object(document):
                raise LocalControlPlaneError("local Eyvan control-plane state did not serialize to a JSON object")
            temporary_path = self._write_owner_only_json_temporary(document, prefix=f".{self.path.name}.")

            if existing_doc is not None and existing_doc.version == 1:
                assert existing_snap is not None
                self._ensure_v1_backup(existing_snap.payload)
                self._revalidate_current_v1(existing_snap)

            os.replace(temporary_path, self.path)
            replaced, temporary_path = True, None
            self._fsync_parent()
        except Exception as exc:
            if replaced:
                self._commit_status_ambiguous = True
                raise LocalControlPlaneAmbiguousCommitError(
                    f"local Eyvan control-plane state {self.path} was replaced, but its directory fsync failed; "
                    "commit durability is unknown and this store must be reloaded before another save"
                ) from exc
            if isinstance(exc, LocalControlPlaneError):
                raise
            if isinstance(exc, OSError):
                raise LocalControlPlaneError(
                    f"could not persist local Eyvan control-plane state {self.path}: {exc}"
                ) from exc
            if isinstance(exc, (TypeError, ValueError, RecursionError)):
                raise LocalControlPlaneError(
                    f"could not serialize local Eyvan control-plane state {self.path}: {exc}"
                ) from exc
            raise
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        try:
            self._own_identity = self._meta_id(self.path.lstat())
        except OSError:
            self._own_identity = None

    def _raise_if_ambiguous_commit(self) -> None:
        if self._commit_status_ambiguous:
            raise LocalControlPlaneAmbiguousCommitError(
                f"local Eyvan control-plane state {self.path} has an ambiguous prior commit; "
                "reload the state before another save"
            )

    def _read_document(self) -> tuple[_LocalControlPlaneDocumentBase, _LocalFileSnapshot]:
        model: type[_LocalControlPlaneDocumentBase] | None = None
        try:
            snapshot = self._read_owner_only_regular_snapshot(self.path, description="state")
            raw = json.loads(
                snapshot.payload.decode("utf-8"),
                parse_int=self._parse_json_integer,
                parse_constant=self._reject_json_constant,
            )
            self._validate_json_depth(raw)
            if not is_json_object(raw):
                raise LocalControlPlaneSchemaError(
                    f"local Eyvan control-plane state {self.path} must be a finite JSON object"
                )
            if raw.get("schema") != LOCAL_CONTROL_PLANE_SCHEMA:
                raise LocalControlPlaneSchemaError(
                    f"local Eyvan control-plane state {self.path} has an unsupported or missing schema"
                )
            version = raw.get("version")
            if type(version) is not int or version not in _DOCUMENT_MODELS:
                raise LocalControlPlaneSchemaError(
                    f"local Eyvan control-plane state {self.path} has an unsupported schema version"
                )
            model = _DOCUMENT_MODELS[version]
            document = model.model_validate(raw)
        except LocalControlPlaneSchemaError:
            raise
        except ValidationError as exc:
            errors = exc.errors(include_input=False, include_context=False, include_url=False)
            allowed = model.model_fields if model is not None else {}
            details = [
                err["msg"]
                if not err["loc"] and err["msg"].startswith("Value error, local control-plane ")
                else f"{err['loc'][0] if err['loc'] and err['loc'][0] in allowed else 'document'}: {err['type']}"
                for err in errors[:8]
            ]
            detail = "; ".join(details) + (f"; {len(errors) - 8} further validation errors" if len(errors) > 8 else "")
            raise LocalControlPlaneSchemaError(
                f"could not read local Eyvan control-plane state {self.path}: {detail}"
            ) from None
        except (OSError, ValueError, RecursionError) as exc:
            detail = str(exc)
            detail = detail[:2048] + "..." if len(detail) > 2048 else detail
            raise LocalControlPlaneSchemaError(
                f"could not read local Eyvan control-plane state {self.path}: {detail}"
            ) from exc
        return document, snapshot

    @staticmethod
    def _reject_json_constant(value: str) -> tp.NoReturn:
        raise ValueError(f"local Eyvan control-plane JSON constant {value!r} is not finite")

    @staticmethod
    def _parse_json_integer(value: str) -> int:
        if len(value[1:] if value.startswith("-") else value) > _MAX_INT_DIGITS:
            raise ValueError(f"local Eyvan control-plane JSON integer exceeds {_MAX_INT_DIGITS} digits")
        return int(value)

    @staticmethod
    def _validate_json_depth(value: object, *, validate_integers: bool = False) -> None:
        frames: list[tuple[tp.Iterator[object], int]] = [(iter((value,)), 0)]
        while frames:
            items, parent_depth = frames[-1]
            try:
                item = next(items)
            except StopIteration:
                frames.pop()
                continue
            if isinstance(item, dict):
                depth, children = parent_depth + 1, iter(item.values())
            elif isinstance(item, list):
                depth, children = parent_depth + 1, iter(item)
            elif validate_integers and type(item) is int and abs(item) >= _MAX_INT_BOUND:
                raise ValueError(f"local Eyvan control-plane JSON integer exceeds {_MAX_INT_DIGITS} digits")
            else:
                continue
            if depth > _MAX_JSON_DEPTH:
                raise ValueError(f"local Eyvan control-plane JSON nesting exceeds {_MAX_JSON_DEPTH} containers")
            frames.append((children, depth))

    def _ensure_v1_backup(self, payload: bytes) -> None:
        backup_path = self.v1_backup_path
        temp_path: Path | None = None
        try:
            try:
                meta = backup_path.lstat()
            except FileNotFoundError:
                meta = None
            if meta is not None:
                self._validate_owner_only_regular(meta, backup_path, description="v1 backup")
            else:
                temp_path = self._write_owner_only_temporary(payload, prefix=f".{backup_path.name}.")
                try:
                    os.link(temp_path, backup_path, follow_symlinks=False)
                except FileExistsError:
                    self._validate_owner_only_regular(backup_path.lstat(), backup_path, description="v1 backup")
                else:
                    temp_path.unlink()
                    temp_path = None
            snap = self._read_owner_only_regular_snapshot(backup_path, description="v1 backup", synchronize=True)
            if snap.payload != payload:
                raise LocalControlPlaneError(
                    f"local Eyvan v1 backup {backup_path} does not match the state being upgraded; "
                    "preserve or move it before retrying"
                )
            self._fsync_parent()
        except LocalControlPlaneError:
            raise
        except OSError as exc:
            raise LocalControlPlaneError(f"could not preserve local Eyvan v1 backup {backup_path}: {exc}") from exc
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    def _revalidate_current_v1(self, expected: _LocalFileSnapshot) -> None:
        current = self._read_owner_only_regular_snapshot(self.path, description="state")
        if current.identity != expected.identity or current.payload != expected.payload:
            raise LocalControlPlaneError(
                f"local Eyvan v1 state {self.path} changed after its backup was secured; "
                "refusing to replace the newer pathname"
            )

    def _write_owner_only_json_temporary(self, document: JsonObject, *, prefix: str) -> Path:
        encoded = json.dumps(document, separators=(",", ":"), sort_keys=True, allow_nan=False, ensure_ascii=True)
        if len(encoded) + 1 > LOCAL_CONTROL_PLANE_MAX_BYTES:
            self._raise_oversize_state()
        return self._write_owner_only_temporary((encoded + "\n").encode("ascii"), prefix=prefix)

    def _write_owner_only_temporary(self, payload: bytes, *, prefix: str) -> Path:
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=self.path.parent, prefix=prefix, suffix=".tmp", delete=False
            ) as tmp:
                temp_path = Path(tmp.name)
                os.fchmod(tmp.fileno(), 0o600)
                if len(payload) > LOCAL_CONTROL_PLANE_MAX_BYTES:
                    self._raise_oversize_state()
                tmp.write(payload)
                tmp.flush()
                os.fsync(tmp.fileno())
            return temp_path
        except BaseException:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
            raise

    @staticmethod
    def _raise_oversize_state() -> tp.NoReturn:
        raise LocalControlPlaneError(
            f"local Eyvan control-plane state exceeds the {LOCAL_CONTROL_PLANE_MAX_BYTES}-byte local JSON limit"
        )

    def _existing_metadata(self) -> os.stat_result | None:
        try:
            metadata = self.path.lstat()
        except FileNotFoundError:
            return None
        self._validate_owner_only_regular(metadata, self.path, description="state")
        return metadata

    def _read_owner_only_regular_snapshot(
        self, path: Path, *, description: str, synchronize: bool = False
    ) -> _LocalFileSnapshot:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            before = os.fstat(fd)
            self._validate_owner_only_regular(before, path, description=description)
            if before.st_size > LOCAL_CONTROL_PLANE_MAX_BYTES:
                raise LocalControlPlaneSchemaError(
                    f"local Eyvan control-plane {description} {path} exceeds the "
                    f"{LOCAL_CONTROL_PLANE_MAX_BYTES}-byte local JSON limit"
                )
            with os.fdopen(fd, "rb", closefd=False) as stream:
                payload = stream.read(LOCAL_CONTROL_PLANE_MAX_BYTES + 1)
            if len(payload) > LOCAL_CONTROL_PLANE_MAX_BYTES:
                raise LocalControlPlaneSchemaError(
                    f"local Eyvan control-plane {description} {path} exceeds the "
                    f"{LOCAL_CONTROL_PLANE_MAX_BYTES}-byte local JSON limit"
                )
            after = os.fstat(fd)
            self._validate_owner_only_regular(after, path, description=description)
            if self._meta_id(before) != self._meta_id(after) or len(payload) != after.st_size:
                raise LocalControlPlaneSchemaError(
                    f"local Eyvan control-plane {description} {path} changed while it was being read"
                )
            if synchronize:
                os.fsync(fd)
            final = os.fstat(fd)
            self._validate_owner_only_regular(final, path, description=description)
            identity = self._meta_id(final)
            if identity != self._meta_id(after):
                raise LocalControlPlaneSchemaError(
                    f"local Eyvan control-plane {description} {path} changed while it was being secured"
                )
            path_meta = path.lstat()
            self._validate_owner_only_regular(path_meta, path, description=description)
            if self._meta_id(path_meta) != identity:
                raise LocalControlPlaneSchemaError(
                    f"local Eyvan control-plane {description} {path} changed pathname identity while it was being read"
                )
            return _LocalFileSnapshot(payload=payload, identity=identity)
        finally:
            os.close(fd)

    @staticmethod
    def _meta_id(meta: os.stat_result) -> _LocalFileIdentity:
        return (meta.st_dev, meta.st_ino, meta.st_size, meta.st_mtime_ns, meta.st_ctime_ns)

    @staticmethod
    def _validate_owner_only_regular(meta: os.stat_result, path: Path, *, description: str) -> None:
        if stat.S_ISLNK(meta.st_mode) or not stat.S_ISREG(meta.st_mode):
            raise LocalControlPlaneSchemaError(f"local Eyvan control-plane {description} {path} must be a regular file")
        if stat.S_IMODE(meta.st_mode) & 0o077:
            raise LocalControlPlaneSchemaError(
                f"local Eyvan control-plane {description} {path} must not be group- or world-readable"
            )

    def _read_text(self) -> str:
        return self._read_owner_only_regular_snapshot(self.path, description="state").payload.decode("utf-8")

    def _fsync_parent(self) -> None:
        fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            meta = os.fstat(fd)
            if not stat.S_ISDIR(meta.st_mode):
                raise OSError(errno.ENOTDIR, "local Eyvan control-plane parent is not a directory", self.path.parent)
            identity = (meta.st_dev, meta.st_ino)
            for step in range(2):
                pm = self.path.parent.lstat()
                if not stat.S_ISDIR(pm.st_mode) or (pm.st_dev, pm.st_ino) != identity:
                    raise OSError(errno.ESTALE, "local Eyvan control-plane parent pathname changed", self.path.parent)
                if step == 0:
                    os.fsync(fd)
        finally:
            os.close(fd)


class LocalControlPlaneLease:
    """Lifetime advisory lock that limits one local JSON store to one server process."""

    def __init__(self, state_path: Path):
        self.path = state_path.with_suffix(state_path.suffix + ".lock")
        self._handle: tp.TextIO | None = None

    def acquire(self) -> None:
        if self._handle is not None:
            return
        ensure_private_dir(self.path.parent)
        try:
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        except OSError as exc:
            raise LocalControlPlaneError(f"could not open local Eyvan control-plane lock {self.path}: {exc}") from exc
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise LocalControlPlaneError(f"local Eyvan control-plane lock {self.path} must be a regular file")
            os.fchmod(fd, 0o600)
            handle = os.fdopen(fd, "a+", encoding="utf-8")
        except BaseException:
            os.close(fd)
            raise
        import fcntl

        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            holder = self._recorded_holder(handle)
            handle.close()
            if exc.errno in {errno.EACCES, errno.EAGAIN}:
                suffix = f" (pid {holder})" if holder is not None else ""
                raise LocalControlPlaneInUseError(
                    f"local Eyvan control-plane state {self.path.with_suffix('')} "
                    f"is already owned by another server{suffix}"
                ) from None
            raise LocalControlPlaneError(f"could not lock local Eyvan control-plane state {self.path}: {exc}") from exc
        try:
            handle.seek(0)
            handle.truncate()
            handle.write(f"{os.getpid()}\n")
            handle.flush()
        except OSError:
            pass
        self._handle = handle

    @staticmethod
    def _recorded_holder(handle: tp.TextIO) -> int | None:
        try:
            handle.seek(0)
            pid = int(handle.read().strip())
        except (OSError, ValueError):
            return None
        return pid if pid > 0 else None

    def release(self) -> None:
        handle = self._handle
        if handle is None:
            return
        import fcntl

        try:
            fcntl.flock(handle, fcntl.LOCK_UN)
        finally:
            handle.close()
            self._handle = None


class LocalJsonSession(StateSession):
    """Transaction-local state view for :class:`LocalJsonRepository`."""


class LocalJsonRepository(StateRepository):
    """Durable single-server repository for the zero-configuration loopback API."""

    session_type = LocalJsonSession

    def __init__(
        self,
        path: Path | str = DEFAULT_LOCAL_CONTROL_PLANE_PATH,
        *,
        lease_timeout_s: float = LOCAL_CONTROL_PLANE_LEASE_TIMEOUT_S,
    ):
        if lease_timeout_s < 0:
            raise ValueError("lease_timeout_s must not be negative")
        super().__init__()
        self.store = LocalControlPlaneStore(path)
        self._lease = LocalControlPlaneLease(self.store.path)
        self._lease_timeout_s = lease_timeout_s
        self._opened = False
        self._lifecycle_lock = asyncio.Lock()

    async def open(self) -> None:
        async with self._lifecycle_lock:
            if self._opened:
                self.store._raise_if_ambiguous_commit()
                return
            deadline = time.monotonic() + self._lease_timeout_s
            while True:
                try:
                    self._lease.acquire()
                    break
                except LocalControlPlaneInUseError:
                    if time.monotonic() >= deadline:
                        raise
                    await asyncio.sleep(LOCAL_CONTROL_PLANE_LEASE_POLL_INTERVAL_S)
            try:
                self._state = self.store.load()
                if self._recover_interrupted_outbox_claims():
                    self.store.save(self._state)
                self._opened = True
            except BaseException:
                self._lease.release()
                raise

    async def ping(self) -> None:
        async with self._lifecycle_lock:
            self.store._raise_if_ambiguous_commit()
            if not self._opened:
                raise LocalControlPlaneError("local Eyvan control-plane repository is not open")

    @asynccontextmanager
    async def transaction(self) -> tp.AsyncIterator[LocalJsonSession]:
        async with super().transaction() as transaction:
            self.store._raise_if_ambiguous_commit()
            yield tp.cast(LocalJsonSession, transaction)

    async def close(self) -> None:
        async with self._lifecycle_lock:
            if not self._opened:
                return
            self._opened = False
            self._lease.release()

    async def _persist_async(self, state: ControlPlaneState) -> None:
        try:
            await asyncio.to_thread(self._persist, state)
        except LocalControlPlaneAmbiguousCommitError:
            self._state = state
            raise

    def _persist(self, state: ControlPlaneState) -> None:
        if not self._opened:
            raise LocalControlPlaneError("local Eyvan control-plane repository is not open")
        self.store.save(state)

    def _recover_interrupted_outbox_claims(self) -> bool:
        now = rec.utcnow()
        recovered = False
        for record_id, record in tuple(self._state.outbox.items()):
            if record.state is not rec.OutboxState.PROCESSING:
                continue
            self._state.outbox[record_id] = record.model_copy(
                update={
                    "state": rec.OutboxState.PENDING,
                    "claimed_by": None,
                    "claimed_until": None,
                    "available_at": now,
                    "updated_at": now,
                }
            )
            recovered = True
        if recovered:
            self._state.revision += 1
        return recovered


__all__ = tuple(
    sorted(
        name
        for name in globals()
        if name.startswith(("LOCAL_CONTROL_PLANE_", "LocalControlPlane", "LocalJson", "LocalProgress"))
        or name == "local_control_plane_document"
    )
)
