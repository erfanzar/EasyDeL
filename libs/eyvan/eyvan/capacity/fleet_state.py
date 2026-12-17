# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Durable, fenced state shared by Eyvan cell agents."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import tempfile
import time
import typing as tp
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from threading import Event, RLock, Thread

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic import JsonValue as PydanticJsonValue

from eyvan._internal.json_types import JsonObject, JsonValue, is_json_object, model_json
from eyvan._internal.workspace import create_private_directory
from eyvan.capacity import CapacityStatus
from eyvan.capacity.drivers.base import DriverBusyError
from eyvan.capacity.gcs_rest import GcsPreconditionFailed, GcsRestError, GcsRestObject
from eyvan.capacity.providers._common import run_gcloud_subprocess

_READ_ATTEMPTS = 3
SCHEMA_VERSION = 1
SCHEMA_ID = "eyvan.fleet-state"
DEFAULT_LOCAL_PATH = Path("~/.eyvan/fleet-state.json").expanduser()
MAX_CELL_TOMBSTONES = 1024
DocumentToken: tp.TypeAlias = int | None
_T = tp.TypeVar("_T")

_PROCESS_OWNER = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex}"
_MAX_EXCLUSIVE_LOCKS = 256
_EXCLUSIVE_LOCKS: OrderedDict[tuple[str, str], RLock] = OrderedDict()
_EXCLUSIVE_LOCKS_GUARD = RLock()


def _lock_for(owner: str, scope: str) -> RLock:
    key = (owner, scope)
    with _EXCLUSIVE_LOCKS_GUARD:
        if (lock := _EXCLUSIVE_LOCKS.get(key)) is not None:
            _EXCLUSIVE_LOCKS.move_to_end(key)
            return lock
        lock = _EXCLUSIVE_LOCKS[key] = RLock()
        while len(_EXCLUSIVE_LOCKS) > _MAX_EXCLUSIVE_LOCKS:
            evict = next(
                (k for k, v in _EXCLUSIVE_LOCKS.items() if k != key and v.acquire(blocking=False) and not v.release()),
                None,
            )
            if evict is None:
                break
            _EXCLUSIVE_LOCKS.pop(evict, None)
        return lock


def _holder_is_dead(holder: str) -> bool:
    parts = holder.split(":")
    if len(parts) != 3 or parts[0] != socket.gethostname() or not parts[1].isdigit() or int(parts[1]) <= 0:
        return False
    try:
        os.kill(int(parts[1]), 0)
    except ProcessLookupError:
        return True
    except OSError:
        return False
    return False


class ConflictError(RuntimeError): ...


class StaleFenceError(RuntimeError): ...


class FleetCellNotRegisteredError(StaleFenceError): ...


class FleetLeaseBusyError(DriverBusyError): ...


class FleetStateSchemaError(RuntimeError): ...


class FleetStateUnavailableError(RuntimeError): ...


def _parse_json(raw: str, error_message: str) -> JsonValue:
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise FleetStateSchemaError(error_message) from exc


def _empty_document() -> JsonObject:
    return {
        "schema": SCHEMA_ID,
        "version": SCHEMA_VERSION,
        "cells": {},
        "cell_tombstones": {},
        "workload_fences": {},
        "lease": None,
    }


def _validate_document(value: JsonValue) -> JsonObject:
    if not is_json_object(value):
        raise FleetStateSchemaError("Eyvan fleet state must be a JSON object")
    if not value:
        return _empty_document()
    if value.get("schema") != SCHEMA_ID:
        raise FleetStateSchemaError("fleet state is not an Eyvan document; use a dedicated EYVAN_FLEET_STATE_URI")
    if value.get("version") != SCHEMA_VERSION:
        raise FleetStateSchemaError(
            f"unsupported Eyvan fleet-state version {value.get('version')!r}; expected {SCHEMA_VERSION}"
        )
    for fname in ("cells", "cell_tombstones", "workload_fences"):
        entries = value.get(fname)
        if not isinstance(entries, dict):
            raise FleetStateSchemaError(f"Eyvan fleet-state field {fname!r} must be an object")
        if any(not isinstance(e, dict) for e in entries.values()):
            raise FleetStateSchemaError(f"Eyvan fleet-state field {fname!r} entries must be objects")
    if value.get("lease") is not None and not isinstance(value.get("lease"), dict):
        raise FleetStateSchemaError("Eyvan fleet-state field 'lease' must be an object or null")
    return value


def _object_field(document: JsonObject, field_name: str) -> JsonObject:
    if not is_json_object(val := document.get(field_name)):
        raise FleetStateSchemaError(f"Eyvan fleet-state field {field_name!r} must be an object")
    return val


def _required_generation(value: JsonObject, *, context: str) -> int:
    if isinstance(gen := value.get("generation"), bool) or not isinstance(gen, int):
        raise FleetStateSchemaError(f"{context} generation must be an integer")
    return gen


def _lease_expiry(lease: JsonObject) -> float:
    if isinstance(val := lease.get("expires", 0), bool) or not isinstance(val, (int, float)):
        raise FleetStateSchemaError("fleet mutation lease expiry must be numeric")
    return float(val)


def _predecessors(fence: JsonObject) -> tuple[JsonObject, ...]:
    val = fence.get("predecessors", [])
    if not isinstance(val, list) or not all(is_json_object(item) for item in val):
        raise FleetStateSchemaError("workload fence predecessors must be an array of objects")
    return tuple(dict(item) for item in val if is_json_object(item))


def _cell_entry_dict(cells: JsonObject, name: str) -> JsonObject | None:
    if (val := cells.get(name)) is None:
        return None
    if not is_json_object(val):
        raise FleetStateSchemaError(f"fleet cell {name!r} must be an object")
    return val


class DocumentBackend(tp.Protocol):
    @property
    def mutation_scope(self) -> str: ...
    def read(self) -> tuple[JsonObject, DocumentToken]: ...
    def update(self, mutate: tp.Callable[[JsonObject], None]) -> JsonObject: ...


class LocalBackend:
    """Atomic local JSON storage guarded by an advisory file lock."""

    def __init__(self, path: Path | str = DEFAULT_LOCAL_PATH):
        self.path = Path(path).expanduser()
        self._lock_path = self.path.with_suffix(self.path.suffix + ".lock")

    @property
    def mutation_scope(self) -> str:
        return f"local:{self.path.resolve(strict=False)}"

    def read(self) -> tuple[JsonObject, None]:
        if not self.path.exists():
            return _empty_document(), None
        return _validate_document(
            _parse_json(self.path.read_text() or "{}", f"Eyvan fleet state at {self.path} is not valid JSON")
        ), None

    def update(self, mutate: tp.Callable[[JsonObject], None]) -> JsonObject:
        import fcntl

        create_private_directory(self.path.parent)
        with self._lock_path.open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            document, _ = self.read()
            mutate(document)
            with tempfile.NamedTemporaryFile(
                "w", dir=self.path.parent, prefix=f".{self.path.name}.", suffix=".tmp", delete=False
            ) as tmp:
                json.dump(document, tmp, indent=2, sort_keys=True)
                tmp.flush()
                os.fsync(tmp.fileno())
                tmp_path = Path(tmp.name)
            os.replace(tmp_path, self.path)
            return document


def _gcloud(args: tp.Sequence[str]) -> subprocess.CompletedProcess[str]:
    return run_gcloud_subprocess(args, timeout_env="EYVAN_GCLOUD_STORAGE_TIMEOUT_S", default_timeout_s=30.0)


class GcsBackend:
    """GCS JSON storage using object generations for compare-and-swap."""

    def __init__(
        self,
        uri: str,
        *,
        runner: tp.Callable[[tp.Sequence[str]], subprocess.CompletedProcess[str]] = _gcloud,
        rest: GcsRestObject | None = None,
    ):
        if not uri.startswith("gs://") or uri.endswith("/"):
            raise ValueError("fleet state URI must be a gs:// object path")
        self.uri = uri
        self._runner = runner
        default_rest = GcsRestObject(uri) if runner is _gcloud else None
        self._rest: GcsRestObject | None = default_rest if rest is None else (rest or None)

    @property
    def mutation_scope(self) -> str:
        return f"gcs:{self.uri}"

    @staticmethod
    def _missing(result: subprocess.CompletedProcess[str]) -> bool:
        detail = f"{result.stdout}\n{result.stderr}".lower()
        return result.returncode != 0 and any(tok in detail for tok in ("404", "not found", "no urls matched"))

    def read(self) -> tuple[JsonObject, int]:
        described = self._runner(("storage", "objects", "describe", self.uri, "--format=json"))
        if self._missing(described):
            return _empty_document(), 0
        if described.returncode != 0:
            raise RuntimeError(described.stderr.strip() or f"could not describe {self.uri}")
        meta = _parse_json(described.stdout or "{}", f"GCS metadata for {self.uri} is not valid JSON")
        if not is_json_object(meta):
            raise RuntimeError(f"GCS metadata for {self.uri} is not a JSON object")
        raw_gen = meta.get("generation", 0)
        try:
            if isinstance(raw_gen, bool) or not isinstance(raw_gen, (int, str)):
                raise ValueError
            generation = int(raw_gen)
        except ValueError as exc:
            raise RuntimeError(f"GCS metadata for {self.uri} has an invalid generation") from exc
        body = self._runner(("storage", "cat", self.uri))
        for attempt in range(_READ_ATTEMPTS - 1):
            if not self._missing(body) and body.returncode == 0 and body.stdout.strip():
                break
            time.sleep(min(0.2 * (2**attempt), 2.0))
            body = self._runner(("storage", "cat", self.uri))
        if self._missing(body) or body.returncode != 0:
            raise FleetStateUnavailableError(
                body.stderr.strip() or f"could not read {self.uri} at generation {generation}"
            )
        if not body.stdout.strip():
            raise FleetStateUnavailableError(
                f"{self.uri} exists at generation {generation} but read back empty; "
                "refusing to treat it as an empty fleet"
            )
        return _validate_document(
            _parse_json(body.stdout, f"Eyvan fleet state at {self.uri} is not valid JSON")
        ), generation

    def _write(self, document: JsonObject, generation: int) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
            json.dump(document, tmp, indent=2, sort_keys=True)
            tmp_path = tmp.name
        try:
            result = self._runner(("storage", "cp", tmp_path, self.uri, f"--if-generation-match={generation}"))
        except subprocess.TimeoutExpired:
            try:
                if self.read()[0] == document:
                    return
            except (subprocess.TimeoutExpired, RuntimeError):
                pass
            raise FleetStateUnavailableError(f"conditional write to {self.uri} timed out and did not land") from None
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        if result.returncode == 0:
            return
        if any(tok in f"{result.stdout}\n{result.stderr}".lower() for tok in ("412", "precondition", "condition")):
            raise ConflictError(f"fleet state {self.uri} changed concurrently")
        raise RuntimeError(result.stderr.strip() or f"could not write {self.uri}")

    def update(self, mutate: tp.Callable[[JsonObject], None], *, retries: int = 5) -> JsonObject:
        last_error: ConflictError | None = None
        for attempt in range(retries):
            document, generation = self._read_fast()
            mutate(document)
            try:
                self._write_fast(document, generation)
                return document
            except ConflictError as exc:
                last_error = exc
                time.sleep(min(0.2 * (2**attempt), 3.0))
        raise last_error or ConflictError("fleet state update failed")

    def _read_fast(self) -> tuple[JsonObject, int]:
        if self._rest is not None:
            try:
                body, gen = self._rest.read()
                return (_empty_document(), 0) if body is None else (_validate_document(body), gen)
            except GcsRestError:
                pass
        return self.read()

    def _write_fast(self, document: JsonObject, generation: int) -> None:
        if self._rest is not None:
            try:
                self._rest.write(document, generation)
                return
            except GcsPreconditionFailed as exc:
                raise ConflictError(str(exc)) from exc
            except GcsRestError:
                pass
        self._write(document, generation)


class FleetCellRecord(BaseModel):
    """Provider identity and fenced desired state for one cell."""

    model_config = ConfigDict(extra="forbid")
    name: str
    project: str | None = None
    zone: str | None = None
    accelerator_type: str | None = None
    capacity_class: str = "spot"
    runtime_version: str | None = None
    qr_id: str | None = None
    provider_generation: int = 0
    desired_state: str = "up"
    state: CapacityStatus = CapacityStatus.UNOBSERVED
    head_ip: str | None = None
    execution_endpoint: str | None = None
    generation: int = 0
    fencing_token: str | None = None
    idempotency_keys: list[str] = Field(default_factory=list)
    metadata: dict[str, PydanticJsonValue] = Field(default_factory=dict)

    def to_dict(self) -> JsonObject:
        return model_json(self)

    @classmethod
    def from_dict(cls, value: tp.Mapping[str, JsonValue]) -> FleetCellRecord:
        known = cls.model_fields
        data = {k: v for k, v in value.items() if k in known}
        if not is_json_object(meta := data.get("metadata", {})):
            raise FleetStateSchemaError("fleet cell metadata must be a JSON object")
        data["metadata"] = {**meta, **{k: v for k, v in value.items() if k not in known}}
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            raise FleetStateSchemaError("fleet cell record is malformed") from exc

    def next_qr_id(self) -> str:
        return f"{self.name}-r{self.provider_generation + 1}"


class _GangMutation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    idempotency_key: str = Field(min_length=1)
    generation: int = Field(ge=0, strict=True)
    fencing_token: str = Field(min_length=1)


class _GangMember(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    cell_id: str = Field(min_length=1)
    agent_endpoint: str = Field(min_length=1)
    mutation: _GangMutation


class FleetStateStore:
    """Typed, fenced operations over a shared Eyvan fleet document."""

    DEFAULT_LEASE_TTL_S: tp.ClassVar[float] = 300

    def __init__(self, backend: DocumentBackend, *, lease_ttl_s: float = DEFAULT_LEASE_TTL_S, owner: str | None = None):
        if lease_ttl_s <= 0:
            raise ValueError("fleet mutation lease TTL must be positive")
        self.backend = backend
        self.lease_ttl_s = lease_ttl_s
        self._owner = owner or _PROCESS_OWNER
        self._exclusive_lock = _lock_for(self._owner, backend.mutation_scope)

    @classmethod
    def from_uri(cls, uri: str | None, *, lease_ttl_s: float = 300, owner: str | None = None) -> FleetStateStore:
        if uri and "://" in uri:
            if uri.startswith("gs://"):
                return cls(GcsBackend(uri), lease_ttl_s=lease_ttl_s, owner=owner)
            raise ValueError(
                f"unsupported fleet-state URI scheme {uri.split('://', 1)[0]!r}; use a gs:// URI or a filesystem path"
            )
        return cls(LocalBackend(uri or DEFAULT_LOCAL_PATH), lease_ttl_s=lease_ttl_s, owner=owner)

    def _holder(self) -> str:
        return self._owner

    @property
    def owner(self) -> str:
        return self._owner

    def _run_update(self, fn: tp.Callable[[JsonObject], _T]) -> _T:
        box: list[_T] = []

        def apply(document: JsonObject) -> None:
            box.clear()
            box.append(fn(document))

        self.backend.update(apply)
        return box[0]

    def load(self) -> dict[str, FleetCellRecord]:
        doc, _ = self.backend.read()
        return {n: FleetCellRecord.from_dict(v) for n, v in _object_field(doc, "cells").items() if is_json_object(v)}

    def get(self, name: str) -> FleetCellRecord | None:
        val = _object_field(self.backend.read()[0], "cells").get(name)
        return FleetCellRecord.from_dict(val) if is_json_object(val) else None

    def _read_entry(self, section: str, key: str) -> JsonObject | None:
        val = _object_field(self.backend.read()[0], section).get(key)
        return dict(val) if is_json_object(val) else None

    def cell_tombstone(self, name: str) -> JsonObject | None:
        return self._read_entry("cell_tombstones", name)

    def workload_fence(self, workload_id: str) -> JsonObject | None:
        return self._read_entry("workload_fences", workload_id)

    @staticmethod
    def _record_tombstone(document: JsonObject, name: str, payload: JsonObject) -> None:
        tombstones = _object_field(document, "cell_tombstones")
        tombstones.pop(name, None)
        tombstones[name] = payload
        if (excess := len(tombstones) - MAX_CELL_TOMBSTONES) > 0:
            active = _object_field(document, "cells")
            for k in [k for k in tombstones if k != name and k not in active][:excess]:
                tombstones.pop(k, None)

    @staticmethod
    def _validate_fence(name: str, generation: int, fencing_token: str, current: JsonValue, *, action: str) -> None:
        if not is_json_object(current):
            return
        cur_gen = _required_generation(current, context=f"{action} cell {name!r}")
        if generation < cur_gen:
            raise StaleFenceError(f"generation {generation} is older than {action} cell {name!r} generation {cur_gen}")
        if generation == cur_gen and current.get("fencing_token") != fencing_token:
            raise StaleFenceError(f"fencing token does not own {action} cell {name!r} generation {cur_gen}")

    def _mutate_cell(
        self, name: str, mutate: tp.Callable[[FleetCellRecord], None], *, generation: int | None, allow_create: bool
    ) -> FleetCellRecord:
        def update(document: JsonObject) -> FleetCellRecord:
            if generation is not None and is_json_object(tomb := _object_field(document, "cell_tombstones").get(name)):
                fenced_gen = _required_generation(tomb, context=f"cell tombstone {name!r}")
                if generation <= fenced_gen:
                    raise StaleFenceError(
                        f"generation {generation} is not newer than fenced cell {name!r} generation {fenced_gen}"
                    )
            cells = _object_field(document, "cells")
            if (val := _cell_entry_dict(cells, name)) is None:
                if not allow_create:
                    raise FleetCellNotRegisteredError(f"cell {name!r} is not registered")
                record = FleetCellRecord(name=name)
            else:
                record = FleetCellRecord.from_dict(val)
            mutate(record)
            cells[name] = record.to_dict()
            return record

        return self._run_update(update)

    def mutate_record(
        self, name: str, mutate: tp.Callable[[FleetCellRecord], None], *, generation: int | None = None
    ) -> FleetCellRecord:
        return self._mutate_cell(name, mutate, generation=generation, allow_create=False)

    def mutate_or_create_record(
        self, name: str, mutate: tp.Callable[[FleetCellRecord], None], *, generation: int | None = None
    ) -> FleetCellRecord:
        return self._mutate_cell(name, mutate, generation=generation, allow_create=True)

    def drain_record(
        self, name: str, generation: int, fencing_token: str, mutate: tp.Callable[[FleetCellRecord], None]
    ) -> FleetCellRecord | None:
        def update(document: JsonObject) -> FleetCellRecord | None:
            self._validate_fence(
                name, generation, fencing_token, _object_field(document, "cell_tombstones").get(name), action="fenced"
            )
            cells = _object_field(document, "cells")
            val = _cell_entry_dict(cells, name)
            record = FleetCellRecord.from_dict(val) if val is not None else None
            if record is not None:
                self._validate_fence(
                    name,
                    generation,
                    fencing_token,
                    {"generation": record.generation, "fencing_token": record.fencing_token},
                    action="drained",
                )
                mutate(record)
                cells[name] = record.to_dict()
            self._record_tombstone(
                document,
                name,
                {"generation": generation, "fencing_token": fencing_token, "state": CapacityStatus.DRAINING},
            )
            return record

        return self._run_update(update)

    def tombstone_record(
        self,
        name: str,
        generation: int,
        fencing_token: str,
        predicate: tp.Callable[[FleetCellRecord], bool],
        *,
        metadata: tp.Mapping[str, JsonValue] | None = None,
    ) -> bool:
        def update(document: JsonObject) -> bool:
            self._validate_fence(
                name, generation, fencing_token, _object_field(document, "cell_tombstones").get(name), action="released"
            )
            cells = _object_field(document, "cells")
            if is_json_object(val := cells.get(name)) and not predicate(FleetCellRecord.from_dict(val)):
                return False
            extra = dict(metadata or {})
            if {"generation", "fencing_token"} & extra.keys():
                raise ValueError("cell tombstone metadata cannot replace its generation fence")
            cells.pop(name, None)
            self._record_tombstone(document, name, {"generation": generation, "fencing_token": fencing_token, **extra})
            return True

        return self._run_update(update)

    def fence_missing_record(self, name: str, generation: int, fencing_token: str) -> bool:
        def update(document: JsonObject) -> bool:
            tomb = _object_field(document, "cell_tombstones").get(name)
            self._validate_fence(name, generation, fencing_token, tomb, action="fenced")
            if (
                is_json_object(tomb)
                and _required_generation(tomb, context=f"fenced cell {name!r}") == generation
                and tomb.get("fencing_token") == fencing_token
            ) or _cell_entry_dict(_object_field(document, "cells"), name) is not None:
                return False
            self._record_tombstone(document, name, {"generation": generation, "fencing_token": fencing_token})
            return True

        return self._run_update(update)

    @staticmethod
    def _prior_predecessors(current: JsonObject, workload_id: str, *, for_gang: bool) -> list[JsonObject]:
        preds = (
            [dict(i) for i in raw if is_json_object(i)] if isinstance(raw := current.get("predecessors"), list) else []
        )
        if for_gang and current.get("kind") == "gang":
            if isinstance(prior_m := current.get("members"), list):
                p_rid = current.get("remote_id")
                p_coord = current.get("coordinator_cell_id")
                if not isinstance(p_rid, str) or not isinstance(p_coord, str):
                    raise FleetStateSchemaError("gang workload predecessor identity is malformed")
                preds.append(
                    {
                        "kind": "gang",
                        "remote_id": p_rid,
                        "coordinator_cell_id": p_coord,
                        "members": [dict(m) for m in prior_m if is_json_object(m)],
                    }
                )
        elif current.get("remote_id") and current.get("cell_id"):
            p_tok = current.get("fencing_token")
            p_rid = current.get("remote_id")
            p_cid = current.get("cell_id")
            if not all(isinstance(i, str) for i in (p_tok, p_rid, p_cid)):
                raise FleetStateSchemaError(
                    "single workload predecessor identity is malformed"
                    if for_gang
                    else f"workload {workload_id!r} predecessor identity is malformed"
                )
            preds.append(
                {
                    **({"kind": "single"} if for_gang else {}),
                    "generation": _required_generation(current, context=f"workload {workload_id!r}"),
                    "fencing_token": p_tok,
                    "remote_id": p_rid,
                    "cell_id": p_cid,
                }
            )
        return preds

    def _claim_fence(self, workload_id: str, generation: int, payload: JsonObject, *, for_gang: bool) -> JsonObject:
        def update(document: JsonObject) -> JsonObject:
            fences = _object_field(document, "workload_fences")
            current = fences.get(workload_id)
            if is_json_object(current):
                cur_gen = _required_generation(current, context=f"workload {workload_id!r}")
                if generation < cur_gen:
                    raise StaleFenceError(
                        f"generation {generation} is older than workload {workload_id!r} generation {cur_gen}"
                    )
                if not for_gang and (
                    current.get("kind") == "gang" or any(p.get("kind") == "gang" for p in _predecessors(current))
                ):
                    raise StaleFenceError(
                        f"single-cell submission does not own gang workload {workload_id!r} "
                        f"generation {cur_gen}; use gang submission to retire its ranks"
                    )
                if generation == cur_gen:
                    if for_gang:
                        if any(
                            current.get(k) != payload[k] for k in ("kind", "remote_id", "coordinator_cell_id", "members")
                        ):
                            raise StaleFenceError(
                                f"native gang does not own workload {workload_id!r} generation {cur_gen}"
                            )
                    else:
                        if current.get("fencing_token") != payload["fencing_token"]:
                            raise StaleFenceError(
                                f"fencing token does not own workload {workload_id!r} generation {cur_gen}"
                            )
                        for fname in ("remote_id", "cell_id"):
                            if (persisted := current.get(fname)) is not None and persisted != payload[fname]:
                                raise StaleFenceError(
                                    f"{fname} does not own workload {workload_id!r} generation {cur_gen}"
                                )
                    return dict(current)
            preds = self._prior_predecessors(current, workload_id, for_gang=for_gang) if is_json_object(current) else []
            unique = (
                {
                    (
                        str(i.get("kind", "single")),
                        str(i.get("remote_id", "")),
                        repr(i.get("members", i.get("cell_id"))),
                    ): i
                    for i in preds
                    if i.get("remote_id")
                }
                if for_gang
                else {
                    (i["cell_id"], i["remote_id"]): i
                    for i in preds
                    if isinstance(i.get("cell_id"), str) and isinstance(i.get("remote_id"), str)
                }
            )
            fence: JsonObject = {**payload, **({"predecessors": list(unique.values())} if unique else {})}
            fences[workload_id] = fence
            return dict(fence)

        return self._run_update(update)

    def claim_workload_fence(
        self, workload_id: str, generation: int, fencing_token: str, *, remote_id: str, cell_id: str
    ) -> JsonObject:
        payload: JsonObject = {
            "generation": generation,
            "fencing_token": fencing_token,
            "remote_id": remote_id,
            "cell_id": cell_id,
        }
        return self._claim_fence(workload_id, generation, payload, for_gang=False)

    @staticmethod
    def _canonical_gang_members(members: tp.Sequence[tp.Mapping[str, JsonValue]]) -> tuple[_GangMember, ...]:
        try:
            norm = [_GangMember.model_validate(m) for m in members]
        except ValidationError as exc:
            raise ValueError("gang workload member is malformed") from exc
        if any(
            v != v.strip()
            for m in norm
            for v in (m.cell_id, m.agent_endpoint, m.mutation.idempotency_key, m.mutation.fencing_token)
        ):
            raise ValueError("gang workload member strings must be trimmed")
        for ok, msg in (
            (len(norm) >= 2, "gang workload submission requires at least two members"),
            (len({m.cell_id for m in norm}) == len(norm), "gang workload member cell IDs must be unique"),
            (len({m.agent_endpoint for m in norm}) == 1, "gang workload members must use one agent endpoint"),
            (len({m.mutation.generation for m in norm}) == 1, "gang workload member generations must match"),
        ):
            if not ok:
                raise ValueError(msg)
        return tuple(sorted(norm, key=lambda m: m.cell_id))

    def claim_gang_workload_fence(
        self,
        workload_id: str,
        *,
        remote_id: str,
        coordinator_cell_id: str,
        members: tp.Sequence[tp.Mapping[str, JsonValue]],
    ) -> JsonObject:
        norm = self._canonical_gang_members(members)
        if coordinator_cell_id != norm[0].cell_id:
            raise ValueError("native gang coordinator must be the lexicographically first member cell")
        if not isinstance(remote_id, str) or not remote_id or remote_id != remote_id.strip():
            raise ValueError("gang workload remote_id must be non-empty and trimmed")
        gen = norm[0].mutation.generation
        payload: JsonObject = {
            "kind": "gang",
            "generation": gen,
            "remote_id": remote_id,
            "coordinator_cell_id": coordinator_cell_id,
            "members": [model_json(m) for m in norm],
        }
        return self._claim_fence(workload_id, gen, payload, for_gang=True)

    def clear_workload_predecessors(self, workload_id: str, generation: int, fencing_token: str) -> None:
        def update(document: JsonObject) -> None:
            cur = _object_field(document, "workload_fences").get(workload_id)
            if not is_json_object(cur):
                raise StaleFenceError(f"workload {workload_id!r} has no durable fence")
            cur_gen = _required_generation(cur, context=f"workload {workload_id!r}")
            if generation != cur_gen or cur.get("fencing_token") != fencing_token:
                raise StaleFenceError(
                    f"generation {generation} does not own workload {workload_id!r} generation {cur_gen}"
                )
            cur.pop("predecessors", None)

        self.backend.update(update)

    def clear_gang_workload_predecessors(
        self, workload_id: str, *, members: tp.Sequence[tp.Mapping[str, JsonValue]]
    ) -> None:
        norm = self._canonical_gang_members(members)
        gen = norm[0].mutation.generation
        serialized = [model_json(m) for m in norm]

        def update(document: JsonObject) -> None:
            cur = _object_field(document, "workload_fences").get(workload_id)
            if (
                not is_json_object(cur)
                or cur.get("kind") != "gang"
                or _required_generation(cur, context=f"workload {workload_id!r}") != gen
                or cur.get("members") != serialized
            ):
                raise StaleFenceError(f"native gang does not own workload {workload_id!r} generation {gen}")
            cur.pop("predecessors", None)

        self.backend.update(update)

    def acquire_lease(self, *, ttl: float | None = None) -> bool:
        owner = self._holder()
        now = time.time()

        def update(document: JsonObject) -> bool:
            current = document.get("lease")
            if (
                is_json_object(current)
                and current.get("holder") != owner
                and _lease_expiry(current) > now
                and not _holder_is_dead(str(current.get("holder", "")))
            ):
                return False
            expires = now + (self.lease_ttl_s if ttl is None else ttl)
            if is_json_object(current) and current.get("holder") == owner:
                expires = max(expires, _lease_expiry(current))
            document["lease"] = {"holder": owner, "expires": expires}
            return True

        return self._run_update(update)

    def release_lease(self) -> None:
        owner = self._holder()

        def update(document: JsonObject) -> None:
            if is_json_object(cur := document.get("lease")) and cur.get("holder") == owner:
                document["lease"] = None

        self.backend.update(update)

    def lease_holder(self) -> str | None:
        current = self.backend.read()[0].get("lease")
        if not is_json_object(current) or _lease_expiry(current) <= time.time():
            return None
        return val if isinstance(val := current.get("holder"), str) and val else None

    def require_lease(self) -> None:
        if self.lease_holder() != self._holder():
            raise StaleFenceError("Eyvan fleet mutation lease ownership was lost")

    @contextmanager
    def exclusive(self):
        with self._exclusive_lock:
            if not self.acquire_lease():
                raise FleetLeaseBusyError("Eyvan fleet mutation lease is busy")
            stop_renewal = Event()
            renewal_errors: list[BaseException] = []

            def renew() -> None:
                interval = min(max(self.lease_ttl_s / 3, 0.001), 30.0)
                while not stop_renewal.wait(interval):
                    try:
                        acquired = self.acquire_lease()
                    except BaseException as exc:
                        renewal_errors.append(exc)
                        return
                    if stop_renewal.is_set():
                        self.release_lease()
                        return
                    if not acquired:
                        renewal_errors.append(StaleFenceError("Eyvan fleet mutation lease ownership was lost"))
                        return

            renewal = Thread(target=renew, name="eyvan-fleet-lease-renewal", daemon=True)
            renewal.start()
            try:
                yield
                if renewal_errors:
                    raise StaleFenceError("Eyvan fleet mutation lease renewal failed") from renewal_errors[0]
                self.require_lease()
            finally:
                stop_renewal.set()
                renewal.join()
                self.release_lease()

    @contextmanager
    def workload_submission(self, workload_id: str, cell_id: str, remote_id: str, generation: int, fencing_token: str):
        with self.exclusive():
            yield _predecessors(
                self.claim_workload_fence(workload_id, generation, fencing_token, remote_id=remote_id, cell_id=cell_id)
            )

    @contextmanager
    def gang_workload_submission(
        self,
        workload_id: str,
        *,
        remote_id: str,
        coordinator_cell_id: str,
        members: tp.Sequence[tp.Mapping[str, JsonValue]],
    ):
        with self.exclusive():
            yield _predecessors(
                self.claim_gang_workload_fence(
                    workload_id, remote_id=remote_id, coordinator_cell_id=coordinator_cell_id, members=members
                )
            )
