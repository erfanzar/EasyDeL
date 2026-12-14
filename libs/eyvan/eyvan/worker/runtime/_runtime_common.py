# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared runtime, fencing, atomic-I/O, and HTTP helpers for Eyvan workers and agents."""

from __future__ import annotations

import fcntl
import hashlib
import hmac
import json
import math
import os
import re
import shlex
import stat
import tempfile
import typing as tp
from contextlib import contextmanager, nullcontext
from datetime import datetime
from pathlib import Path, PurePosixPath

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

try:
    import httpx2 as _httpx2

    HTTP_ERRORS: tuple[type[Exception], ...] = (httpx.HTTPError, _httpx2.HTTPError)
    HTTP_STATUS_ERRORS: tuple[type[Exception], ...] = (httpx.HTTPStatusError, _httpx2.HTTPStatusError)
    HTTP_TRANSPORT_ERRORS: tuple[type[Exception], ...] = (httpx.TransportError, _httpx2.TransportError)
    HTTP_PROTOCOL_ERRORS: tuple[type[Exception], ...] = (httpx.RemoteProtocolError, _httpx2.RemoteProtocolError)
except ImportError:
    HTTP_ERRORS = (httpx.HTTPError,)
    HTTP_STATUS_ERRORS = (httpx.HTTPStatusError,)
    HTTP_TRANSPORT_ERRORS = (httpx.TransportError,)
    HTTP_PROTOCOL_ERRORS = (httpx.RemoteProtocolError,)

from eyvan._internal.build_identity import build_identity
from eyvan._internal.compat import UTC
from eyvan._internal.json_types import JsonObject, JsonValue, is_json_object
from eyvan._internal.workspace import create_private_directory
from eyvan.capacity.drivers.base import ExecutionWorkloadStatus, MutationContext, StaleMutationError
from eyvan.identity.mtls import MutualTlsFiles, client_ssl_context
from eyvan.worker.distributed_environment import without_distributed_topology_overrides
from eyvan.worker.runtime.preemption import read_checkpoint_receipt

if tp.TYPE_CHECKING:
    from eyvan.worker.agent.models import CellStageAction, CellStageActionResult
    from eyvan.worker.runtime.log_records import LogPage
    from eyvan.worker.runtime.stage_executor import AssetStageDriver, AssetStageResult

TERMINAL_STATES = frozenset(
    (
        ExecutionWorkloadStatus.SUCCEEDED,
        ExecutionWorkloadStatus.FAILED,
        ExecutionWorkloadStatus.STOPPED,
        ExecutionWorkloadStatus.LOST,
    )
)
FINAL_STATES = TERMINAL_STATES | {ExecutionWorkloadStatus.INDETERMINATE}
COLLECTABLE_STATES = frozenset(
    (ExecutionWorkloadStatus.SUCCEEDED, ExecutionWorkloadStatus.FAILED, ExecutionWorkloadStatus.STOPPED)
)
DURABLE_STATES = FINAL_STATES | {ExecutionWorkloadStatus.PENDING, ExecutionWorkloadStatus.RUNNING}
QUIESCENT_RETIRE_STATUSES = TERMINAL_STATES | {ExecutionWorkloadStatus.NOT_FOUND}

ENVIRONMENT_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")
SHELL_CONTROL_TOKENS = frozenset(("&", "&&", "|", "|&", ";", ";;", "(", ")"))
STANDALONE_REDIRECT = re.compile(r"\d*(>>?|<<?)|\d*>&\d*")
DIRECTORY_OPEN_FLAGS = (
    os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
)
MULTIHOST_SITE_PATH = "/opt/eyvan-native/multihost"
DEFAULT_WORKLOAD_DIRECTORY = "/var/lib/eyvan/workload"


def is_strict_int(value: object) -> tp.TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def positive_int(value: object) -> int | None:
    return value if is_strict_int(value) and value > 0 else None


def split_safe_shell_command(entrypoint: str) -> list[str] | None:
    """Split a simple command string, returning ``None`` on shell control or redirection syntax."""
    try:
        parts = shlex.split(entrypoint)
    except ValueError:
        return None
    if any(p in SHELL_CONTROL_TOKENS or STANDALONE_REDIRECT.fullmatch(p) for p in parts):
        return None
    return parts


def render_region_guard_sitecustomize(*, oci: bool = False) -> str:
    """Render a standalone ``sitecustomize.py`` that auto-arms Eyvan's cross-region guard."""
    doc = "OCI workload Python processes" if oci else "native-local Python workloads"
    where = " in OCI runtime" if oci else ""
    return (
        "# Copyright (C) 2026 Erfan Zare Chavoshi\n# This file is part of Eyvan.\n#\n"
        f'# SPDX-License-Identifier: AGPL-3.0-or-later\n\n"""Auto-arm Eyvan\'s cross-region GCS guard for {doc}."""\n\n'
        "from __future__ import annotations\n\nimport os\nimport sys\n\n"
        "_policy = (os.environ.get('EYVAN_CROSS_REGION_POLICY') or '').strip().lower()\n"
        "if _policy in {'warn', 'ban'}:\n    try:\n        import eyvan_region_guard\n"
        "    except Exception as _exc:\n        if _policy == 'ban':\n            sys.stderr.write(\n"
        f"                'EYVAN_CROSS_REGION_TRANSFER_BANNED: cross-region guard module unavailable{where}: '\n"
        "                f'{_exc}\\n'\n            )\n            sys.stderr.flush()\n"
        "            _kill = (os.environ.get('EYVAN_CROSS_REGION_KILL') or '').strip().lower()\n"
        "            if _kill in {'1', 'true', 'yes', 'on'}:\n"
        "                os._exit(95)\n            raise\n    else:\n"
        "        eyvan_region_guard.arm_cross_region_guard_from_environment()\n"
    )


def json_error_handler(status_code: int, code: str) -> tp.Callable[[Request, Exception], tp.Awaitable[JSONResponse]]:
    async def handler(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=status_code, content={"detail": str(exc), "code": code})

    return handler


def mutation_context(request: tp.Any) -> MutationContext:
    m = request.mutation
    return MutationContext(m.idempotency_key, m.generation, m.fencing_token, correlation_id=m.correlation_id)


def require_record_field(record: tp.Mapping[str, JsonValue], key: str, detail: str) -> str:
    if (value := nonempty_str(record, key)) is None:
        raise RuntimeError(detail)
    return value


def validate_env_map(
    items: tp.Iterable[tuple[object, object]],
    *,
    label: str,
    strict_names: bool = True,
    forbid_newlines: bool = True,
    forbid_nul: bool = False,
) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw_name, raw_value in items:
        if strict_names:
            if not isinstance(raw_name, str) or not ENVIRONMENT_NAME_RE.fullmatch(raw_name):
                raise ValueError(f"{label} environment variable names must be valid shell identifiers")
        elif not isinstance(raw_name, str) or not raw_name or raw_name != raw_name.strip():
            raise ValueError(f"{label} environment variable names must be non-empty strings")
        if not isinstance(raw_value, str):
            raise ValueError(f"{label} environment variable {raw_name!r} must have a string value")
        if forbid_nul and "\x00" in raw_value:
            raise ValueError(f"{label} environment variable {raw_name!r} must not contain NUL bytes")
        if forbid_newlines and ("\n" in raw_value or "\r" in raw_value):
            raise ValueError(f"{label} environment variable {raw_name!r} must not contain a newline")
        result[raw_name] = raw_value
    return result


def utcnow() -> str:
    return datetime.now(UTC).isoformat()


def elapsed_iso_seconds(value: object, *, default: float = 0.0) -> float:
    try:
        return (datetime.now(UTC) - datetime.fromisoformat(str(value))).total_seconds()
    except (TypeError, ValueError):
        return default


def nonempty_str(mapping: tp.Mapping[str, JsonValue], key: str) -> str | None:
    return v if isinstance(v := mapping.get(key), str) and v else None


def record_name(remote_id: str) -> str:
    return hashlib.sha256(remote_id.encode("utf-8")).hexdigest()


def safe_prefixed_name(remote_id: str, *, prefix: str, suffix: str = "", label: str) -> str:
    if not isinstance(remote_id, str) or not remote_id.strip():
        raise ValueError(f"{label} submission ID must be a non-empty string")
    normalized = (SAFE_NAME_RE.sub("-", remote_id.strip()).strip(".-") or "workload")[:48].rstrip(".-") or "workload"
    return f"{prefix}-{normalized}-{hashlib.sha256(remote_id.encode('utf-8')).hexdigest()[:16]}{suffix}"


def default_runtime_dir(primary_env: str, agent_subpath: str) -> Path:
    if configured := os.getenv(primary_env):
        return Path(configured).expanduser()
    if agent_state := os.getenv("EYVAN_AGENT_STATE_DIR"):
        return Path(agent_state).expanduser() / agent_subpath
    return Path.home() / ".local" / "state" / "eyvan" / agent_subpath


def env_float(
    name: str, default: float, *, strict: bool = False, minimum: float | None = None, non_negative: bool = False
) -> float:
    if (raw := os.getenv(name)) is None:
        value = default
    else:
        try:
            value = float(raw)
        except ValueError:
            value = float("nan")
        if not math.isfinite(value) or (non_negative and value < 0.0):
            if strict:
                raise ValueError(f"{name} must be a finite numeric value, got {raw!r}")
            value = default
    return max(value, minimum) if minimum is not None else value


def env_bool(name: str, *, default: bool) -> bool:
    if (raw := os.getenv(name)) is None:
        return default
    if (norm := raw.strip().lower()) in {"1", "true", "yes", "on"}:
        return True
    if norm in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value")


def optional_int(value: str | None) -> int | None:
    if value is None or not (stripped := value.strip()):
        return None
    try:
        return int(stripped)
    except ValueError:
        return None


def open_directory_no_follow(directory: Path) -> int:
    fd = os.open(directory, DIRECTORY_OPEN_FLAGS)
    if not stat.S_ISDIR(os.fstat(fd).st_mode):
        os.close(fd)
        raise RuntimeError("runtime state path is not a directory")
    return fd


def ensure_owned_directory(directory: Path, *, mode: int = 0o700, label: str = "runtime state") -> None:
    if mode == 0o700:
        create_private_directory(directory)
    else:
        directory.mkdir(parents=True, exist_ok=True, mode=mode)
    try:
        fd = open_directory_no_follow(directory)
    except OSError:
        raise RuntimeError(f"{label} directory is unsafe") from None
    try:
        if os.fstat(fd).st_uid != os.geteuid():
            raise RuntimeError(f"{label} directory is not owned by this process identity")
        os.fchmod(fd, mode)
    finally:
        os.close(fd)


def fsync_directory(directory: Path) -> None:
    fd = open_directory_no_follow(directory)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def durable_unlink(path: Path, *, fsync_dir_fn: tp.Callable[[Path], None] | None = None) -> bool:
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    (fsync_dir_fn or fsync_directory)(path.parent)
    return True


def record_lock_path(record_path: Path) -> Path:
    return record_path.with_suffix(".lock")


@contextmanager
def file_lock(
    path: Path, *, shared: bool = False, strict: bool = True, flock_fn: tp.Callable[[int, int], None] | None = None
) -> tp.Iterator[None]:
    flock = flock_fn or fcntl.flock
    if strict:
        ensure_owned_directory(path.parent)
        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    else:
        create_private_directory(path.parent)
        flags = os.O_CREAT | os.O_RDWR
    fd = os.open(path, flags, 0o600)
    locked = False
    try:
        if strict:
            meta = os.fstat(fd)
            if not stat.S_ISREG(meta.st_mode) or meta.st_uid != os.geteuid() or meta.st_nlink != 1:
                raise RuntimeError("runtime state lock is unsafe")
        os.fchmod(fd, 0o600)
        flock(fd, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        locked = True
        yield
    finally:
        if locked:
            flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def atomic_write_text(
    path: Path,
    text: str,
    *,
    dir_mode: int = 0o700,
    file_mode: int = 0o600,
    fsync_dir: bool = True,
    durable_cleanup: bool = True,
    unlink_published_on_error: bool = False,
    guard_lock: Path | None = None,
    cleanup_error: str | None = None,
    dir_label: str = "runtime state",
    mkstemp_fn: tp.Callable[..., tuple[int, str]] | None = None,
    flock_fn: tp.Callable[[int, int], None] | None = None,
    fsync_dir_fn: tp.Callable[[Path], None] | None = None,
) -> None:
    """Atomically write UTF-8 text with fsync, mode tightening, and safe error cleanup."""
    ensure_owned_directory(path.parent, mode=dir_mode, label=dir_label)
    ctx = file_lock(guard_lock, shared=True, flock_fn=flock_fn) if guard_lock is not None else nullcontext()
    mkstemp = mkstemp_fn or tempfile.mkstemp
    fsync_dir_call = fsync_dir_fn or fsync_directory
    with ctx:
        fd, temp_name = mkstemp(prefix=f".{path.name}.", dir=path.parent)
        temp_path = Path(temp_name)
        published = False
        try:
            os.fchmod(fd, file_mode)
            stream = os.fdopen(fd, "w", encoding="utf-8")
            fd = -1
            with stream:
                stream.write(text)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_path, path)
            published = True
            if fsync_dir:
                fsync_dir_call(path.parent)
        except BaseException:
            target = path if (published and unlink_published_on_error) else (None if published else temp_path)
            if target is not None:
                try:
                    if durable_cleanup:
                        durable_unlink(target, fsync_dir_fn=fsync_dir_call)
                    else:
                        target.unlink(missing_ok=True)
                except BaseException as exc:
                    if cleanup_error:
                        raise RuntimeError(cleanup_error) from exc
                    raise
            raise
        finally:
            if fd >= 0:
                os.close(fd)


def load_json_object(path: Path, *, label: str) -> JsonObject | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if not is_json_object(payload):
        raise RuntimeError(f"{label} execution record {path} is not a JSON object")
    return payload


def required_record_int(record: tp.Mapping[str, JsonValue], field: str) -> int:
    if field not in record or isinstance(v := record[field], bool) or not isinstance(v, int):
        raise ValueError(f"record has invalid integer {field!r} field")
    return v


def required_record_str(record: tp.Mapping[str, JsonValue], field: str) -> str:
    if field not in record or not isinstance(v := record[field], str):
        raise ValueError(f"record has invalid string {field!r} field")
    return v


def parse_persisted_status(
    remote_id: str,
    record: tp.Mapping[str, JsonValue],
    *,
    label: str,
    allowed: tp.AbstractSet[ExecutionWorkloadStatus] | None = None,
    exc_cls: type[Exception] = RuntimeError,
) -> ExecutionWorkloadStatus:
    if "status" not in record:
        raise exc_cls(f"{label} execution {remote_id!r} has no persisted status")
    if not isinstance(raw_status := record["status"], str):
        raise exc_cls(f"{label} execution {remote_id!r} has a non-string persisted status")
    try:
        status = ExecutionWorkloadStatus(raw_status)
    except ValueError as exc:
        raise exc_cls(f"{label} execution {remote_id!r} has unsupported persisted status {raw_status!r}") from exc
    if allowed is not None and status not in allowed:
        raise exc_cls(f"{label} execution {remote_id!r} has unsupported durable status {status.value!r}")
    return status


def validate_record_fence(
    remote_id: str, record: tp.Mapping[str, JsonValue], context: MutationContext, *, label: str
) -> None:
    try:
        generation = required_record_int(record, "generation")
        token = required_record_str(record, "fencing_token")
    except ValueError as exc:
        raise StaleMutationError(f"{label} execution {remote_id!r} has an invalid persisted generation") from exc
    if generation != context.generation:
        raise StaleMutationError(
            f"generation {context.generation} does not own {label} execution {remote_id!r} generation {generation}"
        )
    if token != context.fencing_token:
        raise StaleMutationError(f"fencing token does not own {label} execution {remote_id!r} generation {generation}")


def extract_spec_environment(
    spec: tp.Mapping[str, JsonValue], *, label: str, strict_names: bool = False, forbid_newlines: bool = False
) -> dict[str, str]:
    runtime_env = {} if (raw_re := spec.get("runtime_env")) is None else raw_re
    if not isinstance(runtime_env, tp.Mapping):
        raise ValueError(f"{label} runtime_env must be a mapping")
    if unsupported := sorted(str(k) for k in runtime_env if k != "env_vars"):
        raise ValueError(f"{label} execution does not support runtime_env field {unsupported[0]!r}")
    legacy = runtime_env.get("env_vars") or {}
    neutral = spec.get("environment") or {}
    if not isinstance(legacy, tp.Mapping) or not isinstance(neutral, tp.Mapping):
        raise ValueError(f"{label} environment variables must be a mapping")
    result = validate_env_map(
        (*legacy.items(), *neutral.items()), label=label, strict_names=strict_names, forbid_newlines=forbid_newlines
    )
    result.setdefault("EYVAN_REPLICA_INDEX", "0")
    result.setdefault("EYVAN_REPLICA_COUNT", "1")
    return result


def validate_submit_spec(
    spec: tp.Mapping[str, JsonValue],
    context: MutationContext,
    *,
    label: str,
    strict_names: bool = False,
    forbid_newlines: bool = False,
) -> tuple[str, str, dict[str, str], JsonObject, str | None]:
    """Validate single-replica submit fields and return ``(remote_id, entrypoint, env, metadata, workload_id)``."""
    if not isinstance(entrypoint := spec.get("entrypoint"), str) or not entrypoint.strip():
        raise ValueError(f"{label} workloads require a non-empty entrypoint")
    if not isinstance(gang := spec.get("gang"), dict):
        raise ValueError(f"{label} workloads require a gang resource contract")
    if not is_strict_int(replicas := gang.get("replicas")):
        raise ValueError(f"{label} gang replicas must be an integer")
    if replicas != 1:
        raise ValueError(f"{label} execution supports exactly one replica")
    if not isinstance(gang.get("per_replica"), dict):
        raise ValueError(f"{label} gang per_replica resources must be a mapping")
    if (topology := gang.get("required_topology")) is not None and not isinstance(topology, dict):
        raise ValueError(f"{label} required topology must be a mapping")
    if topology:
        raise ValueError(f"{label} execution does not support topology constraints")
    environment = extract_spec_environment(spec, label=label, strict_names=strict_names, forbid_newlines=forbid_newlines)
    if (raw_id := spec.get("submission_id")) is not None and not isinstance(raw_id, str):
        raise ValueError(f"{label} submission ID must be a string")
    if not (remote_id := (context.idempotency_key if raw_id is None else raw_id).strip()):
        raise ValueError(f"{label} submission ID must be non-empty")
    metadata = {} if (raw_meta := spec.get("metadata")) is None else raw_meta
    if not is_json_object(metadata):
        raise ValueError(f"{label} workload metadata must be a JSON object")
    if (wl_id := metadata.get("eyvan_workload_id")) is not None and (not isinstance(wl_id, str) or not wl_id.strip()):
        raise ValueError(f"{label} eyvan_workload_id must be a non-empty string")
    return remote_id, entrypoint, environment, metadata, wl_id


def make_initial_record(
    remote_id: str,
    message: str,
    context: MutationContext,
    entrypoint: str,
    environment: tp.Mapping[str, str],
    metadata: tp.Mapping[str, JsonValue],
    **extra: JsonValue,
) -> JsonObject:
    now = utcnow()
    return {
        "remote_id": remote_id,
        "status": ExecutionWorkloadStatus.PENDING.value,
        "message": message,
        "generation": context.generation,
        "fencing_token": context.fencing_token,
        "idempotency_key": context.idempotency_key,
        "entrypoint": entrypoint,
        "environment": tp.cast(JsonObject, dict(environment)),
        "metadata": dict(metadata),
        "stop_requested": False,
        "created_at": now,
        "updated_at": now,
        "started_at": None,
        "finished_at": None,
        **extra,
    }


def retire_poll_params(*, strict: bool = False) -> tuple[float, float]:
    return (
        env_float("EYVAN_SUPERSEDE_WAIT_TIMEOUT_S", 300.0, strict=strict, minimum=0.1),
        env_float("EYVAN_SUPERSEDE_POLL_S", 0.1, strict=strict, minimum=0.01),
    )


def build_checkpoint_spec(
    remote_id: str, hook: str, environment: tp.Mapping[str, str], context: MutationContext
) -> JsonObject:
    return {
        "entrypoint": hook,
        "submission_id": context.idempotency_key,
        "environment": dict(environment),
        "gang": {"replicas": 1, "per_replica": {"cpu": 1}},
        "metadata": {"eyvan_operation": "checkpoint", "eyvan_source_job_id": remote_id},
    }


def claim_logical_workload_fence(
    path: Path,
    workload_id: str,
    remote_id: str,
    context: MutationContext,
    *,
    load_fn: tp.Callable[[Path], JsonObject | None],
    write_fn: tp.Callable[[Path, tp.Mapping[str, JsonValue]], None],
    retire_fn: tp.Callable[[str, MutationContext], None],
) -> None:
    """Advance or verify one logical workload's durable high-watermark fence."""
    predecessor: tuple[int, str, str] | None = None
    if (current := load_fn(path)) is not None:
        try:
            gen = required_record_int(current, "generation")
            cur_rid = required_record_str(current, "remote_id")
            tok = required_record_str(current, "fencing_token")
        except ValueError as exc:
            raise StaleMutationError(f"logical workload {workload_id!r} has an invalid persisted fence") from exc
        if gen < 0 or not cur_rid or not tok:
            raise StaleMutationError(f"logical workload {workload_id!r} has an invalid persisted fence")
        if context.generation < gen:
            raise StaleMutationError(
                f"generation {context.generation} is older than logical workload {workload_id!r} generation {gen}"
            )
        if context.generation == gen:
            if tok != context.fencing_token:
                raise StaleMutationError(f"fencing token does not own logical workload {workload_id!r} generation {gen}")
            if cur_rid != remote_id:
                raise StaleMutationError(
                    f"submission {remote_id!r} does not own logical workload {workload_id!r} generation {gen}"
                )
            return
        predecessor = (gen, tok, cur_rid)

    doc: JsonObject = {
        "workload_id": workload_id,
        "generation": context.generation,
        "fencing_token": context.fencing_token,
        "remote_id": remote_id,
        "updated_at": utcnow(),
    }
    if predecessor is not None:
        pred_gen, pred_token, pred_remote = predecessor
        retire_fn(
            pred_remote,
            MutationContext(f"supersede:{workload_id}:{context.generation}", pred_gen, pred_token),
        )
        doc["predecessor"] = {"generation": pred_gen, "fencing_token": pred_token, "remote_id": pred_remote}
    write_fn(path, doc)


def prepend_pythonpath(environment: dict[str, str], support_dir: str) -> None:
    parts = [p for p in environment.get("PYTHONPATH", "").split(os.pathsep) if p]
    if support_dir not in parts:
        environment["PYTHONPATH"] = os.pathsep.join([support_dir, *parts]) if parts else support_dir


def with_cross_region_pythonpath(environment: dict[str, str], support_dir: str) -> None:
    if (environment.get("EYVAN_CROSS_REGION_POLICY") or "").strip().lower() in {"warn", "ban"}:
        prepend_pythonpath(environment, support_dir)


def strip_topology_keep_cross_region(source_environment: tp.Mapping[str, str]) -> dict[str, str]:
    cleaned = without_distributed_topology_overrides(source_environment)
    for key, value in source_environment.items():
        if key == "EYVAN_HOST_REGION" or key.startswith("EYVAN_CROSS_REGION_"):
            cleaned[key] = value
    return cleaned


def checkpoint_rank(environment: tp.Mapping[str, str]) -> int | None:
    for name in ("EYVAN_DISTRIBUTED_PROCESS_ID", "JAX_PROCESS_ID"):
        if (raw := environment.get(name)) is not None:
            try:
                if (rank := int(raw)) >= 0:
                    return rank
            except ValueError:
                continue
    return None


def rank_checkpoint_uri(output_uri: str | None, rank: int | None) -> str:
    return f"{output_uri.rstrip('/')}/rank-{rank}" if output_uri and rank is not None else (output_uri or "")


def rank_profile_uri(output_uri: str | None, rank: int | None) -> str:
    if not output_uri:
        return ""
    base = f"{output_uri.rstrip('/')}/profiles"
    return base if rank is None else f"{base}/rank-{rank}"


def read_checkpoint_uri_from_record_or_receipt(
    record: tp.Mapping[str, JsonValue] | None, receipt_path: Path
) -> str | None:
    if record is not None and isinstance(stored := record.get("checkpoint_uri"), str) and stored.strip():
        return stored.strip()
    if (
        (receipt := read_checkpoint_receipt(receipt_path)) is not None
        and isinstance(uri := receipt.get("checkpoint_uri"), str)
        and uri.strip()
    ):
        return uri.strip()
    return None


def validate_container_artifact_mounts(value: tp.Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise ValueError("native worker container artifact mounts must be a list")
    mounts: list[str] = []
    for item in value:
        if not isinstance(item, str) or item != item.strip() or "\x00" in item:
            raise ValueError("native worker container artifact mounts must be trimmed NUL-free paths")
        path = PurePosixPath(item)
        if not path.is_absolute() or ".." in path.parts or str(path) == "/" or str(path).startswith("//"):
            raise ValueError("native worker container artifact mounts must be absolute non-root paths without '..'")
        mounts.append(str(path))
    if len(mounts) != len(set(mounts)):
        raise ValueError("native worker container artifact mounts must be unique")
    return tuple(mounts)


def verify_bearer_credential(authorization: str | None, secret: str | None, *, detail: str) -> None:
    if secret is None:
        return
    try:
        ok = authorization is not None and hmac.compare_digest(authorization, f"Bearer {secret}")
    except TypeError:
        ok = False
    if not ok:
        raise HTTPException(status_code=401, detail=detail)


def agent_build_from_identity() -> tp.Any:
    from eyvan.worker.agent.models import AgentBuild

    return AgentBuild.model_validate(build_identity(), from_attributes=True)


def dispatch_stage_action(
    stager: AssetStageDriver, cell_id: str, action: CellStageAction, asset: str, *, max_bytes: int
) -> AssetStageResult:
    from eyvan.worker.agent.models import CellStageAction

    if action is CellStageAction.EVICT:
        return stager.evict(cell_id, asset)
    return (stager.measure if action is CellStageAction.MEASURE else stager.stage)(cell_id, asset, max_bytes=max_bytes)


def stage_result_to_wire(asset: str, action: CellStageAction, result: AssetStageResult) -> CellStageActionResult:
    from eyvan.worker.agent.models import CellStageAction, CellStageActionResult, CellStageVerdict

    return CellStageActionResult(
        asset=asset,
        action=action,
        verdict=CellStageVerdict(result.verdict.value),
        size_bytes=0 if action is CellStageAction.EVICT else result.size_bytes,
        digest=None if action is CellStageAction.EVICT else result.digest,
        detail=result.detail[:2048],
        path=result.path,
    )


def log_page_to_wire(page: LogPage) -> JsonObject:
    return {
        "records": [tp.cast(JsonObject, dict(r.as_json())) for r in page.records],
        "next_cursor": page.next_cursor,
        "unavailable": page.unavailable,
        "detail": page.detail,
        "truncated_ranks": list(page.truncated_ranks),
    }


def reclaim_notice_payload(request: tp.Any, *, default_workload_id: str | None = None) -> JsonObject:
    fields = ("reason", "requested_by", "deadline_at", "deadline_epoch_s", "grace_seconds", "policy", "checkpoint_uri")
    return {**{f: getattr(request, f) for f in fields}, "workload_id": request.workload_id or default_workload_id}


def build_mtls_httpx_client(
    base_url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
    mtls: MutualTlsFiles | None = None,
    label: str,
    client_cls: type[httpx.Client] = httpx.Client,
) -> httpx.Client:
    if mtls is not None and httpx.URL(base_url).scheme != "https":
        raise ValueError(f"mutual TLS requires an HTTPS {label} endpoint")
    return client_cls(
        base_url=base_url,
        timeout=timeout,
        **({"headers": headers} if headers is not None else {}),
        **({"verify": client_ssl_context(mtls)} if mtls is not None else {}),
    )
