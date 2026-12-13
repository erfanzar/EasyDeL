# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Standalone JAX distributed initialization and locality guard for staged worker sitecustomize."""

from __future__ import annotations

import os
import sys
import time
import typing as tp

DEFAULT_HEARTBEAT_TIMEOUT_S, DEFAULT_INITIALIZATION_TIMEOUT_S = 900, 600
INITIALIZATION_TIMEOUT_ENV = "EYVAN_JAX_INIT_TIMEOUT_S"
HEARTBEAT_TIMEOUT_ENV = "EYVAN_JAX_HEARTBEAT_TIMEOUT_S"
FATAL_INITIALIZATION_ENV = "EYVAN_JAX_INIT_FATAL"

GANG_INITIALIZATION_DEADLINE_EXIT_CODE = 93
GANG_INITIALIZATION_ERROR_EXIT_CODE = 94
CROSS_REGION_TRANSFER_BANNED_EXIT_CODE = 95
CROSS_REGION_TRANSFER_BANNED_MARKER = "eyvan-cross-region-transfer-banned"
CROSS_REGION_TRANSFER_BANNED_REASON = "cross-region-transfer-banned"
GANG_INITIALIZATION_JOINED_MARKER = "eyvan-gang-init-joined"
GANG_INITIALIZATION_FAILED_MARKER = "eyvan-gang-init-failed"
GANG_NEVER_FORMED_REASON = "gang-init-never-formed"

_DEADLINE_FRACTION, _ERROR_DETAIL_LIMIT = 0.95, 240
_OPTIONAL_INITIALIZE_ARGUMENTS = frozenset(("heartbeat_timeout_seconds", "initialization_timeout"))
terminate_rank: tp.Callable[[int], tp.NoReturn] = os._exit


def _arm_cross_region_guard(environment: tp.Mapping[str, str]) -> None:
    policy = (environment.get("EYVAN_CROSS_REGION_POLICY") or "").strip().lower()
    if not policy or policy == "allow":
        return
    try:
        from eyvan_region_guard import arm_cross_region_guard_from_environment  # type: ignore[import-not-found]
    except ImportError:
        try:
            from eyvan.storage._region_guard import arm_cross_region_guard_from_environment
        except ImportError:
            return
    arm_cross_region_guard_from_environment(environment)


def _scrub_gce_topology_overrides(environment: tp.MutableMapping[str, str]) -> None:
    try:
        from eyvan_distributed_environment import remove_gce_tpu_topology_overrides  # type: ignore[import-not-found]
    except ImportError:
        from eyvan.worker.distributed_environment import remove_gce_tpu_topology_overrides
    remove_gce_tpu_topology_overrides(environment)


class GangInitializationPolicy:
    """Coordination deadlines applied to one multi-host workload (manual class for staged exec)."""

    __slots__ = ("fatal", "heartbeat_timeout_s", "initialization_timeout_s")

    def __init__(
        self,
        initialization_timeout_s: int = DEFAULT_INITIALIZATION_TIMEOUT_S,
        heartbeat_timeout_s: int = DEFAULT_HEARTBEAT_TIMEOUT_S,
        fatal: bool = True,
    ) -> None:
        for name, value in (
            ("initialization_timeout_s", initialization_timeout_s),
            ("heartbeat_timeout_s", heartbeat_timeout_s),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"gang {name} must be an integer number of seconds")
            if value <= 0:
                raise ValueError(f"gang {name} must be positive")
        if not isinstance(fatal, bool):
            raise ValueError("gang initialization fatality must be a boolean")
        self.initialization_timeout_s, self.heartbeat_timeout_s, self.fatal = (
            initialization_timeout_s,
            heartbeat_timeout_s,
            fatal,
        )

    def __repr__(self) -> str:
        return (
            f"GangInitializationPolicy(initialization_timeout_s={self.initialization_timeout_s}, "
            f"heartbeat_timeout_s={self.heartbeat_timeout_s}, fatal={self.fatal})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GangInitializationPolicy):
            return NotImplemented
        return (self.initialization_timeout_s, self.heartbeat_timeout_s, self.fatal) == (
            other.initialization_timeout_s,
            other.heartbeat_timeout_s,
            other.fatal,
        )

    def __hash__(self) -> int:
        return hash((self.initialization_timeout_s, self.heartbeat_timeout_s, self.fatal))

    def environment(self) -> dict[str, str]:
        return {
            INITIALIZATION_TIMEOUT_ENV: str(self.initialization_timeout_s),
            HEARTBEAT_TIMEOUT_ENV: str(self.heartbeat_timeout_s),
            FATAL_INITIALIZATION_ENV: "1" if self.fatal else "0",
        }


DEFAULT_GANG_INITIALIZATION = GangInitializationPolicy()


def gang_initialization_outcome(exit_status: int | None) -> str | None:
    if exit_status == GANG_INITIALIZATION_DEADLINE_EXIT_CODE:
        return "deadline"
    return "error" if exit_status == GANG_INITIALIZATION_ERROR_EXIT_CODE else None


def gang_formation_failure_reason(
    *, deadline_s: int, deadline_ranks: tp.Sequence[int], error_ranks: tp.Sequence[int]
) -> str:
    parts: list[str] = []
    if deadline_ranks:
        parts.append(
            f"rank(s) {', '.join(str(r) for r in sorted(deadline_ranks))} "
            f"waited the full {deadline_s}s initialization deadline"
        )
    if error_ranks:
        parts.append(
            f"rank(s) {', '.join(str(r) for r in sorted(error_ranks))} failed to join before the {deadline_s}s deadline"
        )
    detail = "; ".join(parts) if parts else f"no rank joined within the {deadline_s}s deadline"
    return (
        f"{GANG_NEVER_FORMED_REASON}: the gang never formed -- {detail}. "
        f"Each rank's observed wait is on its {GANG_INITIALIZATION_FAILED_MARKER} log line."
    )


def extract_cross_region_ban_marker(text: str | None) -> str | None:
    if not text:
        return None
    for line in reversed(text.splitlines()):
        if (idx := line.find(CROSS_REGION_TRANSFER_BANNED_MARKER)) != -1:
            detail = (
                line[idx + len(CROSS_REGION_TRANSFER_BANNED_MARKER) :]
                .strip()
                .replace("\r", " ")
                .replace("\n", " ")[:400]
            )
            return detail or CROSS_REGION_TRANSFER_BANNED_MARKER
    return None


def cross_region_ban_failure_reason(*, banned_ranks: tp.Sequence[int], marker_detail: str | None = None) -> str:
    ranks = ", ".join(str(r) for r in sorted(set(banned_ranks)))
    if marker_detail:
        return (
            f"{CROSS_REGION_TRANSFER_BANNED_REASON}: rank(s) {ranks} blocked ({marker_detail})."
            if ranks
            else f"{CROSS_REGION_TRANSFER_BANNED_REASON}: {marker_detail}."
        )
    subject = f"rank(s) {ranks}" if ranks else "workload"
    return (
        f"{CROSS_REGION_TRANSFER_BANNED_REASON}: {subject} terminated with exit code "
        f"{CROSS_REGION_TRANSFER_BANNED_EXIT_CODE}."
    )


def _timeout(name: str, default: int) -> int:
    if not (raw := os.getenv(name)):
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer number of seconds") from exc
    if value <= 0:
        raise RuntimeError(f"{name} must be positive")
    return value


def _fatal_initialization() -> bool:
    raw = os.getenv(FATAL_INITIALIZATION_ENV, "")
    if raw in {"", "0", "false", "False"}:
        return False
    if raw in {"1", "true", "True"}:
        return True
    raise RuntimeError(f"{FATAL_INITIALIZATION_ENV} must be 0 or 1")


def _emit(line: str) -> None:
    try:
        if (stream := sys.stderr) is not None:
            stream.write(f"{line}\n")
            stream.flush()
    except Exception:
        return


def _supported_arguments(initialize: tp.Callable[..., tp.Any], arguments: tp.Mapping[str, tp.Any]) -> dict[str, tp.Any]:
    import inspect

    try:
        parameters = inspect.signature(initialize).parameters
    except (TypeError, ValueError):
        return dict(arguments)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return dict(arguments)
    supported: dict[str, tp.Any] = {}
    for name, value in arguments.items():
        if name in parameters or name not in _OPTIONAL_INITIALIZE_ARGUMENTS:
            supported[name] = value
        else:
            print(
                f"eyvan: this JAX's distributed.initialize() does not accept {name}; joining without it",
                file=sys.stderr,
                flush=True,
            )
    return supported


def _initialize_distributed(
    distributed: tp.Any, arguments: tp.Mapping[str, tp.Any], *, deadline_s: int, fatal: bool
) -> None:
    rank, processes, started = (
        os.getenv("JAX_PROCESS_ID") or "unknown",
        os.getenv("JAX_PROCESS_COUNT") or "unknown",
        time.monotonic(),
    )
    try:
        distributed.initialize(**_supported_arguments(distributed.initialize, arguments))
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as error:
        waited = time.monotonic() - started
        outcome = "deadline" if waited >= deadline_s * _DEADLINE_FRACTION else "error"
        detail = f"{type(error).__name__}: {error}".replace("\n", " ").replace("\r", " ")[:_ERROR_DETAIL_LIMIT]
        _emit(
            f"{GANG_INITIALIZATION_FAILED_MARKER} rank={rank} processes={processes} "
            f"waited_s={waited:.1f} deadline_s={deadline_s} outcome={outcome} error={detail}"
        )
        if fatal:
            terminate_rank(
                GANG_INITIALIZATION_DEADLINE_EXIT_CODE if outcome == "deadline" else GANG_INITIALIZATION_ERROR_EXIT_CODE
            )
        raise
    _emit(
        f"{GANG_INITIALIZATION_JOINED_MARKER} rank={rank} processes={processes} "
        f"waited_s={time.monotonic() - started:.1f} deadline_s={deadline_s}"
    )


def initialize_worker_runtime(environment: tp.MutableMapping[str, str] | None = None) -> None:
    """Arm locality guards, scrub GCE overrides when needed, and initialize JAX."""
    target = os.environ if environment is None else environment
    _arm_cross_region_guard(target)
    if target.get("EYVAN_JAX_CLUSTER_DETECTION") == "gcetpu":
        _scrub_gce_topology_overrides(target)
    initialize_from_environment()


def initialize_from_environment() -> None:
    """Initialize JAX from Eyvan's explicit multi-host environment."""
    if os.getenv("EYVAN_JAX_MULTIHOST") != "1":
        return
    os.environ.pop("EYVAN_JAX_MULTIHOST", None)
    deadline_s = _timeout(INITIALIZATION_TIMEOUT_ENV, DEFAULT_INITIALIZATION_TIMEOUT_S)
    heartbeat_s = _timeout(HEARTBEAT_TIMEOUT_ENV, DEFAULT_HEARTBEAT_TIMEOUT_S)
    fatal, detection_method = _fatal_initialization(), os.getenv("EYVAN_JAX_CLUSTER_DETECTION", "explicit")
    if detection_method == "gcetpu":
        args: dict[str, tp.Any] = {
            "cluster_detection_method": "gcetpu",
            "initialization_timeout": deadline_s,
            "heartbeat_timeout_seconds": heartbeat_s,
        }
    elif detection_method == "explicit":
        coord, proc_count, proc_id = (
            os.getenv("JAX_COORDINATOR_ADDRESS"),
            os.getenv("JAX_PROCESS_COUNT"),
            os.getenv("JAX_PROCESS_ID"),
        )
        if not coord or proc_count is None or proc_id is None:
            raise RuntimeError("Eyvan multi-host JAX workload is missing distributed process configuration")
        try:
            num_processes, rank = int(proc_count), int(proc_id)
        except ValueError as exc:
            raise RuntimeError("Eyvan multi-host JAX process configuration must be integers") from exc
        if num_processes == 1 and rank == 0:
            return
        if num_processes < 1 or rank < 0 or rank >= num_processes:
            raise RuntimeError("Eyvan multi-host JAX process configuration is invalid")
        args = {
            "coordinator_address": coord,
            "num_processes": num_processes,
            "process_id": rank,
            "cluster_detection_method": "deactivate",
            "initialization_timeout": deadline_s,
            "heartbeat_timeout_seconds": heartbeat_s,
        }
    else:
        raise RuntimeError(f"Eyvan does not support JAX cluster detection method {detection_method!r}")
    import jax

    if not jax.distributed.is_initialized():
        _initialize_distributed(jax.distributed, args, deadline_s=deadline_s, fatal=fatal)


__all__ = (
    "CROSS_REGION_TRANSFER_BANNED_EXIT_CODE",
    "CROSS_REGION_TRANSFER_BANNED_MARKER",
    "CROSS_REGION_TRANSFER_BANNED_REASON",
    "DEFAULT_GANG_INITIALIZATION",
    "DEFAULT_HEARTBEAT_TIMEOUT_S",
    "DEFAULT_INITIALIZATION_TIMEOUT_S",
    "FATAL_INITIALIZATION_ENV",
    "GANG_INITIALIZATION_DEADLINE_EXIT_CODE",
    "GANG_INITIALIZATION_ERROR_EXIT_CODE",
    "GANG_INITIALIZATION_FAILED_MARKER",
    "GANG_INITIALIZATION_JOINED_MARKER",
    "GANG_NEVER_FORMED_REASON",
    "HEARTBEAT_TIMEOUT_ENV",
    "INITIALIZATION_TIMEOUT_ENV",
    "GangInitializationPolicy",
    "cross_region_ban_failure_reason",
    "extract_cross_region_ban_marker",
    "gang_formation_failure_reason",
    "gang_initialization_outcome",
    "initialize_from_environment",
    "initialize_worker_runtime",
)
