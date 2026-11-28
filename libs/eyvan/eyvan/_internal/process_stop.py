# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Verified process shutdown helpers shared by local daemon and cell-agent supervisors."""

from __future__ import annotations

import typing as tp
from pathlib import Path

from eyvan._internal.compat import StrEnum

Clock: tp.TypeAlias = tp.Callable[[], float]
Sleeper: tp.TypeAlias = tp.Callable[[float], None]
ProcessLiveness: tp.TypeAlias = tp.Callable[[int], bool]
ProcessTerminator: tp.TypeAlias = tp.Callable[[int], None]
ProcessKiller: tp.TypeAlias = tp.Callable[[int], None]
ProcessVerifier: tp.TypeAlias = tp.Callable[[int], bool]


class VerifiedProcessStopOutcome(StrEnum):
    """Result of stopping a process whose identity was checked before signalling it."""

    STOPPED = "stopped"
    PROCESS_CHANGED = "process_changed"
    TIMED_OUT = "timed_out"


def single_option_value(arguments: tuple[str, ...], option: str) -> str | None:
    """Return an unambiguous command-line option value, if it is present exactly once."""

    values = tuple(arguments[index + 1] for index, value in enumerate(arguments[:-1]) if value == option)
    if len(values) != 1:
        return None
    return values[0]


def _wait_for_process_exit(
    pid: int,
    *,
    process_liveness: ProcessLiveness,
    timeout_s: float,
    poll_interval_s: float,
    clock: Clock,
    sleeper: Sleeper,
) -> bool:
    """Wait for one PID to exit without sending any additional signals."""

    deadline = clock() + timeout_s
    while process_liveness(pid):
        remaining = deadline - clock()
        if remaining <= 0:
            return False
        sleeper(min(poll_interval_s, remaining))
    return True


def stop_verified_process(
    pid: int,
    *,
    process_liveness: ProcessLiveness,
    process_verifier: ProcessVerifier,
    process_terminator: ProcessTerminator,
    process_killer: ProcessKiller,
    graceful_timeout_s: float,
    forced_timeout_s: float,
    poll_interval_s: float,
    clock: Clock,
    sleeper: Sleeper,
) -> VerifiedProcessStopOutcome:
    """Stop a verified owned PID, escalating only after it ignores graceful shutdown.

    The process command is verified again immediately before ``SIGKILL``. This
    prevents a recycled PID from receiving a forced signal after the original
    Eyvan process has exited.
    """

    try:
        process_terminator(pid)
    except ProcessLookupError:
        return VerifiedProcessStopOutcome.STOPPED
    if _wait_for_process_exit(
        pid,
        process_liveness=process_liveness,
        timeout_s=graceful_timeout_s,
        poll_interval_s=poll_interval_s,
        clock=clock,
        sleeper=sleeper,
    ):
        return VerifiedProcessStopOutcome.STOPPED
    if not process_verifier(pid):
        return VerifiedProcessStopOutcome.PROCESS_CHANGED
    try:
        process_killer(pid)
    except ProcessLookupError:
        return VerifiedProcessStopOutcome.STOPPED
    if _wait_for_process_exit(
        pid,
        process_liveness=process_liveness,
        timeout_s=forced_timeout_s,
        poll_interval_s=poll_interval_s,
        clock=clock,
        sleeper=sleeper,
    ):
        return VerifiedProcessStopOutcome.STOPPED
    return VerifiedProcessStopOutcome.TIMED_OUT


def stop_recorded_managed_process(
    pid: int,
    *,
    endpoint_url: str,
    log_path: Path,
    process_label: str,
    error_type: type[Exception],
    process_liveness: ProcessLiveness,
    process_verifier: ProcessVerifier,
    process_terminator: ProcessTerminator,
    process_killer: ProcessKiller,
    graceful_timeout_s: float,
    forced_timeout_s: float,
    poll_interval_s: float,
    clock: Clock,
    sleeper: Sleeper,
) -> None:
    """Verify and stop one recorded locally managed Eyvan process, raising ``error_type`` on failure."""

    if not process_liveness(pid):
        return
    if not process_verifier(pid):
        raise error_type(
            f"the recorded PID {pid} for {endpoint_url} is not the expected {process_label} process; refusing to stop it"
        )
    try:
        outcome = stop_verified_process(
            pid,
            process_liveness=process_liveness,
            process_verifier=process_verifier,
            process_terminator=process_terminator,
            process_killer=process_killer,
            graceful_timeout_s=graceful_timeout_s,
            forced_timeout_s=forced_timeout_s,
            poll_interval_s=poll_interval_s,
            clock=clock,
            sleeper=sleeper,
        )
    except ProcessLookupError:
        return
    except PermissionError as exc:
        raise error_type(f"could not stop the recorded {process_label} PID {pid}: permission denied") from exc
    except OSError as exc:
        raise error_type(f"could not stop the recorded {process_label} PID {pid}: {exc}") from exc
    if outcome is VerifiedProcessStopOutcome.TIMED_OUT:
        raise error_type(f"the recorded {process_label} PID {pid} did not exit after forced restart. See {log_path}.")


__all__ = (
    "Clock",
    "ProcessKiller",
    "ProcessLiveness",
    "ProcessTerminator",
    "ProcessVerifier",
    "Sleeper",
    "VerifiedProcessStopOutcome",
    "single_option_value",
    "stop_recorded_managed_process",
    "stop_verified_process",
)
