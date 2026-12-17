# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""External P8 monitor: measure the control plane from outside and post fail-closed evidence."""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import selectors
import shlex
import subprocess
import time
import typing as tp
from pathlib import Path

import click

if tp.TYPE_CHECKING:
    from eyvan.sdk.commands.state import CliSession

SOAK_EVIDENCE_PATH: tp.Final[str] = "/api/v1/system/soak-evidence"
SPEND_RECONCILIATION_INVARIANT: tp.Final[str] = "I5"
MAX_INVENTORY_OUTPUT_BYTES = 4_096
MAX_PROCESS_OUTPUT_BYTES = 1_048_576
MAX_PID_FILE_BYTES = 64
MAX_CLEANUP_CELLS = 10_000
_DIGITS = re.compile(r"[0-9]{1,19}")
_opt = click.option
_file_path = click.Path(dir_okay=False, path_type=Path)


def _bounded_int(value: object) -> int | None:
    from eyvan.soak_contract import MAX_SAFE_COUNTER

    return value if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= MAX_SAFE_COUNTER else None


def _bounded_count(text: str) -> int | None:
    s = text.strip()
    return _bounded_int(int(s)) if _DIGITS.fullmatch(s) is not None else None


def _run_command(
    argv: tp.Sequence[str], *, timeout_s: float, max_output_bytes: int = MAX_PROCESS_OUTPUT_BYTES
) -> subprocess.CompletedProcess[str] | None:
    """Capture bounded stdout/stderr streams, killing and reaping timed-out or oversized children."""
    from eyvan._internal.subprocess_env import provider_cli_env

    if not (math.isfinite(timeout_s) and timeout_s > 0 and max_output_bytes > 0):
        return None
    deadline = time.monotonic() + timeout_s
    cmd = list(argv)
    try:
        with subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=provider_cli_env()
        ) as proc:
            try:
                assert proc.stdout is not None and proc.stderr is not None
                stdout = bytearray()
                stderr = bytearray()
                with selectors.DefaultSelector() as sel:
                    for pipe, buf in ((proc.stdout, stdout), (proc.stderr, stderr)):
                        os.set_blocking(pipe.fileno(), False)
                        sel.register(pipe, selectors.EVENT_READ, buf)
                    while sel.get_map():
                        if (rem := deadline - time.monotonic()) <= 0:
                            return None
                        for key, _ in sel.select(rem):
                            buf = key.data
                            try:
                                chunk = os.read(key.fd, min(65_536, max_output_bytes + 1 - len(buf)))
                            except BlockingIOError:
                                continue
                            if not chunk:
                                sel.unregister(key.fileobj)
                            else:
                                buf.extend(chunk)
                                if len(buf) > max_output_bytes:
                                    return None
                if (rem := deadline - time.monotonic()) <= 0:
                    return None
                rc = proc.wait(timeout=rem)
                pipes = ((stdout, proc.stdout), (stderr, proc.stderr))
                out, err = (
                    b.decode(getattr(p, "encoding", None) or "utf-8").replace("\r\n", "\n").replace("\r", "\n")
                    for b, p in pipes
                )
                return subprocess.CompletedProcess(cmd, rc, out, err)
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _run_stdout(argv: tp.Sequence[str], *, timeout_s: float, limit: int = MAX_PROCESS_OUTPUT_BYTES) -> str | None:
    done = _run_command(argv, timeout_s=timeout_s, max_output_bytes=limit)
    return done.stdout if done is not None and done.returncode == 0 else None


def read_pid_file(path: Path) -> int | None:
    """Read a positive control-plane pid from ``path`` with bounded acquisition, or None."""
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_PID_FILE_BYTES + 1)
        parsed = None if len(raw) > MAX_PID_FILE_BYTES else _bounded_count(raw.decode("ascii"))
    except (OSError, UnicodeDecodeError):
        return None
    return parsed if parsed is not None and parsed > 0 else None


def measure_process_rss_bytes(pid: int, *, timeout_s: float) -> int | None:
    """Measure resident set size in bytes for ``pid`` via ``/proc`` or ``ps``."""
    with contextlib.suppress(OSError):
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                kb = _bounded_count(parts[1]) if len(parts) == 3 and parts[2].lower() == "kb" else None
                return None if kb is None else kb * 1024
    out = _run_stdout(["ps", "-o", "rss=", "-p", str(pid)], timeout_s=timeout_s)
    return None if out is None or (kb := _bounded_count(out)) is None else kb * 1024


def measure_process_fd_count(pid: int, *, timeout_s: float) -> int | None:
    """Count open file descriptors for ``pid`` via ``/proc`` or ``lsof``."""
    with contextlib.suppress(OSError):
        return _bounded_int(sum(1 for _ in os.scandir(Path(f"/proc/{pid}/fd"))))
    out = _run_stdout(["lsof", "-p", str(pid), "-F", "f"], timeout_s=timeout_s)
    if out is None:
        return None
    return _bounded_int(sum(line.startswith("f") and _bounded_count(line[1:]) is not None for line in out.splitlines()))


def measure_local_state_bytes(path: Path) -> int | None:
    """Return the byte size of the local state document, or None if unreadable."""
    try:
        return _bounded_int(path.expanduser().stat().st_size)
    except OSError:
        return None


def measure_postgres_database_bytes(database_url: str, *, timeout_s: float) -> int | None:
    """Return ``pg_database_size(current_database())`` on a short-lived connection, or None."""
    import asyncio

    from sqlalchemy import text as sql_text
    from sqlalchemy.ext.asyncio import create_async_engine

    async def _query() -> object:
        engine = create_async_engine(database_url, poolclass=None)
        try:
            async with engine.connect() as conn:
                return (await conn.execute(sql_text("SELECT pg_database_size(current_database())"))).scalar_one()
        finally:
            await engine.dispose()

    try:
        return _bounded_int(asyncio.run(asyncio.wait_for(_query(), timeout=timeout_s)))
    except Exception:
        return None


def measure_provider_inventory(command: str, *, timeout_s: float) -> int | None:
    """Run ``command`` without a shell and parse its bounded live cell count, or None."""
    try:
        argv = shlex.split(command)
    except ValueError:
        return None
    out = _run_stdout(argv, timeout_s=timeout_s, limit=MAX_INVENTORY_OUTPUT_BYTES) if argv else None
    return None if out is None or len(out) > MAX_INVENTORY_OUTPUT_BYTES else _bounded_count(out)


def read_spend_reconciled(client: tp.Any) -> bool | None:
    """Return whether invariant ``I5`` holds with zero unpriced cells, or None if unknown."""
    try:
        inv = client.request("GET", "/api/v1/system/invariants")
        billing = client.request("GET", "/api/v1/capacity/billing")
    except Exception:
        return None
    if not (isinstance(inv, dict) and isinstance(billing, dict)):
        return None
    checked = inv.get("checked")
    viols = inv.get("violations")
    if not (isinstance(checked, list) and SPEND_RECONCILIATION_INVARIANT in checked and isinstance(viols, list)):
        return None
    if inv.get("violations_truncated") is not False:
        return None
    for item in viols:
        if not isinstance(item, dict) or not isinstance(item.get("invariant"), str):
            return None
        if item["invariant"] == SPEND_RECONCILIATION_INVARIANT:
            return False
    unpriced = billing.get("unpriced_cells")
    return None if isinstance(unpriced, bool) or not isinstance(unpriced, int) or unpriced < 0 else unpriced == 0


def read_cleanup_complete(client: tp.Any) -> bool | None:
    """Return whether every listed cell is in ``deleted`` state, or None if unknown."""
    from eyvan.records import CellState

    try:
        cells = client.request("GET", "/api/v1/cells")
    except Exception:
        return None
    if not isinstance(cells, list) or len(cells) > MAX_CLEANUP_CELLS:
        return None
    known = frozenset(s.value for s in CellState)
    states = [cell.get("state") for cell in cells if isinstance(cell, dict)]
    if len(states) != len(cells) or any(not isinstance(s, str) or s not in known for s in states):
        return None
    return all(s == CellState.DELETED.value for s in states)


@click.command("soak-monitor")
@_opt("--proof-id", envvar="EYVAN_SOAK_PROOF_ID", required=True, help="Opaque sha256 proof/run identifier.")
@_opt("--control-plane-pid", type=int, help="Pid of the control-plane process to measure.")
@_opt(
    "--control-plane-pid-file",
    type=_file_path,
    help="Pid file re-read every tick, so a restarted control plane keeps being measured.",
)
@_opt("--state-path", type=_file_path, help="Local control-plane state document to size.")
@_opt("--database-url", help="PostgreSQL URL to size with pg_database_size.")
@_opt(
    "--provider-inventory-command",
    required=True,
    help="Command printing the provider's live cell count; split without a shell.",
)
@_opt("--interval-s", type=float, default=30.0, show_default=True, help="Seconds between samples.")
@_opt("--samples", type=int, default=0, show_default=True, help="Stop after N samples; 0 watches until killed.")
@_opt("--command-timeout-s", type=float, default=30.0, show_default=True, help="Bound on each external probe.")
@click.pass_obj
def soak_monitor(session: CliSession, **kw: tp.Any) -> None:
    """Measure the control plane from outside it and post proof-bound P8 evidence.

    Emits one JSON line per tick on stdout: ``emitted`` with the exact sample
    that was accepted, ``incomplete`` naming the fields that could not be
    measured, or ``not_delivered`` when the control plane did not take a
    complete sample. Exits non-zero if any tick was not an ``emitted``, so a
    bounded ``--samples`` run is usable as a check.
    """
    from eyvan.soak_contract import is_opaque_id
    from eyvan.soak_evidence import build_external_evidence_sample

    proof_id = kw["proof_id"]
    pid_arg = kw["control_plane_pid"]
    pid_file = kw["control_plane_pid_file"]
    state_path = kw["state_path"]
    database_url = kw["database_url"]
    inv_cmd = kw["provider_inventory_command"]
    interval_s = kw["interval_s"]
    samples = kw["samples"]
    t_out = kw["command_timeout_s"]
    for bad, msg in (
        (not is_opaque_id(proof_id), "--proof-id must be a lowercase sha256 opaque identifier"),
        ((pid_arg is None) == (pid_file is None), "pass exactly one of --control-plane-pid or --control-plane-pid-file"),
        (pid_arg is not None and pid_arg <= 0, "--control-plane-pid must be a positive process identifier"),
        ((state_path is None) == (database_url is None), "pass exactly one of --state-path or --database-url"),
        (not math.isfinite(interval_s) or interval_s < 0, "--interval-s must be finite and non-negative"),
        (not math.isfinite(t_out) or t_out <= 0, "--command-timeout-s must be finite and positive"),
        (samples < 0, "--samples must be zero or positive"),
    ):
        if bad:
            raise click.UsageError(msg)

    def observe_once() -> dict[str, object]:
        pid = pid_arg if pid_arg is not None else read_pid_file(pid_file)
        if state_path is not None:
            db = measure_local_state_bytes(state_path)
        else:
            db = measure_postgres_database_bytes(database_url, timeout_s=t_out)
        rss = None if pid is None else measure_process_rss_bytes(pid, timeout_s=t_out)
        fds = None if pid is None else measure_process_fd_count(pid, timeout_s=t_out)
        inv_cnt = measure_provider_inventory(inv_cmd, timeout_s=t_out)
        sample, unmeasured = build_external_evidence_sample(
            proof_id,
            rss_bytes=rss,
            fd_count=fds,
            database_bytes=db,
            spend_reconciled=read_spend_reconciled(session.client),
            provider_inventory_count=inv_cnt,
            cleanup_complete=read_cleanup_complete(session.client),
        )
        if sample is None:
            return {"outcome": "incomplete", "unmeasurable": list(unmeasured)}
        try:
            session.client.request("POST", SOAK_EVIDENCE_PATH, json=tp.cast(tp.Any, sample.as_dict()))
        except Exception:
            return {"outcome": "not_delivered", "unmeasurable": []}
        return {"outcome": "emitted", "sample": sample.as_dict()}

    incomplete = tick = 0
    with contextlib.suppress(KeyboardInterrupt):
        while samples == 0 or tick < samples:
            outcome = observe_once()
            incomplete += outcome["outcome"] != "emitted"
            click.echo(json.dumps(outcome, sort_keys=True))
            tick += 1
            if samples == 0 or tick < samples:
                time.sleep(interval_s)
    if incomplete:
        raise SystemExit(1)


def register_soak_monitor_commands(main: click.Group) -> None:
    """Attach the external evidence monitor to the CLI root."""
    main.add_command(soak_monitor)


__all__ = (
    "MAX_CLEANUP_CELLS",
    "MAX_INVENTORY_OUTPUT_BYTES",
    "MAX_PID_FILE_BYTES",
    "SOAK_EVIDENCE_PATH",
    "SPEND_RECONCILIATION_INVARIANT",
    "measure_local_state_bytes",
    "measure_postgres_database_bytes",
    "measure_process_fd_count",
    "measure_process_rss_bytes",
    "measure_provider_inventory",
    "read_cleanup_complete",
    "read_pid_file",
    "read_spend_reconciled",
    "register_soak_monitor_commands",
    "soak_monitor",
)
