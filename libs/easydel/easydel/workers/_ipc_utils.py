# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared ZMQ IPC endpoint and subprocess lifecycle utilities for EasyDeL workers.

Centralizes the ``ipc://`` socket path allocation (with ``zmq.IPC_PATH_MAX_LEN``
enforcement so macOS ``/var/folders/...`` temporary directories safely fall back
to ``/tmp``), socket file cleanup, CPU-isolated child environment construction,
startup endpoint polling, and SIGTERM/SIGKILL process reaping shared across the
auth, response-store, and tokenizer worker managers.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import typing as tp
import uuid

__all__ = (
    "build_cpu_worker_env",
    "default_ipc_dir",
    "ipc_path_max_len",
    "make_ipc_endpoint",
    "terminate_process",
    "unlink_ipc_file",
    "wait_for_endpoint",
)

_FALLBACK_IPC_DIR = "/tmp"


def ipc_path_max_len() -> int:
    """Return the maximum safe UTF-8 byte length for a ZMQ ``ipc://`` socket path."""
    try:
        import zmq

        limit = getattr(zmq, "IPC_PATH_MAX_LEN", None)
        if isinstance(limit, int) and limit > 0:
            return limit
    except Exception:
        pass
    return 103 if sys.platform == "darwin" else 107


def _is_writable_dir(path: str) -> bool:
    return os.path.isdir(path) and os.access(path, os.W_OK | os.X_OK)


def default_ipc_dir(*, probe_prefix: str = "responses", max_len: int | None = None) -> str:
    """Return a writable temporary directory whose ZMQ IPC paths fit ``zmq.IPC_PATH_MAX_LEN``.

    On macOS, ``tempfile.gettempdir()`` commonly resolves to a long
    ``/var/folders/.../T`` path that pushes ``easydel_<prefix>_<uuid>.sock``
    past ``zmq.IPC_PATH_MAX_LEN`` (103 bytes). When the system temp directory
    would exceed the limit, falls back to ``/tmp`` if writable.

    Args:
        probe_prefix: Representative filename prefix used for the length check.
        max_len: Optional explicit socket path byte limit override.

    Returns:
        Directory path suitable for hosting ``ipc://`` socket files.
    """
    limit = ipc_path_max_len() if max_len is None else int(max_len)
    temp_dir = tempfile.gettempdir()
    probe_path = os.path.join(temp_dir, f"easydel_{probe_prefix}_{'0' * 32}.sock")
    if len(probe_path.encode("utf-8")) <= limit:
        return temp_dir
    if _is_writable_dir(_FALLBACK_IPC_DIR):
        return _FALLBACK_IPC_DIR
    return temp_dir


def make_ipc_endpoint(
    ipc_dir: str | None,
    prefix: str,
    *,
    max_len: int | None = None,
) -> str:
    """Allocate a unique ``ipc://`` endpoint guaranteed to fit ``zmq.IPC_PATH_MAX_LEN``.

    Args:
        ipc_dir: Preferred directory for the socket file, or ``None`` to use
            :func:`default_ipc_dir`.
        prefix: Short slug embedded in the filename (e.g. ``"auth"``,
            ``"responses"``, ``"tokenizer"``).
        max_len: Optional explicit maximum UTF-8 byte length for the filesystem
            socket path (defaults to :func:`ipc_path_max_len`).

    Returns:
        A ZMQ ``ipc://`` endpoint URI whose underlying socket path length does
        not exceed the platform limit.

    Raises:
        ValueError: If no directory/filename combination can fit within ``max_len``.
    """
    limit = ipc_path_max_len() if max_len is None else int(max_len)
    target_dir = ipc_dir or default_ipc_dir(probe_prefix=prefix, max_len=limit)
    token = uuid.uuid4().hex
    file_path = os.path.join(target_dir, f"easydel_{prefix}_{token}.sock")

    if len(file_path.encode("utf-8")) > limit:
        candidate_dirs = [target_dir]
        if target_dir != _FALLBACK_IPC_DIR and _is_writable_dir(_FALLBACK_IPC_DIR):
            candidate_dirs.append(_FALLBACK_IPC_DIR)

        resolved_dir: str | None = None
        resolved_path: str | None = None
        for candidate_dir in candidate_dirs:
            for filename in (
                f"easydel_{prefix}_{token}.sock",
                f"ed_{prefix[:8]}_{token[:12]}.sock",
                f"ed_{token[:12]}.sock",
                f"e_{token[:8]}.sock",
            ):
                candidate_path = os.path.join(candidate_dir, filename)
                if len(candidate_path.encode("utf-8")) <= limit:
                    resolved_dir = candidate_dir
                    resolved_path = candidate_path
                    break
            if resolved_path is not None:
                break

        if resolved_dir is None or resolved_path is None:
            raise ValueError(f"Cannot construct an IPC socket path within {limit} bytes for directory {target_dir!r}.")
        target_dir = resolved_dir
        file_path = resolved_path

    os.makedirs(target_dir, exist_ok=True)
    return f"ipc://{file_path}"


def unlink_ipc_file(endpoint: str | None, *, log: tp.Any = None) -> None:
    """Remove the socket file backing an ``ipc://`` endpoint if it exists.

    Args:
        endpoint: Endpoint URI (non-IPC and ``None`` values are ignored).
        log: Optional logger for debug confirmation on removal.
    """
    if not endpoint or not endpoint.startswith("ipc://"):
        return
    path = endpoint[len("ipc://") :]
    try:
        os.unlink(path)
        if log is not None:
            log.debug(f"Cleaned up IPC file: {path}")
    except FileNotFoundError:
        pass


def build_cpu_worker_env(base_env: tp.Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a child environment forcing CPU-only JAX without distributed init.

    Args:
        base_env: Optional base environment mapping; defaults to ``os.environ``.

    Returns:
        A fresh ``dict[str, str]`` safe to pass to :class:`subprocess.Popen`.
    """
    env = dict(os.environ if base_env is None else base_env)
    # Module startup imports EasyDeL before worker_main can isolate JAX.
    # Override model-process settings before any child imports run.
    env["JAX_PLATFORMS"] = "cpu"
    env["JAX_PLATFORM_NAME"] = "cpu"
    env["ENABLE_DISTRIBUTED_INIT"] = "0"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def wait_for_endpoint(
    endpoint: str,
    process: subprocess.Popen | None,
    *,
    timeout: float,
    worker_name: str,
    timeout_hint: str | None = None,
    clock: tp.Callable[[], float] | None = None,
    sleep: tp.Callable[[float], None] | None = None,
    log: tp.Any = None,
) -> None:
    """Block until a worker binds to ``endpoint``, exits early, or times out.

    Args:
        endpoint: ZMQ endpoint URI the worker is expected to bind.
        process: Spawned worker process, or ``None`` to skip liveness checks.
        timeout: Maximum seconds to wait before raising :class:`TimeoutError`.
        worker_name: Human-readable worker label (e.g. ``"auth"``, ``"tokenizer"``).
        timeout_hint: Optional remediation hint appended to the timeout message.
        clock: Optional wall-clock callable (defaults to ``time.time``).
        sleep: Optional sleep callable (defaults to ``time.sleep``).
        log: Optional logger for wait/bound status messages.

    Raises:
        RuntimeError: If ``process`` exits before binding.
        TimeoutError: If the socket file does not appear before ``timeout``.
    """
    now = time.time if clock is None else clock
    wait = time.sleep if sleep is None else sleep
    deadline = now() + timeout
    path = endpoint[len("ipc://") :] if endpoint.startswith("ipc://") else None
    if log is not None:
        log.info(f"Waiting for {worker_name} worker to bind to {endpoint}")
    while now() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(
                f"{worker_name.capitalize()} worker process for {endpoint} exited with code {process.returncode}"
            )
        if path and os.path.exists(path):
            if log is not None:
                log.info(f"{worker_name.capitalize()} worker bound to {endpoint}")
            return
        wait(0.05)
    pid_text = f" (pid={process.pid})" if process is not None and process.poll() is None else ""
    suffix = f" {timeout_hint}" if timeout_hint else ""
    raise TimeoutError(
        f"Timed out waiting {timeout:.1f}s for {worker_name} worker to bind to {endpoint}{pid_text}.{suffix}"
    )


def terminate_process(
    process: subprocess.Popen | None,
    *,
    worker_name: str = "worker",
    grace_timeout: float = 0.0,
    terminate_timeout: float = 5.0,
    log: tp.Any = None,
) -> None:
    """Terminate and reap a worker subprocess (optional grace wait -> SIGTERM -> SIGKILL -> wait).

    Args:
        process: Subprocess handle to terminate, or ``None`` (no-op).
        worker_name: Human-readable label for log messages.
        grace_timeout: Optional seconds to wait for an already-signaled worker
            to exit cleanly before sending ``SIGTERM``.
        terminate_timeout: Seconds to wait after ``SIGTERM`` before escalating
            to ``SIGKILL``.
        log: Optional logger for termination / escalation messages.
    """
    if process is None:
        return
    if grace_timeout > 0 and process.poll() is None:
        try:
            process.wait(timeout=grace_timeout)
        except subprocess.TimeoutExpired:
            pass
    if process.poll() is None:
        if log is not None:
            log.info(f"Terminating {worker_name} worker process")
        try:
            process.terminate()
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=terminate_timeout)
        except subprocess.TimeoutExpired:
            if log is not None:
                log.warning(
                    "%s worker process (pid=%s) did not exit after SIGTERM; sending SIGKILL.",
                    worker_name.capitalize(),
                    getattr(process, "pid", None),
                )
            try:
                process.kill()
            except ProcessLookupError:
                pass
            process.wait()
    else:
        process.wait()
