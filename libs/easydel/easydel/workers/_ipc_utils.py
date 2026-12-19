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

"""Shared ZMQ IPC endpoint and subprocess lifecycle utilities for EasyDeL workers."""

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
    """Return a writable temp directory whose ZMQ IPC paths fit ``zmq.IPC_PATH_MAX_LEN``."""
    limit = ipc_path_max_len() if max_len is None else int(max_len)
    temp_dir = tempfile.gettempdir()
    if len(os.path.join(temp_dir, f"easydel_{probe_prefix}_{'0' * 32}.sock").encode("utf-8")) <= limit:
        return temp_dir
    return _FALLBACK_IPC_DIR if _is_writable_dir(_FALLBACK_IPC_DIR) else temp_dir


def make_ipc_endpoint(ipc_dir: str | None, prefix: str, *, max_len: int | None = None) -> str:
    """Allocate a unique ``ipc://`` endpoint guaranteed to fit ``zmq.IPC_PATH_MAX_LEN``."""
    limit = ipc_path_max_len() if max_len is None else int(max_len)
    target_dir = ipc_dir or default_ipc_dir(probe_prefix=prefix, max_len=limit)
    token = uuid.uuid4().hex
    file_path = os.path.join(target_dir, f"easydel_{prefix}_{token}.sock")

    if len(file_path.encode("utf-8")) > limit:
        dirs = [target_dir] + (
            [_FALLBACK_IPC_DIR] if target_dir != _FALLBACK_IPC_DIR and _is_writable_dir(_FALLBACK_IPC_DIR) else []
        )
        names = (
            f"easydel_{prefix}_{token}.sock",
            f"ed_{prefix[:8]}_{token[:12]}.sock",
            f"ed_{token[:12]}.sock",
            f"e_{token[:8]}.sock",
        )
        resolved = next(
            ((d, os.path.join(d, n)) for d in dirs for n in names if len(os.path.join(d, n).encode("utf-8")) <= limit),
            None,
        )
        if resolved is None:
            raise ValueError(f"Cannot construct an IPC socket path within {limit} bytes for directory {target_dir!r}.")
        target_dir, file_path = resolved

    os.makedirs(target_dir, exist_ok=True)
    return f"ipc://{file_path}"


def unlink_ipc_file(endpoint: str | None, *, log: tp.Any = None) -> None:
    """Remove the socket file backing an ``ipc://`` endpoint if it exists."""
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
    """Return a child environment forcing CPU-only JAX without distributed init."""
    env = dict(os.environ if base_env is None else base_env)
    env.update(
        JAX_PLATFORMS="cpu", JAX_PLATFORM_NAME="cpu", ENABLE_DISTRIBUTED_INIT="0", XLA_PYTHON_CLIENT_PREALLOCATE="false"
    )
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
    """Block until a worker binds to ``endpoint``, exits early, or times out."""
    now, wait = clock or time.time, sleep or time.sleep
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


def _signal_quiet(fn: tp.Callable[[], None]) -> None:
    try:
        fn()
    except ProcessLookupError:
        pass


def terminate_process(
    process: subprocess.Popen | None,
    *,
    worker_name: str = "worker",
    grace_timeout: float = 0.0,
    terminate_timeout: float = 5.0,
    log: tp.Any = None,
) -> None:
    """Terminate and reap a worker subprocess (grace wait -> SIGTERM -> SIGKILL -> wait)."""
    if process is None:
        return
    if grace_timeout > 0 and process.poll() is None:
        try:
            process.wait(timeout=grace_timeout)
        except subprocess.TimeoutExpired:
            pass
    if process.poll() is not None:
        process.wait()
        return
    if log is not None:
        log.info(f"Terminating {worker_name} worker process")
    _signal_quiet(process.terminate)
    try:
        process.wait(timeout=terminate_timeout)
    except subprocess.TimeoutExpired:
        if log is not None:
            log.warning(
                "%s worker process (pid=%s) did not exit after SIGTERM; sending SIGKILL.",
                worker_name.capitalize(),
                getattr(process, "pid", None),
            )
        _signal_quiet(process.kill)
        process.wait()
