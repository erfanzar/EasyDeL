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

"""Unified ZeroMQ RPC client, worker server, subprocess supervisor, and atomic JSON storage helpers."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import traceback
import typing as tp
import weakref
from pathlib import Path

import zmq

from ._ipc_utils import (
    build_cpu_worker_env,
    default_ipc_dir,
    make_ipc_endpoint,
    terminate_process,
    unlink_ipc_file,
    wait_for_endpoint,
)

__all__ = (
    "RpcHandler",
    "ZmqRpcClient",
    "ZmqWorkerSupervisor",
    "atomic_write_bytes",
    "atomic_write_json",
    "cleanup_supervised_worker",
    "dispatch_rpc_command",
    "is_parent_alive",
    "read_json_with_backup",
    "serve_zmq_rpc_worker",
    "supervisor_attr",
)

ClientT = tp.TypeVar("ClientT")
RpcHandler = tp.Callable[[tp.Any, dict[str, tp.Any]], dict[str, tp.Any]]


def _companion(path: Path, suffix: str, *, append_suffix: bool) -> Path:
    return path.with_suffix(path.suffix + suffix) if append_suffix else path.with_suffix(suffix)


def atomic_write_bytes(
    path: Path, data: bytes, *, keep_backup: bool = False, append_suffix: bool = True, log: tp.Any = None
) -> None:
    """Atomically write ``data`` to ``path`` via a sibling temp file and optional ``.bak`` retention."""
    temp_path = _companion(path, ".tmp", append_suffix=append_suffix)
    backup_path = _companion(path, ".bak", append_suffix=append_suffix)
    try:
        temp_path.write_bytes(data)
        if path.exists():
            backup_path.unlink(missing_ok=True)
            path.rename(backup_path)
        temp_path.rename(path)
        if not keep_backup:
            backup_path.unlink(missing_ok=True)
        if log is not None:
            log.debug(f"Successfully saved: {path}")
    except BaseException as exc:
        if log is not None:
            log.error(f"Failed to write {path}: {exc}")
        if backup_path.exists() and not path.exists():
            backup_path.rename(path)
        raise
    finally:
        temp_path.unlink(missing_ok=True)


def atomic_write_json(
    path: Path,
    payload: tp.Any,
    *,
    keep_backup: bool = True,
    append_suffix: bool = False,
    indent: int | None = 2,
    log: tp.Any = None,
) -> None:
    """Serialize ``payload`` as UTF-8 JSON and write it atomically."""
    raw = json.dumps(payload, indent=indent, ensure_ascii=False).encode("utf-8")
    atomic_write_bytes(path, raw, keep_backup=keep_backup, append_suffix=append_suffix, log=log)


def read_json_with_backup(
    path: Path,
    *,
    append_suffix: bool = False,
    restore_primary: bool = True,
    validator: tp.Callable[[tp.Any], tp.Any] | None = None,
    log: tp.Any = None,
) -> tuple[tp.Any, bool]:
    """Load JSON from ``path``, falling back to ``.bak`` and restoring primary if recovered."""
    for is_backup, candidate in ((False, path), (True, _companion(path, ".bak", append_suffix=append_suffix))):
        if not candidate.exists():
            continue
        try:
            raw = json.loads(candidate.read_text(encoding="utf-8"))
            result = validator(raw) if validator is not None else raw
            if is_backup and restore_primary:
                path.write_text(json.dumps(raw), encoding="utf-8")
            return result, True
        except Exception as exc:
            if log is not None:
                log.error(f"Failed to load {'backup' if is_backup else 'primary'} JSON {candidate}: {exc}")
    return None, False


def is_parent_alive(parent_pid: int) -> bool:
    """Return whether ``parent_pid`` is still this worker's live parent process."""
    if parent_pid <= 0 or os.getppid() != parent_pid:
        return False
    try:
        os.kill(parent_pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def dispatch_rpc_command(
    handlers: tp.Mapping[str, RpcHandler], state: tp.Any, message: dict[str, tp.Any]
) -> tuple[dict[str, tp.Any], bool]:
    """Dispatch one RPC command dict against ``handlers`` and return ``(reply, should_stop)``."""
    cmd = message.get("cmd")
    handler = handlers.get(cmd) if isinstance(cmd, str) else None
    if handler is None:
        return (
            ({"status": "ok"}, False)
            if cmd == "health"
            else ({"status": "error", "message": f"Unknown cmd {cmd}"}, False)
        )
    return handler(state, message), cmd == "shutdown"


def _set_signals(mapping: tp.Iterable[tuple[int, tp.Any]]) -> dict[int, tp.Any]:
    previous: dict[int, tp.Any] = {}
    for sig, handler in mapping:
        if handler is None:
            continue
        try:
            prev = signal.getsignal(sig)
            signal.signal(sig, handler)
            if prev is not None:
                previous[sig] = prev
        except (OSError, ValueError, TypeError):
            pass
    return previous


def serve_zmq_rpc_worker(
    endpoint: str,
    handlers: tp.Mapping[str, RpcHandler],
    state: tp.Any = None,
    *,
    parent_pid: int | None = None,
    parent_poll_interval_ms: int = 1000,
    on_close: tp.Callable[[], None] | None = None,
    unlink_on_exit: bool = False,
    log: tp.Any = None,
    worker_name: str = "worker",
    log_traceback: bool = False,
    install_signals: bool = True,
) -> None:
    """Bind a ZMQ ``REP`` socket and serve commands until ``shutdown``, signal, or parent exit."""
    if parent_pid is not None and not is_parent_alive(parent_pid):
        return
    prev_signals: dict[int, tp.Any] = {}
    ctx: zmq.Context | None = None
    socket: zmq.Socket | None = None
    bound = False
    try:
        if install_signals and threading.current_thread() is threading.main_thread():
            stop = lambda _s, _f: (_ for _ in ()).throw(SystemExit(0))  # noqa: E731
            prev_signals = _set_signals(((signal.SIGTERM, stop), (signal.SIGINT, stop)))

        ctx = zmq.Context()
        socket = ctx.socket(zmq.REP)
        socket.bind(endpoint)
        bound = True
        if log is not None:
            log.info(f"{worker_name.capitalize()} worker bound to {endpoint}")

        while True:
            if parent_pid is not None:
                if not is_parent_alive(parent_pid):
                    break
                if not socket.poll(parent_poll_interval_ms):
                    continue
            message = socket.recv_pyobj()
            try:
                response, should_stop = dispatch_rpc_command(handlers, state, message)
                socket.send_pyobj(response)
                if should_stop:
                    break
            except Exception as exc:
                if log is not None:
                    log.error(f"{worker_name.capitalize()} worker error: {type(exc).__name__}: {exc}")
                    if log_traceback:
                        log.error(traceback.format_exc())
                socket.send_pyobj({"status": "error", "message": str(exc), "exception_type": type(exc).__name__})
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        _set_signals(prev_signals.items())
        try:
            if on_close is not None:
                on_close()
        finally:
            if socket is not None:
                socket.close(0)
            if ctx is not None:
                ctx.term()
            if unlink_on_exit and bound:
                unlink_ipc_file(endpoint)


class ZmqRpcClient:
    """Thread-safe ZeroMQ ``REQ`` client with error mapping, timeouts, and context-manager cleanup."""

    def __init__(
        self,
        endpoint: str,
        *,
        request_timeout: float | None = None,
        worker_name: str = "Worker",
        error_map: tp.Mapping[str, type[Exception]] | None = None,
    ) -> None:
        """Connect a ``REQ`` socket to ``endpoint``."""
        if not endpoint:
            raise ValueError(f"{worker_name} endpoint must be provided.")
        if request_timeout is not None and request_timeout <= 0:
            raise ValueError("request_timeout must be positive")
        self._context = zmq.Context.instance()
        self._endpoint, self._worker_name = endpoint, worker_name
        self._request_timeout_ms = max(1, int(request_timeout * 1000)) if request_timeout is not None else None
        self._error_map = dict(error_map) if error_map else {}
        self._lock = threading.RLock()
        self._socket: zmq.Socket | None = self._connect_socket()

    def _connect_socket(self) -> zmq.Socket:
        socket = self._context.socket(zmq.REQ)
        if self._request_timeout_ms is not None:
            socket.setsockopt(zmq.SNDTIMEO, self._request_timeout_ms)
            socket.setsockopt(zmq.RCVTIMEO, self._request_timeout_ms)
        socket.setsockopt(zmq.LINGER, 0)
        socket.connect(self._endpoint)
        return socket

    def _reset_socket(self) -> None:
        if self._socket is not None:
            old, self._socket = self._socket, None
            old.close(0)
        self._socket = self._connect_socket()

    def _request(self, payload: dict[str, tp.Any]) -> dict[str, tp.Any]:
        """Send one REQ/REP round-trip under the lock and translate worker errors."""
        with self._lock:
            if self._socket is None:
                raise RuntimeError(f"{self._worker_name} client is closed")
            try:
                self._socket.send_pyobj(payload)
                resp = tp.cast(dict[str, tp.Any], self._socket.recv_pyobj())
            except zmq.Again as error:
                self._reset_socket()
                raise TimeoutError(f"Worker request timed out: {payload.get('cmd')}") from error
            except BaseException:
                self._reset_socket()
                raise
            if resp.get("status") != "ok":
                exc_cls = self._error_map.get(str(resp.get("exception_type")), RuntimeError)
                raise exc_cls(resp.get("message", f"{self._worker_name} failed"))
            return resp

    def _call(self, cmd: str, **params: tp.Any) -> dict[str, tp.Any]:
        return self._request({"cmd": cmd, **params})

    def health_check(self) -> bool:
        """Return ``True`` if the remote worker answers a ``health`` probe."""
        try:
            return self._call("health").get("status") == "ok"
        except Exception:
            return False

    def shutdown(self, *, timeout: float | None = 5.0) -> None:
        """Send ``shutdown`` with a bounded timeout and always close the local socket."""
        with self._lock:
            try:
                if self._socket is not None:
                    if timeout is not None:
                        ms = max(1, int(timeout * 1000))
                        ms = min(self._request_timeout_ms, ms) if self._request_timeout_ms is not None else ms
                        self._socket.setsockopt(zmq.SNDTIMEO, ms)
                        self._socket.setsockopt(zmq.RCVTIMEO, ms)
                    self._socket.send_pyobj({"cmd": "shutdown"})
                    self._socket.recv_pyobj()
            except Exception:
                pass
            finally:
                self.close()

    def close(self) -> None:
        """Close the local ``REQ`` socket without stopping an externally managed worker."""
        with self._lock:
            if self._socket is not None:
                self._socket.close(0)
                self._socket = None

    @property
    def endpoint(self) -> str:
        return self._endpoint

    @property
    def enabled(self) -> bool:
        return True

    def __enter__(self) -> tp.Self:
        return self

    def __exit__(self, *_exc: tp.Any) -> None:
        self.close()


def cleanup_supervised_worker(
    process: subprocess.Popen | None, endpoint: str | None, worker_name: str = "worker"
) -> None:
    """Best-effort GC/atexit cleanup for an owned worker subprocess and IPC socket."""
    for fn in (lambda: terminate_process(process, worker_name=worker_name), lambda: unlink_ipc_file(endpoint)):
        try:
            fn()
        except Exception:
            pass


def supervisor_attr(name: str) -> property:
    """Return a read/write property delegating ``self.<attr>`` to ``self._supervisor.<name>``."""
    return property(lambda s: getattr(s._supervisor, name), lambda s, v: setattr(s._supervisor, name, v))


class ZmqWorkerSupervisor(tp.Generic[ClientT]):
    """Subprocess spawn, attach/owned lifecycle, finalizer, and shutdown supervisor for ZMQ workers."""

    def __init__(
        self,
        *,
        worker_name: str,
        ipc_prefix: str,
        startup_timeout: float = 30.0,
        ipc_dir: str | None = None,
        timeout_hint: str | None = None,
        use_finalizer: bool = True,
        log: tp.Any = None,
    ) -> None:
        self.worker_name, self.ipc_prefix = worker_name, ipc_prefix
        self.startup_timeout = startup_timeout
        self.ipc_dir = ipc_dir or default_ipc_dir(probe_prefix=ipc_prefix)
        self.timeout_hint, self.use_finalizer, self.log = timeout_hint, use_finalizer, log
        self.client: ClientT | None = None
        self.process: subprocess.Popen | None = None
        self.owned = False
        self.endpoint: str | None = None
        self.finalizer: weakref.finalize | None = None

    @property
    def is_running(self) -> bool:
        return self.client is not None or (self.process is not None and self.process.poll() is None)

    def spawn(
        self, cmd: list[str], *, stdin_payload: str | None = None, log_command: bool = False, endpoint: str | None = None
    ) -> subprocess.Popen:
        """Launch a CPU-isolated worker subprocess, optionally piping a secret via stdin."""
        env = build_cpu_worker_env()
        if self.log is not None:
            if log_command and stdin_payload is None:
                self.log.info(f"Spawning {self.worker_name} worker: {' '.join(cmd)}")
            elif endpoint:
                self.log.info(f"Spawning {self.worker_name} worker at {endpoint}")
        if stdin_payload is None:
            return subprocess.Popen(cmd, env=env)
        process = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, text=True)
        try:
            assert process.stdin is not None
            process.stdin.write(stdin_payload)
            process.stdin.close()
        except BaseException:
            terminate_process(process, worker_name=self.worker_name, log=self.log)
            raise
        return process

    def wait_ready(self, endpoint: str, process: subprocess.Popen | None, **kwargs: tp.Any) -> None:
        """Block until the worker binds to ``endpoint``, exits early, or times out."""
        kwargs.setdefault("worker_name", self.worker_name)
        kwargs.setdefault("timeout_hint", self.timeout_hint)
        wait_for_endpoint(endpoint, process, timeout=self.startup_timeout, **kwargs)

    def terminate_process(self, *, grace_timeout: float = 0.0, terminate_timeout: float = 5.0) -> None:
        """Terminate and reap the owned subprocess if present."""
        process, self.process = self.process, None
        terminate_process(
            process,
            worker_name=self.worker_name,
            grace_timeout=grace_timeout,
            terminate_timeout=terminate_timeout,
            log=self.log,
        )

    def start(
        self,
        *,
        endpoint: str | None,
        spawn_fn: tp.Callable[[str], subprocess.Popen],
        client_factory: tp.Callable[[str], ClientT],
        wait_fn: tp.Callable[[str, subprocess.Popen | None], None] | None = None,
        owner: tp.Any = None,
        already_started_msg: str | None = None,
    ) -> ClientT:
        """Spawn (or attach to) the worker, wait for readiness, and return a connected client."""
        if self.client is not None:
            raise RuntimeError(already_started_msg or f"{self.worker_name.capitalize()} worker has already started.")
        if endpoint is None:
            endpoint = make_ipc_endpoint(self.ipc_dir, self.ipc_prefix)
            self.endpoint, self.process, self.owned = endpoint, spawn_fn(endpoint), True
            if self.use_finalizer and owner is not None:
                self.finalizer = weakref.finalize(
                    owner, cleanup_supervised_worker, self.process, endpoint, self.worker_name
                )
            try:
                (wait_fn or (lambda ep, proc: self.wait_ready(ep, proc, log=self.log)))(endpoint, self.process)
            except BaseException:
                self.shutdown(graceful=False)
                raise
        else:
            self.owned, self.endpoint = False, endpoint
        try:
            self.client = client_factory(endpoint)
        except BaseException:
            self.shutdown(graceful=False)
            raise
        return self.client

    def _detach_finalizer(self) -> None:
        if (fin := self.finalizer) is not None:
            self.finalizer = None
            fin.detach()

    def shutdown(self, *, grace_timeout: float = 0.0, graceful: bool = True) -> None:
        """Stop (if owned) or close (if attached) the client, reap process, and clean up IPC."""
        if self.client is None and self.process is None and not self.owned and self.endpoint is None:
            self._detach_finalizer()
            return
        owned, endpoint, sent_graceful = self.owned, self.endpoint, False
        try:
            if self.client is not None:
                try:
                    if graceful and owned and (self.process is None or self.process.poll() is None):
                        self.client.shutdown()
                        sent_graceful = True
                    else:
                        self.client.close()
                except Exception:
                    if self.log is not None:
                        self.log.debug(f"{self.worker_name.capitalize()} client shutdown error", exc_info=True)
                finally:
                    self.client = None
        finally:
            self.terminate_process(grace_timeout=grace_timeout if sent_graceful else 0.0)
            if owned:
                unlink_ipc_file(endpoint, log=self.log)
            self._detach_finalizer()
            self.owned, self.endpoint = False, None
