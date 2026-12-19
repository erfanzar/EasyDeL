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

"""Dashboard supervisor and cross-front ``/metrics`` aggregation middleware for DP serving."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
import typing as tp
from pathlib import Path

from ._common import format_host_port, restart_backoff, terminate_process

DASHBOARD_BINARY = "esurge-dashboard"
DASHBOARD_STABLE_S = 300.0
DASHBOARD_MAX_BACKOFF_S = 60.0
DASHBOARD_MISSING_RETRY_S = 300.0
DASHBOARD_BUILD_TIMEOUT_S = 1800.0
_PEER_TIMEOUT_S = 5.0
_MAX_UNIX_PATH = 100
_SUMMED_FIELDS = (
    "total_requests",
    "successful_requests",
    "failed_requests",
    "total_tokens_generated",
    "active_requests",
)


def dashboard_source_dir() -> Path:
    """Return ``libs/esurge-dashboard`` of the checkout this package runs from."""
    return Path(__file__).resolve().parents[5] / DASHBOARD_BINARY


def find_dashboard_binary(
    *, build: bool = True, log: tp.Callable[[str], None] = print, stop: threading.Event | None = None
) -> str | None:
    """Locate ``esurge-dashboard`` on ``PATH`` or in the checkout, optionally building via ``cargo``."""
    if found := shutil.which(DASHBOARD_BINARY):
        return found
    source = dashboard_source_dir()
    built = source / "target" / "release" / DASHBOARD_BINARY
    if built.is_file() and os.access(built, os.X_OK):
        return str(built)
    if not build or not (source / "Cargo.toml").is_file():
        return None
    cargo = shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo")
    if not os.access(cargo, os.X_OK):
        return None
    log(f"building {DASHBOARD_BINARY} in {source}")
    with tempfile.TemporaryFile() as errors:
        try:
            proc = subprocess.Popen(
                [cargo, "build", "--release", "--locked", "--target-dir", str(source / "target")],
                cwd=source,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=errors,
                start_new_session=True,
            )
        except OSError as exc:
            log(f"building {DASHBOARD_BINARY} failed: {exc}")
            return None
        deadline = time.monotonic() + DASHBOARD_BUILD_TIMEOUT_S
        while proc.poll() is None:
            stopped = stop.wait(1.0) if stop is not None else bool(time.sleep(1.0))
            if stopped or time.monotonic() > deadline:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                log(f"building {DASHBOARD_BINARY} {'stopped' if stopped else 'timed out'}")
                return None
        if proc.returncode != 0:
            errors.seek(max(0, errors.seek(0, os.SEEK_END) - 500))
            log(f"building {DASHBOARD_BINARY} failed: {errors.read().decode(errors='replace')}")
            return None
    return str(built) if built.is_file() else None


def _port_free(host: str, port: int) -> bool:
    bare = host.strip("[]") or "0.0.0.0"
    probe = socket.socket(socket.AF_INET6 if ":" in bare else socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((bare, int(port)))
        return True
    except OSError:
        return False
    finally:
        probe.close()


def _tied_to_parent(argv: list[str]) -> list[str]:
    setpriv = shutil.which("setpriv")
    return [setpriv, "--pdeathsig", "TERM", "--", *argv] if setpriv else argv


class DashboardSupervisor:
    """Supervise one ``esurge-dashboard`` child process next to the endpoint with backoff restarts."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        endpoint_port: int,
        log: tp.Callable[[str], None],
        find_binary: tp.Callable[..., str | None] = find_dashboard_binary,
        max_backoff_s: float = DASHBOARD_MAX_BACKOFF_S,
        missing_retry_s: float = DASHBOARD_MISSING_RETRY_S,
    ) -> None:
        bare = str(host).strip().strip("[]")
        listen_host = bare or "0.0.0.0"
        upstream_host = "::1" if bare == "::" else ("127.0.0.1" if bare in {"0.0.0.0", ""} else bare)
        self.host, self.port = listen_host, int(port)
        self.listen = format_host_port(listen_host, port)
        self.upstream = f"http://{format_host_port(upstream_host, endpoint_port)}"
        self._log, self._find_binary = log, find_binary
        self._max_backoff_s, self._missing_retry_s = float(max_backoff_s), float(missing_retry_s)
        self._stop, self._thread, self._process, self.starts = threading.Event(), None, None, 0

    @property
    def pid(self) -> int | None:
        """Process ID of the current or last started dashboard, or ``None``."""
        return None if self._process is None else self._process.pid

    def start(self) -> DashboardSupervisor:
        """Start the background supervisor thread and return ``self``."""
        self._thread = threading.Thread(target=self._run, name="esurge-dashboard-supervisor", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        """Signal shutdown, terminate any running dashboard, and join the supervisor thread."""
        self._stop.set()
        terminate_process(self._process, timeout_s=5.0, reap=False)
        if self._thread is not None:
            self._thread.join(timeout=15)

    def _run(self) -> None:
        restarts, build, port_busy_logged = 0, True, False
        while not self._stop.is_set():
            binary = self._find_binary(build=build, log=self._log, stop=self._stop)
            build = False
            if self._stop.is_set():
                return
            if binary is None:
                self._log(
                    f"{DASHBOARD_BINARY} not found; looking again in {self._missing_retry_s:.0f}s "
                    "(set server.dashboard: false to turn the dashboard off)"
                )
                self._stop.wait(self._missing_retry_s)
                continue
            if not _port_free(self.host, self.port):
                if not port_busy_logged:
                    self._log(f"dashboard port {self.listen} is in use; the dashboard starts once it is free")
                    port_busy_logged = True
                self._stop.wait(self._max_backoff_s)
                continue
            port_busy_logged = False
            started = time.monotonic()
            try:
                proc = subprocess.Popen(
                    _tied_to_parent([binary, "--upstream", self.upstream, "--listen", self.listen]),
                    stdin=subprocess.DEVNULL,
                )
            except OSError as exc:
                self._log(f"starting {DASHBOARD_BINARY} failed: {exc}")
                self._stop.wait(self._max_backoff_s)
                continue
            self._process = proc
            self.starts += 1
            if not self._stop.is_set():
                self._log(f"dashboard (pid {proc.pid}) on http://{self.listen} reading {self.upstream}/metrics")
                while proc.poll() is None and not self._stop.wait(0.5):
                    pass
            if self._stop.is_set():
                terminate_process(proc, timeout_s=5.0, reap=False)
                return
            lived = time.monotonic() - started
            restarts, wait = restart_backoff(
                lived, restarts, stable_s=DASHBOARD_STABLE_S, max_backoff_s=self._max_backoff_s
            )
            self._log(
                f"dashboard (pid {proc.pid}) exited with code {proc.returncode} after {lived:.0f}s; restarting it in {wait:.0f}s"
            )
            self._stop.wait(wait)


def create_front_socket_dir() -> str:
    """Create a fresh mode-0700 directory for private DP-front unix sockets."""
    directory = tempfile.mkdtemp(prefix="esurge-fronts-")
    if len(front_socket_path(directory, 99)) > _MAX_UNIX_PATH:
        os.rmdir(directory)
        directory = tempfile.mkdtemp(prefix="esurge-fronts-", dir="/tmp")
    return directory


def front_socket_path(directory: str, index: int) -> str:
    """Return the private unix socket path for front ``index`` inside ``directory``."""
    return os.path.join(directory, f"front-{int(index)}.sock")


def bind_unix_socket(path: str) -> socket.socket:
    """Bind and listen on a mode-0600 unix stream socket at ``path``, replacing any stale file."""
    if os.path.lexists(path):
        os.unlink(path)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.bind(path)
        os.chmod(path, 0o600)
        sock.listen(64)
        return sock
    except BaseException:
        sock.close()
        with contextlib.suppress(OSError):
            if os.path.lexists(path):
                os.unlink(path)
        raise


def merge_front_metrics(
    payloads: list[dict], *, window_seconds: float, recent_limit: int = 20, expected: int | None = None
) -> dict:
    """Merge per-front ``/metrics`` payloads and recompute windowed summaries over unified request rows."""
    from ..metrics import RequestMetrics, summarize_requests

    row_fields = {f.name for f in dataclasses.fields(RequestMetrics)}
    merged: dict[str, tp.Any] = {
        "uptime_seconds": max((float(p.get("uptime_seconds") or 0.0) for p in payloads), default=0.0),
        "status": next(
            (p["status"] for p in payloads if p.get("status") == "ready"),
            payloads[0].get("status") if payloads else None,
        ),
        "models_loaded": max((int(p.get("models_loaded") or 0) for p in payloads), default=0),
        "fronts": len(payloads),
        "fronts_expected": len(payloads) if expected is None else int(expected),
        **{f: sum(int(p.get(f) or 0) for p in payloads) for f in _SUMMED_FIELDS},
    }
    rates = [float(p["average_tokens_per_second"]) for p in payloads if p.get("average_tokens_per_second")]
    merged["average_tokens_per_second"] = round(sum(rates) / len(rates), 2) if rates else 0.0
    if auth := [p["auth_stats"] for p in payloads if isinstance(p.get("auth_stats"), dict)]:
        merged["auth_stats"] = {
            k: (max if k in {"total_keys", "active_keys"} else sum)(
                a.get(k) for a in auth if isinstance(a.get(k), (int, float))
            )
            for k in auth[0]
            if isinstance(auth[0][k], (int, float)) and not isinstance(auth[0][k], bool)
        }
    engines: dict[str, dict] = {}
    for name in dict.fromkeys(n for p in payloads for n in (p.get("engine_metrics") or {})):
        views = [
            p["engine_metrics"][name] for p in payloads if isinstance((p.get("engine_metrics") or {}).get(name), dict)
        ]
        if not views:
            continue
        rows: dict[str, RequestMetrics] = {}
        for view in views:
            for row in view.get("request_rows") or ():
                with contextlib.suppress(TypeError, AttributeError):
                    rows[str(row.get("request_id"))] = RequestMetrics(
                        **{k: v for k, v in row.items() if k in row_fields}
                    )
        summary = summarize_requests(list(rows.values()), window_seconds=window_seconds, recent_limit=recent_limit)
        engines[name] = {
            **{k: v for k, v in views[0].items() if k != "request_rows"},
            "running_requests": max(int(v.get("running_requests") or 0) for v in views),
            "waiting_requests": max(int(v.get("waiting_requests") or 0) for v in views),
            **summary,
        }
    merged["engine_metrics"] = engines
    return merged


async def _fetch_peer(path: str) -> dict | None:
    reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(path), _PEER_TIMEOUT_S)
    try:
        writer.write(b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        await asyncio.wait_for(writer.drain(), _PEER_TIMEOUT_S)
        raw = await asyncio.wait_for(reader.read(), _PEER_TIMEOUT_S)
    finally:
        writer.close()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(writer.wait_closed(), _PEER_TIMEOUT_S)
    head, _, body = raw.partition(b"\r\n\r\n")
    if head.split(b" ", 2)[1:2] != [b"200"]:
        return None
    payload = json.loads(body)
    return payload if isinstance(payload, dict) else None


def _dumps(payload: tp.Any) -> bytes:
    return json.dumps(payload, default=str).encode()


def _start(status: int, length: int = 0) -> dict:
    return {
        "type": "http.response.start",
        "status": status,
        "headers": [(b"content-type", b"application/json"), (b"content-length", str(length).encode())],
    }


async def _respond(send, status: int, body: bytes) -> None:
    await send(_start(status, len(body)))
    await send({"type": "http.response.body", "body": body})


class FrontMetricsMiddleware:
    """ASGI middleware merging ``GET /metrics`` across all DP fronts via private peer sockets."""

    def __init__(
        self,
        app: tp.Any,
        *,
        own_socket: str,
        sockets: list[str],
        local_metrics: tp.Callable[[], dict],
        request_rows: tp.Callable[[str], list[dict]],
        window_seconds: float,
    ) -> None:
        self.app, self.own_socket, self.sockets = app, own_socket, list(sockets)
        self.local_metrics, self.request_rows, self.window_seconds = local_metrics, request_rows, float(window_seconds)

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http" or scope.get("path") != "/metrics" or scope.get("method") != "GET":
            await self.app(scope, receive, send)
            return
        if self._from_peer(scope):
            await _respond(send, 200, _dumps(self._with_rows(self.local_metrics())))
            return
        await self._merged(scope, receive, send)

    def _from_peer(self, scope) -> bool:
        server = scope.get("server")
        return scope.get("client") is None and bool(server) and server[0] == self.own_socket

    def _with_rows(self, payload: dict) -> dict:
        for name, view in (payload.get("engine_metrics") or {}).items():
            if isinstance(view, dict):
                view["request_rows"] = self.request_rows(name)
        return payload

    async def _merged(self, scope, receive, send) -> None:
        start: dict = {}
        chunks: list[bytes] = []

        async def capture(msg) -> None:
            if msg["type"] == "http.response.start":
                start.update(msg)
            elif msg["type"] == "http.response.body":
                chunks.append(msg.get("body", b""))

        await self.app(scope, receive, capture)
        body, own = b"".join(chunks), None
        if start.get("status") == 200:
            with contextlib.suppress(ValueError):
                own = json.loads(body)
        if not isinstance(own, dict):
            await send({**start, "type": "http.response.start"} if start else _start(500))
            await send({"type": "http.response.body", "body": body})
            return
        peers = [p for p in self.sockets if p != self.own_socket]
        results = await asyncio.gather(*(_fetch_peer(p) for p in peers), return_exceptions=True)
        payloads = [self._with_rows(own)] + [r for r in results if isinstance(r, dict)]
        merged_dict = merge_front_metrics(
            payloads, window_seconds=self.window_seconds, expected=max(len(self.sockets), len(payloads))
        )
        if "auth_stats" not in own:
            merged_dict.pop("auth_stats", None)
        own_engines = own.get("engine_metrics") if isinstance(own.get("engine_metrics"), dict) else None
        if own_engines is not None and isinstance(merged_dict.get("engine_metrics"), dict):
            filtered: dict[str, tp.Any] = {}
            for name, own_view in own_engines.items():
                if not isinstance(view := merged_dict["engine_metrics"].get(name), dict):
                    continue
                if isinstance(own_view, dict) and "recent_requests" not in own_view:
                    view = {k: v for k, v in view.items() if k != "recent_requests"}
                filtered[name] = view
            merged_dict["engine_metrics"] = filtered
            if "models_loaded" in own:
                merged_dict["models_loaded"] = len(filtered)
        merged = _dumps(merged_dict)
        headers = [(k, v) for k, v in start.get("headers", ()) if k.lower() != b"content-length"]
        headers.append((b"content-length", str(len(merged)).encode()))
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        await send({"type": "http.response.body", "body": merged})
