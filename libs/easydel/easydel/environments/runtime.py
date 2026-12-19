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

"""Stateful sandbox sessions backed by Kiri/Docker containers or local child processes."""

from __future__ import annotations

import abc
import asyncio
import collections.abc
import dataclasses
import hashlib
import http.client
import inspect
import io
import json
import math
import os
import posixpath
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import typing as tp
import urllib.parse
import uuid
from pathlib import Path

if tp.TYPE_CHECKING:
    from easydel.trainers._shared.sandbox import SandboxResult

_POSIX = os.name == "posix"
_CPU_BUDGET_RETURNCODE: int | None = -signal.SIGXCPU if _POSIX else None
_SAFE_ENV_KEYS = ("LANG", "LC_ALL", "TZ")
_DEFAULT_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
_IDLE_CONTAINER_CMD = ["/bin/sh", "-c", "trap 'exit 0' TERM INT; while :; do sleep 3600; done"]
_TERM_GRACE_S = 0.2
_JAIL_POLICIES = ("auto", "required", "pidns", "off")
_HEX_BYTES = b"0123456789abcdefABCDEF"

SANDBOX_TOKEN_HEADER = "X-EasyDeL-Sandbox-Token"
"""HTTP header carrying the shared secret for authenticated cross-host sandbox bridges."""

# Wraps every container exec: args = (pid_file, backstop_s, stdin_file_or_empty, *argv).
# The child subshell alone opens & unlinks stdin (so no sibling exposes it in /proc/<pid>/fd) and execs
# under setsid when available; a detached sibling SIGKILLs the group if the client backstop expires.
_EXEC_WATCHDOG_SCRIPT = (
    "f=$1; t=$2; s=$3; shift 3; g=; if command -v setsid >/dev/null 2>&1; then g=setsid; fi; "
    '( if [ -n "$s" ]; then exec <"$s" || exit 126; rm -f "$s" </dev/null; fi; exec $g "$@" ) & p=$!; '
    'echo "$p" > "$f" 2>/dev/null; '
    '( trap \'kill "$w" 2>/dev/null; exit 0\' TERM; sleep "$t" & w=$!; '
    'wait "$w" && { kill -KILL -"$p"; kill -KILL "$p"; } ) </dev/null >/dev/null 2>&1 & k=$!; '
    'wait "$p"; r=$?; kill "$k" 2>/dev/null; exit "$r"'
)
_KILL_ALL_SCRIPT = "kill -9 -1 2>/dev/null; exit 0"
_KILL_ALL_WAIT_S = 2.0
_EXEC_KILL_SCRIPT = (
    'p=$(cat "$1" 2>/dev/null) || exit 0; kill -KILL -"$p" 2>/dev/null; kill -KILL "$p" 2>/dev/null; rm -f "$1"'
)
_TAR_READ_SLACK_BYTES = 16 * 1024
_TAR_META_TYPEFLAGS = (b"x", b"g", b"L", b"K", b"X")


class SandboxInfraError(RuntimeError):
    """Raised when the underlying container or sandbox infrastructure fails."""


def _signal_group(pgid: int, sig: int) -> bool:
    """Send ``sig`` to process group ``pgid``; return ``False`` if gone or not ours."""
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def _wait_groups_gone(pgids: list[int], timeout: float) -> list[int]:
    """Poll ``pgids`` with signal 0 until all exit or ``timeout`` elapses; return survivors."""
    live = list(pgids)
    deadline = time.monotonic() + max(0.0, timeout)
    while live and time.monotonic() < deadline:
        time.sleep(0.01)
        live = [g for g in live if _signal_group(g, 0)]
    return live


def _terminate_process_groups(pgids: collections.abc.Iterable[int], *, grace: float = _TERM_GRACE_S) -> None:
    """SIGTERM every process group in ``pgids`` (excluding our own), then SIGKILL survivors."""
    if not _POSIX:
        return
    own = os.getpgrp()
    live = [g for g in pgids if g > 0 and g != own and _signal_group(g, signal.SIGTERM)]
    for g in _wait_groups_gone(live, grace):
        _signal_group(g, signal.SIGKILL)


@dataclasses.dataclass(frozen=True)
class ExecResult:
    """Outcome of executing one command inside a stateful sandbox session."""

    ok: bool
    stdout: str
    stderr: str
    returncode: int | None
    timed_out: bool = False
    infra_error: str | None = None

    @classmethod
    def _infra(cls, message: str, *, stdout: str = "", stderr: str = "") -> ExecResult:
        return cls(ok=False, stdout=stdout, stderr=stderr, returncode=None, infra_error=message)

    @classmethod
    def _timeout(cls) -> ExecResult:
        return cls(ok=False, stdout="", stderr="", returncode=None, timed_out=True)

    def to_sandbox_result(self) -> SandboxResult:
        """Convert to :class:`easydel.trainers._shared.sandbox.SandboxResult`."""
        from easydel.trainers._shared.sandbox import SandboxResult

        err = f"{self.stderr}\n{self.infra_error}".strip() if self.infra_error else self.stderr
        return SandboxResult(
            ok=self.ok and self.infra_error is None,
            stdout=self.stdout,
            stderr=err,
            returncode=self.returncode,
            timed_out=self.timed_out,
        )

    def combined_output(self, max_chars: int | None = None) -> str:
        """Format stdout, stderr, and exit metadata for tool observations."""
        if self.infra_error:
            text = f"Sandbox infrastructure error: {self.infra_error}"
        elif self.timed_out:
            text = f"{self.stdout}\nError: command timed out." if self.stdout else "Error: command timed out."
        else:
            parts = [p for p in (self.stdout, f"[stderr]\n{self.stderr}" if self.stderr else "") if p]
            if self.returncode not in (0, None):
                parts.append(f"[exit code: {self.returncode}]")
            text = "\n".join(parts) if parts else "(no output)"
        if max_chars is not None and max_chars > 0 and len(text) > max_chars:
            return text[:max_chars] + "\n... (output truncated)"
        return text


@dataclasses.dataclass
class ContainerConfig:
    """Resource, filesystem, and security configuration for one sandbox episode."""

    image: str = "python:3.11-slim"
    workdir: str = "/workspace"
    memory_mb: int = 2048
    cpus: float = 1.0
    pids_limit: int = 256
    network: bool | None = None
    read_only_rootfs: bool = False
    tmpfs_mb: int = 256
    workspace_tmpfs_mb: int = 0
    timeout: float = 30.0
    max_output_chars: int = 16384
    env: dict[str, str] = dataclasses.field(default_factory=dict)
    binds: list[str] = dataclasses.field(default_factory=list)
    pull_if_missing: bool = True
    use_jail: str = "auto"
    max_stdin_bytes: int = 16 * 1024 * 1024
    max_file_size_mb: int = 1024


def _parse_tmpfs_size_mb(raw: str) -> int | None:
    text = raw.strip().lower()
    if not text:
        return None
    suffix_scales = {"m": (1, 1), "g": (1024, 1), "k": (1, 1024)}
    if text[-1] in suffix_scales:
        digits = text[:-1]
        if not (digits.isascii() and digits.isdigit()):
            return None
        num = int(digits)
        mul, div = suffix_scales[text[-1]]
        if div == 1:
            return num * mul
        return 0 if num <= 0 else max(1, (num + div - 1) // div)
    if text.isascii() and text.isdigit():
        b = int(text)
        return 0 if b <= 0 else max(1, (b + 1024 * 1024 - 1) // (1024 * 1024))
    return None


def _has_blocked_tmpfs_option(text: str) -> bool:
    return any(
        (tok := part.strip().lower()) in ("size", "nr_blocks") or tok.startswith(("size=", "nr_blocks="))
        for part in text.split(",")
    )


def _filter_tmpfs_options(raw_opt_list: tp.Any) -> list[tp.Any]:
    if not isinstance(raw_opt_list, list):
        raise ValueError("TmpfsOptions.Options must be a list")
    filtered: list[tp.Any] = []
    for entry in raw_opt_list:
        if isinstance(entry, list):
            if not all(isinstance(item, str) for item in entry):
                raise ValueError("TmpfsOptions.Options entries must be lists of strings")
            if entry and not any(_has_blocked_tmpfs_option(item) for item in entry):
                filtered.append(entry)
        elif isinstance(entry, str):
            if not _has_blocked_tmpfs_option(entry):
                filtered.append(entry)
        else:
            raise ValueError("TmpfsOptions.Options entries must be strings or lists of strings")
    return filtered


def _pop_ci(mapping: dict[str, tp.Any], key_cf: str) -> tuple[bool, tp.Any]:
    """Pop all keys matching ``key_cf`` case-insensitively and return ``(found, last_value)``."""
    keys = [k for k in list(mapping) if k.casefold() == key_cf]
    if not keys:
        return False, None
    val = mapping.pop(keys[-1])
    for k in keys[:-1]:
        mapping.pop(k, None)
    return True, val


def _clamp_int(raw: tp.Any, cap: int, label: str) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"{label} must be an integer, not bool")
    if isinstance(raw, float) and not math.isfinite(raw):
        raise ValueError(f"{label} must be finite")
    value = int(raw or 0)
    return cap if value <= 0 else min(value, cap)


@dataclasses.dataclass(frozen=True)
class KiriDaemonBudget:
    """Per-daemon resource budget for RAM-backed (``/dev/shm``) Kiri pools."""

    cpus: float = 4.0
    memory_mb: int = 8192
    pids_limit: int = 1024
    tmpfs_mb: int = 4096

    def clamp_host_config(self, host_config: dict[str, tp.Any]) -> dict[str, tp.Any]:
        """Return ``host_config`` with CPU, memory, pids and tmpfs limits capped by this budget.

        Raises:
            ValueError: When a limit is not an integer or mount config has an invalid shape.
        """
        out = dict(host_config)
        if self.memory_mb > 0:
            out["Memory"] = _clamp_int(out.get("Memory"), int(self.memory_mb) * 1024 * 1024, "Memory")
            if out.get("MemorySwap") is not None:
                out["MemorySwap"] = _clamp_int(out.get("MemorySwap"), out["Memory"], "MemorySwap")
        if self.cpus > 0:
            out["NanoCpus"] = _clamp_int(out.get("NanoCpus"), int(float(self.cpus) * 1_000_000_000), "NanoCpus")
        if self.pids_limit > 0:
            out["PidsLimit"] = _clamp_int(out.get("PidsLimit"), int(self.pids_limit), "PidsLimit")
        if self.tmpfs_mb > 0 and out.get("ShmSize") is not None:
            out["ShmSize"] = _clamp_int(out.get("ShmSize"), int(self.tmpfs_mb) * 1024 * 1024, "ShmSize")

        tmpfs = out.get("Tmpfs")
        if tmpfs is not None and self.tmpfs_mb > 0:
            if not isinstance(tmpfs, dict):
                raise ValueError("HostConfig.Tmpfs must be a mapping")
            capped: dict[str, str] = {}
            for mount, opts in tmpfs.items():
                raw_parts = [p.strip() for p in str(opts).split(",") if p.strip()]
                parts = [p for p in raw_parts if not p.lower().startswith(("size=", "nr_blocks="))]
                size_mb = self.tmpfs_mb
                for p in raw_parts:
                    if p.lower().startswith("size="):
                        parsed_mb = _parse_tmpfs_size_mb(p[5:])
                        size_mb = self.tmpfs_mb if parsed_mb is None or parsed_mb <= 0 else min(parsed_mb, self.tmpfs_mb)
                capped[mount] = ",".join([*parts, f"size={size_mb}m"])
            out["Tmpfs"] = capped

        mounts = out.get("Mounts")
        if mounts is not None and self.tmpfs_mb > 0:
            if not isinstance(mounts, list):
                raise ValueError("HostConfig.Mounts must be a list")
            max_tmpfs_bytes = int(self.tmpfs_mb) * 1024 * 1024
            clamped_mounts: list[tp.Any] = []
            for mount in mounts:
                if not isinstance(mount, dict):
                    raise ValueError("HostConfig.Mounts entries must be objects")
                m = dict(mount)
                m_type = next((v for k, v in m.items() if k.casefold() == "type"), "")
                if str(m_type).lower() == "tmpfs":
                    _, raw_opts = _pop_ci(m, "tmpfsoptions")
                    if raw_opts is None:
                        t_opts: dict[str, tp.Any] = {}
                    elif isinstance(raw_opts, dict):
                        t_opts = dict(raw_opts)
                    else:
                        raise ValueError("HostConfig.Mounts TmpfsOptions must be an object")
                    _, raw_size = _pop_ci(t_opts, "sizebytes")
                    t_opts["SizeBytes"] = (
                        max_tmpfs_bytes
                        if raw_size is None
                        else _clamp_int(raw_size, max_tmpfs_bytes, "TmpfsOptions.SizeBytes")
                    )
                    has_opts, raw_opt_list = _pop_ci(t_opts, "options")
                    if has_opts and raw_opt_list is not None:
                        filtered_opts = _filter_tmpfs_options(raw_opt_list)
                        if filtered_opts:
                            t_opts["Options"] = filtered_opts
                    m["TmpfsOptions"] = t_opts
                clamped_mounts.append(m)
            out["Mounts"] = clamped_mounts
        return out


@dataclasses.dataclass(frozen=True)
class _HTTPResponse:
    status: int
    headers: dict[str, str]
    body: bytes
    truncated: bool = False


class _DeadlineRawIO(io.RawIOBase):
    """RawIO adapter over a socket enforcing a single monotonic deadline on every recv."""

    def __init__(self, owner: _DeadlineSocket, sock: socket.socket, deadline: float):
        self._owner = owner
        self._sock = sock
        self._deadline = deadline

    def readable(self) -> bool:
        return True

    def readinto(self, b: tp.Any) -> int:
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("container engine response exceeded its deadline")
        self._sock.settimeout(remaining)
        return self._sock.recv_into(b)

    def close(self) -> None:
        if not self.closed:
            super().close()
            self._owner._release()


class _DeadlineSocket:
    """Socket proxy enforcing one monotonic deadline across sends and ``http.client`` reads."""

    def __init__(self, sock: socket.socket, deadline: float):
        self._sock = sock
        self._deadline = deadline
        self._refs = 1
        self._closed = False

    def _release(self) -> None:
        self._refs -= 1
        if self._refs <= 0:
            self._sock.close()

    def makefile(self, mode: str = "rb", buffering: int | None = None) -> tp.Any:
        self._refs += 1
        raw = _DeadlineRawIO(self, self._sock, self._deadline)
        return raw if buffering == 0 else io.BufferedReader(raw, buffer_size=65536)

    def sendall(self, data: bytes | bytearray | memoryview) -> None:
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("container engine request exceeded its deadline")
        self._sock.settimeout(remaining)
        self._sock.sendall(data)

    def settimeout(self, timeout: float | None) -> None:
        remaining = self._deadline - time.monotonic()
        eff = remaining if timeout is None else min(timeout, remaining)
        self._sock.settimeout(max(0.001, eff))

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._release()


class _EngineHTTPResponse(http.client.HTTPResponse):
    """``http.client.HTTPResponse`` enforcing strict RFC 7230 hex chunk sizes."""

    def _read_next_chunk_size(self) -> int:
        line = self.fp.readline(http.client._MAXLINE + 1)
        if len(line) > http.client._MAXLINE:
            raise http.client.LineTooLong("chunk size")
        token = line.split(b";", 1)[0].strip()
        if not token or not token.isascii() or not all(ch in _HEX_BYTES for ch in token):
            self.close()
            raise http.client.HTTPException(f"Malformed HTTP chunk size from container engine: {token!r}")
        return int(token, 16)


class _EngineHTTPConnection(http.client.HTTPConnection):
    """``http.client.HTTPConnection`` over Unix or TCP sockets with a monotonic deadline."""

    response_class = _EngineHTTPResponse

    def __init__(self, connect_fn: tp.Callable[[float], socket.socket], connect_timeout: float, deadline: float):
        super().__init__("kiri", timeout=connect_timeout)
        self._connect_fn = connect_fn
        self._connect_timeout = connect_timeout
        self._deadline = deadline

    def connect(self) -> None:
        self.sock = _DeadlineSocket(self._connect_fn(self._connect_timeout), self._deadline)


def _consume_http_response(
    resp: http.client.HTTPResponse, *, method: str, max_body_bytes: int | None = None
) -> _HTTPResponse:
    """Validate headers and read ``resp`` up to ``max_body_bytes`` without draining excess data."""
    resp_headers = {k.lower(): v for k, v in resp.getheaders()}
    if resp.status in (204, 304) or method == "HEAD":
        return _HTTPResponse(status=resp.status, headers=resp_headers, body=b"")
    for raw_cl in resp.headers.get_all("content-length") or ():
        cl = raw_cl.strip()
        if not cl or not cl.isascii() or not cl.isdigit():
            raise SandboxInfraError(f"Invalid Content-Length header from container engine: {cl!r}")
    cap = None if max_body_bytes is None else max(0, int(max_body_bytes))
    if cap is None:
        return _HTTPResponse(status=resp.status, headers=resp_headers, body=resp.read())
    if not resp.chunked and resp.length is not None and resp.length > cap:
        return _HTTPResponse(status=resp.status, headers=resp_headers, body=resp.read(cap), truncated=True)
    data = resp.read(cap + 1)
    if len(data) > cap:
        return _HTTPResponse(status=resp.status, headers=resp_headers, body=data[:cap], truncated=True)
    return _HTTPResponse(status=resp.status, headers=resp_headers, body=data)


def _parse_endpoint(endpoint: str) -> tuple[str, str | tuple[str, int]]:
    if endpoint.startswith("unix://"):
        return "unix", endpoint[len("unix://") :]
    if endpoint.startswith(("http://", "tcp://")):
        parsed = urllib.parse.urlparse(endpoint)
        return "tcp", (parsed.hostname or "127.0.0.1", parsed.port or 2375)
    return "unix", endpoint


def _demux_docker_stream(payload: bytes, max_chars: int) -> tuple[str, str]:
    """Decode Docker/Kiri 8-byte multiplexed stdout/stderr frames with raw fallback."""
    if not payload:
        return "", ""
    mv = memoryview(payload)
    pos, total = 0, len(mv)
    out_chunks, err_chunks = [], []
    out_bytes = err_bytes = 0
    byte_cap = max(max_chars * 4, 4096)

    while pos + 8 <= total:
        stype = mv[pos]
        if stype not in (0, 1, 2) or mv[pos + 1] or mv[pos + 2] or mv[pos + 3]:
            return bytes(mv).decode("utf-8", errors="replace")[:max_chars], ""
        frame_len = struct.unpack(">I", mv[pos + 4 : pos + 8])[0]
        pos += 8
        end = min(total, pos + frame_len)
        frame = bytes(mv[pos:end])
        pos = end
        if stype == 1 and out_bytes < byte_cap:
            keep = frame[: byte_cap - out_bytes]
            out_chunks.append(keep)
            out_bytes += len(keep)
        elif stype == 2 and err_bytes < byte_cap:
            keep = frame[: byte_cap - err_bytes]
            err_chunks.append(keep)
            err_bytes += len(keep)

    if pos != total and not out_chunks and not err_chunks:
        return payload.decode("utf-8", errors="replace")[:max_chars], ""
    return (
        b"".join(out_chunks).decode("utf-8", errors="replace")[:max_chars],
        b"".join(err_chunks).decode("utf-8", errors="replace")[:max_chars],
    )


def _normalize_container_relpath(rel_path: str, base_dir: str) -> str:
    """Validate and normalize ``rel_path`` relative to ``base_dir`` inside a container."""
    base = posixpath.normpath(base_dir)
    raw = posixpath.relpath(posixpath.normpath(rel_path), base) if posixpath.isabs(rel_path) else rel_path.lstrip("/")
    clean = posixpath.normpath(raw)
    if clean in ("", ".", "..") or clean.startswith("../") or posixpath.isabs(clean):
        raise ValueError(f"File path '{rel_path}' escapes base_dir '{base_dir}'.")
    return clean


def _first_regular_tar_member(archive: bytes, max_bytes: int | None) -> bytes | None:
    """Return data of the first regular-file member of a (possibly truncated) ustar/pax archive."""
    pos, total = 0, len(archive)
    while pos + 512 <= total:
        header = archive[pos : pos + 512]
        if header == b"\0" * 512:
            return None
        try:
            size = int(header[124:136].split(b"\0", 1)[0].strip() or b"0", 8)
        except ValueError:
            return None
        if size < 0:
            return None
        typeflag = header[156:157]
        data_start = pos + 512
        if typeflag in (b"0", b"\0", b"7"):
            keep = size if max_bytes is None else min(size, max(0, int(max_bytes)))
            return bytes(archive[data_start : data_start + keep])
        if typeflag in _TAR_META_TYPEFLAGS:
            pos = data_start + ((size + 511) // 512) * 512
            continue
        return None
    return None


class EngineSocketClient:
    """HTTP/1.1 client for Kiri and Docker Engine v1.41 sockets built on ``http.client``."""

    api_prefix: str = "/v1.41"

    def __init__(
        self,
        endpoint: str,
        *,
        connect_timeout: float = 10.0,
        token: str | None = None,
        budget: KiriDaemonBudget | None = None,
    ):
        """Create a client for ``endpoint`` (``unix://``, ``http://`` or ``tcp://``)."""
        self.endpoint = endpoint
        self._kind, self._addr = _parse_endpoint(endpoint)
        self._connect_timeout = float(connect_timeout)
        self._token = token
        self.budget = budget
        self._present_images: set[str] = set()
        self._images_lock = threading.Lock()

    def _connect(self, timeout: float) -> socket.socket:
        if self._kind == "unix":
            if not hasattr(socket, "AF_UNIX"):
                raise SandboxInfraError("Unix domain sockets are not supported on this platform.")
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(timeout)
            sock.connect(tp.cast(str, self._addr))
            return sock
        sock = socket.create_connection(tp.cast(tuple[str, int], self._addr), timeout=timeout)
        sock.settimeout(timeout)
        return sock

    def _request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | dict[str, tp.Any] | None = None,
        content_type: str = "application/json",
        extra_headers: dict[str, str] | None = None,
        timeout: float = 30.0,
        max_body_bytes: int | None = None,
    ) -> _HTTPResponse:
        payload = json.dumps(body).encode("utf-8") if isinstance(body, dict) else (b"" if body is None else body)
        deadline = time.monotonic() + max(0.0, float(timeout))
        conn = _EngineHTTPConnection(self._connect, max(0.01, min(self._connect_timeout, timeout)), deadline)
        try:
            conn.connect()
        except OSError as exc:
            raise SandboxInfraError(f"Failed to connect to container engine at {self.endpoint}: {exc}") from exc

        resp: http.client.HTTPResponse | None = None
        try:
            conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
            conn.putheader("Host", "kiri")
            conn.putheader("Connection", "close")
            conn.putheader("Content-Length", str(len(payload)))
            if payload or method in ("POST", "PUT"):
                conn.putheader("Content-Type", content_type)
            if self._token:
                conn.putheader(SANDBOX_TOKEN_HEADER, self._token)
            for k, v in (extra_headers or {}).items():
                conn.putheader(k, v)
            conn.endheaders(payload or None)
            resp = conn.getresponse()
            return _consume_http_response(resp, method=method, max_body_bytes=max_body_bytes)
        except (TimeoutError, SandboxInfraError):
            raise
        except (OSError, http.client.HTTPException) as exc:
            raise SandboxInfraError(f"Container engine I/O error on {method} {path}: {exc}") from exc
        finally:
            if resp is not None:
                resp.close()
            conn.close()

    @staticmethod
    def _read_response(
        sock: socket.socket,
        *,
        method: str,
        max_body_bytes: int | None = None,
        deadline: float | None = None,
    ) -> _HTTPResponse:
        """Read one HTTP response from ``sock``, enforcing ``deadline`` and ``max_body_bytes``."""
        dsock = _DeadlineSocket(sock, deadline if deadline is not None else time.monotonic() + 30.0)
        resp = _EngineHTTPResponse(dsock, method=method)
        try:
            resp.begin()
            return _consume_http_response(resp, method=method, max_body_bytes=max_body_bytes)
        except (TimeoutError, SandboxInfraError):
            raise
        except http.client.HTTPException as exc:
            raise SandboxInfraError(f"Malformed HTTP response from container engine: {exc}") from exc
        finally:
            resp.close()

    @staticmethod
    def _error_message(resp: _HTTPResponse) -> str:
        if resp.body:
            text = resp.body.decode("utf-8", errors="replace")
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict) and "message" in parsed:
                    return str(parsed["message"])
            except json.JSONDecodeError:
                pass
            return text.strip()
        return f"HTTP {resp.status}"

    def ping(self, timeout: float = 2.0) -> bool:
        """Return ``True`` when the engine responds 2xx to ``/_ping``."""
        try:
            return (
                200
                <= self._request("GET", "/_ping", extra_headers={"X-Kiri-Background": "1"}, timeout=timeout).status
                < 300
            )
        except Exception:
            return False

    def version(self, timeout: float = 5.0) -> dict[str, tp.Any]:
        """Return the ``/version`` payload from Kiri or Docker."""
        resp = self._request("GET", "/version", extra_headers={"X-Kiri-Background": "1"}, timeout=timeout)
        if not (200 <= resp.status < 300):
            raise SandboxInfraError(f"Engine /version failed: {self._error_message(resp)}")
        return json.loads(resp.body.decode("utf-8", errors="replace"))

    def engine_flavor(self) -> str:
        """Identify whether the connected daemon is ``'kiri'`` or ``'docker'``."""
        info = self.version()
        if "KiriVersion" in info or str(info.get("Platform", {}).get("Name", "")).lower().startswith("kiri"):
            return "kiri"
        return "docker"

    def ensure_image(self, image: str, *, pull: bool = True, timeout: float = 300.0) -> None:
        """Verify ``image`` exists locally (caching confirmed images), pulling when ``pull=True``."""
        with self._images_lock:
            if image in self._present_images:
                return
        encoded = urllib.parse.quote(image, safe="")
        resp = self._request("GET", f"{self.api_prefix}/images/{encoded}/json", timeout=10.0)
        if not (200 <= resp.status < 300):
            if resp.status != 404 or not pull:
                raise SandboxInfraError(f"Image '{image}' unavailable: {self._error_message(resp)}")
            pull_resp = self._request("POST", f"{self.api_prefix}/images/create?fromImage={encoded}", timeout=timeout)
            if not (200 <= pull_resp.status < 300):
                raise SandboxInfraError(f"Failed to pull image '{image}': {self._error_message(pull_resp)}")
        with self._images_lock:
            self._present_images.add(image)

    def container_gateway_ip(self, container_id: str) -> str | None:
        """Return the network gateway IP of ``container_id``, if any."""
        resp = self._request("GET", f"{self.api_prefix}/containers/{container_id}/json", timeout=10.0)
        if not (200 <= resp.status < 300):
            return None
        try:
            meta = json.loads(resp.body.decode("utf-8", errors="replace"))
        except json.JSONDecodeError:
            return None
        settings = meta.get("NetworkSettings") if isinstance(meta, dict) else None
        if not isinstance(settings, dict):
            return None
        if settings.get("Gateway"):
            return str(settings["Gateway"])
        networks = settings.get("Networks")
        if isinstance(networks, dict):
            for net in networks.values():
                if isinstance(net, dict) and net.get("Gateway"):
                    return str(net["Gateway"])
        return None

    def create_container(self, config: ContainerConfig, *, name: str | None = None) -> str:
        """Create an isolated idle container and return its ID."""
        if config.pull_if_missing:
            self.ensure_image(config.image, pull=True)
        tmpfs = {}
        if config.tmpfs_mb > 0:
            tmpfs["/tmp"] = f"rw,exec,nosuid,size={config.tmpfs_mb}m"
        if config.workspace_tmpfs_mb > 0:
            tmpfs[config.workdir] = f"rw,exec,nosuid,size={config.workspace_tmpfs_mb}m"

        host_config: dict[str, tp.Any] = {
            "NetworkMode": "bridge" if config.network else "none",
            "ReadonlyRootfs": bool(config.read_only_rootfs),
            "SecurityOpt": ["no-new-privileges"],
        }
        if config.memory_mb > 0:
            host_config["Memory"] = int(config.memory_mb) * 1024 * 1024
        if config.cpus > 0:
            host_config["NanoCpus"] = int(float(config.cpus) * 1_000_000_000)
        if config.pids_limit > 0:
            host_config["PidsLimit"] = int(config.pids_limit)
        if tmpfs:
            host_config["Tmpfs"] = tmpfs
        if config.binds:
            host_config["Binds"] = list(config.binds)
        if self.budget is not None:
            host_config = self.budget.clamp_host_config(host_config)

        payload: dict[str, tp.Any] = {
            "Image": config.image,
            "Cmd": list(_IDLE_CONTAINER_CMD),
            "WorkingDir": config.workdir,
            "Env": [f"{k}={v}" for k, v in config.env.items()],
            "Tty": False,
            "HostConfig": host_config,
        }
        query = f"?name={urllib.parse.quote(name)}" if name else ""
        resp = self._request("POST", f"{self.api_prefix}/containers/create{query}", body=payload, timeout=30.0)
        if resp.status == 404 and config.pull_if_missing:
            with self._images_lock:
                was_cached = config.image in self._present_images
                self._present_images.discard(config.image)
            if was_cached:
                self.ensure_image(config.image, pull=True)
                resp = self._request("POST", f"{self.api_prefix}/containers/create{query}", body=payload, timeout=30.0)
        if resp.status != 201:
            raise SandboxInfraError(f"Container create failed: {self._error_message(resp)}")
        cid = json.loads(resp.body.decode("utf-8")).get("Id")
        if not cid:
            raise SandboxInfraError("Container create returned no Id.")
        return str(cid)

    def start_container(self, container_id: str) -> None:
        """Start a created container."""
        resp = self._request("POST", f"{self.api_prefix}/containers/{container_id}/start", timeout=30.0)
        if resp.status not in (204, 304):
            raise SandboxInfraError(f"Container start failed: {self._error_message(resp)}")

    def remove_container(self, container_id: str, *, force: bool = True) -> None:
        """Stop and remove a container, ignoring 404 if already gone."""
        flag = "true" if force else "false"
        resp = self._request("DELETE", f"{self.api_prefix}/containers/{container_id}?force={flag}&v=true", timeout=15.0)
        if resp.status not in (200, 204, 404):
            raise SandboxInfraError(f"Container remove failed: {self._error_message(resp)}")

    def put_files(
        self,
        container_id: str,
        files: collections.abc.Mapping[str, bytes | str],
        *,
        base_dir: str = "/workspace",
        timeout: float = 30.0,
    ) -> None:
        """Upload in-memory files into ``container_id`` via tar archive."""
        if not files:
            return
        buf = io.BytesIO()
        now = int(time.time())
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for rel_path, content in files.items():
                raw = content.encode("utf-8") if isinstance(content, str) else bytes(content)
                info = tarfile.TarInfo(name=_normalize_container_relpath(rel_path, base_dir))
                info.size, info.mtime, info.mode = len(raw), now, 0o644
                tf.addfile(info, io.BytesIO(raw))
        encoded_path = urllib.parse.quote(base_dir, safe="/")
        resp = self._request(
            "PUT",
            f"{self.api_prefix}/containers/{container_id}/archive?path={encoded_path}",
            body=buf.getvalue(),
            content_type="application/x-tar",
            timeout=timeout,
        )
        if not (200 <= resp.status < 300):
            raise SandboxInfraError(f"Archive upload failed: {self._error_message(resp)}")

    def get_file(self, container_id: str, path: str, *, max_bytes: int | None = None) -> bytes:
        """Download a single regular file from ``container_id`` via tar archive."""
        encoded_path = urllib.parse.quote(path, safe="/")
        body_cap = None if max_bytes is None else max(0, int(max_bytes)) + _TAR_READ_SLACK_BYTES
        resp = self._request(
            "GET",
            f"{self.api_prefix}/containers/{container_id}/archive?path={encoded_path}",
            timeout=30.0,
            max_body_bytes=body_cap,
        )
        if resp.status >= 500:
            raise SandboxInfraError(f"Engine error reading '{path}' from container: {self._error_message(resp)}")
        if not (200 <= resp.status < 300):
            raise FileNotFoundError(f"Cannot read '{path}' from container: {self._error_message(resp)}")
        data = _first_regular_tar_member(resp.body, max_bytes)
        if data is None:
            raise FileNotFoundError(f"Archive for '{path}' contained no regular file.")
        return data

    def exec_run(
        self,
        container_id: str,
        cmd: list[str],
        *,
        workdir: str | None = None,
        env: collections.abc.Mapping[str, str] | None = None,
        stdin: str | None = None,
        timeout: float = 30.0,
        max_output_chars: int = 16384,
        max_stdin_bytes: int = 16 * 1024 * 1024,
    ) -> ExecResult:
        """Execute ``cmd`` in ``container_id`` with one overall deadline and bounded output."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        if stdin is not None and len(stdin.encode("utf-8", errors="replace")) > max_stdin_bytes:
            return ExecResult(False, "", f"stdin payload exceeds max_stdin_bytes={max_stdin_bytes}.", None)
        stdin_path: str | None = None
        killed = exec_started = False
        pid_path = f"/tmp/.ed_pid_{uuid.uuid4().hex}"
        backstop_s = max(1, math.ceil(float(timeout))) + 2

        try:
            if stdin is not None:
                if (remaining := deadline - time.monotonic()) <= 0:
                    return ExecResult._timeout()
                stdin_name = f".ed_stdin_{uuid.uuid4().hex}"
                stdin_path = f"/tmp/{stdin_name}"
                try:
                    if type(self).put_files is EngineSocketClient.put_files:
                        self.put_files(container_id, {stdin_name: stdin}, base_dir="/tmp", timeout=remaining)
                    else:
                        self.put_files(container_id, {stdin_name: stdin}, base_dir="/tmp")
                except TimeoutError:
                    return ExecResult._timeout()

            exec_cmd = ["/bin/sh", "-c", _EXEC_WATCHDOG_SCRIPT, "sh", pid_path, str(backstop_s), stdin_path or "", *cmd]
            create_payload: dict[str, tp.Any] = {
                "AttachStdout": True,
                "AttachStderr": True,
                "AttachStdin": False,
                "Tty": False,
                "Cmd": exec_cmd,
            }
            if workdir:
                create_payload["WorkingDir"] = workdir
            if env:
                create_payload["Env"] = [f"{k}={v}" for k, v in env.items()]

            if (remaining := deadline - time.monotonic()) <= 0:
                return ExecResult._timeout()
            try:
                created = self._request(
                    "POST",
                    f"{self.api_prefix}/containers/{container_id}/exec",
                    body=create_payload,
                    timeout=min(15.0, remaining),
                )
            except TimeoutError:
                return ExecResult._timeout()
            if not (200 <= created.status < 300):
                return ExecResult._infra(f"exec create failed: {self._error_message(created)}")
            try:
                exec_id = json.loads(created.body.decode("utf-8")).get("Id")
            except (UnicodeDecodeError, json.JSONDecodeError, AttributeError) as exc:
                return ExecResult._infra(f"exec create returned invalid JSON: {exc}")
            if not exec_id:
                return ExecResult._infra("exec create returned no Id.")

            remaining = deadline - time.monotonic()
            try:
                if remaining <= 0:
                    raise TimeoutError("exec deadline expired before start")
                exec_started = True
                started = self._request(
                    "POST",
                    f"{self.api_prefix}/exec/{exec_id}/start",
                    body={"Detach": False, "Tty": False},
                    timeout=remaining,
                    max_body_bytes=max(max_output_chars * 8, 65536),
                )
            except TimeoutError:
                killed = True
                self._kill_exec(container_id, pid_path)
                return ExecResult._timeout()
            except BaseException:
                if exec_started:
                    killed = True
                    self._kill_exec(container_id, pid_path)
                raise

            if not (200 <= started.status < 300):
                return ExecResult._infra(f"exec start failed: {self._error_message(started)}")

            stdout, stderr = _demux_docker_stream(started.body, max_output_chars)
            if getattr(started, "truncated", False):
                killed = True
                self._kill_exec(container_id, pid_path)
                note = "[output limit exceeded; command killed]"
                return ExecResult(False, stdout, f"{stderr}\n{note}" if stderr else note, None)

            inspected = self._request("GET", f"{self.api_prefix}/exec/{exec_id}/json", timeout=10.0)
            if not (200 <= inspected.status < 300):
                return ExecResult._infra(
                    f"exec inspect failed: {self._error_message(inspected)}", stdout=stdout, stderr=stderr
                )
            try:
                meta = json.loads(inspected.body.decode("utf-8", errors="replace"))
            except json.JSONDecodeError as exc:
                return ExecResult._infra(f"exec inspect returned invalid JSON: {exc}", stdout=stdout, stderr=stderr)
            if not isinstance(meta, dict) or bool(meta.get("Running", False)) or meta.get("ExitCode") is None:
                return ExecResult._infra(
                    "exec inspect returned null ExitCode or still-running process.", stdout=stdout, stderr=stderr
                )
            exit_code = int(meta["ExitCode"])
            return ExecResult(ok=(exit_code == 0), stdout=stdout, stderr=stderr, returncode=exit_code)
        except (SandboxInfraError, TimeoutError) as exc:
            return ExecResult._infra(str(exc))
        finally:
            leftovers = [p for p in (stdin_path, pid_path if (exec_started and not killed) else None) if p]
            if leftovers:
                try:
                    self._cleanup_temp(container_id, *leftovers)
                except Exception:
                    pass

    def _kill_exec(self, container_id: str, pid_path: str) -> None:
        try:
            self._detached_exec(container_id, ["/bin/sh", "-c", _EXEC_KILL_SCRIPT, "sh", pid_path])
        except Exception:
            pass

    def _cleanup_temp(self, container_id: str, *paths: str) -> None:
        self._detached_exec(container_id, ["rm", "-f", *paths])

    def _detached_exec(self, container_id: str, cmd: list[str], *, user: str | None = None) -> str | None:
        payload: dict[str, tp.Any] = {"AttachStdout": False, "AttachStderr": False, "Tty": False, "Cmd": cmd}
        if user is not None:
            payload["User"] = user
        created = self._request("POST", f"{self.api_prefix}/containers/{container_id}/exec", body=payload, timeout=5.0)
        if not (200 <= created.status < 300):
            return None
        try:
            exec_id = json.loads(created.body.decode("utf-8")).get("Id")
        except (UnicodeDecodeError, json.JSONDecodeError, AttributeError):
            return None
        if not exec_id:
            return None
        started = self._request(
            "POST", f"{self.api_prefix}/exec/{exec_id}/start", body={"Detach": True, "Tty": False}, timeout=5.0
        )
        return str(exec_id) if 200 <= started.status < 300 else None

    def kill_all_processes(self, container_id: str, *, wait: float = _KILL_ALL_WAIT_S) -> None:
        """SIGKILL every process in ``container_id`` except pid 1, waiting up to ``wait`` seconds."""
        exec_id = self._detached_exec(container_id, ["/bin/sh", "-c", _KILL_ALL_SCRIPT], user="root")
        if exec_id is None:
            raise SandboxInfraError(f"Could not start the process-kill exec in container {container_id}.")
        deadline = time.monotonic() + max(0.0, float(wait))
        while True:
            remaining = deadline - time.monotonic()
            try:
                resp = self._request(
                    "GET",
                    f"{self.api_prefix}/exec/{exec_id}/json",
                    timeout=max(0.05, min(2.0, remaining)) if remaining > 0 else 0.05,
                )
                meta = json.loads(resp.body.decode("utf-8", errors="replace")) if 200 <= resp.status < 300 else {}
            except (SandboxInfraError, TimeoutError, json.JSONDecodeError):
                meta = {}
            if isinstance(meta, dict) and meta.get("Running") is False:
                return
            if time.monotonic() >= deadline:
                break
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
        raise SandboxInfraError(
            f"Timed out after {wait}s waiting for process-kill exec {exec_id} in container {container_id} to complete."
        )


_PRLIMIT_BIN: str | None = shutil.which("prlimit") if _POSIX else None
_UNSHARE_PREFIX_LOCK = threading.Lock()
_UNSHARE_PREFIX_CACHE: dict[tuple[str, bool], tuple[str, ...] | None] = {}


def _resolve_unshare_pidns_prefix(*, unshare_net: bool = False) -> tuple[str, ...] | None:
    """Return a probed Linux ``unshare`` user+PID namespace prefix, or ``None`` if unavailable."""
    if not _POSIX or (unshare_bin := shutil.which("unshare")) is None:
        return None
    cache_key = (unshare_bin, bool(unshare_net))
    with _UNSHARE_PREFIX_LOCK:
        if cache_key in _UNSHARE_PREFIX_CACHE:
            return _UNSHARE_PREFIX_CACHE[cache_key]
    true_bin = "/bin/true" if os.path.exists("/bin/true") else (shutil.which("true") or "/bin/true")
    net = ("--net",) if unshare_net else ()
    base = (unshare_bin, "--user")
    mid = ("--pid", "--fork", "--mount-proc")
    candidates = (
        (*base, "--map-current-user", *mid, "--kill-child=SIGKILL", *net),
        (*base, "--map-current-user", *mid, *net),
        (*base, *mid, "--kill-child=SIGKILL", *net),
        (*base, *mid, *net),
    )
    resolved: tuple[str, ...] | None = None
    for cand in candidates:
        try:
            probe = subprocess.run(
                [*cand, "--", true_bin],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5.0,
                check=False,
            )
            if probe.returncode == 0:
                resolved = cand
                break
        except (OSError, subprocess.SubprocessError):
            continue
    with _UNSHARE_PREFIX_LOCK:
        _UNSHARE_PREFIX_CACHE[cache_key] = resolved
    return resolved


_POST_EXEC_RLIMIT_CODE = (
    "import os, resource, signal, sys\n"
    "cpu, mem, fsize = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])\n"
    "try:\n"
    "    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGXCPU})\n"
    "    signal.signal(signal.SIGXCPU, signal.SIG_DFL)\n"
    "except (ValueError, OSError):\n"
    "    pass\n"
    "resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))\n"
    "if mem > 0:\n"
    "    try:\n        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))\n    except (ValueError, OSError):\n        pass\n"
    "if fsize > 0:\n"
    "    resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))\n"
    "os.execvp(sys.argv[4], sys.argv[4:])\n"
)


class SandboxSession(abc.ABC):
    """Stateful per-episode execution environment (local workspace or container)."""

    @property
    @abc.abstractmethod
    def workdir(self) -> str:
        """Default working directory inside the session."""

    @property
    @abc.abstractmethod
    def jailed(self) -> bool:
        """Whether execution is isolated inside a container or namespace jail."""

    @abc.abstractmethod
    def exec(
        self,
        cmd: list[str] | str,
        *,
        workdir: str | None = None,
        env: collections.abc.Mapping[str, str] | None = None,
        stdin: str | None = None,
        timeout: float | None = None,
    ) -> ExecResult:
        """Execute ``cmd`` (argv list or shell string) inside the session."""

    async def exec_async(
        self,
        cmd: list[str] | str,
        *,
        workdir: str | None = None,
        env: collections.abc.Mapping[str, str] | None = None,
        stdin: str | None = None,
        timeout: float | None = None,
    ) -> ExecResult:
        """Non-blocking wrapper around :meth:`exec`."""
        return await asyncio.to_thread(self.exec, cmd, workdir=workdir, env=env, stdin=stdin, timeout=timeout)

    def run_python(self, code: str, *, stdin: str | None = None, timeout: float | None = None) -> ExecResult:
        """Execute an isolated Python snippet inside the session."""
        py_bin = sys.executable if isinstance(self, LocalSandboxSession) else "python3"
        return self.exec([py_bin, "-I", "-c", code], stdin=stdin, timeout=timeout)

    def run_bash(self, command: str, *, shell: str = "/bin/sh", timeout: float | None = None) -> ExecResult:
        """Execute a shell command inside the session."""
        return self.exec([shell, "-c", command], timeout=timeout)

    @abc.abstractmethod
    def write_files(self, files: collections.abc.Mapping[str, bytes | str]) -> None:
        """Write relative or session-rooted files into the workspace."""

    @abc.abstractmethod
    def read_file(self, path: str, *, max_chars: int | None = None) -> str:
        """Read a UTF-8 file from the session workspace (up to ``max_chars + 1`` when bounded)."""

    def kill_sandbox_processes(self) -> None:
        """SIGKILL every process running inside the sandbox, leaving the session usable."""
        raise NotImplementedError(f"{type(self).__name__} does not implement kill_sandbox_processes().")

    @abc.abstractmethod
    def close(self) -> None:
        """Destroy the container or temporary workspace."""

    def __enter__(self) -> SandboxSession:
        return self

    def __exit__(self, exc_type: tp.Any, exc: tp.Any, tb: tp.Any) -> None:
        self.close()


class ContainerSandboxSession(SandboxSession):
    """Stateful session backed by a Kiri or Docker container."""

    def __init__(self, client: EngineSocketClient, config: ContainerConfig):
        self._client = client
        self._config = config
        self._container_id = client.create_container(config)
        self._closed = False
        try:
            params = inspect.signature(client.exec_run).parameters
            self._client_accepts_max_stdin = "max_stdin_bytes" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            self._client_accepts_max_stdin = isinstance(client, EngineSocketClient)
        try:
            client.start_container(self._container_id)
            res = client.exec_run(self._container_id, ["mkdir", "-p", "--", config.workdir], workdir="/", timeout=10.0)
            if res.infra_error or res.timed_out or (not res.ok and isinstance(client, EngineSocketClient)):
                detail = res.infra_error or res.stderr or f"exit code {res.returncode}"
                raise SandboxInfraError(f"Failed to prepare container workdir '{config.workdir}': {detail}")
        except BaseException:
            try:
                client.remove_container(self._container_id, force=True)
            except Exception:
                pass
            raise

    @property
    def container_id(self) -> str:
        return self._container_id

    @property
    def workdir(self) -> str:
        return self._config.workdir

    @property
    def jailed(self) -> bool:
        return True

    def exec(
        self,
        cmd: list[str] | str,
        *,
        workdir: str | None = None,
        env: collections.abc.Mapping[str, str] | None = None,
        stdin: str | None = None,
        timeout: float | None = None,
    ) -> ExecResult:
        if self._closed:
            return ExecResult._infra("Session is closed.")
        if stdin is not None and len(stdin.encode("utf-8", errors="replace")) > self._config.max_stdin_bytes:
            return ExecResult(False, "", f"stdin payload exceeds max_stdin_bytes={self._config.max_stdin_bytes}.", None)
        argv = ["/bin/sh", "-c", cmd] if isinstance(cmd, str) else list(cmd)
        merged_env = {**self._config.env, **(env or {})}
        extra = {"max_stdin_bytes": self._config.max_stdin_bytes} if self._client_accepts_max_stdin else {}
        return self._client.exec_run(
            self._container_id,
            argv,
            workdir=workdir or self._config.workdir,
            env=merged_env or None,
            stdin=stdin,
            timeout=float(timeout if timeout is not None else self._config.timeout),
            max_output_chars=self._config.max_output_chars,
            **extra,
        )

    def write_files(self, files: collections.abc.Mapping[str, bytes | str]) -> None:
        if self._closed:
            raise SandboxInfraError("Session is closed.")
        if not files:
            return
        norm_paths = [_normalize_container_relpath(p, self._config.workdir) for p in files]
        dirs = sorted({posixpath.dirname(c) for c in norm_paths if posixpath.dirname(c) not in ("", ".")})
        if dirs:
            targets = [posixpath.join(self._config.workdir, d) for d in dirs]
            res = self._client.exec_run(self._container_id, ["mkdir", "-p", "--", *targets], workdir="/", timeout=10.0)
            if res.infra_error or res.timed_out:
                raise SandboxInfraError(
                    f"Failed to create directories in container: {res.infra_error or 'command timed out'}"
                )
            if not res.ok:
                raise OSError(
                    f"Failed to create directories in container: {res.stderr or f'exit code {res.returncode}'}"
                )
        self._client.put_files(self._container_id, files, base_dir=self._config.workdir)

    def read_file(self, path: str, *, max_chars: int | None = None) -> str:
        if self._closed:
            raise SandboxInfraError("Session is closed.")
        full = path if posixpath.isabs(path) else posixpath.join(self._config.workdir, path)
        if max_chars is None:
            return self._client.get_file(self._container_id, full).decode("utf-8", errors="replace")
        limit = max(0, int(max_chars))
        return self._client.get_file(self._container_id, full, max_bytes=limit * 4 + 4).decode(
            "utf-8", errors="replace"
        )[: limit + 1]

    def kill_sandbox_processes(self) -> None:
        """SIGKILL every process in the container except pid 1."""
        if self._closed:
            raise SandboxInfraError("Session is closed.")
        self._client.kill_all_processes(self._container_id)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._client.remove_container(self._container_id, force=True)
            except Exception:
                pass


def _rmtree_force(root: str) -> None:
    """Remove ``root``, restoring directory permissions (without following symlinks) if needed."""
    abs_root = os.path.abspath(root)

    def _within(p: str) -> bool:
        ap = os.path.abspath(p)
        return ap == abs_root or ap.startswith(abs_root + os.sep)

    def _on_error(func: tp.Any, path: str, _exc: tp.Any) -> None:
        try:
            for candidate in (path, os.path.dirname(path)):
                if candidate and _within(candidate) and not os.path.islink(candidate):
                    os.chmod(candidate, stat.S_IMODE(os.lstat(candidate).st_mode) | stat.S_IRWXU)
            if func in (os.unlink, os.remove, os.rmdir):
                func(path)
        except (OSError, TypeError):
            pass

    rm_kw = {"onexc": _on_error} if sys.version_info >= (3, 12) else {"onerror": _on_error}
    for attempt in range(5):
        if not os.path.exists(root):
            return
        try:
            shutil.rmtree(root, **rm_kw)
        except OSError:
            pass
        if not os.path.exists(root):
            return
        if attempt < 4:
            time.sleep(0.05)


def _open_regular_fd(
    path: str,
    flags: int,
    *,
    open_mode: str,
    err_label: str,
    dir_fd: int | None = None,
    file_mode: int = 0o644,
) -> tp.IO[bytes]:
    """Open a regular file non-blockingly with ``O_NOFOLLOW``, rejecting FIFOs/symlinks/devices."""
    full_flags = flags | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, full_flags, file_mode, dir_fd=dir_fd) if dir_fd is not None else os.open(path, full_flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(err_label)
        if hasattr(os, "set_blocking"):
            os.set_blocking(fd, True)
        return os.fdopen(fd, open_mode)
    except BaseException:
        os.close(fd)
        raise


class LocalSandboxSession(SandboxSession):
    """Child-process session with a persistent per-episode workspace and optional ``bwrap``/``unshare`` jail."""

    def __init__(self, config: ContainerConfig):
        policy = config.use_jail
        if policy not in _JAIL_POLICIES:
            raise ValueError(f"use_jail must be one of {_JAIL_POLICIES}; got {policy!r}.")
        bwrap = shutil.which("bwrap") if (policy != "off" and _POSIX) else None
        unshare_prefix: tuple[str, ...] | None = None
        if policy in ("auto", "required") and bwrap is None:
            raise SandboxInfraError(
                f"use_jail={policy!r} requires `bwrap` (bubblewrap) on PATH to isolate local sandbox commands. "
                "Install bubblewrap, use a container backend, pass ContainerConfig(use_jail='pidns') for Linux "
                "`unshare` PID-namespace isolation, or pass ContainerConfig(use_jail='off') to run model commands "
                "UNJAILED explicitly."
            )
        if policy == "pidns" and bwrap is None:
            if config.read_only_rootfs:
                raise SandboxInfraError(
                    "read_only_rootfs=True cannot be enforced with use_jail='pidns' when `bwrap` is unavailable; "
                    "install bubblewrap or disable read_only_rootfs."
                )
            unshare_prefix = _resolve_unshare_pidns_prefix(unshare_net=(config.network is False))
            if unshare_prefix is None:
                raise SandboxInfraError(
                    "use_jail='pidns' requires `bwrap` or a working Linux `unshare` (user+pid namespace) on PATH. "
                    "Enable unprivileged user namespaces, install bubblewrap, or pass ContainerConfig(use_jail='off') "
                    "to run model commands UNJAILED explicitly."
                )
        if bwrap is None and unshare_prefix is None:
            if config.network is False:
                raise SandboxInfraError(
                    "network=False was requested but cannot be enforced with use_jail='off'; "
                    "leave network unset (None), use use_jail='pidns', or enable the bwrap jail."
                )
            if config.read_only_rootfs:
                raise SandboxInfraError(
                    "read_only_rootfs=True cannot be enforced with use_jail='off'; enable the bwrap jail."
                )
        self._config = config
        self._bwrap = bwrap
        self._unshare_prefix = unshare_prefix
        self._root = os.path.realpath(tempfile.mkdtemp(prefix="edenv-"))
        self._closed = False
        self._pgid_lock = threading.Lock()
        self._spawned_pgids: set[int] = set()

    @property
    def workdir(self) -> str:
        return self._root

    @property
    def jailed(self) -> bool:
        return self._bwrap is not None

    @property
    def pid_isolated(self) -> bool:
        """Whether commands run in a private PID namespace (via ``bwrap`` or ``unshare``)."""
        return self._bwrap is not None or self._unshare_prefix is not None

    def _strip_workdir_prefix(self, abs_path: str) -> str:
        cfg_wd = self._config.workdir.rstrip("/")
        if cfg_wd and abs_path == cfg_wd:
            return ""
        if cfg_wd and abs_path.startswith(cfg_wd + "/"):
            return abs_path[len(cfg_wd) + 1 :]
        return abs_path.lstrip("/")

    def _resolve_local_path(self, rel_or_abs: str) -> str:
        if os.path.isabs(rel_or_abs):
            real = os.path.realpath(rel_or_abs)
            if real == self._root or real.startswith(self._root + os.sep):
                return real
            target = os.path.realpath(os.path.join(self._root, self._strip_workdir_prefix(rel_or_abs)))
        else:
            target = os.path.realpath(os.path.join(self._root, rel_or_abs))
        if target != self._root and not target.startswith(self._root + os.sep):
            raise ValueError(f"Path '{rel_or_abs}' escapes sandbox workspace.")
        return target

    def _resolve_local_write_relpath(self, rel_or_abs: str) -> str:
        """Resolve ``rel_or_abs`` lexically relative to ``self._root`` without following symlinks."""
        if os.path.isabs(rel_or_abs):
            norm = os.path.normpath(rel_or_abs)
            if norm == self._root:
                return ""
            if norm.startswith(self._root + os.sep):
                return norm[len(self._root) + 1 :]
            if rel_or_abs.startswith(self._root + os.sep):
                raise ValueError(f"Path '{rel_or_abs}' escapes sandbox workspace.")
            joined = os.path.normpath(os.path.join(self._root, self._strip_workdir_prefix(rel_or_abs)))
        else:
            joined = os.path.normpath(os.path.join(self._root, rel_or_abs))
        if joined != self._root and not joined.startswith(self._root + os.sep):
            raise ValueError(f"Path '{rel_or_abs}' escapes sandbox workspace.")
        return "" if joined == self._root else joined[len(self._root) + 1 :]

    @staticmethod
    def _sandbox_path() -> str:
        py_dirs = [os.path.dirname(os.path.abspath(sys.executable))]
        real_dir = os.path.dirname(os.path.realpath(sys.executable))
        if real_dir not in py_dirs:
            py_dirs.append(real_dir)
        return f"{':'.join(py_dirs)}:{_DEFAULT_PATH}"

    def _build_bwrap_argv(self, argv: list[str], cwd: str) -> list[str]:
        assert self._bwrap is not None
        cmd = [
            self._bwrap,
            "--unshare-user",
            "--unshare-pid",
            "--unshare-ipc",
            "--unshare-uts",
            "--cap-drop",
            "ALL",
            "--die-with-parent",
        ]
        runtime_dirs = ["/usr", "/bin", "/sbin", "/lib", "/lib64"]
        for cand in (os.path.realpath(sys.base_prefix), os.path.abspath(sys.prefix), os.path.realpath(sys.prefix)):
            if cand and not any(cand == d or cand.startswith(d + "/") for d in runtime_dirs):
                runtime_dirs.append(cand)
        for d in runtime_dirs:
            if os.path.exists(d):
                cmd += ["--ro-bind", d, d]
        cmd += ["--dev", "/dev", "--proc", "/proc"]
        if self._config.tmpfs_mb > 0:
            cmd += ["--size", str(int(self._config.tmpfs_mb) * 1024 * 1024), "--tmpfs", "/tmp"]
        else:
            cmd += ["--dir", "/tmp"]
        if not self._config.network:
            cmd.append("--unshare-net")
        else:
            for p in ("/etc/resolv.conf", "/etc/hosts", "/etc/nsswitch.conf"):
                if os.path.exists(p):
                    cmd += ["--ro-bind", p, p]
        exe_arg = argv[0]
        if os.path.isabs(exe_arg) or os.sep in exe_arg or (os.altsep and os.altsep in exe_arg):
            resolved_exe = exe_arg
        else:
            resolved_exe = shutil.which(exe_arg, path=self._sandbox_path()) or exe_arg
        return [*cmd, "--bind", self._root, self._root, "--chdir", cwd, "--", resolved_exe, *argv[1:]]

    def exec(
        self,
        cmd: list[str] | str,
        *,
        workdir: str | None = None,
        env: collections.abc.Mapping[str, str] | None = None,
        stdin: str | None = None,
        timeout: float | None = None,
    ) -> ExecResult:
        if self._closed:
            return ExecResult._infra("Session is closed.")
        cwd = self._resolve_local_path(workdir) if workdir else self._root
        os.makedirs(cwd, exist_ok=True)
        budget = float(timeout if timeout is not None else self._config.timeout)
        stdin_bytes = stdin.encode("utf-8", errors="replace") if stdin is not None else None
        if stdin_bytes is not None and len(stdin_bytes) > self._config.max_stdin_bytes:
            return ExecResult(False, "", f"stdin payload exceeds max_stdin_bytes={self._config.max_stdin_bytes}.", None)
        cpu_cap = math.ceil(budget) + 1
        mem_bytes = int(self._config.memory_mb) * 1024 * 1024 if self._config.memory_mb > 0 else 0
        fsize_bytes = int(self._config.max_file_size_mb) * 1024 * 1024 if self._config.max_file_size_mb > 0 else 0

        argv = ["/bin/sh", "-c", cmd] if isinstance(cmd, str) else list(cmd)
        full_argv = self._build_bwrap_argv(argv, cwd) if self._bwrap is not None else argv
        if _POSIX:
            if _PRLIMIT_BIN is not None:
                rlimit = [_PRLIMIT_BIN, f"--cpu={cpu_cap}:{cpu_cap + 1}"]
                if mem_bytes > 0:
                    rlimit.append(f"--as={mem_bytes}:{mem_bytes}")
                if fsize_bytes > 0:
                    rlimit.append(f"--fsize={fsize_bytes}:{fsize_bytes}")
                limited_argv = [*rlimit, "--", *full_argv]
            else:
                limited_argv = [
                    sys.executable,
                    "-c",
                    _POST_EXEC_RLIMIT_CODE,
                    str(cpu_cap),
                    str(mem_bytes),
                    str(fsize_bytes),
                    *full_argv,
                ]
            spawn_argv = (
                [*self._unshare_prefix, "--", *limited_argv] if self._unshare_prefix is not None else limited_argv
            )
        else:
            spawn_argv = full_argv

        proc_env = {
            **{k: os.environ[k] for k in _SAFE_ENV_KEYS if k in os.environ},
            "PATH": self._sandbox_path(),
            "HOME": self._root,
            "TMPDIR": self._root,
            "PYTHONDONTWRITEBYTECODE": "1",
            **self._config.env,
            **(env or {}),
        }
        try:
            proc = subprocess.Popen(
                spawn_argv,
                stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=cwd,
                env=proc_env,
                preexec_fn=None,
                start_new_session=_POSIX,
            )
            if _POSIX:
                with self._pgid_lock:
                    self._spawned_pgids.add(proc.pid)
        except OSError as exc:
            return ExecResult._infra(str(exc))

        out_buf: list[bytes] = []
        err_buf: list[bytes] = []
        cap = self._config.max_output_chars
        byte_cap = max(cap * 4, 4096)

        def _drain(stream: tp.IO[bytes] | None, sink: list[bytes]) -> None:
            if stream is None:
                return
            kept = 0
            try:
                while chunk := (stream.read1(65536) if hasattr(stream, "read1") else stream.read(65536)):
                    if kept < byte_cap:
                        piece = chunk[: byte_cap - kept]
                        sink.append(piece)
                        kept += len(piece)
            except (OSError, ValueError):
                pass
            finally:
                try:
                    stream.close()
                except OSError:
                    pass

        def _feed(stream: tp.IO[bytes], payload: bytes) -> None:
            try:
                stream.write(payload)
            except (BrokenPipeError, OSError, ValueError):
                pass
            finally:
                try:
                    stream.close()
                except (BrokenPipeError, OSError, ValueError):
                    pass

        def _kill_group() -> None:
            if not (_POSIX and _signal_group(proc.pid, signal.SIGKILL)):
                proc.kill()

        t_out = t_err = t_in = None
        timed_out = killed_group = False
        try:
            t_out = threading.Thread(target=_drain, args=(proc.stdout, out_buf), daemon=True)
            t_err = threading.Thread(target=_drain, args=(proc.stderr, err_buf), daemon=True)
            t_out.start()
            t_err.start()
            if stdin_bytes is not None and proc.stdin is not None:
                t_in = threading.Thread(target=_feed, args=(proc.stdin, stdin_bytes), daemon=True)
                t_in.start()
            try:
                proc.wait(timeout=budget)
            except subprocess.TimeoutExpired:
                timed_out = killed_group = True
                _kill_group()
                proc.wait()
        except BaseException:
            killed_group = True
            _kill_group()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
            raise
        finally:
            for pipe, thread in ((proc.stdin, t_in), (proc.stdout, t_out), (proc.stderr, t_err)):
                if pipe is not None and thread is None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
            for thread in (t_in, t_out, t_err):
                if thread is not None:
                    thread.join(timeout=1.0)
            if _POSIX:
                if killed_group:
                    _wait_groups_gone([proc.pid], 0.5)
                if not _signal_group(proc.pid, 0):
                    with self._pgid_lock:
                        self._spawned_pgids.discard(proc.pid)

        timed_out |= _CPU_BUDGET_RETURNCODE is not None and proc.returncode == _CPU_BUDGET_RETURNCODE
        return ExecResult(
            ok=(proc.returncode == 0 and not timed_out),
            stdout=b"".join(out_buf).decode("utf-8", errors="replace")[:cap],
            stderr=b"".join(err_buf).decode("utf-8", errors="replace")[:cap],
            returncode=proc.returncode,
            timed_out=timed_out,
        )

    def write_files(self, files: collections.abc.Mapping[str, bytes | str]) -> None:
        if self._closed:
            raise SandboxInfraError("Session is closed.")
        for rel_path, content in files.items():
            parts = [p for p in self._resolve_local_write_relpath(rel_path).split(os.sep) if p and p != "."]
            if not parts:
                raise IsADirectoryError(f"Cannot write '{rel_path}': destination is a directory.")
            raw = content.encode("utf-8") if isinstance(content, str) else bytes(content)
            if not _POSIX:
                target = self._resolve_local_path(rel_path)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with open(target, "wb") as f:
                    f.write(raw)
                continue
            dir_fd: int | None = None
            try:
                dir_fd = os.open(self._root, os.O_RDONLY | os.O_DIRECTORY)
                dir_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
                for part in parts[:-1]:
                    try:
                        os.mkdir(part, 0o755, dir_fd=dir_fd)
                    except FileExistsError:
                        pass
                    next_fd = os.open(part, dir_flags, dir_fd=dir_fd)
                    os.close(dir_fd)
                    dir_fd = next_fd
                with _open_regular_fd(
                    parts[-1],
                    os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                    open_mode="wb",
                    err_label=f"Cannot write '{rel_path}': destination is not a regular file.",
                    dir_fd=dir_fd,
                ) as f:
                    f.write(raw)
            finally:
                if dir_fd is not None:
                    try:
                        os.close(dir_fd)
                    except OSError:
                        pass

    def read_file(self, path: str, *, max_chars: int | None = None) -> str:
        if self._closed:
            raise SandboxInfraError("Session is closed.")
        with _open_regular_fd(
            self._resolve_local_path(path), os.O_RDONLY, open_mode="rb", err_label=f"'{path}' is not a regular file."
        ) as f:
            raw = f.read() if max_chars is None else f.read(max(0, int(max_chars)) * 4 + 4)
        text = raw.decode("utf-8", errors="replace")
        return text if max_chars is None else text[: max(0, int(max_chars)) + 1]

    def kill_sandbox_processes(self) -> None:
        """SIGKILL every process group this session started (excluding our own)."""
        if not _POSIX:
            raise SandboxInfraError("kill_sandbox_processes requires a POSIX host.")
        own = os.getpgrp()
        with self._pgid_lock:
            pgids = [g for g in self._spawned_pgids if g > 0 and g != own]
        live = _wait_groups_gone([g for g in pgids if _signal_group(g, signal.SIGKILL)], _KILL_ALL_WAIT_S)
        with self._pgid_lock:
            self._spawned_pgids.difference_update(g for g in pgids if g not in live)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if _POSIX:
                own = os.getpgrp()
                with self._pgid_lock:
                    pgids = [g for g in self._spawned_pgids if g > 0 and g != own]
                    self._spawned_pgids.clear()
                if pgids:
                    _terminate_process_groups(pgids, grace=0.05)
                    _wait_groups_gone([g for g in pgids if _signal_group(g, 0)], _KILL_ALL_WAIT_S)
            _rmtree_force(self._root)


def discover_engine_endpoint(backend: str = "kiri", *, auto_install: bool = False) -> tuple[str | None, str]:
    """Resolve an execution backend endpoint into ``(endpoint, resolved_backend)``."""
    endpoint, kind, _started = _discover_engine_endpoint(backend, auto_install=auto_install)
    return endpoint, kind


def _discover_engine_endpoint(backend: str, *, auto_install: bool = False) -> tuple[str | None, str, bool]:
    """Like :func:`discover_engine_endpoint`, also reporting whether this call booted an owned daemon."""
    mode = backend.lower()
    if mode not in {"local", "auto", "kiri", "docker"}:
        raise ValueError(f"backend must be 'local', 'auto', 'kiri', or 'docker'; got {backend!r}.")
    if mode == "local":
        return None, "local", False

    home = Path.home()
    kiri_candidates = [
        "unix:///dev/shm/kiri/.kiri/run/docker.sock",
        "unix:///dev/shm/kiri/vm-0/.kiri/run/docker.sock",
        "unix:///run/kiri/docker.sock",
        f"unix://{home / '.kiri' / 'run' / 'docker.sock'}",
        f"unix://{home / 'Library' / 'Application Support' / 'Kiri' / 'run' / 'docker.sock'}",
    ]
    if mode in {"auto", "kiri"}:
        for cand in kiri_candidates:
            if os.path.exists(cand.removeprefix("unix://")) and EngineSocketClient(cand).ping():
                return cand, "kiri", False
        if mode == "kiri":
            from .kiri_installer import _ensure_daemon

            booted, started = _ensure_daemon(auto_install=auto_install)
            return booted, "kiri", started

    docker_candidates = ([os.environ["DOCKER_HOST"]] if os.environ.get("DOCKER_HOST") else []) + [
        "unix:///var/run/docker.sock",
        f"unix://{home / '.orbstack' / 'run' / 'docker.sock'}",
        f"unix://{home / '.docker' / 'run' / 'docker.sock'}",
    ]
    for cand in docker_candidates:
        if cand.startswith("unix://") and not os.path.exists(cand.removeprefix("unix://")):
            continue
        client = EngineSocketClient(cand)
        if client.ping():
            try:
                flavor = client.engine_flavor()
            except Exception:
                flavor = "docker"
            return cand, flavor, False

    if mode == "docker":
        raise SandboxInfraError("No reachable Docker Engine socket found.")
    return None, "local", False


class KiriRuntime:
    """Factory that provisions :class:`SandboxSession` instances (Kiri, Docker, auto, or local)."""

    def __init__(
        self,
        *,
        backend: str = "kiri",
        endpoint: str | None = None,
        config: ContainerConfig | None = None,
        auto_install: bool = False,
        token: str | None = None,
    ):
        self._requested_backend = backend.lower()
        self._explicit_endpoint = endpoint
        self._default_config = config or ContainerConfig()
        self._auto_install = bool(auto_install)
        self._token = token
        self._owned_lock = threading.Lock()
        self._owned_daemons: list[str] = []
        self._clients_lock = threading.Lock()
        self._clients: dict[str, EngineSocketClient] = {}

    def _client(self, endpoint: str) -> EngineSocketClient:
        from .kiri_installer import kiri_daemon_budget

        budget = kiri_daemon_budget(endpoint)
        with self._clients_lock:
            client = self._clients.get(endpoint)
            if client is None:
                client = EngineSocketClient(endpoint, token=self._token, budget=budget)
                self._clients[endpoint] = client
            elif client.budget != budget:
                client.budget = budget
            return client

    def resolve(self) -> tuple[str | None, str]:
        """Return ``(endpoint, resolved_backend)`` for this runtime."""
        if self._explicit_endpoint is not None:
            client = self._client(self._explicit_endpoint)
            if not client.ping():
                raise SandboxInfraError(f"Container engine at '{self._explicit_endpoint}' did not answer /_ping.")
            try:
                flavor = client.engine_flavor()
            except Exception:
                flavor = "kiri" if self._requested_backend == "kiri" else "docker"
            return self._explicit_endpoint, flavor
        endpoint, kind, started = _discover_engine_endpoint(self._requested_backend, auto_install=self._auto_install)
        if started and endpoint is not None:
            with self._owned_lock:
                self._owned_daemons.append(endpoint)
        return endpoint, kind

    def create_session(self, config: ContainerConfig | None = None) -> SandboxSession:
        """Start and return one isolated :class:`SandboxSession`."""
        cfg = config or self._default_config
        endpoint, backend_kind = self.resolve()
        if endpoint is None or backend_kind == "local":
            if self._requested_backend == "auto" and cfg.use_jail == "auto":
                cfg = dataclasses.replace(cfg, use_jail="required")
            return LocalSandboxSession(cfg)
        return ContainerSandboxSession(self._client(endpoint), cfg)

    async def create_session_async(self, config: ContainerConfig | None = None) -> SandboxSession:
        """Non-blocking :meth:`create_session`."""
        return await asyncio.to_thread(self.create_session, config)

    def close(self) -> None:
        """Stop the Kiri daemons this runtime booted (reused daemons keep running)."""
        with self._clients_lock:
            self._clients.clear()
        with self._owned_lock:
            owned = list(self._owned_daemons)
            self._owned_daemons.clear()
        if owned:
            from .kiri_installer import shutdown_kiri_daemons

            shutdown_kiri_daemons(owned)

    def __enter__(self) -> KiriRuntime:
        return self

    def __exit__(self, exc_type: tp.Any, exc: tp.Any, tb: tp.Any) -> None:
        self.close()


class SandboxPool:
    """Consistent-hashed pool of sandbox runtimes for synchronous and async RL."""

    def __init__(
        self,
        endpoints: collections.abc.Sequence[str] | str | None = None,
        *,
        backend: str = "kiri",
        config: ContainerConfig | None = None,
        token: str | None = None,
        auto_install: bool = False,
    ):
        self._config = config or ContainerConfig()
        self._token = token
        self._auto_install = bool(auto_install)
        self._owned_daemons: list[str] = []
        self._owned_bridges: list[tuple[str, int]] = []
        raw_specs = [endpoints] if isinstance(endpoints, str) else (list(endpoints) if endpoints else [])
        resolved = self._expand_endpoint_specs(raw_specs) if raw_specs else []
        if resolved:
            rt_backend = "kiri" if backend == "local" else backend
            self._runtimes = [
                KiriRuntime(backend=rt_backend, endpoint=ep, config=self._config, token=token) for ep in resolved
            ]
        else:
            self._runtimes = [
                KiriRuntime(backend=backend, config=self._config, token=token, auto_install=self._auto_install)
            ]
        self._rr_lock = threading.Lock()
        self._rr_counter = 0

    def _expand_endpoint_specs(self, specs: list[str]) -> list[str]:
        from .kiri_installer import _ensure_shm_pool, parse_shm_endpoint_spec

        expanded: list[str] = []
        try:
            for spec in specs:
                parsed = parse_shm_endpoint_spec(spec)
                if parsed is None:
                    expanded.append(spec)
                    continue
                uris, started = _ensure_shm_pool(num_daemons=parsed[1], auto_install=self._auto_install)
                self._owned_daemons.extend(started)
                expanded.extend(uris)
        except BaseException:
            self.close()
            raise
        return expanded

    @classmethod
    def _build_shm_pool(
        cls,
        endpoints: list[str],
        started: list[str],
        opened_bridges: list[tuple[str, int]],
        *,
        config: ContainerConfig | None,
        token: str | None = None,
    ) -> SandboxPool:
        from .kiri_installer import _close_tcp_bridges, shutdown_kiri_daemons

        try:
            pool = cls(endpoints=endpoints, backend="kiri", config=config, token=token)
        except BaseException:
            if opened_bridges:
                _close_tcp_bridges(opened_bridges)
            if started:
                shutdown_kiri_daemons(started)
            raise
        pool._owned_daemons.extend(started)
        pool._owned_bridges.extend(opened_bridges)
        return pool

    @classmethod
    def from_pod_shm(
        cls,
        num_daemons_per_host: int = 8,
        *,
        data_dir: str = "/dev/shm/kiri",
        base_port: int = 2375,
        host_ips: collections.abc.Sequence[str] | None = None,
        auto_install: bool = False,
        config: ContainerConfig | None = None,
        budget: KiriDaemonBudget | None = None,
        expose_bridge: bool = False,
        bridge_token: str | None = None,
        allowed_peers: collections.abc.Sequence[str] | None = None,
    ) -> SandboxPool:
        """Create a RAM-backed Kiri pool, optionally spanning every TPU host."""
        from .kiri_installer import _ensure_pod_shm_pool

        endpoints, started, opened_bridges = _ensure_pod_shm_pool(
            num_daemons_per_host,
            data_dir=data_dir,
            base_port=base_port,
            host_ips=list(host_ips) if host_ips is not None else None,
            auto_install=auto_install,
            budget=budget,
            expose_bridge=expose_bridge,
            bridge_token=bridge_token,
            allowed_peers=list(allowed_peers) if allowed_peers is not None else None,
        )
        return cls._build_shm_pool(endpoints, started, opened_bridges, config=config, token=bridge_token)

    @classmethod
    def from_local_shm(
        cls,
        num_daemons: int = 4,
        *,
        data_dir: str = "/dev/shm/kiri",
        auto_install: bool = False,
        config: ContainerConfig | None = None,
        budget: KiriDaemonBudget | None = None,
        kiri_bin: str | None = None,
    ) -> SandboxPool:
        """Create a local RAM-backed Kiri pool in ``/dev/shm``."""
        from .kiri_installer import _ensure_shm_pool

        endpoints, started = _ensure_shm_pool(
            num_daemons, data_dir=data_dir, kiri_bin=kiri_bin, auto_install=auto_install, budget=budget
        )
        return cls._build_shm_pool(endpoints, started, [], config=config)

    @property
    def size(self) -> int:
        return len(self._runtimes)

    def select_index(self, affinity_key: str | int | None = None) -> int:
        """Select a deterministic worker index for ``affinity_key``."""
        if len(self._runtimes) == 1:
            return 0
        if affinity_key is None:
            with self._rr_lock:
                idx = self._rr_counter % len(self._runtimes)
                self._rr_counter += 1
                return idx
        digest = hashlib.sha256(str(affinity_key).encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") % len(self._runtimes)

    def acquire(self, *, affinity_key: str | int | None = None, config: ContainerConfig | None = None) -> SandboxSession:
        """Provision a session pinned by ``affinity_key``."""
        return self._runtimes[self.select_index(affinity_key)].create_session(config=config or self._config)

    async def acquire_async(
        self, *, affinity_key: str | int | None = None, config: ContainerConfig | None = None
    ) -> SandboxSession:
        """Non-blocking :meth:`acquire`."""
        return await self._runtimes[self.select_index(affinity_key)].create_session_async(config=config or self._config)

    def close(self) -> None:
        """Stop the daemons and TCP bridges this pool (or its runtimes) opened."""
        for rt in getattr(self, "_runtimes", []):
            rt.close()
        bridges = list(getattr(self, "_owned_bridges", []))
        if hasattr(self, "_owned_bridges"):
            self._owned_bridges.clear()
        owned = list(self._owned_daemons)
        self._owned_daemons.clear()
        if bridges or owned:
            from .kiri_installer import _close_tcp_bridges, shutdown_kiri_daemons

            if bridges:
                _close_tcp_bridges(bridges)
            if owned:
                shutdown_kiri_daemons(owned)

    def __enter__(self) -> SandboxPool:
        return self

    def __exit__(self, exc_type: tp.Any, exc: tp.Any, tb: tp.Any) -> None:
        self.close()
