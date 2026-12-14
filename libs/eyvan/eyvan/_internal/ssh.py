# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Plain OpenSSH transport: destinations, argv builders, remote commands, and local tunnels."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import ipaddress
import json
import os
import re
import signal
import socket
import subprocess
import time
import typing as tp
from dataclasses import dataclass, field
from pathlib import Path

from eyvan._internal.owner_only_store import atomic_write_text
from eyvan._internal.subprocess_env import provider_cli_env

_USER = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}")
_HOSTNAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?")
_OPTION = re.compile(r"[A-Za-z][A-Za-z0-9]*=[^\s'\"\\;|&$`<>]+")
_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_POLICIES = frozenset({"yes", "no", "accept-new", "ask", "off"})


class SshError(RuntimeError):
    """An SSH transport operation failed."""


@dataclass(frozen=True, slots=True)
class SshDestination:
    """One SSH destination: a host name or IP literal, with an optional user."""

    host: str
    user: str | None = None

    def __post_init__(self) -> None:
        try:
            ipaddress.ip_address(self.host)
        except ValueError:
            if not _HOSTNAME.fullmatch(self.host) or ".." in self.host:
                raise ValueError(f"invalid SSH host {self.host!r}") from None
        if self.user is not None and not _USER.fullmatch(self.user):
            raise ValueError(f"invalid SSH user {self.user!r}")

    @classmethod
    def parse(cls, value: str) -> SshDestination:
        user, sep, host = value.strip().removeprefix("ssh://").rpartition("@")
        if sep and not user:
            raise ValueError(f"invalid SSH destination {value!r}")
        if host.startswith("[") and host.endswith("]"):
            host = host[1:-1]
        return cls(host=host, user=user if sep else None)

    @property
    def ip(self) -> str | None:
        try:
            return str(ipaddress.ip_address(self.host))
        except ValueError:
            return None

    @property
    def target(self) -> str:
        return f"{self.user}@{self.host}" if self.user else self.host

    def remote_path(self, path: str) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"{self.user + '@' if self.user else ''}{host}:{path}"

    def with_host(self, host: str) -> SshDestination:
        return SshDestination(host=host, user=self.user)


@dataclass(frozen=True, slots=True)
class SshOptions:
    """SSH timing and policy options set by Eyvan."""

    connect_timeout_s: int = 15
    command_timeout_s: float = 600.0
    keepalive_interval_s: int = 15
    keepalive_count: int = 3
    host_key_policy: str = "accept-new"
    batch_mode: bool = True
    extra: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("connect_timeout_s", "keepalive_interval_s", "keepalive_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"SSH option {name} must be a positive integer")
        if not self.command_timeout_s > 0:
            raise ValueError("SSH option command_timeout_s must be positive")
        if self.host_key_policy not in _POLICIES:
            raise ValueError(f"SSH host_key_policy must be one of {sorted(_POLICIES)}")
        for option in self.extra:
            if not _OPTION.fullmatch(option):
                raise ValueError(f"SSH option {option!r} must be KEY=VALUE without shell syntax")

    def argv(self) -> tuple[str, ...]:
        options = [
            f"ConnectTimeout={self.connect_timeout_s}",
            f"ServerAliveInterval={self.keepalive_interval_s}",
            f"ServerAliveCountMax={self.keepalive_count}",
            f"StrictHostKeyChecking={self.host_key_policy}",
            *(("BatchMode=yes",) if self.batch_mode else ()),
            *self.extra,
        ]
        return tuple(part for option in options for part in ("-o", option))


@dataclass(frozen=True, slots=True)
class LocalForward:
    """``-L bind:local_port:remote_host:remote_port`` specification."""

    local_port: int
    remote_host: str
    remote_port: int
    bind: str = "127.0.0.1"

    def __post_init__(self) -> None:
        for port in (self.local_port, self.remote_port):
            if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
                raise ValueError("forwarded ports must be integers between 1 and 65535")
        SshDestination(self.remote_host)
        SshDestination(self.bind)

    @property
    def spec(self) -> str:
        remote = f"[{self.remote_host}]" if ":" in self.remote_host else self.remote_host
        return f"{self.bind}:{self.local_port}:{remote}:{self.remote_port}"


def ssh_argv(
    destination: SshDestination,
    command: str | None,
    *,
    options: SshOptions,
    jump: SshDestination | None = None,
    forwards: tp.Sequence[LocalForward] = (),
) -> tuple[str, ...]:
    """Build ``ssh`` argv; with ``command=None`` it holds ``forwards`` open."""

    return (
        "ssh",
        *options.argv(),
        *(("-J", jump.target) if jump is not None else ()),
        *(part for forward in forwards for part in ("-L", forward.spec)),
        *(
            ("-N", "-o", "ExitOnForwardFailure=yes", "-o", "ControlMaster=no", "-o", "ControlPath=none")
            if command is None
            else ()
        ),
        "--",
        destination.target,
        *((command,) if command is not None else ()),
    )


def scp_argv(
    local: Path, destination: SshDestination, remote_dir: str, *, options: SshOptions, jump: SshDestination | None = None
) -> tuple[str, ...]:
    return (
        "scp",
        *options.argv(),
        *(("-J", jump.target) if jump is not None else ()),
        "--",
        str(local),
        destination.remote_path(remote_dir.rstrip("/") + "/"),
    )


class SshRunner(tp.Protocol):
    def __call__(
        self, args: tp.Sequence[str], *, stdin_text: str | None, timeout: float
    ) -> subprocess.CompletedProcess[str]: ...


def run_ssh(args: tp.Sequence[str], *, stdin_text: str | None, timeout: float) -> subprocess.CompletedProcess[str]:
    io_kwargs: dict[str, tp.Any] = {"stdin": subprocess.DEVNULL} if stdin_text is None else {"input": stdin_text}
    return subprocess.run(
        list(args), capture_output=True, text=True, timeout=timeout, check=False, env=provider_cli_env(), **io_kwargs
    )


def free_local_ports(count: int, *, bind: str = "127.0.0.1") -> tuple[int, ...]:
    if count < 1:
        raise ValueError("count must be positive")
    sockets: list[socket.socket] = []
    try:
        for _ in range(count):
            listener = socket.socket(socket.AF_INET6 if ":" in bind else socket.AF_INET, socket.SOCK_STREAM)
            sockets.append(listener)
            listener.bind((bind, 0))
        return tuple(int(s.getsockname()[1]) for s in sockets)
    finally:
        for s in sockets:
            s.close()


def probe_tcp(host: str, port: int, timeout: float) -> str:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return "open"
    except ConnectionRefusedError:
        return "refused"
    except OSError:
        return "filtered"


def port_is_open(host: str, port: int, timeout: float) -> bool:
    return probe_tcp(host, port, timeout) == "open"


@dataclass(frozen=True, slots=True)
class SshTunnelSpec:
    """One supervised ``ssh -N`` process holding a set of local forwards open."""

    key: str
    entry: SshDestination
    forwards: tuple[LocalForward, ...]
    options: SshOptions = field(default_factory=SshOptions)

    def __post_init__(self) -> None:
        if not _KEY.fullmatch(self.key):
            raise ValueError(f"invalid tunnel key {self.key!r}")
        if not self.forwards:
            raise ValueError("a tunnel needs at least one forward")
        if len({f.local_port for f in self.forwards}) != len(self.forwards):
            raise ValueError("tunnel local ports must be distinct")

    def argv(self) -> tuple[str, ...]:
        return ssh_argv(self.entry, None, options=self.options, forwards=self.forwards)

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.argv()).encode()).hexdigest()


def _process_command(pid: int) -> str | None:
    completed = subprocess.run(("ps", "-o", "command=", "-p", str(pid)), capture_output=True, text=True, check=False)
    text = completed.stdout.strip()
    return text if completed.returncode == 0 and text else None


@dataclass
class SshTunnelManager:
    """Start, reuse, and stop SSH tunnels across processes, recorded by key on disk."""

    directory: Path = field(default_factory=lambda: Path("~/.eyvan/tunnels").expanduser())
    startup_timeout_s: float = 30.0
    popen: tp.Callable[..., tp.Any] = subprocess.Popen
    process_command: tp.Callable[[int], str | None] = _process_command
    port_open: tp.Callable[[str, int, float], bool] = port_is_open
    clock: tp.Callable[[], float] = time.monotonic
    sleep: tp.Callable[[float], None] = time.sleep
    _children: dict[int, tp.Any] = field(default_factory=dict, init=False, repr=False)

    def _paths(self, key: str) -> tuple[Path, Path, Path]:
        if not _KEY.fullmatch(key):
            raise ValueError(f"invalid tunnel key {key!r}")
        return (self.directory / f"{key}.json", self.directory / f"{key}.lock", self.directory / f"{key}.log")

    @contextlib.contextmanager
    def _locked(self, key: str) -> tp.Iterator[None]:
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        descriptor = os.open(self._paths(key)[1], os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

    def _record(self, key: str) -> dict[str, tp.Any] | None:
        try:
            doc = json.loads(self._paths(key)[0].read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return doc if isinstance(doc, dict) and isinstance(doc.get("pid"), int) else None

    def _alive(self, record: dict[str, tp.Any]) -> bool:
        pid = int(record["pid"])
        if (child := self._children.get(pid)) is not None:
            return bool(child.poll() is None)
        cmd = self.process_command(pid)
        return cmd is not None and "ssh" in cmd and str(record.get("first_forward", "")) in cmd

    def _all_ports_open(self, spec: SshTunnelSpec) -> bool:
        return all(self.port_open(f.bind, f.local_port, 1.0) for f in spec.forwards)

    def _healthy(self, spec: SshTunnelSpec, record: dict[str, tp.Any] | None) -> bool:
        return (
            record is not None
            and record.get("fingerprint") == spec.fingerprint
            and self._alive(record)
            and self._all_ports_open(spec)
        )

    def status(self, spec: SshTunnelSpec) -> bool:
        return self._healthy(spec, self._record(spec.key))

    def ensure(self, spec: SshTunnelSpec) -> bool:
        with self._locked(spec.key):
            record = self._record(spec.key)
            if self._healthy(spec, record):
                return False
            if record is not None and self._alive(record):
                self._terminate(int(record["pid"]))
            record_path, _, log_path = self._paths(spec.key)
            with log_path.open("ab") as log:
                os.chmod(log_path, 0o600)
                process = self.popen(
                    list(spec.argv()),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=log,
                    start_new_session=True,
                    close_fds=True,
                    env=provider_cli_env(),
                )
            pid = int(process.pid)
            self._children[pid] = process
            document = {
                "pid": pid,
                "fingerprint": spec.fingerprint,
                "first_forward": spec.forwards[0].spec,
                "entry": spec.entry.target,
                "ports": [f.local_port for f in spec.forwards],
            }
            atomic_write_text(record_path, json.dumps(document), mode=0o600)
            deadline = self.clock() + self.startup_timeout_s
            while True:
                if process.poll() is not None:
                    self._children.pop(pid, None)
                    raise SshError(f"ssh tunnel to {spec.entry.target} exited: {self._last_log_line(log_path)}")
                if self._all_ports_open(spec):
                    return True
                if self.clock() >= deadline:
                    self._terminate(pid)
                    raise SshError(
                        f"ssh tunnel to {spec.entry.target} did not open its ports within "
                        f"{self.startup_timeout_s:.0f}s: {self._last_log_line(log_path)}"
                    )
                self.sleep(0.2)

    def stop(self, key: str) -> bool:
        with self._locked(key):
            record = self._record(key)
            stopped = False
            if record is not None and self._alive(record):
                self._terminate(int(record["pid"]))
                stopped = True
            with contextlib.suppress(FileNotFoundError):
                self._paths(key)[0].unlink()
            return stopped

    def _terminate(self, pid: int) -> None:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGTERM)
        if (child := self._children.pop(pid, None)) is not None:
            with contextlib.suppress(Exception):
                child.wait(timeout=5)

    @staticmethod
    def _last_log_line(path: Path) -> str:
        try:
            lines = [line.strip() for line in path.read_text(errors="replace").splitlines() if line.strip()]
        except OSError:
            return "no diagnostic"
        return lines[-1][:300] if lines else "no diagnostic"


__all__ = (
    "LocalForward",
    "SshDestination",
    "SshError",
    "SshOptions",
    "SshRunner",
    "SshTunnelManager",
    "SshTunnelSpec",
    "free_local_ports",
    "port_is_open",
    "probe_tcp",
    "run_ssh",
    "scp_argv",
    "ssh_argv",
)
