# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Host transport and runtime setup helpers for attached GCP TPU slices."""

from __future__ import annotations

import contextlib
import sys
import typing as tp
from dataclasses import dataclass, field
from pathlib import Path

from eyvan._internal import ssh as _ssh


def resolve_attach_runtime(
    *,
    defaults: tp.Any,
    python: str | None = None,
    init_commands: tp.Sequence[str] = (),
    container_image: str | None = None,
    local_python: str | None = None,
) -> tp.Any:
    """Resolve host runtime setup for an attached TPU from defaults and CLI flags."""
    from eyvan.records import NativeContainerConfig, NativeRuntimeConfig

    d = defaults
    py = python or (d.runtime_python if d else None) or local_python or f"{sys.version_info[0]}.{sys.version_info[1]}"
    img = container_image or (d.runtime_container_image if d else None)
    wd = "/var/lib/eyvan/workload"
    ctr = None
    if img:
        ctr = NativeContainerConfig(image=img, pull_policy="if-not-present", working_dir=wd, privileged=True)
    cmds = (*(d.runtime_init_commands if d else ()), *init_commands)
    return NativeRuntimeConfig(init_commands=cmds, container=ctr, python=py)


def runtime_document(runtime: tp.Any) -> dict[str, tp.Any]:
    """Return the fleet-YAML ``runtime`` block, omitting default fields."""
    return runtime.model_dump(mode="json", exclude_defaults=True)


@dataclass(frozen=True, slots=True)
class WorkerLayout:
    """Filesystem paths for an attached host's staging, state, and worker secret."""

    staging_dir: str = "/tmp"
    state_dir: str = "/var/lib/eyvan/native-worker"
    secret_file: str = "/etc/eyvan-native/attached-worker-secret"

    def __post_init__(self) -> None:
        for name in ("staging_dir", "state_dir", "secret_file"):
            v = getattr(self, name)
            if not v.startswith("/") or ".." in v or any(c.isspace() or c in "'\"`$;&|<>\\" for c in v):
                raise ValueError(f"worker layout {name} must be an absolute path without shell syntax")


class HostAccess(tp.Protocol):
    """Build and execute per-host copy and shell commands for an attachment."""

    @property
    def host_count(self) -> int: ...
    def copy_argvs(self, local: str, remote_dir: str) -> tuple[tuple[str, ...], ...]: ...
    def exec_argv(self, worker: int, command: str) -> tuple[str, ...]: ...
    def run(self, argv: tp.Sequence[str], *, stdin_text: str | None, timeout: float) -> tp.Any: ...


@dataclass(frozen=True)
class GcloudHostAccess:
    """``gcloud compute tpus tpu-vm ssh/scp`` transport for credential-visible TPU nodes."""

    node: tp.Any
    internal: bool
    runner: _ssh.SshRunner

    @property
    def host_count(self) -> int:
        return len(self.node.hosts)

    def _tpu_vm(self, sub: str, *args: str, w: int, tail: tuple[str, ...] = ()) -> tuple[str, ...]:
        base = ("gcloud", "compute", "tpus", "tpu-vm", sub, *args, "--zone", self.node.zone, "--project")
        extra = ("--internal-ip",) if self.internal else ()
        return (*base, self.node.project, *extra, f"--worker={w}", "--quiet", *tail)

    def copy_argvs(self, local: str, remote_dir: str) -> tuple[tuple[str, ...], ...]:
        dst = f"{self.node.name}:{remote_dir.rstrip('/')}/"
        return tuple(self._tpu_vm("scp", local, dst, w=w) for w in range(self.host_count))

    def exec_argv(self, worker: int, command: str) -> tuple[str, ...]:
        return self._tpu_vm("ssh", self.node.name, w=worker, tail=("--command", command))

    def run(self, argv: tp.Sequence[str], *, stdin_text: str | None, timeout: float) -> tp.Any:
        cmd = tuple(argv[1:] if argv and argv[0] == "gcloud" else argv)
        return self.runner(cmd, stdin_text=stdin_text, timeout=timeout)


@dataclass(frozen=True)
class SshHostAccess:
    """OpenSSH transport: reaches the entry host directly and peer hosts via jump."""

    entry: _ssh.SshDestination
    internal_ips: tuple[str, ...]
    entry_index: int = 0
    options: _ssh.SshOptions = field(default_factory=_ssh.SshOptions)
    runner: _ssh.SshRunner = _ssh.run_ssh

    def __post_init__(self) -> None:
        if not self.internal_ips:
            raise ValueError("SSH host access needs at least one host")
        if not 0 <= self.entry_index < len(self.internal_ips):
            raise ValueError("entry_index must name one of the hosts")

    @property
    def host_count(self) -> int:
        return len(self.internal_ips)

    def _route(self, w: int) -> tuple[_ssh.SshDestination, _ssh.SshDestination | None]:
        return (self.entry, None) if w == self.entry_index else (self.entry.with_host(self.internal_ips[w]), self.entry)

    def copy_argvs(self, local: str, remote_dir: str) -> tuple[tuple[str, ...], ...]:
        src = Path(local)
        routes = map(self._route, range(self.host_count))
        return tuple(_ssh.scp_argv(src, d, remote_dir, options=self.options, jump=j) for d, j in routes)

    def exec_argv(self, worker: int, command: str) -> tuple[str, ...]:
        dest, jump = self._route(worker)
        return _ssh.ssh_argv(dest, command, options=self.options, jump=jump)

    def run(self, argv: tp.Sequence[str], *, stdin_text: str | None, timeout: float) -> tp.Any:
        return self.runner(argv, stdin_text=stdin_text, timeout=timeout)


def entry_index(node: tp.Any, destination: _ssh.SshDestination, reported_worker: int | None) -> int:
    """Return the worker index for ``destination``, matching IP first then reported worker id."""
    if (ip := destination.ip) is not None:
        if (
            idx := next((i for i, h in enumerate(node.hosts) if ip in (h.external_ip, h.internal_ip)), None)
        ) is not None:
            return idx
    if reported_worker is not None and 0 <= reported_worker < len(node.hosts):
        return reported_worker
    raise ValueError(f"cannot tell which host of TPU {node.name!r} {destination.target} is")


def choose_endpoint_mode(node: tp.Any, *, port: int, probe: tp.Any = _ssh.probe_tcp, timeout_s: float = 5.0) -> str:
    """Return ``'public'`` when external IPs exist and ``port`` is not filtered, else ``'tunnel'``."""
    ext = [h.external_ip for h in node.hosts]
    return "public" if ext and all(ext) and probe(tp.cast(str, ext[0]), port, timeout_s) != "filtered" else "tunnel"


def tunnel_ports_for(fleet_path: Path, count: int) -> tuple[int, ...]:
    """Reuse previously recorded tunnel ports for ``fleet_path``, or allocate new local ports."""
    import yaml

    from eyvan.capacity.providers.gcp.tpu_nodes import OPTION_TUNNEL_PORTS

    doc: tp.Any = None
    with contextlib.suppress(OSError, yaml.YAMLError):
        doc = yaml.safe_load(fleet_path.read_text(encoding="utf-8"))
    pools = doc.get("pools") if isinstance(doc, dict) else None
    for pool in pools.values() if isinstance(pools, dict) else ():
        opts = pool.get("provider_options") if isinstance(pool, dict) else None
        ps = opts.get(OPTION_TUNNEL_PORTS) if isinstance(opts, dict) and all(isinstance(k, str) for k in opts) else None
        if isinstance(ps, list) and len(ps) == count and all(type(p) is int and 1 <= p <= 65535 for p in ps):
            return tuple(ps)
    return _ssh.free_local_ports(count)


__all__ = (
    "GcloudHostAccess",
    "HostAccess",
    "SshHostAccess",
    "WorkerLayout",
    "choose_endpoint_mode",
    "entry_index",
    "resolve_attach_runtime",
    "runtime_document",
    "tunnel_ports_for",
)
