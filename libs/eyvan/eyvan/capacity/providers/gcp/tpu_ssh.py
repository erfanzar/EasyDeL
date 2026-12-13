# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read a Cloud TPU VM node through SSH to one of its hosts."""

from __future__ import annotations

import json
import shlex
import subprocess
import threading
import time
import typing as tp
from dataclasses import dataclass, field

from eyvan._internal.ssh import (
    LocalForward,
    SshDestination,
    SshOptions,
    SshRunner,
    SshTunnelSpec,
    run_ssh,
    ssh_argv,
)
from eyvan.capacity.providers.gcp.tpu_nodes import TpuApiError, TpuNode, TpuNodeParseError, parse_tpu_node

METADATA_ROOT = "http://metadata.google.internal/computeMetadata/v1"
_SSH_UNREACHABLE = 255
_COMMAND_NOT_FOUND = 127


@dataclass(frozen=True, slots=True)
class HostTpuIdentity:
    project: str
    zone: str
    name: str
    accelerator_type: str | None
    worker_id: int | None
    preemptible: bool | None


@dataclass(frozen=True, slots=True)
class HostResources:
    cpus: float
    memory_gib: float


def _identity_command(timeout_s: int) -> str:
    fetch = shlex.join(("curl", "-sf", "-m", str(timeout_s), "-H", "Metadata-Flavor:Google"))
    return "; ".join(
        (
            f"M={shlex.quote(fetch)}",
            f'echo "project=$($M {METADATA_ROOT}/project/project-id 2>/dev/null)"',
            f'echo "preemptible=$($M {METADATA_ROOT}/instance/scheduling/preemptible 2>/dev/null)"',
            f"$M {METADATA_ROOT}/instance/attributes/tpu-env 2>/dev/null || true",
        )
    )


def parse_host_identity(text: str) -> HostTpuIdentity | None:
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if "=" in line and line.split("=", 1)[0] in ("project", "preemptible"):
            k, v = line.split("=", 1)
            values[k] = v.strip()
        elif ":" in line:
            k, v = line.split(":", 1)
            values[k.strip().upper()] = v.strip().strip("'\"")
    name = values.get("NODE_ID")
    zone = values.get("ZONE")
    project = values.get("project")
    if not (name and zone and project):
        return None
    worker = values.get("WORKER_ID", "")
    preempt = values.get("preemptible", "").upper()
    return HostTpuIdentity(
        project=project,
        zone=zone,
        name=name,
        accelerator_type=(values.get("ACCELERATOR_TYPE") or "").lower() or None,
        worker_id=int(worker) if worker.isdecimal() else None,
        preemptible=True if preempt == "TRUE" else (False if preempt == "FALSE" else None),
    )


@dataclass
class SshTpuNodeReader:
    entry: SshDestination
    options: SshOptions = field(default_factory=SshOptions)
    runner: SshRunner = run_ssh
    cache_ttl_s: float = 15.0
    metadata_timeout_s: int = 5
    clock: tp.Callable[[], float] = time.monotonic
    _cache: dict[tuple[str, str, str], tuple[float, TpuNode | None]] = field(
        default_factory=dict, init=False, repr=False
    )
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def _run(self, command: str) -> subprocess.CompletedProcess[str]:
        try:
            return self.runner(
                ssh_argv(self.entry, command, options=self.options),
                stdin_text=None,
                timeout=self.options.command_timeout_s,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise TpuApiError(f"could not run ssh to {self.entry.target}: {type(exc).__name__}", retryable=True) from exc

    @staticmethod
    def _last_error(res: subprocess.CompletedProcess[str]) -> str:
        lines = [line.strip() for line in (res.stderr or "").splitlines() if line.strip()]
        return ([line for line in lines if line.startswith("ERROR:")] or lines or ["no diagnostic"])[-1][:300]

    def identity(self) -> HostTpuIdentity | None:
        res = self._run(_identity_command(self.metadata_timeout_s))
        if res.returncode == _SSH_UNREACHABLE:
            raise TpuApiError(f"ssh to {self.entry.target} failed: {self._last_error(res)}", retryable=True)
        if res.returncode != 0:
            raise TpuApiError(f"metadata probe on {self.entry.target} failed: {self._last_error(res)}", retryable=False)
        return parse_host_identity(res.stdout)

    def get_node(self, project: str, zone: str, name: str) -> TpuNode | None:
        key = (project, zone, name)
        with self._lock:
            if (cached := self._cache.get(key)) is not None and self.clock() - cached[0] < self.cache_ttl_s:
                return cached[1]
        cmd = shlex.join(("gcloud", "compute", "tpus", "tpu-vm", "describe", name, "--zone", zone, "--project", project))
        res = self._run(f"{cmd} --format=json")
        if res.returncode == _SSH_UNREACHABLE:
            raise TpuApiError(f"ssh to {self.entry.target} failed: {self._last_error(res)}", retryable=True)
        if res.returncode == _COMMAND_NOT_FOUND:
            raise TpuApiError(f"gcloud is not installed on {self.entry.target}", retryable=False)
        if res.returncode != 0:
            detail = self._last_error(res)
            if "NOT_FOUND" in detail or "was not found" in detail:
                node = None
            else:
                raise TpuApiError(
                    f"gcloud on {self.entry.target} could not describe TPU {name!r}: {detail}",
                    retryable="UNAVAILABLE" in detail or "DEADLINE" in detail,
                )
        else:
            try:
                doc = json.loads(res.stdout)
            except ValueError as exc:
                raise TpuNodeParseError(f"gcloud on {self.entry.target} returned invalid JSON") from exc
            node = parse_tpu_node(doc, project=project)
        with self._lock:
            if len(self._cache) >= 256 and key not in self._cache:
                self._cache.pop(next(iter(self._cache)), None)
            self._cache[key] = (self.clock(), node)
        return node


def attach_tunnel_spec(
    *,
    management_uid: str,
    entry: SshDestination,
    internal_ips: tp.Sequence[str],
    worker_port: int,
    local_ports: tp.Sequence[int],
    options: SshOptions | None = None,
) -> SshTunnelSpec:
    if len(internal_ips) != len(local_ports) or not internal_ips:
        raise ValueError("an attach tunnel needs exactly one local port per host")
    return SshTunnelSpec(
        key=f"attach-{management_uid}",
        entry=entry,
        forwards=tuple(
            LocalForward(int(p), addr, worker_port) for addr, p in zip(internal_ips, local_ports, strict=True)
        ),
        options=options or SshOptions(),
    )


__all__ = (
    "METADATA_ROOT",
    "HostResources",
    "HostTpuIdentity",
    "SshTpuNodeReader",
    "attach_tunnel_spec",
    "parse_host_identity",
)
