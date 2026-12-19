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

"""Shared networking, subprocess, backoff, and replica-lifecycle helpers for ``esurge.serving``."""

from __future__ import annotations

import contextlib
import glob
import shutil
import subprocess
import time
import typing as tp
from collections.abc import Sequence


def bracket_host(host: str) -> str:
    """Wrap an IPv6 literal in brackets while leaving IPv4 addresses and hostnames bare."""
    bare = str(host).strip().strip("[]")
    return f"[{bare}]" if ":" in bare else bare


def format_host_port(host: str, port: int) -> str:
    """Format ``host`` and ``port`` as ``host:port`` or ``[ipv6]:port``."""
    return f"{bracket_host(host)}:{int(port)}"


def tpu_device_paths() -> list[str]:
    """Return sorted host TPU device paths under ``/dev/vfio`` and ``/dev/accel*``."""
    return sorted(glob.glob("/dev/vfio/[0-9]*")) + sorted(glob.glob("/dev/accel*"))


def zmq_distributed_section(
    token: str, control_port: int, bind_host: str, heartbeat_timeout_s: float
) -> dict[str, tp.Any]:
    """Build the ``esurge.distributed`` ZMQ coordination section dict."""
    return {
        "coordination": "zmq",
        "distributed_auth_token": token,
        "distributed_control_port": int(control_port),
        "distributed_control_bind_host": bind_host,
        "distributed_heartbeat_timeout_s": heartbeat_timeout_s,
    }


def terminate_process(proc: tp.Any, *, timeout_s: float = 5.0, reap: bool = True) -> None:
    """Terminate a child process (escalating to SIGKILL after ``timeout_s``) and optionally reap."""
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    elif reap:
        proc.wait()


def terminate_processes(procs: tp.Iterable[tp.Any], *, timeout_s: float = 10.0) -> None:
    """Terminate and reap subprocesses within a shared ``timeout_s`` budget."""
    live = [p for p in procs if p is not None and p.poll() is None]
    for p in live:
        with contextlib.suppress(OSError):
            p.terminate()
    deadline = time.monotonic() + float(timeout_s)
    for p in live:
        try:
            p.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                p.kill()
                p.wait(timeout=5.0)


def cleanup_fronts(
    dashboard: tp.Any, fronts: tp.Mapping[int, tp.Any], socket_dir: str, *, keep_fronts_alive: bool = False
) -> None:
    """Stop dashboard and (unless ``keep_fronts_alive``) terminate fronts and remove ``socket_dir``."""
    if dashboard is not None:
        dashboard.stop()
    if fronts and not keep_fronts_alive:
        terminate_processes(fronts.values(), timeout_s=10.0)
    if socket_dir and not keep_fronts_alive:
        shutil.rmtree(socket_dir, ignore_errors=True)


def restart_backoff(lived: float, restarts: int, *, stable_s: float, max_backoff_s: float) -> tuple[int, float]:
    """Compute ``(next_restarts, wait_seconds)`` with exponential backoff reset after ``stable_s``."""
    next_restarts = 0 if lived > stable_s else restarts + 1
    return next_restarts, min(float(max_backoff_s), 2.0**next_restarts)


def has_dp_only_mesh(dims: Sequence[int], names: Sequence[str]) -> bool:
    """Return ``True`` when the mesh has ``dp > 1`` and ``pp == 1``."""
    return "dp" in names and "pp" in names and int(dims[names.index("dp")]) > 1 and int(dims[names.index("pp")]) == 1


def plan_replicas_on_mesh(
    dims: Sequence[int], names: Sequence[str], *, address: str, port: int, timeout_s: float, ed: tp.Any | None = None
) -> tuple[tp.Any, dict[str, str]] | None:
    """Build the global mesh on live devices and plan DP sub-slice replicas."""
    import jax
    import spectrax as spx
    from jax._src.distributed import global_state

    if ed is None:
        import easydel as ed
    from .replicas import plan_replicas

    mesh = spx.to_jax_mesh(
        ed.EasyDeLBaseConfig.create_mesh(sharding_axis_dims=tuple(dims), sharding_axis_names=tuple(names))
    )
    return plan_replicas(
        mesh.devices,
        mesh.axis_names,
        process_index=jax.process_index(),
        all_devices=jax.devices(),
        local_devices=jax.local_devices(),
        address=address,
        client=global_state.client,
        port=int(port),
        timeout_s=float(timeout_s),
    )


def init_replica_world(plan: tp.Any, timeout_s: float, *, prepare_tpu_fn: tp.Callable[[], None] | None = None) -> None:
    """Optionally prepare TPU locks/chips and join ``plan``'s replica JAX distributed world."""
    import jax

    if prepare_tpu_fn is not None:
        prepare_tpu_fn()
    jax.distributed.initialize(
        plan.coordinator,
        plan.num_processes,
        plan.rank,
        initialization_timeout=max(1, int(timeout_s)),
        coordinator_bind_address=plan.coordinator,
    )


def attach_managed_replicas(
    plan: tp.Any,
    *,
    connect: tp.Callable[[str], tp.Any],
    on_close: tp.Callable[[], None],
    wait_step: tp.Callable[[], None],
    log: tp.Callable[[str], None],
    attacher_cls: type[tp.Any] | None = None,
) -> tp.Any:
    """Wait for the first replica to attach, start background attaching, and tie teardown to ``router.close()``."""
    from easydel.inference.esurge.distributed.routed_engine import RoutedEngine

    from . import app

    attacher: tp.Any | None = None

    class ManagedRoutedEngine(RoutedEngine):
        def close(self) -> None:
            try:
                if attacher is not None:
                    attacher.stop()
                super().close()
            finally:
                on_close()

    attacher = (app.ReplicaAttacher if attacher_cls is None else attacher_cls)(
        app.replica_candidates(plan), connect=connect, log=log, router_factory=ManagedRoutedEngine
    )
    try:
        while attacher.router is None:
            attacher.attach_round()
            if attacher.router is None:
                wait_step()
        attacher.start()
    except BaseException:
        try:
            attacher.stop()
            if attacher.router is not None:
                attacher.router.close()
        finally:
            on_close()
        raise
    return attacher.router
