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

"""In-place multi-host DP replica entry for scripts calling ``build_esurge()`` on every TPU host."""

from __future__ import annotations

import contextlib
import json
import os
import pickle
import subprocess
import sys
import time
import typing as tp
from collections.abc import Mapping, Sequence

from eformer.loggings import get_logger

from ._common import (
    attach_managed_replicas,
    format_host_port,
    has_dp_only_mesh,
    init_replica_world,
    plan_replicas_on_mesh,
    terminate_process,
    tpu_device_paths,
)
from .ray_replicas import (
    PLAN_TIMEOUT_S,
    control_port_of,
    maybe_launch_replicas,
    mesh_of,
    replica_config,
    running_as_ray_driver,
)

logger = get_logger(__name__)

REPLICA_PORT_OFFSET = 1
PROBE_PORT_OFFSET = 2
ENGINE_STOP_TIMEOUT_S = 60.0
_PROBE_CODE = "from easydel.inference.esurge.serving.host_replicas import probe_main; probe_main()"
_ENGINE_CODE = "from easydel.inference.esurge.serving.host_replicas import leader_engine_main; leader_engine_main()"


def launch_dp_replicas(cfg: Mapping[str, tp.Any]) -> tp.Any | None:
    """Launch DP replicas from a Ray driver or in place on a multi-host TPU slice, else ``None``."""
    return maybe_enter_host_replica(cfg) if (replicas := maybe_launch_replicas(cfg)) is None else replicas


def slice_world() -> tuple[str, int, int] | None:
    """Return ``(coordinator_host, num_processes, process_id)`` of the active JAX world, or ``None``."""
    from jax._src.distributed import global_state

    from ..distributed.coordinator import _split_host_port

    if global_state.client is None or int(global_state.num_processes or 0) <= 1:
        return None
    host, _port = _split_host_port(str(global_state.coordinator_address))
    return host, int(global_state.num_processes), int(global_state.process_id)


def on_tpu_host() -> bool:
    """Return ``True`` if TPU device nodes exist and ``jax_platforms`` does not exclude TPU."""
    import jax

    platforms = str(jax.config.jax_platforms or "")
    return (not platforms or "tpu" in platforms.split(",")) and bool(tpu_device_paths())


def wants_host_replicas(cfg: Mapping[str, tp.Any]) -> bool:
    """Return ``True`` when ``build_esurge`` on this host should switch into a DP replica world."""
    dims, names = mesh_of(cfg)
    return has_dp_only_mesh(dims, names) and not running_as_ray_driver() and slice_world() is not None and on_tpu_host()


def child_env(base: Mapping[str, str], path: Sequence[str], extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build subprocess environment preserving ``sys.path`` and disabling import-time distributed init."""
    return {**base, **(extra or {}), "ENABLE_DISTRIBUTED_INIT": "0", "PYTHONPATH": os.pathsep.join(p for p in path if p)}


def encode_probe_result(planned: tuple[tp.Any, dict[str, str]] | None, token: str) -> bytes:
    """Serialize a planning probe result for pipe transfer."""
    if planned is None:
        return json.dumps({"plan": None}).encode()
    plan, env = planned
    return json.dumps({"plan": plan.to_json(), "env": dict(env), "token": token}).encode()


def decode_probe_result(data: bytes) -> tuple[tp.Any, dict[str, str], str] | None:
    """Deserialize ``(plan, libtpu_env, token)`` from pipe bytes, or ``None``."""
    from .replicas import ReplicaPlan

    obj = json.loads(data.decode())
    if obj["plan"] is None:
        return None
    return ReplicaPlan.from_json(obj["plan"]), {str(k): str(v) for k, v in obj["env"].items()}, str(obj["token"])


def _spawn_pipe(
    make_argv: tp.Callable[[int], list[str]],
    *,
    env: Mapping[str, str],
    child_writes: bool,
    io_fn: tp.Callable[[tp.Any, subprocess.Popen], tp.Any],
) -> tp.Any:
    read_fd, write_fd = os.pipe()
    child_fd, parent_fd, mode = (write_fd, read_fd, "rb") if child_writes else (read_fd, write_fd, "wb")
    try:
        proc = subprocess.Popen(make_argv(child_fd), env=env, pass_fds=(child_fd,))
    except BaseException:
        os.close(parent_fd)
        raise
    finally:
        os.close(child_fd)
    wrapped = False
    try:
        stream = os.fdopen(parent_fd, mode)
        wrapped = True
        with stream:
            return io_fn(stream, proc)
    except BaseException:
        if not wrapped:
            with contextlib.suppress(OSError):
                os.close(parent_fd)
        terminate_process(proc, timeout_s=5.0, reap=True)
        raise


def run_probe(request: Mapping[str, tp.Any]) -> tuple[tp.Any, dict[str, str], str] | None:
    """Run the planning subprocess and read its ``(plan, libtpu_env, token)`` over a pipe."""
    data, code = _spawn_pipe(
        lambda fd: [sys.executable, "-c", _PROBE_CODE, json.dumps({**request, "result_fd": fd})],
        env=child_env(os.environ, sys.path),
        child_writes=True,
        io_fn=lambda stream, proc: (stream.read(), proc.wait()),
    )
    if code != 0 or not data:
        raise RuntimeError(f"dp replica planning subprocess failed (exit code {code})")
    return decode_probe_result(data)


def _prepare_tpu() -> None:
    from .ray_replicas import _require_free_chips, _tolerate_foreign_libtpu_lockfile

    _tolerate_foreign_libtpu_lockfile()
    _require_free_chips()


def probe_main() -> None:
    """Planning subprocess entry point: join planning world, compute replica plan, write over pipe."""
    request = json.loads(sys.argv[1])
    out_fd, timeout_s = int(request["result_fd"]), float(request["timeout_s"])
    import jax

    from .ray_replicas import _require_free_chips, _tolerate_foreign_libtpu_lockfile

    _tolerate_foreign_libtpu_lockfile()
    jax.distributed.initialize(
        request["coordinator"],
        int(request["num_processes"]),
        int(request["process_id"]),
        initialization_timeout=max(1, int(timeout_s)),
        coordinator_bind_address=request["coordinator"],
    )
    try:
        from jax._src.distributed import global_state
        from jax.experimental import multihost_utils

        from .cluster import resolve_bind_host, shared_coordination_token

        _require_free_chips()
        port = int(request["replica_port"])
        planned = plan_replicas_on_mesh(
            request["dims"], request["names"], address=resolve_bind_host("internal"), port=port, timeout_s=timeout_s
        )
        token = (
            shared_coordination_token(
                port, is_leader=jax.process_index() == 0, timeout_s=timeout_s, client=global_state.client
            )
            if planned is not None
            else ""
        )
        multihost_utils.sync_global_devices("easydel-esurge-host-replica-plan")
        payload = memoryview(encode_probe_result(planned, token))
        while payload:
            payload = payload[os.write(out_fd, payload) :]
    finally:
        os.close(out_fd)
        jax.distributed.shutdown()


def maybe_enter_host_replica(cfg: Mapping[str, tp.Any]) -> tp.Any | None:
    """Switch this host into its DP replica world when eligible; return engine/router or ``None``."""
    if not wants_host_replicas(cfg):
        return None
    from jax._src import xla_bridge

    dims, names = mesh_of(cfg)
    if xla_bridge.backends_are_initialized():
        raise RuntimeError(
            f"dp={dims[names.index('dp')]}: the JAX backend ({', '.join(sorted(xla_bridge._backends))}) was started "
            "before build_esurge(), so this host can no longer move into its dp replica's own JAX world. Something "
            "in the script ran jax.devices()/jax.device_count()/jax.default_backend(), created a mesh, built or "
            "loaded a model, or put an array on a device before build_esurge(). Call build_esurge() first (it loads "
            "the model itself), or use dp=1."
        )
    world = slice_world()
    assert world is not None
    host, num_processes, process_id = world
    port = control_port_of(cfg)
    request = {
        "coordinator": format_host_port(host, port + PROBE_PORT_OFFSET),
        "num_processes": num_processes,
        "process_id": process_id,
        "dims": list(dims),
        "names": list(names),
        "replica_port": port + REPLICA_PORT_OFFSET,
        "timeout_s": PLAN_TIMEOUT_S,
    }
    logger.info("dp=%d over %d hosts: planning replicas", dims[names.index("dp")], num_processes)
    planned = run_probe(request)
    if planned is None:
        logger.warning("dp slices are not separate host boxes; building one rank-major engine over the whole mesh")
        return None
    return _enter_replica(cfg, *planned, port)


def _enter_replica(cfg: Mapping[str, tp.Any], plan: tp.Any, env: Mapping[str, str], token: str, port: int) -> tp.Any:
    import jax
    from jax._src.distributed import global_state

    from .cluster import resolve_bind_host

    global_state.client.wait_at_barrier("easydel-esurge-host-replica-switch", int(PLAN_TIMEOUT_S * 1000))
    jax.distributed.shutdown()
    node_cfg = replica_config(
        cfg, count=plan.count, token=token, control_port=port, bind_host=resolve_bind_host("internal")
    )
    logger.info(
        "dp replica %d of %d: worker %d/%d (topology %s, coordinator %s)",
        plan.index,
        plan.count,
        plan.rank,
        plan.num_processes,
        env.get("TPU_TOPOLOGY"),
        plan.coordinator,
    )
    if plan.rank == 0:
        return _leader_front(cfg, node_cfg, plan, env, token, port)

    from easydel.infra.elarge.builders import build_esurge

    os.environ.update(env)
    init_replica_world(plan, PLAN_TIMEOUT_S, prepare_tpu_fn=_prepare_tpu)
    return build_esurge(node_cfg)


def become_single_process() -> None:
    """Reset JAX global distributed state to a single-process CPU front after leaving a slice world."""
    from jax._src.distributed import global_state

    global_state.process_id, global_state.num_processes, global_state.coordinator_address = 0, 1, None


def _leader_engine_body() -> None:
    read_fd, parent = int(sys.argv[1]), int(sys.argv[2])
    with os.fdopen(read_fd, "rb") as source:
        node_cfg, plan = pickle.load(source)
    from easydel.infra.elarge.builders import build_esurge

    init_replica_world(plan, PLAN_TIMEOUT_S, prepare_tpu_fn=_prepare_tpu)
    engine = build_esurge(node_cfg)
    try:
        while os.getppid() == parent and getattr(engine, "alive", True):
            time.sleep(1.0)
        if not getattr(engine, "alive", True):
            raise RuntimeError(f"replica {plan.index} leader engine is no longer alive")
    finally:
        engine.close()


def leader_engine_main() -> None:
    """Replica leader child entry point: run the replica engine until parent exit or SIGTERM."""
    from .app import ShutdownRequested, sigterm_raises

    with sigterm_raises():
        try:
            _leader_engine_body()
        except ShutdownRequested:
            logger.info("replica leader engine received SIGTERM; shut down cleanly")


def start_leader_engine(node_cfg: Mapping[str, tp.Any], plan: tp.Any, env: Mapping[str, str]) -> subprocess.Popen:
    """Start the replica leader's engine subprocess, passing config and plan over an inherited pipe."""

    def _write(stream: tp.Any, proc: subprocess.Popen) -> subprocess.Popen:
        pickle.dump((dict(node_cfg), plan), stream)
        return proc

    return _spawn_pipe(
        lambda fd: [sys.executable, "-c", _ENGINE_CODE, str(fd), str(os.getpid())],
        env=child_env(os.environ, sys.path, env),
        child_writes=False,
        io_fn=_write,
    )


def _leader_front(
    cfg: Mapping[str, tp.Any],
    node_cfg: Mapping[str, tp.Any],
    plan: tp.Any,
    env: Mapping[str, str],
    token: str,
    port: int,
) -> tp.Any:
    import jax

    from .app import elarge_replica_connector

    jax.config.update("jax_platforms", "cpu")
    become_single_process()
    connect = elarge_replica_connector(cfg, control_port=port, token=token)
    proc = start_leader_engine(node_cfg, plan, env)
    logger.info("replica %d leader engine started in process %d; this process is its front", plan.index, proc.pid)

    def wait_step() -> None:
        if proc.poll() is not None:
            raise RuntimeError(
                f"replica {plan.index}'s engine process exited with code {proc.returncode} before any replica came up"
            )
        time.sleep(5.0)

    return attach_managed_replicas(
        plan,
        connect=connect,
        on_close=lambda: terminate_process(proc, timeout_s=ENGINE_STOP_TIMEOUT_S, reap=False),
        wait_step=wait_step,
        log=logger.info,
    )
