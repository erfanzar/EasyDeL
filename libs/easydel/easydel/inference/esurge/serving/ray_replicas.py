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

"""Launch DP sub-slice eSurge replicas as Ray tasks from a Ray driver."""

from __future__ import annotations

import contextlib
import copy
import errno
import os
import secrets
import sys
import time
import typing as tp
from collections.abc import Mapping

from eformer.loggings import get_logger

from ._common import (
    attach_managed_replicas,
    has_dp_only_mesh,
    init_replica_world,
    plan_replicas_on_mesh,
    tpu_device_paths,
    zmq_distributed_section,
)
from .config import EASYDEL_MESH_AXES

logger = get_logger(__name__)

DEFAULT_CONTROL_PORT = 19666
REPLICA_HEARTBEAT_TIMEOUT_S = 120.0
PLAN_TIMEOUT_S = 600.0
LIBTPU_LOCKFILE = "/tmp/libtpu_lockfile"
CHIP_RELEASE_TIMEOUT_S = 180.0
_DEFAULT_DIMS = (1, 1, 1, 1, -1, 1)


def running_as_ray_driver() -> bool:
    """Return ``True`` when running in a connected Ray driver without importing Ray."""
    if (ray := sys.modules.get("ray")) is None:
        return False
    try:
        if not ray.is_initialized():
            return False
        from ray._private import worker

        return worker.global_worker.mode == worker.SCRIPT_MODE
    except Exception:
        return False


def mesh_of(cfg: Mapping[str, tp.Any]) -> tuple[tuple[int, ...], tuple[str, ...]]:
    """Return ``(axis_dims, axis_names)`` from an eLarge config."""
    sharding = cfg.get("sharding") or {}
    return (
        tuple(int(v) for v in sharding.get("axis_dims", _DEFAULT_DIMS)),
        tuple(str(v) for v in sharding.get("axis_names", EASYDEL_MESH_AXES)),
    )


def wants_replicas(cfg: Mapping[str, tp.Any]) -> bool:
    """Return ``True`` when a Ray driver should launch DP replicas instead of one engine."""
    dims, names = mesh_of(cfg)
    return has_dp_only_mesh(dims, names) and running_as_ray_driver()


def control_port_of(cfg: Mapping[str, tp.Any]) -> int:
    """Return the configured ZMQ control port or :data:`DEFAULT_CONTROL_PORT`."""
    return int(
        ((cfg.get("esurge") or {}).get("distributed") or {}).get("distributed_control_port") or DEFAULT_CONTROL_PORT
    )


def replica_config(
    cfg: Mapping[str, tp.Any], *, count: int, token: str, control_port: int, bind_host: str
) -> dict[str, tp.Any]:
    """Return a per-replica copy of ``cfg`` with ``dp=1``, split limits, and ZMQ control plane."""
    from easydel.infra.elarge.builders import normalize_esurge_sections

    from .app import per_replica_sections

    out = copy.deepcopy(dict(cfg))
    sharding = dict(out.get("sharding") or {})
    dims, names = mesh_of(out)
    r_dims = list(dims)
    r_dims[names.index("dp")] = 1
    sharding["axis_dims"] = tuple(r_dims)
    out["sharding"] = sharding
    sections = per_replica_sections({k: v for k, v in normalize_esurge_sections(out.get("esurge")).items() if v}, count)
    sections["distributed"] = zmq_distributed_section(token, control_port, bind_host, REPLICA_HEARTBEAT_TIMEOUT_S)
    out["esurge"] = sections
    return out


def replica_task_env(libtpu_env: Mapping[str, str]) -> dict[str, str]:
    """Build Ray task environment variables preserving planned sub-slice libtpu bounds."""
    return {
        **{str(k): str(v) for k, v in libtpu_env.items()},
        "RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS": "1",
        "ENABLE_DISTRIBUTED_INIT": "0",
    }


def _tolerate_foreign_libtpu_lockfile() -> bool:
    if os.path.exists(LIBTPU_LOCKFILE) and not os.access(LIBTPU_LOCKFILE, os.W_OK):
        os.environ["ALLOW_MULTIPLE_LIBTPU_LOAD"] = "1"
        return True
    return False


def _wait_for_free_chips(timeout_s: float) -> list[str]:
    deadline = time.monotonic() + float(timeout_s)
    while True:
        busy = []
        for path in tpu_device_paths():
            try:
                fd = os.open(path, os.O_RDWR)
            except OSError as exc:
                if exc.errno == errno.EBUSY:
                    busy.append(path)
                continue
            os.close(fd)
        if not busy or time.monotonic() >= deadline:
            return busy
        time.sleep(1.0)


def _require_free_chips() -> None:
    if busy := _wait_for_free_chips(CHIP_RELEASE_TIMEOUT_S):
        raise RuntimeError(f"TPU devices {busy} on this host are still in use after {CHIP_RELEASE_TIMEOUT_S:.0f}s")


def _prepare_tpu() -> None:
    _tolerate_foreign_libtpu_lockfile()
    _require_free_chips()


def _probe(dims: tuple[int, ...], names: tuple[str, ...], port: int, timeout_s: float):
    import jax

    _tolerate_foreign_libtpu_lockfile()
    if not jax.distributed.is_initialized():
        jax.distributed.initialize()
    try:
        import ray
        from jax.experimental import multihost_utils

        _require_free_chips()
        planned = plan_replicas_on_mesh(
            dims, names, address=ray.util.get_node_ip_address(), port=port, timeout_s=timeout_s
        )
        multihost_utils.sync_global_devices("easydel-esurge-ray-replica-probe")
        return planned
    finally:
        jax.distributed.shutdown()


def _run_replica(cfg: dict[str, tp.Any], plan: tp.Any, timeout_s: float) -> None:
    init_replica_world(plan, timeout_s, prepare_tpu_fn=_prepare_tpu)
    from easydel.infra.elarge.builders import build_esurge

    engine = build_esurge(cfg)
    try:
        if engine.is_coordination_leader:
            while getattr(engine, "alive", True):
                time.sleep(1.0)
            if (failure := getattr(engine, "_scheduler_exception", None)) is not None:
                raise RuntimeError(f"replica {plan.index} leader engine failed") from failure
            raise RuntimeError(f"replica {plan.index} leader engine is no longer alive")
        engine.wait_for_shutdown()
    finally:
        engine.close()


def _tpu_nodes(ray: tp.Any) -> list[dict[str, tp.Any]]:
    nodes = [n for n in ray.nodes() if n.get("Alive") and float(n.get("Resources", {}).get("TPU", 0) or 0) > 0]
    return sorted(nodes, key=lambda n: n["NodeManagerAddress"])


def _cpu_only_driver() -> None:
    import jax
    from jax._src import xla_bridge

    if "tpu" in xla_bridge._backends:
        raise RuntimeError(
            "this Ray driver already initialized the TPU backend, so the replica on this host cannot get its chips; "
            "build the dp>1 engine before anything in the driver touches a TPU device"
        )
    if not xla_bridge._backends:
        jax.config.update("jax_platforms", "cpu")


def maybe_launch_replicas(cfg: Mapping[str, tp.Any]) -> tp.Any | None:
    """Launch DP replicas over Ray TPU nodes and return a routed engine, or ``None``."""
    if not wants_replicas(cfg):
        return None
    import ray

    if not (nodes := _tpu_nodes(ray)):
        return None
    _cpu_only_driver()
    return _launch(ray, cfg, nodes)


def _launch(ray: tp.Any, cfg: Mapping[str, tp.Any], nodes: list[dict[str, tp.Any]]) -> tp.Any:
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    from .app import elarge_replica_connector

    dims, names = mesh_of(cfg)
    port = control_port_of(cfg)
    placed = lambda n: {  # noqa: E731
        "scheduling_strategy": NodeAffinitySchedulingStrategy(n["NodeID"], soft=False),
        "resources": {"TPU": float(n["Resources"]["TPU"])},
        "num_cpus": 0,
        "max_retries": 0,
    }
    probe = ray.remote(max_calls=1)(_probe)
    logger.info("dp=%d over %d TPU hosts: planning replicas", dims[names.index("dp")], len(nodes))
    planned = ray.get([probe.options(**placed(n)).remote(dims, names, port + 1, PLAN_TIMEOUT_S) for n in nodes])
    if any(p is None for p in planned):
        raise RuntimeError(
            f"mesh {dims} cannot run as dp replicas from a Ray driver: its dp slices are not whole-host boxes of the "
            "slice. Use dp=1, or start the engine on every host instead of from a driver."
        )
    leaders, token = planned[0][0].leaders, secrets.token_hex(32)
    connect = elarge_replica_connector(cfg, control_port=port, token=token)
    replica = ray.remote(max_calls=1)(_run_replica)
    tasks: list[tp.Any] = []

    def cancel_tasks() -> None:
        for task in tasks:
            with contextlib.suppress(Exception):
                ray.cancel(task, force=True)

    try:
        for node, (plan, env) in zip(nodes, planned, strict=True):
            node_cfg = replica_config(
                cfg, count=len(leaders), token=token, control_port=port, bind_host=node["NodeManagerAddress"]
            )
            opts = {**placed(node), "runtime_env": {"env_vars": replica_task_env(env)}}
            tasks.append(replica.options(**opts).remote(node_cfg, plan, PLAN_TIMEOUT_S))
    except BaseException:
        cancel_tasks()
        raise
    logger.info("started %d replica tasks; replica leaders %s", len(tasks), list(leaders))

    def wait_step() -> None:
        done, _ = ray.wait(tasks, num_returns=1, timeout=5.0)
        if done:
            ray.get(done[0])
            raise RuntimeError("a replica task exited before any replica came up")

    return attach_managed_replicas(
        planned[0][0], connect=connect, on_close=cancel_tasks, wait_step=wait_step, log=logger.info
    )
