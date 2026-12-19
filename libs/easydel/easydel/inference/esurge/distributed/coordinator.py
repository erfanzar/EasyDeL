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

"""Step-coordination protocol, single-host pass-through, and coordinator factory."""

from __future__ import annotations

import ipaddress
import socket
import typing
from dataclasses import dataclass

from ..logger import logger

if typing.TYPE_CHECKING:
    import threading

    from ..outputs import ModelRunnerOutput
    from ..scheduler.output import SchedulerOutput

_LEADER_ADDR_KEY = "easydel/esurge/zmq_leader_addr/{port}"
_WILDCARD_BIND_HOSTS = frozenset({"", "*", "0.0.0.0", "::", "[::]"})


class StepCoordinationError(RuntimeError):
    """Non-recoverable multi-host lockstep coordination failure."""


@dataclass
class StepHandle:
    """In-flight asynchronously dispatched runner step."""

    step_id: int
    runner_handle: typing.Any
    scheduler_output: SchedulerOutput


class StepCoordinator(typing.Protocol):
    """Gateway between the engine loop and runner step execution."""

    is_leader: bool
    rank: int
    world_size: int
    supports_overlap: bool

    def start(self) -> None: ...
    def execute_sync(self, scheduler_output: SchedulerOutput) -> ModelRunnerOutput: ...
    def execute_async(self, scheduler_output: SchedulerOutput) -> StepHandle: ...
    def drain(self, handle: StepHandle) -> ModelRunnerOutput: ...
    def check_health(self) -> None: ...
    def run_worker_loop(self, stop_event: threading.Event) -> None: ...
    def shutdown(self, reason: str = "") -> None: ...


class LocalCoordinator:
    """Single-host coordinator passing runner invocations straight through."""

    is_leader, rank, world_size, supports_overlap = True, 0, 1, True

    def __init__(self, runner) -> None:
        self._runner, self._next_step_id = runner, 0

    def start(self) -> None: ...
    def check_health(self) -> None: ...
    def shutdown(self, reason: str = "") -> None: ...

    def execute_sync(self, scheduler_output: SchedulerOutput) -> ModelRunnerOutput:
        self._next_step_id += 1
        return self._runner.execute_model(scheduler_output)

    def execute_async(self, scheduler_output: SchedulerOutput) -> StepHandle:
        self._next_step_id += 1
        return StepHandle(self._next_step_id, self._runner.execute_model_async(scheduler_output), scheduler_output)

    def drain(self, handle: StepHandle) -> ModelRunnerOutput:
        return self._runner.wait_for_execution(handle.runner_handle)

    def run_worker_loop(self, stop_event) -> None:
        raise StepCoordinationError("LocalCoordinator has no worker loop (world_size == 1).")


def _jax_distributed_state():
    try:
        from jax._src.distributed import global_state

        return global_state
    except Exception:
        return None


def _jax_distributed_client():
    return getattr(_jax_distributed_state(), "client", None)


def format_tcp_endpoint(host: str, port: int) -> str:
    """Format a ZeroMQ ``tcp://`` endpoint, bracketing IPv6 literals."""
    bare = str(host).strip().strip("[]")
    return f"tcp://[{bare}]:{int(port)}" if ":" in bare else f"tcp://{bare}:{int(port)}"


def _split_host_port(address: str) -> tuple[str, int | None]:
    raw = str(address).strip()
    if raw.startswith("["):
        host, sep, rest = raw[1:].partition("]")
        if sep:
            return (host, int(rest[1:])) if (rest.startswith(":") and rest[1:].isdigit()) else (host, None)
    try:
        ipaddress.ip_address(raw)
        return raw, None
    except ValueError:
        pass
    if raw.count(":") > 1:
        return raw, None
    host, sep, port = raw.rpartition(":")
    return (host.strip("[]"), int(port)) if (sep and port.isdigit()) else (raw.strip("[]"), None)


def _default_leader_addr() -> str | None:
    addr = getattr(_jax_distributed_state(), "coordinator_address", None)
    return _split_host_port(addr)[0] if addr else None


def _local_ip_towards(host: str, port: int | None, family: int = socket.AF_UNSPEC) -> str | None:
    try:
        infos = socket.getaddrinfo(host, port or 9, family=family, type=socket.SOCK_DGRAM)
    except OSError:
        return None
    for fam, socktype, proto, _canon, sockaddr in infos:
        try:
            with socket.socket(fam, socktype, proto) as probe:
                probe.connect(sockaddr)
                return str(probe.getsockname()[0])
        except OSError:
            continue
    return None


def _advertised_leader_addr(bind_host: str, configured: str | None) -> str | None:
    if configured:
        return str(configured).strip("[]")
    if str(bind_host) not in _WILDCARD_BIND_HOSTS:
        return str(bind_host).strip("[]")
    family = socket.AF_INET6 if str(bind_host) in {"::", "[::]"} else socket.AF_INET
    if coordinator := getattr(_jax_distributed_state(), "coordinator_address", None):
        if addr := _local_ip_towards(*_split_host_port(coordinator), family=family):
            return addr
    try:
        if family == socket.AF_INET6:
            infos = socket.getaddrinfo(socket.gethostname(), None, family=socket.AF_INET6, type=socket.SOCK_STREAM)
            return str(infos[0][4][0]) if infos else None
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return None


def _publish_leader_addr(control_port: int, bind_host: str, configured: str | None) -> str | None:
    if (client := _jax_distributed_client()) is None:
        return None
    if not (addr := _advertised_leader_addr(bind_host, configured)):
        logger.warning("eSurge coordinator: could not derive an address to advertise for the leader control plane.")
        return None
    client.key_value_set(_LEADER_ADDR_KEY.format(port=int(control_port)), addr, allow_overwrite=True)
    return addr


def _published_leader_addr(control_port: int, timeout_s: float) -> str | None:
    if (client := _jax_distributed_client()) is None:
        return None
    try:
        return str(
            client.blocking_key_value_get(
                _LEADER_ADDR_KEY.format(port=int(control_port)), max(1, int(float(timeout_s) * 1000))
            )
        )
    except Exception as exc:
        logger.warning("eSurge coordinator: no leader address was published within %.0fs (%s).", timeout_s, exc)
        return None


def create_step_coordinator(runner, *, distributed_config, config_fingerprint: str | None, engine_spec=None):
    """Build the :class:`StepCoordinator` matching ``distributed_config`` and process rank."""
    import jax

    dc = distributed_config
    world_size = int(jax.process_count())
    if str(getattr(dc, "coordination", "replicated") or "replicated") != "zmq":
        return LocalCoordinator(runner)

    from .zmq_coordinator import ZmqLeaderCoordinator, ZmqWorkerCoordinator

    if not dc.distributed_auth_token:
        raise StepCoordinationError(
            "coordination='zmq' requires `distributed_auth_token` (the same value on every host)."
        )
    rank, port = int(jax.process_index()), int(dc.distributed_control_port)
    common = dict(
        auth_token=str(dc.distributed_auth_token),
        config_fingerprint=config_fingerprint or "",
        heartbeat_interval_s=float(dc.distributed_heartbeat_interval_s),
        heartbeat_timeout_s=float(dc.distributed_heartbeat_timeout_s),
    )
    if rank == 0:
        leader = ZmqLeaderCoordinator(
            runner,
            world_size=world_size,
            bind_host=str(dc.distributed_control_bind_host),
            control_port=port,
            ready_timeout_s=float(dc.distributed_ready_timeout_s),
            step_timeout_s=float(dc.distributed_step_timeout_s),
            verify_digest_interval=int(dc.distributed_verify_digest_interval),
            max_inflight_steps=int(dc.distributed_max_inflight_steps),
            engine_spec=engine_spec,
            **common,
        )
        if world_size > 1 and (
            advertised := _publish_leader_addr(port, str(dc.distributed_control_bind_host), dc.distributed_leader_addr)
        ):
            logger.info("eSurge coordinator: leader control plane advertised at %s:%d.", advertised, port)
        return leader

    leader_addr = (
        dc.distributed_leader_addr
        or _published_leader_addr(port, float(dc.distributed_connect_timeout_s))
        or _default_leader_addr()
    )
    if not leader_addr and dc.distributed_service_name:
        from .discovery import resolve_service_hosts

        leader_addr = resolve_service_hosts(dc.distributed_service_name, world_size=world_size).rank_to_host[0]
    if not leader_addr:
        raise StepCoordinationError(
            "coordination='zmq' worker cannot resolve the leader address: set "
            "`distributed_leader_addr`, `distributed_service_name`, or initialize jax.distributed."
        )
    return ZmqWorkerCoordinator(
        runner,
        rank=rank,
        world_size=world_size,
        leader_addr=str(leader_addr),
        control_port=port,
        connect_timeout_s=float(dc.distributed_connect_timeout_s),
        **common,
    )
