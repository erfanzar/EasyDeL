# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Environment ownership and device planning for Eyvan-managed distributed runtimes."""

from __future__ import annotations

import re
import typing as tp
from dataclasses import dataclass

from eyvan._internal.compat import StrEnum

DISTRIBUTED_TOPOLOGY_ENVIRONMENT_NAMES = frozenset(
    "EYVAN_DISTRIBUTED_PROCESS_COUNT EYVAN_DISTRIBUTED_PROCESS_ID EYVAN_HOST_REGION EYVAN_JAX_CLUSTER_DETECTION "
    "EYVAN_JAX_MULTIHOST EYVAN_REPLICA_COUNT EYVAN_REPLICA_INDEX GCE_METADATA_IP JAX_COORDINATOR_ADDRESS "
    "JAX_COORDINATOR_BIND_ADDRESS JAX_COORDINATOR_PORT JAX_LOCAL_DEVICE_IDS JAX_PARTITION_INDEX JAX_PROCESS_COUNT "
    "JAX_PROCESS_ID JAX_PROCESS_INDEX JAX_SLICE_INDEX MEGASCALE_COORDINATOR_ADDRESS MEGASCALE_NUM_SLICES "
    "MEGASCALE_SLICE_ID TPU_PROCESS_ADDRESSES TPU_SKIP_MDS_QUERY TPU_WORKER_HOSTNAMES TPU_WORKER_ID".split()
)
GPU_TOPOLOGY_ENVIRONMENT_NAMES = frozenset(
    "CUDA_DEVICE_ORDER CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL GROUP_RANK HIP_VISIBLE_DEVICES LOCAL_RANK "
    "LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT NCCL_COMM_ID NODE_RANK NVIDIA_VISIBLE_DEVICES RANK "
    "ROCR_VISIBLE_DEVICES WORLD_SIZE".split()
)
RUNTIME_OWNED_ENVIRONMENT_NAMES = (
    frozenset(("HOME", "LOGNAME", "PATH", "USER", "VIRTUAL_ENV", "XDG_CACHE_HOME"))
    | DISTRIBUTED_TOPOLOGY_ENVIRONMENT_NAMES
)


def rank_checkpoint_uri(output_uri: str | None, rank: int | None) -> str:
    """Use the same address for the writer, native resume environment and restore receipt."""
    return f"{output_uri.rstrip('/')}/rank-{rank}" if output_uri and rank is not None else (output_uri or "")


def is_distributed_topology_environment_name(name: str) -> bool:
    """Return whether Eyvan, JAX, or GCP owns a topology or locality-policy variable."""
    return name in DISTRIBUTED_TOPOLOGY_ENVIRONMENT_NAMES or name.startswith(
        ("EYVAN_CROSS_REGION_", "EYVAN_JAX_", "MEGASCALE_")
    )


def is_runtime_owned_environment_name(name: str) -> bool:
    """Return whether a secret mount would collide with runtime-owned state."""
    return (
        name in RUNTIME_OWNED_ENVIRONMENT_NAMES
        or name.startswith("EYVAN_")
        or is_distributed_topology_environment_name(name)
    )


def without_distributed_topology_overrides(environment: tp.Mapping[str, str]) -> dict[str, str]:
    """Copy an environment without caller-controlled topology variables."""
    return {k: v for k, v in environment.items() if not is_distributed_topology_environment_name(k)}


def is_gpu_topology_environment_name(name: str) -> bool:
    """Return whether Eyvan owns a GPU device-visibility or rendezvous variable."""
    return name in GPU_TOPOLOGY_ENVIRONMENT_NAMES


def without_gpu_topology_overrides(environment: tp.Mapping[str, str]) -> dict[str, str]:
    """Copy an environment without caller-controlled GPU topology variables."""
    return {k: v for k, v in environment.items() if k not in GPU_TOPOLOGY_ENVIRONMENT_NAMES}


DEFAULT_NATIVE_COORDINATOR_PORT = 12345
DEFAULT_GPU_RENDEZVOUS_PORT = 12346
NATIVE_RENDEZVOUS_PORTS: tuple[int, ...] = (DEFAULT_NATIVE_COORDINATOR_PORT, DEFAULT_GPU_RENDEZVOUS_PORT)


class GpuRankLayout(StrEnum):
    """Interpretation of a GPU gang rank and its ``WORLD_SIZE``."""

    HOST_LAUNCHER = "host-launcher"
    RANK_PROCESS = "rank-process"


DEFAULT_GPU_RANK_LAYOUT = GpuRankLayout.HOST_LAUNCHER


@dataclass(frozen=True, slots=True)
class GpuDeviceAssignment:
    """Host-local and gang-wide GPU devices owned by one rank."""

    rank: int
    host_devices: tuple[int, ...]
    global_devices: tuple[int, ...]
    host_index: int
    local_rank: int
    local_rank_count: int

    def __post_init__(self) -> None:
        if self.rank < 0:
            raise ValueError("a GPU device assignment rank cannot be negative")
        if not self.host_devices or len(self.host_devices) != len(self.global_devices):
            raise ValueError("a GPU device assignment must map every host device to one global device")
        if self.host_index < 0:
            raise ValueError("a GPU device assignment host index cannot be negative")
        if self.local_rank_count < 1:
            raise ValueError("a GPU device assignment host must carry at least one rank")
        if not 0 <= self.local_rank < self.local_rank_count:
            raise ValueError("a GPU device assignment local rank must index the ranks on its own host")

    @property
    def device_count(self) -> int:
        return len(self.host_devices)

    @property
    def global_device_offset(self) -> int:
        return self.global_devices[0]


@dataclass(frozen=True, slots=True)
class GpuDevicePlan:
    """Disjoint per-rank GPU device plan for one gang."""

    assignments: tuple[GpuDeviceAssignment, ...]

    @property
    def host_count(self) -> int:
        return len({a.host_index for a in self.assignments})

    @property
    def rank_count(self) -> int:
        return len(self.assignments)

    @property
    def device_count(self) -> int:
        return sum(a.device_count for a in self.assignments)

    @property
    def shares_a_host(self) -> bool:
        return any(a.local_rank_count > 1 for a in self.assignments)

    def rank_environment(
        self,
        rank: int,
        *,
        rendezvous_host: str,
        rendezvous_port: int = DEFAULT_GPU_RENDEZVOUS_PORT,
        gpu_model: str | None = None,
        layout: GpuRankLayout = DEFAULT_GPU_RANK_LAYOUT,
    ) -> dict[str, str]:
        """Return the GPU coordination environment owned by Eyvan for ``rank``."""
        if not rendezvous_host or rendezvous_host != rendezvous_host.strip():
            raise ValueError("a GPU rendezvous host must be non-empty and trimmed")
        if not isinstance(layout, GpuRankLayout):
            raise TypeError("a GPU rank environment layout must be a GpuRankLayout")
        if layout is GpuRankLayout.HOST_LAUNCHER and self.shares_a_host:
            raise ValueError(
                f"the {GpuRankLayout.HOST_LAUNCHER.value!r} GPU rank layout has no name for a second rank on one "
                f"host; use {GpuRankLayout.RANK_PROCESS.value!r} to place several ranks per host"
            )
        a = self.assignments[rank]
        visible = ",".join(str(i) for i in a.host_devices)
        env = {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": visible,
            "NVIDIA_VISIBLE_DEVICES": visible,
            "MASTER_ADDR": rendezvous_host,
            "MASTER_PORT": str(rendezvous_port),
            "EYVAN_GPU_HOST_COUNT": str(self.host_count),
            "EYVAN_GPU_HOST_INDEX": str(a.host_index),
            "EYVAN_GPU_LOCAL_DEVICE_COUNT": str(a.device_count),
            "EYVAN_GPU_GLOBAL_DEVICE_COUNT": str(self.device_count),
            "EYVAN_GPU_GLOBAL_DEVICE_OFFSET": str(a.global_device_offset),
        }
        if layout is GpuRankLayout.RANK_PROCESS:
            env.update(
                RANK=str(a.rank),
                LOCAL_RANK=str(a.local_rank),
                LOCAL_WORLD_SIZE=str(a.local_rank_count),
                WORLD_SIZE=str(self.rank_count),
                GROUP_RANK=str(a.host_index),
                NODE_RANK=str(a.host_index),
            )
        else:
            env.update(LOCAL_WORLD_SIZE=str(a.device_count), NODE_RANK=str(a.rank), WORLD_SIZE=str(self.device_count))
        if gpu_model is not None:
            env["EYVAN_GPU_MODEL"] = gpu_model
        return env


def gpu_rank_placement_error(devices_per_rank: tp.Sequence[int], rank_hosts: tp.Sequence[str]) -> str | None:
    """Return why these ranks cannot receive disjoint equal GPU slices, or ``None``."""
    if len(devices_per_rank) != len(rank_hosts):
        return f"{len(rank_hosts)} rank hosts cannot describe {len(devices_per_rank)} ranks"
    declared: dict[str, int] = {}
    ranks_per_host: dict[str, int] = {}
    for rank, (host, count) in enumerate(zip(rank_hosts, devices_per_rank, strict=True)):
        if not isinstance(host, str) or not host.strip() or host != host.strip():
            return f"rank {rank} must name a non-empty trimmed host, not {host!r}"
        ranks_per_host[host] = ranks_per_host.get(host, 0) + 1
        if host in declared and declared[host] != count:
            return f"host {host!r} is declared with both {declared[host]} and {count} GPUs"
        declared[host] = count
    for host, count in declared.items():
        if count % (ranks := ranks_per_host[host]):
            return f"host {host!r} carries {count} GPUs, which {ranks} ranks cannot divide evenly"
    return None


def plan_gpu_devices(devices_per_rank: tp.Sequence[int], *, rank_hosts: tp.Sequence[str] | None = None) -> GpuDevicePlan:
    """Assign every gang rank an exact, non-overlapping set of GPU devices."""
    counts = tuple(devices_per_rank)
    if not counts:
        raise ValueError("a GPU device plan requires at least one rank")
    for rank, count in enumerate(counts):
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError(f"rank {rank} must declare a positive integer GPU device count, not {count!r}")
    hosts = tuple(rank_hosts) if rank_hosts is not None else tuple(f"rank-{r}" for r in range(len(counts)))
    if rank_hosts is not None and (reason := gpu_rank_placement_error(counts, hosts)) is not None:
        raise ValueError(f"a GPU device plan cannot place these ranks: {reason}")
    host_indices: dict[str, int] = {}
    ranks_per_host: dict[str, int] = {}
    for host in hosts:
        host_indices.setdefault(host, len(host_indices))
        ranks_per_host[host] = ranks_per_host.get(host, 0) + 1
    assignments: list[GpuDeviceAssignment] = []
    local_ranks: dict[str, int] = {}
    offset = 0
    for rank, (host, count) in enumerate(zip(hosts, counts, strict=True)):
        local_rank = local_ranks.get(host, 0)
        local_ranks[host] = local_rank + 1
        share = count // ranks_per_host[host]
        first = local_rank * share
        assignments.append(
            GpuDeviceAssignment(
                rank,
                tuple(range(first, first + share)),
                tuple(range(offset, offset + share)),
                host_indices[host],
                local_rank,
                ranks_per_host[host],
            )
        )
        offset += share
    return GpuDevicePlan(tuple(assignments))


_CHIP_HOST_SUFFIX = re.compile(r"-tpuhost(\d{1,5})$")
_TPU_PROCESS_BASE_PORT = 8476
_CHIP_BOUNDS = {(0, 1): "1,2,1", (2, 3): "1,2,1", (1, 2): "2,1,1", (0, 3): "2,1,1", (0, 1, 2, 3): "2,2,1"}


def chip_submission_id(base: str, host: int) -> str:
    """Return the submission ID of a chip share running on slice host ``host``."""
    if isinstance(host, bool) or not isinstance(host, int) or host < 0:
        raise ValueError("chip share host must be a non-negative integer")
    return f"{base}-tpuhost{host}"


def chip_host_of(remote_id: str) -> int | None:
    """Return the slice host a chip-share remote ID runs on, or ``None``."""
    return None if (m := _CHIP_HOST_SUFFIX.search(remote_id)) is None else int(m.group(1))


def tpu_chip_environment(local_chips: tp.Sequence[int]) -> dict[str, str]:
    """Return the libtpu environment confining one process to ``local_chips``."""
    chips = tuple(sorted(local_chips))
    if not chips or len(set(chips)) != len(chips) or any(c < 0 for c in chips):
        raise ValueError("a chip share needs unique non-negative local chip indexes")
    bounds = "1,1,1" if len(chips) == 1 else _CHIP_BOUNDS.get(chips)
    if bounds is None:
        raise ValueError(f"chips {list(chips)} have no libtpu process bounds; one process cannot hold them")
    port = _TPU_PROCESS_BASE_PORT + chips[0]
    return {
        "TPU_VISIBLE_CHIPS": ",".join(str(c) for c in chips),
        "TPU_CHIPS_PER_PROCESS_BOUNDS": bounds,
        "TPU_PROCESS_BOUNDS": "1,1,1",
        "TPU_PROCESS_PORT": str(port),
        "TPU_PROCESS_ADDRESSES": f"localhost:{port}",
        "CLOUD_TPU_TASK_ID": "0",
        "ALLOW_MULTIPLE_LIBTPU_LOAD": "1",
    }


def remove_gce_tpu_topology_overrides(environment: tp.MutableMapping[str, str]) -> None:
    """Remove values that must come from GCE TPU metadata discovery."""
    for name in DISTRIBUTED_TOPOLOGY_ENVIRONMENT_NAMES:
        if not name.startswith("EYVAN_") and name != "JAX_COORDINATOR_PORT":
            environment.pop(name, None)


__all__ = (
    "DEFAULT_GPU_RANK_LAYOUT",
    "DEFAULT_GPU_RENDEZVOUS_PORT",
    "DEFAULT_NATIVE_COORDINATOR_PORT",
    "DISTRIBUTED_TOPOLOGY_ENVIRONMENT_NAMES",
    "GPU_TOPOLOGY_ENVIRONMENT_NAMES",
    "NATIVE_RENDEZVOUS_PORTS",
    "RUNTIME_OWNED_ENVIRONMENT_NAMES",
    "GpuDeviceAssignment",
    "GpuDevicePlan",
    "GpuRankLayout",
    "chip_host_of",
    "chip_submission_id",
    "gpu_rank_placement_error",
    "is_distributed_topology_environment_name",
    "is_gpu_topology_environment_name",
    "is_runtime_owned_environment_name",
    "plan_gpu_devices",
    "rank_checkpoint_uri",
    "remove_gce_tpu_topology_overrides",
    "tpu_chip_environment",
    "without_distributed_topology_overrides",
    "without_gpu_topology_overrides",
)
