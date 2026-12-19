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

"""Data-parallel TPU sub-slice replica planning, re-exec, and host-only front spawning."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import typing as tp

import numpy as np

from ._common import format_host_port

DP_AXIS = "dp"
_HOST_KEY = "easydel/esurge/serving/replica_host/{port}/{process}"

# (default_prefix, family, physical_cores_per_chip, prefix_tokens, device_kind_substrings)
_TPU_GENERATIONS: tuple[tuple[str, str, int, tuple[str, ...], tuple[str, ...]], ...] = (
    ("v6e", "v6e", 1, ("v6e", "ct6e", "trillium"), ("v6e", "v6 lite", "trillium")),
    ("v5litepod", "v5e", 1, ("v5litepod", "v5lite", "v5e", "ct5e", "ct5lp"), ("v5 lite", "v5e", "v5lite")),
    ("v5p", "v5p", 2, ("v5p", "ct5p"), ("v5p",)),
    ("v4i", "v4i", 1, ("v4i", "v4lite"), ("v4 lite", "v4i")),
    ("v4", "v4", 2, ("v4", "ct4"), ("v4",)),
    ("v3", "v3", 2, ("v3",), ("v3",)),
    ("v2", "v2", 2, ("v2",), ("v2",)),
    ("tpu7x", "tpu7x", 2, ("tpu7x", "v7x"), ("7x",)),
    ("tpu7", "tpu7", 2, ("tpu7", "v7"), ("tpu7", "tpu 7")),
)


def _parse_accelerator_type(value: str | None) -> tuple[str, int | None] | None:
    raw = str(value or "").strip().lower()
    if not raw:
        return None
    prefix, sep, count = raw.rpartition("-")
    return (prefix, int(count)) if (sep and prefix and count.isdigit()) else (raw, None)


def _generation_from_prefix(prefix: str) -> tuple[str, int] | None:
    norm = prefix.strip().lower().replace("_", "-")
    return next(
        (
            (fam, c)
            for _, fam, c, toks, _ in _TPU_GENERATIONS
            if any(norm == t or norm.startswith(f"{t}-") for t in toks)
        ),
        None,
    )


def _spec_from_device_kind(device_kind: str | None) -> tuple[str, str, int] | None:
    norm = " ".join(str(device_kind or "").strip().lower().split())
    if not norm:
        return None
    return next(
        (
            (p, f, c)
            for p, f, c, _, ks in _TPU_GENERATIONS
            if any(k in norm for k in ks) or (f == "v5p" and norm == "tpu v5")
        ),
        None,
    )


def _infer_accelerator_spec(
    all_devices: tp.Sequence[tp.Any],
    local_devices: tp.Sequence[tp.Any],
    slice_extent: tp.Sequence[int],
    chips_per_host: tp.Sequence[int],
    env: tp.Mapping[str, str] | None = None,
) -> tuple[str, int]:
    """Derive ``(accelerator_prefix, cores_per_chip)`` from live devices and ``TPU_ACCELERATOR_TYPE``."""
    slice_chips, host_chips = max(1, int(np.prod(slice_extent))), max(1, int(np.prod(chips_per_host)))
    dpc = max(1, len(local_devices) // host_chips) if local_devices else 1
    kind = next(
        (
            k
            for d in (*local_devices, *all_devices)
            if isinstance(k := getattr(d, "device_kind", None), str) and k.strip()
        ),
        None,
    )
    env_parsed = _parse_accelerator_type((os.environ if env is None else env).get("TPU_ACCELERATOR_TYPE"))
    dev_spec = _spec_from_device_kind(kind)
    cores_for = lambda tot, fb: max(1, tot // slice_chips) if (tot and tot > 0 and tot % slice_chips == 0) else fb  # noqa: E731
    if dev_spec is not None:
        dev_prefix, dev_family, dev_cores = dev_spec
        if env_parsed is not None and (eg := _generation_from_prefix(env_parsed[0])) is not None and eg[0] == dev_family:
            return env_parsed[0], cores_for(env_parsed[1], max(dev_cores, dpc))
        return dev_prefix, max(dev_cores, dpc)
    if env_parsed is not None:
        eg = _generation_from_prefix(env_parsed[0])
        return env_parsed[0], cores_for(env_parsed[1], max(eg[1], dpc) if eg is not None else dpc)
    return "v5p", max(2, dpc)


@dataclasses.dataclass(frozen=True)
class BoxLayout:
    """Contiguous chip-torus sub-box describing one DP replica's TPU slice."""

    origin: tuple[int, int, int]
    extent: tuple[int, int, int]
    slice_extent: tuple[int, int, int]
    chips_per_host: tuple[int, int, int]
    accelerator_prefix: str | None = None
    cores_per_chip: int | None = None

    @property
    def host_bounds(self) -> tuple[int, int, int]:
        return tuple(e // c for e, c in zip(self.extent, self.chips_per_host, strict=True))  # type: ignore[return-value]

    def host_position(self, chip: tp.Sequence[int]) -> tuple[int, int, int]:
        """Return ``(z, y, x)`` libtpu host order inside the box for ``chip``."""
        x, y, z = ((int(chip[i]) - self.origin[i]) // self.chips_per_host[i] for i in range(3))
        return (z, y, x)

    def libtpu_env(
        self, hostnames: tp.Sequence[str], rank: int, *, env: tp.Mapping[str, str] | None = None
    ) -> dict[str, str]:
        """Return libtpu environment variables presenting this box as a standalone TPU slice."""
        chips = int(np.prod(self.extent))
        if self.accelerator_prefix is not None and self.cores_per_chip is not None:
            prefix, cpc = self.accelerator_prefix, int(self.cores_per_chip)
        else:
            prefix, cpc = _infer_accelerator_spec((), (), self.slice_extent, self.chips_per_host, env=env)
        return {
            "TPU_WORKER_HOSTNAMES": ",".join(hostnames),
            "TPU_WORKER_ID": str(int(rank)),
            "TPU_SKIP_MDS_QUERY": "1",
            "TPU_ACCELERATOR_TYPE": f"{prefix}-{cpc * chips}",
            "TPU_TOPOLOGY": "x".join(str(v) for v in self.extent),
            "TPU_TOPOLOGY_WRAP": ",".join(
                "true" if e == s else "false" for e, s in zip(self.extent, self.slice_extent, strict=True)
            ),
            "TPU_HOST_BOUNDS": ",".join(str(v) for v in self.host_bounds),
            "TPU_CHIPS_PER_HOST_BOUNDS": ",".join(str(v) for v in self.chips_per_host),
        }


@dataclasses.dataclass(frozen=True)
class ReplicaPlan:
    """Per-process replica world plan serialized across re-exec and front spawns."""

    index: int
    rank: int
    num_processes: int
    coordinator: str
    leaders: tuple[str, ...]
    token_fd: int = -1
    role: str = "engine"
    hosts: tuple[tuple[str, ...], ...] = ()
    front_index: int = 0
    front_socket_dir: str = ""

    @property
    def count(self) -> int:
        return len(self.leaders)

    @property
    def is_front(self) -> bool:
        return self.role == "front"

    @property
    def spawns_front(self) -> bool:
        return self.role == "engine" and self.index == 0

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self))

    @classmethod
    def from_json(cls, text: str) -> ReplicaPlan:
        data = json.loads(text)
        data["leaders"], data["hosts"] = tuple(data["leaders"]), tuple(tuple(h) for h in data.get("hosts", ()))
        return cls(**data)

    def read_token(self) -> str:
        """Read (once) and close the inherited pipe carrying the request-plane token."""
        chunks = []
        while chunk := os.read(self.token_fd, 4096):
            chunks.append(chunk)
        os.close(self.token_fd)
        return b"".join(chunks).decode()


def split_dp_slices(device_mesh: np.ndarray, axis_names: tp.Sequence[str]) -> list[np.ndarray] | None:
    """Split a global mesh along ``dp`` when ``dp > 1`` and no process spans multiple slices."""
    names = tuple(axis_names)
    if DP_AXIS not in names:
        return None
    axis = names.index(DP_AXIS)
    devices = np.asarray(device_mesh, dtype=object)
    if int(devices.shape[axis]) <= 1:
        return None
    slices = [np.take(devices, [r], axis=axis).reshape(-1) for r in range(int(devices.shape[axis]))]
    owners = [{int(d.process_index) for d in s} for s in slices]
    return slices if sum(len(o) for o in owners) == len(set().union(*owners)) else None


def box_layout(box: tp.Sequence[tp.Any], all_devices: tp.Sequence[tp.Any], local_devices: tp.Sequence[tp.Any]):
    """Return a :class:`BoxLayout` if ``box`` forms a whole-host torus sub-box, else ``None``."""
    coords = np.asarray([tuple(d.coords)[:3] for d in box])
    origin = coords.min(axis=0)
    extent = coords.max(axis=0) - origin + 1
    unique_coords = {tuple(int(v) for v in c) for c in coords}
    local = np.asarray([tuple(d.coords)[:3] for d in local_devices])
    local_unique = {tuple(int(v) for v in c) for c in local}
    if not local_unique or len(local_devices) % len(local_unique) != 0:
        return None
    dpc = len(local_devices) // len(local_unique)
    if int(np.prod(extent)) != len(unique_coords) or len(box) != len(unique_coords) * dpc:
        return None
    full = np.asarray([tuple(d.coords)[:3] for d in all_devices]).max(axis=0) + 1
    per_host = local.max(axis=0) - local.min(axis=0) + 1
    if np.any(extent % per_host) or np.any(origin % per_host):
        return None
    t3 = lambda a: tuple(int(v) for v in a)  # noqa: E731
    prefix, cpc = _infer_accelerator_spec(all_devices, local_devices, full, per_host)
    return BoxLayout(t3(origin), t3(extent), t3(full), t3(per_host), accelerator_prefix=prefix, cores_per_chip=cpc)


def plan_replicas(
    device_mesh: np.ndarray,
    axis_names: tp.Sequence[str],
    *,
    process_index: int,
    all_devices: tp.Sequence[tp.Any],
    local_devices: tp.Sequence[tp.Any],
    address: str,
    client: tp.Any,
    port: int,
    timeout_s: float,
) -> tuple[ReplicaPlan, dict[str, str]] | None:
    """Compute this host's ``(ReplicaPlan, libtpu_env)`` across the slice KV store, or ``None``."""
    if (slices := split_dp_slices(device_mesh, axis_names)) is None:
        return None
    layouts = [box_layout(s, all_devices, local_devices) for s in slices]
    if any(layout is None for layout in layouts):
        return None
    me = int(process_index)
    mine = next(r for r, s in enumerate(slices) if any(int(d.process_index) == me for d in s))
    layout = layouts[mine]
    own_chip = min(tuple(d.coords)[:3] for d in local_devices)
    client.key_value_set(
        _HOST_KEY.format(port=int(port), process=me),
        json.dumps({"address": address, "position": layout.host_position(own_chip)}),
        allow_overwrite=True,
    )
    timeout_ms = max(1, int(float(timeout_s) * 1000))
    orders: list[list[tuple[tuple[int, ...], str, int]]] = []
    for s in slices:
        entries = []
        for p in sorted({int(d.process_index) for d in s}):
            info = json.loads(client.blocking_key_value_get(_HOST_KEY.format(port=int(port), process=p), timeout_ms))
            entries.append((tuple(info["position"]), str(info["address"]), p))
        orders.append(sorted(entries))
    order = orders[mine]
    rank = next(i for i, (_, _, p) in enumerate(order) if p == me)
    hostnames = [addr for _, addr, _ in order]
    plan = ReplicaPlan(
        index=mine,
        rank=rank,
        num_processes=len(order),
        coordinator=format_host_port(hostnames[0], port),
        leaders=tuple(o[0][1] for o in orders),
        hosts=tuple(tuple(addr for _, addr, _ in o) for o in orders),
    )
    return plan, layout.libtpu_env(hostnames, rank)


_SLICE_COORD_ENV_EXACT = frozenset(
    {
        "JAX_COORDINATOR_ADDRESS",
        "JAX_COORDINATOR_BIND_ADDRESS",
        "JAX_COORDINATOR_PORT",
        "JAX_LOCAL_DEVICE_IDS",
        "JAX_PARTITION_INDEX",
        "JAX_PROCESS_COUNT",
        "JAX_PROCESS_ID",
        "JAX_PROCESS_INDEX",
        "JAX_SLICE_INDEX",
    }
)
_SLICE_COORD_ENV_PREFIXES = ("EYVAN_JAX_", "MEGASCALE_")
_TPU_TOPOLOGY_ENV_EXACT = frozenset(
    {
        "JAX_PLATFORM_NAME",
        "TPU_ACCELERATOR_TYPE",
        "TPU_CHIPS_PER_HOST_BOUNDS",
        "TPU_HOST_BOUNDS",
        "TPU_PROCESS_ADDRESSES",
        "TPU_SKIP_MDS_QUERY",
        "TPU_TOPOLOGY",
        "TPU_TOPOLOGY_WRAP",
        "TPU_WORKER_HOSTNAMES",
        "TPU_WORKER_ID",
    }
)


def _sanitized_child_env(
    environ: tp.Mapping[str, str] | None = None,
    *,
    strip_tpu: bool = False,
) -> dict[str, str]:
    """Copy ``environ`` without inherited slice-level JAX/Eyvan coordination overrides.

    Re-exec'd sub-slice replicas and CPU-only front processes must not inherit parent-slice
    ``EYVAN_JAX_*`` or ``JAX_COORDINATOR_*``/``JAX_PROCESS_*`` variables: otherwise an
    orchestrator ``sitecustomize`` hook (such as Eyvan's ``EYVAN_JAX_CLUSTER_DETECTION=gcetpu``
    scrubber or ``EYVAN_JAX_MULTIHOST=1`` auto-join) would wipe ``libtpu_env`` overrides or
    attempt to re-join the already-shutdown slice world.
    """
    source = os.environ if environ is None else environ
    cleaned: dict[str, str] = {}
    for key, value in source.items():
        if key in _SLICE_COORD_ENV_EXACT or key.startswith(_SLICE_COORD_ENV_PREFIXES):
            continue
        if strip_tpu and key in _TPU_TOPOLOGY_ENV_EXACT:
            continue
        cleaned[key] = value
    return cleaned


def reexec_into_replica(plan: ReplicaPlan, env: tp.Mapping[str, str], token: str) -> tp.NoReturn:
    """Replace this process with the same command inside its replica's world.

    Call after leaving the slice world (``jax.distributed.shutdown``). libtpu opens ``/dev/vfio`` and its lock file
    without close-on-exec; every inherited descriptor is marked close-on-exec here so the kernel releases the chips
    during ``execve``, otherwise the new image finds them busy. The token travels in a pipe, not on the command line.
    """
    read_fd = _token_pipe(token)
    for name in os.listdir("/proc/self/fd"):
        fd = int(name)
        if fd > 2 and fd != read_fd:
            try:
                os.set_inheritable(fd, False)
            except OSError:
                pass
    os.set_inheritable(read_fd, True)
    child_env = {**_sanitized_child_env(), **env, "ENABLE_DISTRIBUTED_INIT": "0"}
    argv = relaunch_argv(dataclasses.replace(plan, token_fd=read_fd))
    sys.stdout.flush()
    sys.stderr.flush()
    os.execve(sys.executable, argv, child_env)


def spawn_front(plan: ReplicaPlan, token: str, index: int = 0) -> subprocess.Popen:
    """Spawn a host-only CPU front process serving the OpenAI API over every replica."""
    read_fd = _token_pipe(token)
    front = dataclasses.replace(plan, role="front", token_fd=read_fd, front_index=int(index))
    env = {**_sanitized_child_env(strip_tpu=True), "JAX_PLATFORMS": "cpu", "ENABLE_DISTRIBUTED_INIT": "0"}
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        return subprocess.Popen(relaunch_argv(front), env=env, pass_fds=(read_fd,))
    finally:
        os.close(read_fd)


def relaunch_argv(plan: ReplicaPlan) -> list[str]:
    """Return this process's command line with ``--replica-plan`` set to ``plan``."""
    argv = list(sys.orig_argv[1:])
    if "--replica-plan" in argv:
        at = argv.index("--replica-plan")
        del argv[at : at + 2]
    return [sys.executable, *argv, "--replica-plan", plan.to_json()]


def _token_pipe(token: str) -> int:
    read_fd, write_fd = os.pipe()
    os.write(write_fd, token.encode())
    os.close(write_fd)
    return read_fd
