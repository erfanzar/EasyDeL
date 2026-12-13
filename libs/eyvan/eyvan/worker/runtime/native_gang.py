# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Coordinated native execution across independently managed execution cells."""

from __future__ import annotations

import logging
import typing as tp
from dataclasses import dataclass, replace
from urllib.parse import urlparse

import httpx

from eyvan._internal.json_types import JsonObject, JsonValue
from eyvan.capacity.drivers.base import (
    ExecutionWorkloadObservation,
    ExecutionWorkloadResult,
    ExecutionWorkloadStatus,
    MutationContext,
)
from eyvan.identity.mtls import MutualTlsFiles, client_ssl_context
from eyvan.worker.distributed_environment import (
    DEFAULT_GPU_RANK_LAYOUT,
    DEFAULT_NATIVE_COORDINATOR_PORT,
    GpuDevicePlan,
    GpuRankLayout,
    plan_gpu_devices,
)
from eyvan.worker.runtime import _native_fanout as _nf
from eyvan.worker.runtime._multihost_site import DEFAULT_GANG_INITIALIZATION, GangInitializationPolicy
from eyvan.worker.runtime._runtime_common import MULTIHOST_SITE_PATH, rank_checkpoint_uri
from eyvan.worker.runtime.native_remote import NativeRemoteExecutor
from eyvan.worker.runtime.native_slice import JaxClusterDetectionMode

_MULTIHOST_SITE_PATH = MULTIHOST_SITE_PATH
_COORDINATOR_PORT = DEFAULT_NATIVE_COORDINATOR_PORT
logger = logging.getLogger(__name__)


class NativeGangWorkerResult(tp.TypedDict):
    rank: int
    cell_id: str
    endpoint: str
    remote_id: str
    status: ExecutionWorkloadStatus
    message: str
    checkpoint_uri: str | None


class NativeGangWorkloadResult(ExecutionWorkloadResult):
    workers: list[NativeGangWorkerResult]


@dataclass(frozen=True, slots=True)
class NativeGangMember:
    """Native-worker endpoints and fence owned by one execution cell."""

    cell_id: str
    endpoints: tuple[str, ...]
    secret: str
    context: MutationContext
    gpu_devices_per_host: int | None = None
    gpu_model: str | None = None
    jax_cluster_detection: JaxClusterDetectionMode = JaxClusterDetectionMode.EXPLICIT

    def __post_init__(self) -> None:
        if not isinstance(self.jax_cluster_detection, JaxClusterDetectionMode):
            raise TypeError("native gang member JAX cluster detection must be a JaxClusterDetectionMode")
        if not isinstance(self.cell_id, str) or not self.cell_id.strip():
            raise ValueError("native gang member cell ID must be non-empty and trimmed")
        if not self.endpoints or any(not isinstance(ep, str) or not ep.strip() for ep in self.endpoints):
            raise ValueError("native gang member requires non-empty worker endpoints")
        if len(self.endpoints) != len(set(self.endpoints)):
            raise ValueError("native gang member worker endpoints must be unique")
        if not isinstance(self.secret, str) or not self.secret.strip():
            raise ValueError("native gang member requires a non-empty worker bearer secret")
        if self.gpu_devices_per_host is not None and (
            isinstance(self.gpu_devices_per_host, bool)
            or not isinstance(self.gpu_devices_per_host, int)
            or self.gpu_devices_per_host <= 0
        ):
            raise ValueError("native gang member GPU device count must be a positive integer or absent")
        if self.gpu_model is not None:
            if (
                not isinstance(self.gpu_model, str)
                or not self.gpu_model.strip()
                or self.gpu_model != self.gpu_model.strip()
            ):
                raise ValueError("native gang member GPU model must be non-empty and trimmed or absent")
            if self.gpu_devices_per_host is None:
                raise ValueError("native gang member naming a GPU model must also state its device count")


@dataclass(frozen=True, slots=True)
class _GangWorker:
    cell_id: str
    cell_index: int
    endpoint: str
    context: MutationContext
    executor: NativeRemoteExecutor
    gpu_devices: int | None = None
    gpu_model: str | None = None
    jax_cluster_detection: JaxClusterDetectionMode = JaxClusterDetectionMode.EXPLICIT


@dataclass(frozen=True, slots=True)
class _GangWorkerObservation:
    rank: int
    worker: _GangWorker
    observation: ExecutionWorkloadObservation
    checkpoint_uri: str | None = None

    def as_result(self) -> NativeGangWorkerResult:
        w, o = self.worker, self.observation
        return {
            "rank": self.rank,
            "cell_id": w.cell_id,
            "endpoint": w.endpoint,
            "remote_id": o.remote_id,
            "status": o.status,
            "message": o.message,
            "checkpoint_uri": self.checkpoint_uri,
        }


def _aggregate_status(workers: tp.Sequence[_GangWorkerObservation]) -> ExecutionWorkloadStatus:
    return _nf._aggregate_status(workers, subject="native gang")


def _refuse_unplaceable_gpu_ranks(
    endpoints: tp.Sequence[str], rank_hosts: tp.Sequence[str], *, layout: GpuRankLayout
) -> None:
    if layout is GpuRankLayout.HOST_LAUNCHER:
        if shared := sorted({h for h in rank_hosts if h and rank_hosts.count(h) > 1}):
            raise ValueError(
                f"native gang worker endpoints place several ranks on host(s) {', '.join(shared)}; "
                f"the {GpuRankLayout.HOST_LAUNCHER.value!r} GPU rank layout supports one rank per host, "
                f"and {GpuRankLayout.RANK_PROCESS.value!r} supports several"
            )
    elif unnamed := sorted(ep for ep, h in zip(endpoints, rank_hosts, strict=True) if not h):
        raise ValueError(
            f"the {GpuRankLayout.RANK_PROCESS.value!r} GPU rank layout groups ranks by host, so every worker "
            f"endpoint must name one; these do not: {', '.join(unnamed)}"
        )


class NativeGangExecutor(_nf._NativeFanoutBase):
    """Fan one fenced JAX/GPU workload across independently allocated Eyvan cells."""

    _subject = "native gang"

    def __init__(
        self,
        members: tp.Sequence[NativeGangMember],
        *,
        clients: tp.Sequence[httpx.Client | None] | None = None,
        initialization: GangInitializationPolicy = DEFAULT_GANG_INITIALIZATION,
        gpu_rank_layout: GpuRankLayout = DEFAULT_GPU_RANK_LAYOUT,
        mtls: MutualTlsFiles | None = None,
    ) -> None:
        if not isinstance(initialization, GangInitializationPolicy):
            raise TypeError("native gang initialization must be a GangInitializationPolicy")
        if not isinstance(gpu_rank_layout, GpuRankLayout):
            raise TypeError("native gang GPU rank layout must be a GpuRankLayout")
        ordered = tuple(sorted(members, key=lambda m: m.cell_id))
        if len(ordered) < 2:
            raise ValueError("native gang execution requires at least two execution cells")
        if len({m.cell_id for m in ordered}) != len(ordered):
            raise ValueError("native gang execution cell IDs must be unique")
        flattened = [(m, ci, ep.rstrip("/")) for ci, m in enumerate(ordered) for ep in m.endpoints]
        endpoints = tuple(ep for _, _, ep in flattened)
        self._coordinator_host, self._coordinator_address = _nf._validate_fanout_endpoints(
            endpoints,
            clients,
            mtls,
            label="native gang",
            unique_error="native gang execution worker endpoints must be unique across cells",
            ssl_context_fn=client_ssl_context,
        )
        declared_gpu = [m.gpu_devices_per_host is not None for m in ordered]
        if any(declared_gpu) and not all(declared_gpu):
            undeclared = ", ".join(m.cell_id for m in ordered if m.gpu_devices_per_host is None)
            raise ValueError(
                "native gang GPU coordination requires every member to declare its device count; "
                f"missing for cell(s) {undeclared}"
            )
        rank_hosts = tuple(urlparse(ep).hostname or "" for ep in endpoints)
        if all(declared_gpu):
            _refuse_unplaceable_gpu_ranks(endpoints, rank_hosts, layout=gpu_rank_layout)
        self.members, self.endpoints, self.initialization, self.gpu_rank_layout = (
            ordered,
            endpoints,
            initialization,
            gpu_rank_layout,
        )
        self._workers = tuple(
            _GangWorker(
                m.cell_id,
                ci,
                ep,
                m.context,
                NativeRemoteExecutor(ep, secret=m.secret, client=c, **({"mtls": mtls} if mtls is not None else {})),
                m.gpu_devices_per_host,
                m.gpu_model,
                m.jax_cluster_detection,
            )
            for (m, ci, ep), c in zip(flattened, clients or (None,) * len(flattened), strict=True)
        )
        gpu_devs = [m.gpu_devices_per_host for m, _, _ in flattened if m.gpu_devices_per_host is not None]
        self.gpu_plan: GpuDevicePlan | None = (
            plan_gpu_devices(gpu_devs, rank_hosts=rank_hosts if all(rank_hosts) else None) if all(declared_gpu) else None
        )
        self._checkpoint_output_uris: dict[str, str] = {}

    def _all_executors(self) -> tp.Iterable[NativeRemoteExecutor]:
        return (w.executor for w in self._workers)

    def _ranked_executors(self, remote_id: str) -> list[tuple[int, NativeRemoteExecutor]]:
        return [(r, w.executor) for r, w in enumerate(self._workers)]

    def _log_targets(self, remote_id: str) -> list[tuple[str, NativeRemoteExecutor]]:
        return [(f"rank {r} cell {w.cell_id} {w.endpoint}", w.executor) for r, w in enumerate(self._workers)]

    def _process_status_targets(self, remote_id: str) -> list[tuple[int, str, str | None, NativeRemoteExecutor]]:
        return [(r, w.endpoint, w.cell_id, w.executor) for r, w in enumerate(self._workers)]

    def _cell_world(self, worker: _GangWorker, rank: int) -> tuple[str, str, int, int]:
        first = next(i for i, c in enumerate(self._workers) if c.cell_id == worker.cell_id)
        width = sum(1 for c in self._workers if c.cell_id == worker.cell_id)
        coord = urlparse(self._workers[first].endpoint)
        if coord.scheme not in {"http", "https"} or not coord.hostname:
            raise ValueError("native gang cell coordinator endpoint must be an HTTP URL with a host")
        return coord.hostname, f"{coord.hostname}:{_COORDINATOR_PORT}", width, rank - first

    def _ranked_spec(self, spec: tp.Mapping[str, JsonValue], rank: int, worker: _GangWorker) -> JsonObject:
        one_world = spec.get("placement") == "elastic"
        coord_host, coord_addr, proc_count, proc_id = (
            self._cell_world(worker, rank)
            if one_world
            else (self._coordinator_host, self._coordinator_address, len(self._workers), rank)
        )
        extra = {
            "EYVAN_GANG_CELL_ID": worker.cell_id,
            "EYVAN_GANG_CELL_INDEX": str(worker.cell_index),
            **(
                {"EYVAN_JAX_CLUSTER_DETECTION": JaxClusterDetectionMode.GCE_TPU.value}
                if one_world and worker.jax_cluster_detection is JaxClusterDetectionMode.GCE_TPU
                else {
                    "JAX_COORDINATOR_ADDRESS": coord_addr,
                    "JAX_COORDINATOR_PORT": str(_COORDINATOR_PORT),
                    "JAX_PARTITION_INDEX": str(worker.cell_index),
                    "JAX_PROCESS_COUNT": str(proc_count),
                    "JAX_PROCESS_ID": str(proc_id),
                    "JAX_PROCESS_INDEX": str(proc_id),
                }
            ),
            **(
                self.gpu_plan.rank_environment(
                    rank, rendezvous_host=coord_host, gpu_model=worker.gpu_model, layout=self.gpu_rank_layout
                )
                if self.gpu_plan is not None
                else {}
            ),
        }
        return _nf._prepare_ranked_spec(
            spec,
            rank=rank,
            count=len(self._workers),
            initialization=self.initialization,
            label="native gang",
            member_cell_id=worker.cell_id,
            strip_gpu=self.gpu_plan is not None,
            extra_env=extra,
        )

    def submit(self, spec: tp.Mapping[str, JsonValue]) -> str:
        expected_id = _nf._extract_submission_id(spec, label="native gang")
        return self._submit_fanout(
            (
                (
                    f"rank {r} ({w.endpoint})",
                    w.executor,
                    w.context,
                    lambda w=w, r=r: w.executor.submit(self._ranked_spec(spec, r, w), w.context),
                )
                for r, w in enumerate(self._workers)
            ),
            expected_id=expected_id,
            logger=logger,
        )

    def status(self, remote_id: str) -> NativeGangWorkloadResult:
        ckpt_base = self._checkpoint_output_uris.get(remote_id)
        workers = [
            _GangWorkerObservation(
                r,
                w,
                _nf._observe_worker(w.executor, remote_id, w.endpoint),
                None if ckpt_base is None else rank_checkpoint_uri(ckpt_base, r),
            )
            for r, w in enumerate(self._workers)
        ]
        return tp.cast(
            NativeGangWorkloadResult,
            self._status_result(remote_id, workers, [(r, w.executor) for r, w in enumerate(self._workers)]),
        )

    def notify_reclaim(self, remote_id: str, *, notice: tp.Mapping[str, JsonValue], grace_s: int) -> None:
        self._notify_reclaim_fanout(((w.executor, w.context) for w in self._workers), remote_id, notice, grace_s)

    def stop(self, remote_id: str) -> None:
        self._mutate_fanout("stop", ((w.executor, w.context) for w in self._workers), remote_id)

    def retire(self, remote_id: str) -> None:
        self._mutate_fanout("retire", ((w.executor, w.context) for w in self._workers), remote_id)

    def checkpoint(self, remote_id: str, *, hook: str, output_uri: str | None, context: MutationContext) -> str:
        if not isinstance(checkpoint_id := context.idempotency_key, str) or not checkpoint_id.strip():
            raise ValueError("native gang checkpoint requires a shared idempotency key")
        targets = [
            (
                f"rank {r} cell {w.cell_id} ({w.endpoint})",
                w.executor,
                wctx := replace(w.context, idempotency_key=checkpoint_id),
                lambda w=w, wctx=wctx: w.executor.checkpoint(remote_id, hook=hook, output_uri=output_uri, context=wctx),
            )
            for r, w in enumerate(self._workers)
        ]
        result = self._checkpoint_fanout(targets, hook=hook, expected_id=checkpoint_id, logger=logger)
        if output_uri:
            if len(self._checkpoint_output_uris) >= 256 and remote_id not in self._checkpoint_output_uris:
                self._checkpoint_output_uris.pop(next(iter(self._checkpoint_output_uris)))
            self._checkpoint_output_uris[remote_id] = output_uri
        return result

    def exec_in_workload(self, remote_id: str, command: tp.Sequence[str], *, timeout_s: float = 30.0) -> JsonObject:
        return self._exec_result(
            remote_id, [(r, w.endpoint, w.executor) for r, w in enumerate(self._workers)], command, timeout_s=timeout_s
        )

    def close(self) -> None:
        self._checkpoint_output_uris.clear()
        super().close()


__all__ = ("NativeGangExecutor", "NativeGangMember")
