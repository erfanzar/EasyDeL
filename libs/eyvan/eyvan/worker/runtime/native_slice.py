# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Coordinated native execution and staging across every host in one TPU slice group."""

from __future__ import annotations

import concurrent.futures
import hashlib
import logging
import typing as tp
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, replace
from time import monotonic as monotonic  # re-exported test seam

import httpx

from eyvan._internal.compat import StrEnum
from eyvan._internal.json_types import JsonObject, JsonValue
from eyvan.capacity.drivers.base import (
    ExecutionWorkloadObservation,
    ExecutionWorkloadResult,
    ExecutionWorkloadStatus,
    MutationContext,
    UnsupportedCapabilityError,
)
from eyvan.identity.mtls import MutualTlsFiles, client_ssl_context
from eyvan.worker.distributed_environment import DEFAULT_NATIVE_COORDINATOR_PORT, chip_host_of, chip_submission_id
from eyvan.worker.runtime import _native_fanout as _nf
from eyvan.worker.runtime._multihost_site import DEFAULT_GANG_INITIALIZATION, GangInitializationPolicy
from eyvan.worker.runtime._native_fanout import _EXEC_CONCURRENCY_LIMIT
from eyvan.worker.runtime._native_fanout import _RESUME_CHECKPOINT_ENV as _RESUME_CHECKPOINT_ENV
from eyvan.worker.runtime._runtime_common import HTTP_ERRORS, MULTIHOST_SITE_PATH, is_strict_int
from eyvan.worker.runtime.native_remote import NativeRemoteExecutor
from eyvan.worker.runtime.stage_executor import AssetStageDriver, AssetStageResult, AssetStageVerdict

_MULTIHOST_SITE_PATH = MULTIHOST_SITE_PATH
_COORDINATOR_PORT = DEFAULT_NATIVE_COORDINATOR_PORT
_STAGE_SUMMARY_LIMIT = 4
_StageAction: tp.TypeAlias = tp.Literal["measure", "stage", "evict"]
StageFence: tp.TypeAlias = tp.Callable[[], int]
logger = logging.getLogger(__name__)


class JaxClusterDetectionMode(StrEnum):
    EXPLICIT = "explicit"
    GCE_TPU = "gcetpu"


class NativeSliceWorkerResult(tp.TypedDict):
    rank: int
    endpoint: str
    remote_id: str
    status: ExecutionWorkloadStatus
    message: str


class NativeSliceWorkloadResult(ExecutionWorkloadResult):
    workers: list[NativeSliceWorkerResult]


@dataclass(frozen=True, slots=True)
class _SliceWorkerObservation:
    rank: int
    endpoint: str
    observation: ExecutionWorkloadObservation

    def as_result(self) -> NativeSliceWorkerResult:
        o = self.observation
        return {
            "rank": self.rank,
            "endpoint": self.endpoint,
            "remote_id": o.remote_id,
            "status": o.status,
            "message": o.message,
        }


def _aggregate_status(workers: tp.Sequence[_SliceWorkerObservation]) -> ExecutionWorkloadStatus:
    return _nf._aggregate_status(workers, subject="native slice")


@dataclass(frozen=True, slots=True)
class _HostStageAnswer:
    rank: int
    endpoint: str
    result: AssetStageResult


def _stage_summary(
    answers: tp.Sequence[_HostStageAnswer], render: tp.Callable[[AssetStageResult], str] | None = None
) -> str:
    def _fmt(a: _HostStageAnswer) -> str:
        if render is not None:
            return f"rank {a.rank} ({a.endpoint})={render(a.result)}"
        head = f"rank {a.rank} ({a.endpoint})={a.result.verdict.value}"
        return f"{head}: {d}" if (d := a.result.detail.strip()) else head

    rendered = [_fmt(a) for a in answers[:_STAGE_SUMMARY_LIMIT]]
    if (rem := len(answers) - _STAGE_SUMMARY_LIMIT) > 0:
        rendered.append(f"+{rem} more")
    return "; ".join(rendered)


def _sole_value(values: tp.Sequence[object]) -> tuple[bool, object]:
    distinct = set(values)
    return (True, next(iter(distinct))) if len(distinct) == 1 else (False, None)


@dataclass(frozen=True, slots=True)
class _SliceStageFanout:
    hosts: int
    answers: tuple[_HostStageAnswer, ...]
    stopped: str = ""

    @property
    def complete(self) -> bool:
        return not self.stopped and len(self.answers) == self.hosts

    def matching(self, verdict: AssetStageVerdict) -> tuple[_HostStageAnswer, ...]:
        return tuple(a for a in self.answers if a.result.verdict is verdict)

    def unreached(self) -> AssetStageResult:
        prefix = (
            f"all {self.hosts} hosts answered before the stop"
            if len(self.answers) == self.hosts
            else f"only {len(self.answers)} of {self.hosts} hosts were asked"
        )
        detail = f"{prefix}: {self.stopped}"
        summary = _stage_summary(self.answers)
        return AssetStageResult(AssetStageVerdict.INCONCLUSIVE, detail=f"{detail}; {summary}" if summary else detail)


class NativeSliceStageDriver:
    """Fenced multi-host ``AssetStageDriver`` fanning staging actions across every host in a slice."""

    def __init__(
        self,
        workers: tp.Sequence[NativeRemoteExecutor],
        endpoints: tp.Sequence[str],
        *,
        generation: int,
        fence: StageFence | None = None,
    ) -> None:
        if len(workers) != len(endpoints):
            raise ValueError("native slice staging needs one endpoint per worker")
        if not workers:
            raise ValueError("native slice staging requires at least one host")
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
            raise ValueError("native slice staging generation must be a non-negative integer")
        self._workers = tuple(workers)
        self._endpoints = tuple(endpoints)
        self._generation = generation
        self._fence = fence

    def measure(self, cell_id: str, asset: str, *, max_bytes: int) -> AssetStageResult:
        return self._reduce_measure(self._fanout("measure", cell_id, asset, max_bytes=max_bytes, mutating=False))

    def stage(self, cell_id: str, asset: str, *, max_bytes: int) -> AssetStageResult:
        return self._reduce_stage(self._fanout("stage", cell_id, asset, max_bytes=max_bytes, mutating=True))

    def evict(self, cell_id: str, asset: str) -> AssetStageResult:
        return self._reduce_evict(self._fanout("evict", cell_id, asset, max_bytes=0, mutating=True))

    def _fanout(
        self, action: _StageAction, cell_id: str, asset: str, *, max_bytes: int, mutating: bool
    ) -> _SliceStageFanout:
        if mutating and (moved := self._fence_moved()):
            return self._stopped(action, asset, cell_id, 0, (), moved)
        pairs = list(zip(self._endpoints, self._workers, strict=True))
        answers_by_rank: list[_HostStageAnswer | None] = [None] * len(pairs)
        cap_failures: list[tuple[int, str, UnsupportedCapabilityError]] = []
        with ThreadPoolExecutor(max_workers=len(pairs), thread_name_prefix=f"eyvan-{action}") as pool:
            futs = {
                pool.submit(copy_context().run, self._act, w, action, cell_id, asset, max_bytes=max_bytes): (r, ep)
                for r, (ep, w) in enumerate(pairs)
            }
            for future in concurrent.futures.as_completed(futs):
                rank, ep = futs[future]
                try:
                    result = future.result()
                except UnsupportedCapabilityError as exc:
                    msg = f"rank {rank} of cell {cell_id!r} ({ep}) has no staging executor, so this cell has none: {exc}"
                    cap_failures.append((rank, msg, exc))
                    continue
                except (*HTTP_ERRORS, RuntimeError, ValueError) as exc:
                    msg = f"native worker {ep} could not be asked: {type(exc).__name__}: {exc}"
                    result = AssetStageResult(AssetStageVerdict.INCONCLUSIVE, detail=msg)
                answers_by_rank[rank] = _HostStageAnswer(rank, ep, result)
        acted = [a for a in answers_by_rank if a is not None]
        if cap_failures:
            rank, reason, cap_exc = min(cap_failures, key=lambda x: x[0])
            if not mutating or not acted:
                raise UnsupportedCapabilityError(reason) from cap_exc
            return self._stopped(action, asset, cell_id, rank, acted, reason)
        if mutating and (moved := self._fence_moved()):
            first_missing = next((r for r, a in enumerate(answers_by_rank) if a is None), len(answers_by_rank))
            return self._stopped(action, asset, cell_id, first_missing, acted, moved)
        return _SliceStageFanout(len(self._workers), tuple(acted))

    def _stopped(
        self,
        action: _StageAction,
        asset: str,
        cell_id: str,
        rank: int,
        answers: tp.Sequence[_HostStageAnswer],
        reason: str,
    ) -> _SliceStageFanout:
        logger.warning(
            "native slice %s of %s on cell %s stopped at rank %s after %s hosts: %s",
            action,
            asset,
            cell_id,
            rank,
            len(answers),
            reason,
        )
        return _SliceStageFanout(len(self._workers), tuple(answers), reason)

    @staticmethod
    def _act(
        worker: NativeRemoteExecutor, action: _StageAction, cell_id: str, asset: str, *, max_bytes: int
    ) -> AssetStageResult:
        if action == "evict":
            return worker.evict(cell_id, asset)
        if action in {"measure", "stage"}:
            return tp.cast(AssetStageResult, getattr(worker, action)(cell_id, asset, max_bytes=max_bytes))
        raise ValueError(f"unsupported native slice staging action {action!r}")

    def _fence_moved(self) -> str:
        if self._fence is None:
            return ""
        try:
            current = self._fence()
        except Exception as exc:
            return f"the cell's generation could not be re-read: {type(exc).__name__}: {exc}"
        return (
            f"the cell moved to generation {current} while generation {self._generation} was acting"
            if current != self._generation
            else ""
        )

    @staticmethod
    def _check_verdicts(
        f: _SliceStageFanout, refused_fn: tp.Callable[[int], str], inconclusive_fn: tp.Callable[[int], str]
    ) -> AssetStageResult | None:
        if not f.complete:
            return f.unreached()
        for verdict, fn in ((AssetStageVerdict.REFUSED, refused_fn), (AssetStageVerdict.INCONCLUSIVE, inconclusive_fn)):
            if matched := f.matching(verdict):
                return AssetStageResult(verdict, detail=f"{fn(len(matched))}: {_stage_summary(matched)}")
        return None

    def _reduce_measure(self, f: _SliceStageFanout) -> AssetStageResult:
        if err := self._check_verdicts(
            f,
            lambda n: f"{n} of {f.hosts} hosts will never hold this asset, so this cell cannot",
            lambda n: f"{n} of {f.hosts} hosts could not say what this asset would cost",
        ):
            return err
        sizes = [a.result.size_bytes for a in f.answers]
        largest = max(sizes)
        detail = f"every one of {f.hosts} hosts can be asked; the largest declares {largest} bytes"
        if not _sole_value(sizes)[0]:
            detail = f"{detail}; hosts declare {_stage_summary(f.answers, lambda r: f'{r.size_bytes} bytes')}"
        return AssetStageResult(AssetStageVerdict.OK, size_bytes=largest, detail=detail)

    def _reduce_stage(self, f: _SliceStageFanout) -> AssetStageResult:
        if err := self._check_verdicts(
            f,
            lambda n: f"{n} of {f.hosts} hosts refused this asset, so this cell will never hold it",
            lambda n: f"{f.hosts - n} of {f.hosts} hosts staged this asset, so the cell does not hold it",
        ):
            return err
        agreed_size, size = _sole_value([a.result.size_bytes for a in f.answers])
        if not agreed_size:
            s = _stage_summary(f.answers, lambda r: f"{r.size_bytes} bytes")
            msg = (
                f"this cell's hosts hold different numbers of bytes under one asset name, so they are not one asset: {s}"
            )
            return AssetStageResult(AssetStageVerdict.REFUSED, detail=msg)
        digests = [a.result.digest for a in f.answers]

        def render_digest(result: AssetStageResult) -> str:
            return result.digest or "no digest"

        if any(d is None for d in digests) and any(d is not None for d in digests):
            s = _stage_summary(f.answers, render_digest)
            msg = f"some of this cell's hosts proved no digest, so its copies cannot be shown to match: {s}"
            return AssetStageResult(AssetStageVerdict.INCONCLUSIVE, detail=msg)
        agreed_digest, digest = _sole_value(digests)
        if not agreed_digest:
            s = _stage_summary(f.answers, render_digest)
            msg = f"this cell's hosts hold different bytes under one asset name, so they are not one asset: {s}"
            return AssetStageResult(AssetStageVerdict.REFUSED, detail=msg)
        _, path = _sole_value([a.result.path for a in f.answers])
        return AssetStageResult(
            AssetStageVerdict.OK,
            size_bytes=tp.cast(int, size),
            digest=tp.cast("str | None", digest),
            detail=f"staged on every one of {f.hosts} hosts in this cell",
            path=tp.cast("str | None", path),
        )

    def _reduce_evict(self, f: _SliceStageFanout) -> AssetStageResult:
        proven = f.matching(AssetStageVerdict.OK)
        if f.complete and len(proven) == f.hosts:
            return AssetStageResult(
                AssetStageVerdict.OK,
                size_bytes=sum(a.result.size_bytes for a in proven),
                detail=f"removed from every one of {f.hosts} hosts in this cell",
            )
        if not f.complete:
            return f.unreached()
        remaining = tuple(a for a in f.answers if a.result.verdict is not AssetStageVerdict.OK)
        return AssetStageResult(
            AssetStageVerdict.INCONCLUSIVE,
            detail=(
                f"{len(proven)} of {f.hosts} hosts confirmed removal, "
                f"so this asset may still be on the cell: {_stage_summary(remaining)}"
            ),
        )


@tp.runtime_checkable
class MultiHostStageCapableDriver(tp.Protocol):
    def asset_stage_driver(self, *, generation: int, fence: StageFence | None = None) -> AssetStageDriver: ...


class NativeSliceExecutor(_nf._NativeFanoutBase):
    """Fan one fenced workload out to every host in an atomic TPU slice group."""

    _log_page_parallel = True
    _subject = "native slice"

    def __init__(
        self,
        endpoints: tp.Sequence[str],
        *,
        secret: str,
        clients: tp.Sequence[httpx.Client] | None = None,
        jax_cluster_detection: JaxClusterDetectionMode = JaxClusterDetectionMode.EXPLICIT,
        initialization: GangInitializationPolicy = DEFAULT_GANG_INITIALIZATION,
        mtls: MutualTlsFiles | None = None,
    ) -> None:
        normalized = tuple(ep.rstrip("/") for ep in endpoints)
        if not normalized or any(not ep or ep != ep.strip() for ep in normalized):
            raise ValueError("native slice execution requires non-empty worker endpoints")
        if not isinstance(jax_cluster_detection, JaxClusterDetectionMode):
            raise TypeError("native slice JAX cluster detection must be a JaxClusterDetectionMode")
        if not isinstance(initialization, GangInitializationPolicy):
            raise TypeError("native slice initialization must be a GangInitializationPolicy")
        _, self._coordinator_address = _nf._validate_fanout_endpoints(
            normalized,
            clients,
            mtls,
            label="native slice",
            unique_error="native slice execution worker endpoints must be unique",
            ssl_context_fn=client_ssl_context,
        )
        self.endpoints = normalized
        self.jax_cluster_detection = jax_cluster_detection
        self.initialization = initialization
        self._workers = tuple(
            NativeRemoteExecutor(ep, secret=secret, client=c, **({"mtls": mtls} if mtls is not None else {}))
            for ep, c in zip(normalized, clients or (None,) * len(normalized), strict=True)
        )

    def _all_executors(self) -> tp.Iterable[NativeRemoteExecutor]:
        return self._workers

    def _ranked_executors(self, remote_id: str) -> list[tuple[int, NativeRemoteExecutor]]:
        return self._targets(remote_id)

    def _log_targets(self, remote_id: str) -> list[tuple[str, NativeRemoteExecutor]]:
        return [(f"rank {r} {self.endpoints[r]}", w) for r, w in self._targets(remote_id)]

    def _process_status_targets(self, remote_id: str) -> list[tuple[int, str, str | None, NativeRemoteExecutor]]:
        return [(r, self.endpoints[r], None, w) for r, w in self._targets(remote_id)]

    def worker_builds(self) -> list[dict[str, object]]:
        return [
            {"rank": r, "endpoint": ep, "build": None if (b := w.build()) is None else b.model_dump(mode="json")}
            for r, (ep, w) in enumerate(zip(self.endpoints, self._workers, strict=True))
        ]

    def asset_stage_driver(self, *, generation: int, fence: StageFence | None = None) -> NativeSliceStageDriver:
        return NativeSliceStageDriver(self._workers, self.endpoints, generation=generation, fence=fence)

    def _targets(self, remote_id: str) -> list[tuple[int, NativeRemoteExecutor]]:
        if (host := chip_host_of(remote_id)) is None:
            return list(enumerate(self._workers))
        if host >= len(self._workers):
            raise ValueError(f"chip share names host {host}, but this slice has {len(self._workers)} hosts")
        return [(host, self._workers[host])]

    def _ranked_spec(self, spec: tp.Mapping[str, JsonValue], rank: int) -> JsonObject:
        extra = {
            "EYVAN_JAX_CLUSTER_DETECTION": self.jax_cluster_detection.value,
            "JAX_COORDINATOR_PORT": str(_COORDINATOR_PORT),
            **(
                {
                    "JAX_COORDINATOR_ADDRESS": self._coordinator_address,
                    "JAX_PROCESS_COUNT": str(len(self._workers)),
                    "JAX_PROCESS_ID": str(rank),
                    "JAX_PROCESS_INDEX": str(rank),
                }
                if self.jax_cluster_detection is JaxClusterDetectionMode.EXPLICIT
                else {}
            ),
        }
        return _nf._prepare_ranked_spec(
            spec,
            rank=rank,
            count=len(self._workers),
            initialization=self.initialization,
            label="native slice",
            extra_env=extra,
        )

    def submit(self, spec: tp.Mapping[str, JsonValue], context: MutationContext) -> str:
        expected_id = _nf._extract_submission_id(spec, label="native slice", fallback=context.idempotency_key)
        chip_host = chip_host_of(expected_id)
        return self._submit_fanout(
            (
                (
                    f"rank {r} ({w.endpoint})",
                    w,
                    context,
                    lambda w=w, r=r: w.submit(
                        dict(spec) if chip_host is not None else self._ranked_spec(spec, r), context
                    ),
                )
                for r, w in self._targets(expected_id)
            ),
            expected_id=expected_id,
            logger=logger,
        )

    def status(self, remote_id: str) -> NativeSliceWorkloadResult:
        def observe(rank: int, worker: NativeRemoteExecutor) -> _SliceWorkerObservation:
            ep = self.endpoints[rank]
            return _SliceWorkerObservation(rank, ep, _nf._observe_worker(worker, remote_id, ep))

        workers = (
            [observe(r, w) for r, w in self._targets(remote_id)]
            if chip_host_of(remote_id) is not None
            else _nf._each_host(self._workers, observe, concurrency_limit=_EXEC_CONCURRENCY_LIMIT)
        )
        return tp.cast(NativeSliceWorkloadResult, self._status_result(remote_id, workers, self._targets(remote_id)))

    def notify_reclaim(
        self, remote_id: str, *, notice: tp.Mapping[str, JsonValue], grace_s: int, context: MutationContext
    ) -> None:
        self._notify_reclaim_fanout(((w, context) for _, w in self._targets(remote_id)), remote_id, notice, grace_s)

    def stop(self, remote_id: str, context: MutationContext) -> None:
        self._mutate_fanout("stop", ((w, context) for _, w in self._targets(remote_id)), remote_id)

    def retire(self, remote_id: str, context: MutationContext) -> None:
        self._mutate_fanout("retire", ((w, context) for _, w in self._targets(remote_id)), remote_id)

    def checkpoint(self, remote_id: str, *, hook: str, output_uri: str | None, context: MutationContext) -> str:
        if (host := chip_host_of(remote_id)) is not None:
            # Workers use the mutation key as the hook's job ID. Keep the route
            # on that ID even after a restart, without growing a full-length key.
            if not context.idempotency_key.strip():
                raise ValueError("native slice checkpoint requires a non-empty idempotency key")
            key = hashlib.sha256(context.idempotency_key.encode()).hexdigest()
            context = replace(context, idempotency_key=chip_submission_id(f"checkpoint-{key}", host))
        return self._checkpoint_fanout(
            (
                (
                    f"rank {r} ({w.endpoint})",
                    w,
                    context,
                    lambda w=w: w.checkpoint(remote_id, hook=hook, output_uri=output_uri, context=context),
                )
                for r, w in self._targets(remote_id)
            ),
            hook=hook,
            expected_id=context.idempotency_key,
            logger=logger,
        )

    def exec_in_workload_rank(
        self, remote_id: str, command: tp.Sequence[str], *, timeout_s: float, runtime_rank: int
    ) -> JsonObject:
        return self.exec_in_workload(remote_id, command, timeout_s=timeout_s, runtime_rank=runtime_rank)

    def exec_in_workload(
        self, remote_id: str, command: tp.Sequence[str], *, timeout_s: float = 30.0, runtime_rank: int | None = None
    ) -> JsonObject:
        if runtime_rank is not None and (not is_strict_int(runtime_rank) or not 0 <= runtime_rank < len(self._workers)):
            raise ValueError("runtime rank does not belong to this slice")
        workers = [
            (r, ep, w)
            for r, (ep, w) in enumerate(zip(self.endpoints, self._workers, strict=True))
            if runtime_rank is None or r == runtime_rank
        ]
        return self._exec_result(remote_id, workers, command, timeout_s=timeout_s)


__all__ = ("MultiHostStageCapableDriver", "NativeSliceExecutor", "NativeSliceStageDriver", "StageFence")
