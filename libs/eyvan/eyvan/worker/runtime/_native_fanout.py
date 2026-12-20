# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared multi-host fanout, aggregation, rollback, and log-merging helpers for native slices and gangs."""

from __future__ import annotations

import concurrent.futures
import copy
import logging
import sys
import threading
import typing as tp
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import replace
from time import monotonic
from urllib.parse import urlparse

import httpx
from pydantic import ValidationError

from eyvan._internal.json_types import JsonObject, JsonValue
from eyvan.capacity.drivers.base import (
    ExecutionWorkloadObservation,
    ExecutionWorkloadStatus,
    MutationContext,
    rollback_context,
)
from eyvan.identity.mtls import MutualTlsFiles
from eyvan.worker.device_metrics import DeviceSample, DeviceScope
from eyvan.worker.device_probe import DeviceProbeRequest, matching_samples, restrict_device_scopes
from eyvan.worker.distributed_environment import (
    DEFAULT_NATIVE_COORDINATOR_PORT,
    rank_checkpoint_uri,
    without_gpu_topology_overrides,
)
from eyvan.worker.runtime._multihost_site import (
    CROSS_REGION_TRANSFER_BANNED_EXIT_CODE,
    CROSS_REGION_TRANSFER_BANNED_MARKER,
    CROSS_REGION_TRANSFER_BANNED_REASON,
    GangInitializationPolicy,
    cross_region_ban_failure_reason,
    extract_cross_region_ban_marker,
    gang_formation_failure_reason,
    gang_initialization_outcome,
)
from eyvan.worker.runtime._runtime_common import (
    HTTP_ERRORS,
    HTTP_STATUS_ERRORS,
    HTTP_TRANSPORT_ERRORS,
    MULTIHOST_SITE_PATH,
    strip_topology_keep_cross_region,
)
from eyvan.worker.runtime.log_records import (
    CURSOR_KIND_WORKLOAD_LOG,
    CURSOR_MODE_LIVE,
    CursorContext,
    CursorFresh,
    CursorResume,
    LogPage,
    decode_log_cursor,
    join_log_cursor,
    merge_pages,
)
from eyvan.worker.runtime.native_remote import _EXEC_HTTP_TIMEOUT_MARGIN_S, NativeRemoteExecutor

_RETIRE_SUMMARY_LIMIT = 4
_EXEC_CONCURRENCY_LIMIT = 16
_RESUME_CHECKPOINT_ENV = "EYVAN_RESUME_CHECKPOINT_URI"
_LOST_STATUSES = frozenset((ExecutionWorkloadStatus.LOST, ExecutionWorkloadStatus.NOT_FOUND))
_RUNNING_STATUSES = frozenset(
    (
        ExecutionWorkloadStatus.PENDING,
        ExecutionWorkloadStatus.SUBMITTED,
        ExecutionWorkloadStatus.RUNNING,
        ExecutionWorkloadStatus.STOPPING,
        ExecutionWorkloadStatus.CHECKPOINTING,
    )
)
_MutationAction: tp.TypeAlias = tp.Literal["stop", "retire"]
_T = tp.TypeVar("_T")


class WorkerObservationLike(tp.Protocol):
    @property
    def rank(self) -> int: ...
    @property
    def observation(self) -> ExecutionWorkloadObservation: ...
    def as_result(self) -> tp.Mapping[str, tp.Any]: ...


def _observe_worker(worker: NativeRemoteExecutor, remote_id: str, endpoint: str) -> ExecutionWorkloadObservation:
    """Query one worker's status, mapping transport/validation failures to ``INDETERMINATE``."""
    indet = ExecutionWorkloadStatus.INDETERMINATE
    try:
        obs = worker.status(remote_id)
    except HTTP_TRANSPORT_ERRORS as exc:
        return ExecutionWorkloadObservation(
            remote_id, indet, f"native worker {endpoint} is unreachable: {type(exc).__name__}: {exc}"
        )
    except (*HTTP_STATUS_ERRORS, RuntimeError, ValueError) as exc:
        detail = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, ValidationError):
            for err in exc.errors():
                if (
                    isinstance(inp := err.get("input"), dict)
                    and isinstance(msg := inp.get("message"), str)
                    and msg.strip()
                ):
                    detail = msg
                    break
        return ExecutionWorkloadObservation(
            remote_id, indet, f"native worker {endpoint} returned an invalid observation: {detail}"
        )
    if obs.remote_id != remote_id:
        return ExecutionWorkloadObservation(
            remote_id, indet, f"native worker {endpoint} returned a mismatched remote_id"
        )
    if obs.status is indet and not obs.message:
        return ExecutionWorkloadObservation(
            remote_id, indet, f"native worker {endpoint} reported an indeterminate status without a reason"
        )
    return obs


def _aggregate_status(workers: tp.Sequence[WorkerObservationLike], *, subject: str) -> ExecutionWorkloadStatus:
    states = tuple(w.observation.status for w in workers)
    if not states:
        raise RuntimeError(f"{subject} has no workers to observe")
    st = ExecutionWorkloadStatus
    for uniform in (st.SUCCEEDED, st.NOT_FOUND, st.STOPPED):
        if all(s is uniform for s in states):
            return uniform
    if any(s is st.FAILED for s in states):
        return st.FAILED
    if any(s is st.INDETERMINATE for s in states):
        return st.INDETERMINATE
    if any(s in _RUNNING_STATUSES for s in states) and all(s in _RUNNING_STATUSES | {st.SUCCEEDED} for s in states):
        return st.RUNNING
    if any(s in _LOST_STATUSES | {st.STOPPED, st.SUCCEEDED} for s in states):
        return st.LOST
    if any(s in _RUNNING_STATUSES for s in states):
        return st.RUNNING
    raise RuntimeError(f"{subject} has no aggregate rule for worker states {states!r}")


def _aggregate_workload_status(
    remote_id: str,
    workers: tp.Sequence[WorkerObservationLike],
    targets: tp.Sequence[tuple[int, NativeRemoteExecutor]],
    initialization: GangInitializationPolicy,
    *,
    subject: str,
) -> tuple[ExecutionWorkloadStatus, str]:
    status = _aggregate_status(workers, subject=subject)
    message = "; ".join(
        f"rank {w.rank}={w.observation.status.value}" + (f": {w.observation.message}" if w.observation.message else "")
        for w in workers
    )
    if status is ExecutionWorkloadStatus.FAILED and (
        reason := _terminal_failure_reason(remote_id, workers, targets, initialization)
    ):
        message = f"{reason} {message}"
    return status, message


def _validate_fanout_endpoints(
    endpoints: tuple[str, ...],
    clients: tp.Sequence[httpx.Client | None] | None,
    mtls: MutualTlsFiles | None,
    *,
    label: str,
    unique_error: str,
    ssl_context_fn: tp.Callable[[MutualTlsFiles], tp.Any],
) -> tuple[str, str]:
    if len(endpoints) != len(set(endpoints)):
        raise ValueError(unique_error)
    if clients is not None and len(clients) != len(endpoints):
        raise ValueError(f"{label} clients must match the number of worker endpoints")
    coordinator = urlparse(endpoints[0])
    if coordinator.scheme not in {"http", "https"} or not coordinator.hostname:
        raise ValueError(f"{label} coordinator endpoint must be an HTTP URL with a host")
    if mtls is not None:
        owned = (
            endpoints if clients is None else tuple(ep for ep, c in zip(endpoints, clients, strict=True) if c is None)
        )
        if owned:
            if any(urlparse(ep).scheme != "https" for ep in owned):
                raise ValueError("mutual TLS requires HTTPS native-worker endpoints")
            ssl_context_fn(mtls)
    return coordinator.hostname, f"{coordinator.hostname}:{DEFAULT_NATIVE_COORDINATOR_PORT}"


def _extract_submission_id(spec: tp.Mapping[str, JsonValue], *, label: str, fallback: str | None = None) -> str:
    raw = spec.get("submission_id")
    if raw is None and fallback is not None:
        return fallback
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    raise ValueError(f"{label} submission requires a non-empty submission ID")


def _each_host(
    workers: tp.Sequence[NativeRemoteExecutor],
    read: tp.Callable[[int, NativeRemoteExecutor], _T],
    *,
    concurrency_limit: int = _EXEC_CONCURRENCY_LIMIT,
) -> list[_T]:
    if len(workers) <= 1:
        return [read(rank, worker) for rank, worker in enumerate(workers)]
    with ThreadPoolExecutor(max_workers=min(len(workers), concurrency_limit), thread_name_prefix="eyvan-read") as pool:
        return [f.result() for f in [pool.submit(copy_context().run, read, r, w) for r, w in enumerate(workers)]]


def _exec_fanout(
    workers: tp.Sequence[tuple[int, str, NativeRemoteExecutor]],
    remote_id: str,
    command: tp.Sequence[str],
    *,
    timeout_s: float,
    concurrency_limit: int = _EXEC_CONCURRENCY_LIMIT,
) -> list[JsonValue]:
    cancelled = threading.Event()

    def _now() -> float:
        mod = sys.modules.get("eyvan.worker.runtime.native_slice")
        return fn() if callable(fn := getattr(mod, "monotonic", None)) else monotonic()

    deadline = _now() + timeout_s

    def run(rank: int, endpoint: str, worker: NativeRemoteExecutor, *, single: bool = False) -> JsonObject:
        remaining = timeout_s if single else deadline - _now()
        if cancelled.is_set() or remaining <= 0:
            result: JsonValue = {"observed": False, "detail": "exec deadline expired or dispatch cancelled"}
        else:
            try:
                result = worker.exec_in_workload(remote_id, list(command), timeout_s=remaining)
                if not single and _now() > deadline + _EXEC_HTTP_TIMEOUT_MARGIN_S:
                    result = {"observed": False, "detail": "exec response arrived after the shared deadline"}
            except HTTP_TRANSPORT_ERRORS as exc:
                result = {"observed": False, "detail": f"native worker is unreachable: {type(exc).__name__}: {exc}"}
            except (*HTTP_STATUS_ERRORS, RuntimeError, ValueError) as exc:
                result = {"observed": False, "detail": f"exec failed: {type(exc).__name__}: {exc}"}
            except BaseException:
                cancelled.set()
                raise
        return {"rank": rank, "endpoint": endpoint, "result": result}

    if len(workers) == 1:
        return [run(*workers[0], single=True)]
    results: list[JsonValue] = [None] * len(workers)
    pool = ThreadPoolExecutor(max_workers=min(len(workers), concurrency_limit), thread_name_prefix="eyvan-exec")
    try:
        futures = {pool.submit(copy_context().run, run, *w): i for i, w in enumerate(workers)}
        for future in concurrent.futures.as_completed(futures):
            results[futures[future]] = future.result()
    except BaseException:
        cancelled.set()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return results


def _prepare_ranked_spec(
    spec: tp.Mapping[str, JsonValue],
    *,
    rank: int,
    count: int,
    initialization: GangInitializationPolicy,
    label: str,
    member_cell_id: str | None = None,
    cell_rank: int | None = None,
    strip_gpu: bool = False,
    extra_env: tp.Mapping[str, str] | None = None,
) -> JsonObject:
    payload: JsonObject = copy.deepcopy(dict(spec))
    restrict_device_scopes(payload, cell_id=member_cell_id, rank=rank if cell_rank is None else cell_rank)
    raw_member_regions = payload.pop("member_regions", None) if member_cell_id is not None else None
    if (raw_env := payload.get("environment")) is not None and not isinstance(raw_env, dict):
        raise ValueError(f"{label} workload environment must be a mapping")
    if any(not isinstance(v, str) for v in (raw_env or {}).values()):
        raise ValueError(f"{label} workload environment must be a string mapping")
    cleaned = strip_topology_keep_cross_region(tp.cast(dict[str, str], raw_env or {}))
    if (
        member_cell_id is not None
        and isinstance(raw_member_regions, dict)
        and isinstance(region := raw_member_regions.get(member_cell_id), str)
        and (norm := region.strip())
        and norm.lower() != "local"
    ):
        cleaned["EYVAN_HOST_REGION"] = norm
    if strip_gpu:
        cleaned = without_gpu_topology_overrides(cleaned)
    if resume_uri := cleaned.get(_RESUME_CHECKPOINT_ENV, ""):
        cleaned[_RESUME_CHECKPOINT_ENV] = rank_checkpoint_uri(resume_uri, rank)
    py_path = cleaned.get("PYTHONPATH", "")
    cleaned["PYTHONPATH"] = f"{MULTIHOST_SITE_PATH}:{py_path}" if py_path else MULTIHOST_SITE_PATH
    count_s = str(count)
    rank_s = str(rank)
    cleaned.update(
        EYVAN_DISTRIBUTED_PROCESS_COUNT=count_s,
        EYVAN_DISTRIBUTED_PROCESS_ID=rank_s,
        EYVAN_JAX_MULTIHOST="1",
        EYVAN_REPLICA_COUNT=count_s,
        EYVAN_REPLICA_INDEX=rank_s,
        **initialization.environment(),
        **(extra_env or {}),
    )
    payload["environment"] = tp.cast(JsonObject, cleaned)
    return payload


def _transactional_fanout(
    targets: tp.Iterable[tuple[str, NativeRemoteExecutor, MutationContext, tp.Callable[[], str]]],
    *,
    expected_id: str,
    worker_label: str,
    id_kind: str,
    subject: str,
    cleanup_label: str,
    logger: logging.Logger,
) -> str:
    attempted: list[tuple[str, NativeRemoteExecutor, MutationContext, set[str]]] = []
    try:
        for label, worker, ctx, launch in targets:
            ids = {expected_id}
            attempted.append((label, worker, ctx, ids))
            launched = launch()
            ids.add(launched)
            if launched != expected_id:
                raise RuntimeError(
                    f"{worker_label} returned unexpected {id_kind} {launched!r}; expected {expected_id!r}"
                )
        return expected_id
    except BaseException as exc:
        failures: list[str] = []
        for label, worker, ctx, remote_ids in reversed(attempted):
            for rid in sorted(remote_ids):
                try:
                    worker.retire(rid, rollback_context(ctx))
                except Exception as r_exc:
                    failures.append(f"{label}: {type(r_exc).__name__}")
        if failures:
            summary = "; ".join(failures[:_RETIRE_SUMMARY_LIMIT])
            if (rem := len(failures) - _RETIRE_SUMMARY_LIMIT) > 0:
                summary = f"{summary}; +{rem} more"
            detail = f"{cleanup_label} could not retire {summary}"
            logger.warning("%s failed and %s", subject, detail)
            exc.args = (
                (f"{exc.args[0]}; {detail}", *exc.args[1:])
                if exc.args and isinstance(exc.args[0], str)
                else (*exc.args, detail)
            )
        raise


def _fanout_call(
    targets: tp.Iterable[tuple[NativeRemoteExecutor, MutationContext]],
    invoke: tp.Callable[[NativeRemoteExecutor, MutationContext], None],
) -> None:
    first_error: BaseException | None = None
    for worker, ctx in targets:
        try:
            invoke(worker, ctx)
        except BaseException as exc:
            first_error = first_error or exc
    if first_error is not None:
        raise first_error


def _terminal_failure_reason(
    remote_id: str,
    workers: tp.Sequence[WorkerObservationLike],
    targets: tp.Sequence[tuple[int, NativeRemoteExecutor]],
    initialization: GangInitializationPolicy,
) -> str | None:
    banned_ranks = [
        w.rank
        for w in workers
        if CROSS_REGION_TRANSFER_BANNED_MARKER in w.observation.message
        or CROSS_REGION_TRANSFER_BANNED_REASON in w.observation.message.lower()
    ]
    deadline_ranks: list[int] = []
    error_ranks: list[int] = []
    for rank, worker in targets:
        try:
            detail = worker.process_status(remote_id)
        except (*HTTP_ERRORS, RuntimeError, ValueError):
            continue
        if detail.get("observed") is not True:
            continue
        raw_exit = (
            detail["exec_main_status"]
            if "exec_main_status" in detail and detail["exec_main_status"] is not None
            else detail.get("exit_code")
        )
        exit_status = raw_exit if isinstance(raw_exit, int) and not isinstance(raw_exit, bool) else None
        if exit_status == CROSS_REGION_TRANSFER_BANNED_EXIT_CODE:
            banned_ranks.append(rank)
        elif initialization.fatal and (outcome := gang_initialization_outcome(exit_status)):
            (deadline_ranks if outcome == "deadline" else error_ranks).append(rank)
    if banned_ranks:
        obs_by_rank = {w.rank: w for w in workers}
        worker_by_rank = dict(targets)
        unique_banned = sorted(set(banned_ranks))
        marker_detail = next(
            (
                f
                for r in unique_banned
                if (o := obs_by_rank.get(r)) and (f := extract_cross_region_ban_marker(o.observation.message))
            ),
            None,
        )
        for r in unique_banned:
            if marker_detail is not None:
                break
            if (w := worker_by_rank.get(r)) is not None:
                try:
                    marker_detail = extract_cross_region_ban_marker(w.logs(remote_id))
                except (*HTTP_ERRORS, RuntimeError, ValueError):
                    pass
        return cross_region_ban_failure_reason(banned_ranks=banned_ranks, marker_detail=marker_detail)
    if not initialization.fatal or not (deadline_ranks or error_ranks):
        return None
    return gang_formation_failure_reason(
        deadline_s=initialization.initialization_timeout_s, deadline_ranks=deadline_ranks, error_ranks=error_ranks
    )


class _NativeFanoutBase:
    """Shared read, mutation, log, introspection, and teardown fanout for slices and gangs."""

    _log_page_parallel: tp.ClassVar[bool] = False
    _subject: tp.ClassVar[str] = "native fanout"
    initialization: GangInitializationPolicy

    def _all_executors(self) -> tp.Iterable[NativeRemoteExecutor]:
        raise NotImplementedError

    def _ranked_executors(self, remote_id: str) -> list[tuple[int, NativeRemoteExecutor]]:
        raise NotImplementedError

    def device_metrics(self, remote_id: str, scopes: list[DeviceScope], *, fencing_token: str) -> list[DeviceSample]:
        """Use cell-local ranks only; a gang's global ranks do not name hosts in a cell."""
        from eyvan.worker.runtime.native_slice import NativeSliceExecutor

        if not isinstance(self, NativeSliceExecutor):
            return []
        request = DeviceProbeRequest.for_target(remote_id, scopes)
        batches: dict[int, list[DeviceScope]] = {}
        for scope in request.scopes:
            batches.setdefault(int(scope.host_id.removeprefix("rank:")), []).append(scope)
        targets = [(rank, worker) for rank, worker in self._ranked_executors(remote_id) if rank in batches]

        def read(index: int, worker: NativeRemoteExecutor) -> list[DeviceSample]:
            rank = targets[index][0]
            batch = batches[rank]
            try:
                samples = worker.device_metrics(remote_id, batch, rank=rank, fencing_token=fencing_token)
                return matching_samples(batch, samples)
            except (*HTTP_ERRORS, RuntimeError, ValueError):
                return []

        replies = _each_host([worker for _, worker in targets], read)
        return matching_samples(request.scopes, [sample for reply in replies for sample in reply])

    def _log_targets(self, remote_id: str) -> list[tuple[str, NativeRemoteExecutor]]:
        raise NotImplementedError

    def _process_status_targets(self, remote_id: str) -> list[tuple[int, str, str | None, NativeRemoteExecutor]]:
        raise NotImplementedError

    def _submit_fanout(
        self,
        targets: tp.Iterable[tuple[str, NativeRemoteExecutor, MutationContext, tp.Callable[[], str]]],
        *,
        expected_id: str,
        logger: logging.Logger,
    ) -> str:
        return _transactional_fanout(
            targets,
            expected_id=expected_id,
            worker_label=f"{self._subject} worker",
            id_kind="remote ID",
            subject=f"{self._subject} submission",
            cleanup_label="partial-launch cleanup",
            logger=logger,
        )

    def _checkpoint_fanout(
        self,
        targets: tp.Iterable[tuple[str, NativeRemoteExecutor, MutationContext, tp.Callable[[], str]]],
        *,
        hook: str,
        expected_id: str,
        logger: logging.Logger,
    ) -> str:
        if not isinstance(hook, str) or not hook.strip():
            raise ValueError(f"{self._subject} checkpoint hook must be non-empty")
        return _transactional_fanout(
            targets,
            expected_id=expected_id,
            worker_label=f"{self._subject} worker",
            id_kind="checkpoint ID",
            subject=f"{self._subject} checkpoint",
            cleanup_label="partial checkpoint cleanup",
            logger=logger,
        )

    def _status_result(
        self,
        remote_id: str,
        workers: tp.Sequence[WorkerObservationLike],
        targets: tp.Sequence[tuple[int, NativeRemoteExecutor]],
    ) -> dict[str, tp.Any]:
        status, message = _aggregate_workload_status(
            remote_id, workers, targets, self.initialization, subject=self._subject
        )
        return {
            "remote_id": remote_id,
            "status": status,
            "message": message,
            "workers": [w.as_result() for w in workers],
        }

    def _notify_reclaim_fanout(
        self,
        targets: tp.Iterable[tuple[NativeRemoteExecutor, MutationContext]],
        remote_id: str,
        notice: tp.Mapping[str, JsonValue],
        grace_s: int,
    ) -> None:
        _fanout_call(targets, lambda w, c: w.notify_reclaim(remote_id, notice=notice, grace_s=grace_s, context=c))

    def _mutate_fanout(
        self,
        action: _MutationAction,
        targets: tp.Iterable[tuple[NativeRemoteExecutor, MutationContext]],
        remote_id: str,
    ) -> None:
        if action not in {"stop", "retire"}:
            raise ValueError(f"unsupported {self._subject} mutation action {action!r}")
        _fanout_call(
            targets, (lambda w, c: w.stop(remote_id, c)) if action == "stop" else (lambda w, c: w.retire(remote_id, c))
        )

    def _exec_result(
        self,
        remote_id: str,
        workers: tp.Sequence[tuple[int, str, NativeRemoteExecutor]],
        command: tp.Sequence[str],
        *,
        timeout_s: float,
    ) -> JsonObject:
        return {
            "remote_id": remote_id,
            "ranks": _exec_fanout(
                workers, remote_id, command, timeout_s=timeout_s, concurrency_limit=_EXEC_CONCURRENCY_LIMIT
            ),
        }

    def health(self) -> bool:
        return all(w.health() for w in self._all_executors())

    def read_checkpoint_uri(self, remote_id: str) -> str | None:
        for _, worker in self._ranked_executors(remote_id):
            try:
                uri = worker.read_checkpoint_uri(remote_id)
            except (*HTTP_ERRORS, RuntimeError, ValueError):
                continue
            if isinstance(uri, str) and uri.strip():
                return uri.strip()
        return None

    def logs(self, remote_id: str) -> str:
        sections: list[str] = []
        for banner, worker in self._log_targets(remote_id):
            try:
                body = worker.logs(remote_id)
            except HTTP_TRANSPORT_ERRORS as exc:
                body = f"native worker is unreachable: {type(exc).__name__}: {exc}"
            except (*HTTP_STATUS_ERRORS, RuntimeError, ValueError) as exc:
                body = f"native worker log retrieval failed: {type(exc).__name__}: {exc}"
            sections.append(f"===== {banner} =====\n{body}")
        return "\n".join(sections)

    def log_page(self, remote_id: str, *, after: str = "", limit: int = 200) -> LogPage:
        targets = self._ranked_executors(remote_id)
        target_ranks = tuple(rank for rank, _ in targets)
        outcome = decode_log_cursor(
            after, expected=CursorContext(kind=CURSOR_KIND_WORKLOAD_LOG, mode=CURSOR_MODE_LIVE, ranks=target_ranks)
        )
        if not isinstance(outcome, (CursorFresh, CursorResume)):
            return LogPage(unavailable=True, detail=f"{outcome.reason}: {outcome.detail}", truncated_ranks=target_ranks)
        attempt = outcome.attempt if isinstance(outcome, CursorResume) else None
        cursors = outcome.cursors if isinstance(outcome, CursorResume) else {}

        def read(rank: int, worker: NativeRemoteExecutor) -> LogPage:
            try:
                return worker.log_page(remote_id, after=cursors.get(rank, ""), limit=limit)
            except (*HTTP_ERRORS, RuntimeError, ValueError) as exc:
                return LogPage(unavailable=True, detail=f"{type(exc).__name__}: {exc}")

        answers = (
            _each_host([w for _, w in targets], lambda i, w: read(targets[i][0], w))
            if self._log_page_parallel
            else [read(r, w) for r, w in targets]
        )
        pages: dict[int, LogPage] = {}
        next_cursors: dict[int, str] = {}
        for rank, page in zip(target_ranks, answers, strict=True):
            pages[rank] = LogPage(
                tuple(replace(r, rank=rank) for r in page.records),
                page.next_cursor,
                page.unavailable,
                page.detail,
                (rank,) if page.truncated_ranks else (),
            )
            if advanced := (cursors.get(rank, "") if page.unavailable else (page.next_cursor or cursors.get(rank, ""))):
                next_cursors[rank] = advanced
        merged = merge_pages(pages)
        return replace(merged, next_cursor=join_log_cursor(attempt or 0, next_cursors))

    def process_status(self, remote_id: str) -> JsonObject:
        ranks: list[JsonValue] = []
        for rank, endpoint, cell_id, worker in self._process_status_targets(remote_id):
            try:
                detail: JsonValue = worker.process_status(remote_id)
            except HTTP_TRANSPORT_ERRORS as exc:
                detail = {"observed": False, "detail": f"native worker is unreachable: {type(exc).__name__}: {exc}"}
            except (*HTTP_STATUS_ERRORS, RuntimeError, ValueError) as exc:
                detail = {"observed": False, "detail": f"process status failed: {type(exc).__name__}: {exc}"}
            ranks.append(
                {
                    "rank": rank,
                    "endpoint": endpoint,
                    "status": detail,
                    **({"cell_id": cell_id} if cell_id is not None else {}),
                }
            )
        return {"remote_id": remote_id, "ranks": ranks}

    def close(self) -> None:
        for w in self._all_executors():
            w.close()
