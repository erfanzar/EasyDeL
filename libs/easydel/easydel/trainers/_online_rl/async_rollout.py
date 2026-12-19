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
"""Bounded completion-order coordination for asynchronous policy rollouts."""

from __future__ import annotations

import concurrent.futures
import queue
import threading
import time
import types
import typing as tp
from dataclasses import dataclass, field

from .._shared.rollout_lifecycle import after_futures

SnapshotT = tp.TypeVar("SnapshotT")
PayloadT = tp.TypeVar("PayloadT")
ResultT = tp.TypeVar("ResultT")

_CLOSE_SENTINEL = object()


def _immutable_metadata(metadata: tp.Mapping[str, tp.Any] | None) -> tp.Mapping[str, tp.Any]:
    return types.MappingProxyType({} if metadata is None else dict(metadata))


@dataclass(frozen=True, slots=True)
class PolicySnapshot(tp.Generic[SnapshotT]):
    """Versioned, caller-owned policy state used by rollout workers."""

    version: int
    state: SnapshotT
    metadata: tp.Mapping[str, tp.Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        if self.version < 0:
            raise ValueError(f"snapshot version must be non-negative, got {self.version}")
        object.__setattr__(self, "metadata", _immutable_metadata(self.metadata))


def admission_is_feasible(deadlines: tp.Iterable[int], *, head_version: int, groups_per_update: int = 1) -> bool:
    """Return whether every outstanding rollout can still be consumed before its deadline."""
    if groups_per_update <= 0:
        raise ValueError(f"groups_per_update must be positive, got {groups_per_update}")
    for index, deadline in enumerate(sorted(int(v) for v in deadlines), start=1):
        if deadline < head_version or index > groups_per_update * (deadline - head_version + 1):
            return False
    return True


def min_admissible_version(
    outstanding_deadlines: tp.Iterable[int], *, head_version: int, max_staleness: int, groups_per_update: int = 1
) -> int:
    """Return the earliest policy version at which a freshly anchored rollout is admissible."""
    if max_staleness < 0:
        raise ValueError(f"max_staleness must be non-negative, got {max_staleness}")
    if groups_per_update <= 0:
        raise ValueError(f"groups_per_update must be positive, got {groups_per_update}")
    ordered = sorted(int(v) for v in outstanding_deadlines)
    version = int(head_version)
    while True:
        remaining = [v for v in ordered[groups_per_update * (version - head_version) :] if v >= version]
        if admission_is_feasible(
            [*remaining, version + max_staleness], head_version=version, groups_per_update=groups_per_update
        ):
            return version
        version += 1


@dataclass(frozen=True, slots=True)
class RolloutTicket:
    """Stable identity and version metadata for one submitted rollout."""

    submission_id: int
    policy_version: int
    submitted_at: float
    metadata: tp.Mapping[str, tp.Any] = field(default_factory=dict)
    deadline_version: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", _immutable_metadata(self.metadata))


@dataclass(frozen=True, slots=True)
class CompletedRollout(tp.Generic[ResultT]):
    """A successful rollout returned in completion order."""

    value: ResultT
    ticket: RolloutTicket
    snapshot_created_at: float
    snapshot_metadata: tp.Mapping[str, tp.Any]
    started_at: float
    completed_at: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "snapshot_metadata", _immutable_metadata(self.snapshot_metadata))

    @property
    def policy_version(self) -> int:
        return self.ticket.policy_version

    @property
    def queue_time(self) -> float:
        return max(0.0, self.started_at - self.ticket.submitted_at)

    @property
    def execution_time(self) -> float:
        return max(0.0, self.completed_at - self.started_at)

    def staleness(self, current_policy_version: int) -> int:
        return max(0, int(current_policy_version) - self.policy_version)


class AsyncRolloutError(RuntimeError):
    """Base error carrying the ticket for an unsuccessful rollout."""

    def __init__(self, message: str, ticket: RolloutTicket) -> None:
        super().__init__(message)
        self.ticket = ticket


class AsyncRolloutAdmissionDeferred(RuntimeError):
    """Raised when a submission would miss its staleness deadline."""

    def __init__(self, *, retry_at_version: int, deadline_version: int, head_version: int) -> None:
        super().__init__(
            f"rollout with deadline version {deadline_version} is infeasible at head version {head_version}; "
            f"retry from policy version {retry_at_version}"
        )
        self.retry_at_version = retry_at_version
        self.deadline_version = deadline_version
        self.head_version = head_version


class AsyncRolloutCancelled(AsyncRolloutError):
    """Raised when the next completion was cancelled before execution."""


class AsyncRolloutWorkerError(AsyncRolloutError):
    """Raised when a rollout worker fails."""

    def __init__(self, ticket: RolloutTicket, *, started_at: float, completed_at: float) -> None:
        super().__init__(f"rollout {ticket.submission_id} from policy version {ticket.policy_version} failed", ticket)
        self.started_at = started_at
        self.completed_at = completed_at


@dataclass(frozen=True, slots=True)
class _WorkerSuccess(tp.Generic[ResultT]):
    value: ResultT
    started_at: float
    completed_at: float


class _WorkerFailure(Exception):
    def __init__(self, exception: Exception, *, started_at: float, completed_at: float) -> None:
        super().__init__(str(exception))
        self.exception = exception
        self.started_at = started_at
        self.completed_at = completed_at


@dataclass(slots=True)
class _SubmissionRecord(tp.Generic[ResultT]):
    ticket: RolloutTicket
    snapshot_created_at: float
    snapshot_metadata: tp.Mapping[str, tp.Any]
    future: concurrent.futures.Future[_WorkerSuccess[ResultT]]
    settled: bool = False


class BoundedAsyncRolloutCoordinator(tp.Generic[SnapshotT, PayloadT, ResultT]):
    """Run bounded rollout work and consume it in completion order with optional deadline admission."""

    def __init__(
        self,
        worker: tp.Callable[[PolicySnapshot[SnapshotT], PayloadT], ResultT],
        *,
        max_workers: int = 1,
        max_outstanding: int | None = None,
        thread_name_prefix: str = "online-rl-rollout",
        max_staleness: int | None = None,
        groups_per_update: int = 1,
        head_version: int = 0,
    ) -> None:
        if max_workers <= 0:
            raise ValueError(f"max_workers must be positive, got {max_workers}")
        max_outstanding = max_workers if max_outstanding is None else max_outstanding
        if max_outstanding <= 0:
            raise ValueError(f"max_outstanding must be positive, got {max_outstanding}")
        if max_outstanding < max_workers:
            raise ValueError(f"max_outstanding ({max_outstanding}) cannot be smaller than max_workers ({max_workers})")
        if max_staleness is not None and max_staleness < 0:
            raise ValueError(f"max_staleness must be non-negative, got {max_staleness}")
        if groups_per_update <= 0:
            raise ValueError(f"groups_per_update must be positive, got {groups_per_update}")

        self._worker = worker
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix=thread_name_prefix
        )
        self._max_outstanding = max_outstanding
        self._capacity = threading.BoundedSemaphore(max_outstanding)
        self._completion_ids: queue.Queue[int | object] = queue.Queue()
        self._records: dict[int, _SubmissionRecord[ResultT]] = {}
        self._lock = threading.Lock()
        self._next_submission_id = 0
        self._waiters = 0
        self._closed = False
        self._closed_event = threading.Event()
        self._credits_in_use = 0
        self._max_staleness = max_staleness
        self._groups_per_update = int(groups_per_update)
        self._head_version = int(head_version)
        self._admission_deferred = 0

    @property
    def outstanding_count(self) -> int:
        with self._lock:
            return len(self._records)

    @property
    def credits_in_use(self) -> int:
        with self._lock:
            return self._credits_in_use

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    @property
    def head_version(self) -> int:
        with self._lock:
            return self._head_version

    @property
    def admission_deferred_count(self) -> int:
        with self._lock:
            return self._admission_deferred

    def advance_head(self, version: int) -> None:
        with self._lock:
            self._head_version = max(self._head_version, int(version))

    def _check_admission_locked(self, snapshot_version: int) -> int | None:
        if self._max_staleness is None:
            return None
        deadline, head = int(snapshot_version) + self._max_staleness, self._head_version
        outstanding = [
            r.ticket.deadline_version
            for r in self._records.values()
            if r.ticket.deadline_version is not None and r.ticket.deadline_version >= head
        ]
        if admission_is_feasible([*outstanding, deadline], head_version=head, groups_per_update=self._groups_per_update):
            return deadline
        self._admission_deferred += 1
        retry = min_admissible_version(
            outstanding, head_version=head, max_staleness=self._max_staleness, groups_per_update=self._groups_per_update
        )
        raise AsyncRolloutAdmissionDeferred(retry_at_version=retry, deadline_version=deadline, head_version=head)

    def _settle_locked(self, submission_id: int) -> _SubmissionRecord[ResultT] | None:
        record = self._records.pop(submission_id, None)
        if record is None or record.settled:
            return None
        record.settled = True
        self._credits_in_use -= 1
        self._capacity.release()
        return record

    def _on_future_done(self, submission_id: int) -> None:
        if self._closed_event.is_set():
            return
        with self._lock:
            if not self._closed and submission_id in self._records:
                self._completion_ids.put_nowait(submission_id)

    def submit(
        self,
        payload: PayloadT,
        *,
        snapshot: PolicySnapshot[SnapshotT],
        metadata: tp.Mapping[str, tp.Any] | None = None,
        timeout: float | None = None,
    ) -> RolloutTicket:
        """Submit one rollout, blocking while bounded capacity is full."""
        if timeout is not None and timeout < 0:
            raise ValueError(f"timeout must be non-negative, got {timeout}")
        with self._lock:
            if self._closed:
                raise RuntimeError("cannot submit to a closed rollout coordinator")
            self._check_admission_locked(snapshot.version)

        acquired = self._capacity.acquire() if timeout is None else self._capacity.acquire(timeout=timeout)
        if not acquired:
            raise TimeoutError("timed out waiting for asynchronous rollout capacity")

        with self._lock:
            try:
                if self._closed:
                    raise RuntimeError("cannot submit to a closed rollout coordinator")
                deadline = self._check_admission_locked(snapshot.version)
                submission_id = self._next_submission_id
                ticket = RolloutTicket(
                    submission_id=submission_id,
                    policy_version=snapshot.version,
                    submitted_at=time.monotonic(),
                    metadata=_immutable_metadata(metadata),
                    deadline_version=deadline,
                )
                future = self._executor.submit(self._run_worker, snapshot, payload)
            except BaseException:
                self._capacity.release()
                raise
            self._next_submission_id += 1
            self._credits_in_use += 1
            self._records[submission_id] = _SubmissionRecord(
                ticket=ticket,
                snapshot_created_at=snapshot.created_at,
                snapshot_metadata=snapshot.metadata,
                future=future,
            )
        future.add_done_callback(lambda _f, cid=submission_id: self._on_future_done(cid))
        return ticket

    def _run_worker(self, snapshot: PolicySnapshot[SnapshotT], payload: PayloadT) -> _WorkerSuccess[ResultT]:
        started_at = time.monotonic()
        try:
            value = self._worker(snapshot, payload)
        except Exception as exc:
            raise _WorkerFailure(exc, started_at=started_at, completed_at=time.monotonic()) from exc
        return _WorkerSuccess(value=value, started_at=started_at, completed_at=time.monotonic())

    def next_completed(self, *, timeout: float | None = None) -> CompletedRollout[ResultT]:
        """Consume the next rollout in completion order and release its capacity credit."""
        if timeout is not None and timeout < 0:
            raise ValueError(f"timeout must be non-negative, got {timeout}")
        with self._lock:
            if not self._records:
                raise RuntimeError("no outstanding rollouts")
            if self._closed:
                raise RuntimeError("rollout coordinator is closed")
            self._waiters += 1

        deadline = None if timeout is None else time.monotonic() + timeout
        try:
            while True:
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                try:
                    sub_id = (
                        self._completion_ids.get() if remaining is None else self._completion_ids.get(timeout=remaining)
                    )
                except queue.Empty as exc:
                    raise TimeoutError("timed out waiting for an asynchronous rollout") from exc
                if sub_id is _CLOSE_SENTINEL:
                    self._completion_ids.put_nowait(_CLOSE_SENTINEL)
                    raise RuntimeError("rollout coordinator was closed while waiting for completion")
                with self._lock:
                    closed = self._closed
                    record = self._settle_locked(tp.cast(int, sub_id))
                if record is not None:
                    break
                if closed:
                    raise RuntimeError("rollout coordinator was closed while waiting for completion")
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("timed out waiting for an asynchronous rollout")
        finally:
            with self._lock:
                self._waiters -= 1

        if record.future.cancelled():
            raise AsyncRolloutCancelled(
                f"rollout {record.ticket.submission_id} from policy version {record.ticket.policy_version} was cancelled",
                record.ticket,
            )
        try:
            outcome = record.future.result()
        except _WorkerFailure as failure:
            raise AsyncRolloutWorkerError(
                record.ticket, started_at=failure.started_at, completed_at=failure.completed_at
            ) from failure.exception
        return CompletedRollout(
            value=outcome.value,
            ticket=record.ticket,
            snapshot_created_at=record.snapshot_created_at,
            snapshot_metadata=record.snapshot_metadata,
            started_at=outcome.started_at,
            completed_at=outcome.completed_at,
        )

    def cancel(self, ticket: RolloutTicket | int) -> bool:
        sub_id = ticket if isinstance(ticket, int) else ticket.submission_id
        with self._lock:
            record = self._records.get(sub_id)
            future = None if record is None else record.future
        return False if future is None else future.cancel()

    def cancel_pending(self) -> int:
        with self._lock:
            futures = [r.future for r in self._records.values()]
        return sum(f.cancel() for f in futures)

    def close(
        self, *, wait: bool = True, cancel_pending: bool = True, on_idle: tp.Callable[[], None] | None = None
    ) -> None:
        """Stop accepting work, settle all outstanding rollouts, and wake blocked consumers."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._closed_event.set()
            futures = [r.future for r in self._records.values()]
            for sub_id in tuple(self._records):
                self._settle_locked(sub_id)
            waiters = self._waiters
            while True:
                try:
                    self._completion_ids.get_nowait()
                except queue.Empty:
                    break
            for _ in range(max(waiters, 1)):
                self._completion_ids.put_nowait(_CLOSE_SENTINEL)
        self._executor.shutdown(wait=wait, cancel_futures=cancel_pending)
        if on_idle is not None:
            after_futures(futures, on_idle)

    def __enter__(self) -> BoundedAsyncRolloutCoordinator[SnapshotT, PayloadT, ResultT]:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close(wait=True, cancel_pending=True)


__all__ = (
    "AsyncRolloutAdmissionDeferred",
    "AsyncRolloutCancelled",
    "AsyncRolloutError",
    "AsyncRolloutWorkerError",
    "BoundedAsyncRolloutCoordinator",
    "CompletedRollout",
    "PolicySnapshot",
    "RolloutTicket",
    "admission_is_feasible",
    "min_admissible_version",
)
