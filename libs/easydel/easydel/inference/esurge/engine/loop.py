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

"""Background scheduler-thread state machine for the eSurge engine."""

from __future__ import annotations

import collections
import contextlib
import logging
import threading
import time
import traceback
import typing

from easydel.utils import flags

from ..benchmarking import zero_schedule_needs_update
from ..distributed.coordinator import LocalCoordinator, StepHandle
from ..logger import logger

if typing.TYPE_CHECKING:
    from ..scheduler.output import SchedulerOutput
    from .core_driver import EngineCoreDriver


class _BetweenStepsCall:
    """One :meth:`EngineLoop.run_between_steps` request, its result, and completion event."""

    __slots__ = ("_error", "_fn", "_value", "done")

    def __init__(self, fn: typing.Callable[[], typing.Any]) -> None:
        self._fn, self._value, self._error, self.done = fn, None, None, threading.Event()

    def run(self) -> None:
        """Invoke the callable once, capturing return value or exception, and signal ``done``."""
        try:
            self._value = self._fn()
        except BaseException as exc:
            self._error = exc
        finally:
            self.done.set()

    def result(self) -> typing.Any:
        """Return the callable's value or re-raise its captured exception."""
        if self._error is not None:
            raise self._error
        return self._value


class _FatalOverlapError(Exception):
    """Sentinel wrapping an overlap failure after scheduler state has already advanced."""

    def __init__(self, cause: Exception) -> None:
        self.cause = cause


# Default to fail-fast so benchmark runs don't spin for hours on fatal errors.
MAX_CONSECUTIVE_SCHEDULER_ERRORS = flags.get_int(flags.EASYDEL_MAX_SCHEDULER_ERRORS)


class EngineLoop:
    """Background scheduler loop driving sync or async-overlap inference steps."""

    _CALLBACK_ATTRS = tuple(
        "core runner _coordinator _emit_outputs _drain_parser_stops _on_fatal _heartbeat "
        "_handle_profiling_step _is_nonrecoverable _info _on_stopped".split()
    )

    def __init__(
        self,
        *,
        core: EngineCoreDriver,
        runner,
        coordinator,
        scheduler_lock: threading.RLock,
        emit_outputs: typing.Callable[[typing.Any], None],
        drain_parser_stops: typing.Callable[[], None],
        on_fatal: typing.Callable[[BaseException], None],
        heartbeat: typing.Callable[[], None],
        handle_profiling_step: typing.Callable[[], None],
        is_nonrecoverable: typing.Callable[[BaseException], bool],
        overlap_execution: bool,
        async_scheduling: bool,
        runner_verbose: bool,
        info: typing.Callable[..., None],
        on_stopped: typing.Callable[[], None] | None = None,
    ) -> None:
        self.core, self.runner, self._coordinator = core, runner, coordinator
        self._scheduler_lock, self._emit_outputs, self._drain_parser_stops = (
            scheduler_lock,
            emit_outputs,
            drain_parser_stops,
        )
        self._on_fatal, self._heartbeat, self._handle_profiling_step = on_fatal, heartbeat, handle_profiling_step
        self._is_nonrecoverable, self._info, self._on_stopped = is_nonrecoverable, info, on_stopped
        self._overlap_execution = bool(overlap_execution)
        self._async_scheduling = bool(async_scheduling)
        self._runner_verbose = bool(runner_verbose)
        self._closed_error = getattr(core, "closed_error", ())
        self._running, self._thread, self._is_idle = False, None, True
        self._between_steps: collections.deque[_BetweenStepsCall] = collections.deque()
        self._between_steps_lock = threading.Lock()
        self._idle_cond = threading.Condition()

    def _mark_busy(self) -> None:
        with self._idle_cond:
            self._is_idle = False

    def _mark_idle(self) -> None:
        with self._idle_cond:
            self._is_idle = True
            self._idle_cond.notify_all()

    def wait_until_idle(self, timeout: float | None = 30.0) -> bool:
        """Block until in-flight steps and trailing zero-token cleanups finish."""
        deadline = None if timeout is None else (time.monotonic() + max(0.0, float(timeout)))
        with self._idle_cond:
            while self._running:
                if self._is_idle and self.core.num_running == 0 and self.core.num_waiting == 0:
                    return True
                wait_for = 0.05
                if deadline is not None:
                    if (remaining := deadline - time.monotonic()) <= 0.0:
                        return False
                    wait_for = min(wait_for, remaining)
                self._idle_cond.wait(timeout=wait_for)
            return True

    def run_between_steps(self, fn: typing.Callable[[], typing.Any]) -> typing.Any:
        """Execute ``fn`` on the loop thread with no model step in flight (or inline if stopped)."""
        if self._thread is not None and threading.current_thread() is self._thread:
            return fn()
        call = _BetweenStepsCall(fn)
        with self._between_steps_lock:
            self._between_steps.append(call)
        while not call.done.wait(timeout=0.05):
            if self._thread is None or not self._thread.is_alive():
                with self._between_steps_lock:
                    claimed = call in self._between_steps
                    if claimed:
                        self._between_steps.remove(call)
                if claimed:
                    call.run()
                    break
        return call.result()

    def _service_between_steps(self) -> None:
        """Run every queued :meth:`run_between_steps` call on the loop thread."""
        while True:
            with self._between_steps_lock:
                if not self._between_steps:
                    return
                call = self._between_steps.popleft()
            call.run()

    running = property(lambda self: self._running, lambda self, v: setattr(self, "_running", bool(v)))
    thread = property(lambda self: self._thread)

    def start(self) -> None:
        """Flip the running flag and spawn the daemon scheduler thread."""
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def request_stop(self) -> None:
        """Ask the loop to exit after its current iteration."""
        self._running = False

    def close(self) -> None:
        """Break engine callback references after the loop has stopped and fail pending calls."""
        self._running = False
        for attr in self._CALLBACK_ATTRS:
            setattr(self, attr, None)
        with self._between_steps_lock:
            pending = list(self._between_steps)
            self._between_steps.clear()
        for call in pending:
            call._error = RuntimeError("Engine loop closed before between-steps call ran")
            call._fn = None
            call.done.set()

    def join(self, timeout: float | None = None) -> None:
        """Join the loop thread and clear ``_thread`` once it exits."""
        if (thread := self._thread) is None:
            return
        thread.join(timeout=timeout)
        if not thread.is_alive() and self._thread is thread:
            self._thread = None

    @staticmethod
    def _can_prefetch_scheduler_output(core: EngineCoreDriver, current: SchedulerOutput) -> bool:
        """Return whether ``schedule()`` may run safely while ``current`` is still in flight."""
        try:
            return bool(core.can_prefetch(current))
        except Exception:
            return False

    _zero_schedule_needs_update = staticmethod(zero_schedule_needs_update)

    @staticmethod
    def _idle_scheduler_tick() -> None:
        time.sleep(0.001)

    def _overlap_loop_enabled(self) -> bool:
        return self._overlap_execution and hasattr(self.runner, "execute_model_async")

    def _schedule_step(self) -> SchedulerOutput:
        """Drain parser stops and invoke ``core.schedule()`` under ``_scheduler_lock``."""
        with self._scheduler_lock:
            self._drain_parser_stops()
            return self.core.schedule()

    def _execute_sync_and_commit(self, scheduler_output: SchedulerOutput) -> tuple[float, float, float, float]:
        """Run one step synchronously, commit to core, emit outputs, and return phase timings."""
        t0 = time.perf_counter()
        model_output = self._coordinator.execute_sync(scheduler_output)
        t1 = time.perf_counter()
        with self._scheduler_lock:
            engine_outputs = self.core.commit(scheduler_output, model_output)
        t2 = time.perf_counter()
        self._emit_outputs(engine_outputs)
        t3 = time.perf_counter()
        self._handle_profiling_step()
        return t1 - t0, t2 - t1, t3 - t2, t3

    def _handle_loop_error(self, exc: Exception, consecutive_errors: int, max_consecutive_errors: int) -> bool:
        """Log a loop exception and return ``True`` when the loop must abort."""
        traceback.print_exc()
        logger.error("Scheduler loop error (attempt %d/%d): %s", consecutive_errors, max_consecutive_errors, exc)
        if self._is_nonrecoverable(exc) or consecutive_errors >= max_consecutive_errors:
            msg = (
                "Fatal scheduler error (non-recoverable invariant violation): %s"
                if self._is_nonrecoverable(exc)
                else f"Scheduler loop encountered {consecutive_errors} consecutive errors. Stopping scheduler to prevent resource exhaustion."
            )
            logger.critical(msg, exc) if self._is_nonrecoverable(exc) else logger.critical(msg)
            self._on_fatal(exc)
            return True
        time.sleep(0.01)
        return False

    def _drain(self, future, scheduler_output: SchedulerOutput) -> None:
        """Block on an in-flight async step, commit outputs to core, and emit to the pipeline."""
        wait_start = time.perf_counter()
        if isinstance(future, StepHandle) and self._coordinator is not None:
            model_output = self._coordinator.drain(future)
        else:
            model_output = self.runner.wait_for_execution(
                future.runner_handle if isinstance(future, StepHandle) else future
            )
        wait_time = time.perf_counter() - wait_start
        total_tokens = int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0)
        update_start = time.perf_counter()
        with self._scheduler_lock:
            engine_outputs = self.core.commit(scheduler_output, model_output)
        update_time = time.perf_counter() - update_start
        process_start = time.perf_counter()
        self._emit_outputs(engine_outputs)
        process_time = time.perf_counter() - process_start
        if total_tokens:
            self.runner.log_it(
                "[perf] overlap_drain tok=%d wait=%.2fms update=%.2fms process=%.2fms total=%.2fms wait_tps=%.1f",
                total_tokens,
                wait_time * 1e3,
                update_time * 1e3,
                process_time * 1e3,
                (wait_time + update_time + process_time) * 1e3,
                total_tokens / wait_time if wait_time > 0 else 0.0,
            )
        self._handle_profiling_step()

    def _run(self) -> None:
        """Background scheduler thread entry point."""
        try:
            self._run_body()
        except BaseException as exc:
            self._on_fatal(exc)
        finally:
            self._service_between_steps()
            self._running = False
            self._mark_idle()
            if self._on_stopped is not None:
                self._on_stopped()

    def _run_body(self) -> None:
        """Initialize the coordinator and enter the sync or async-overlap loop."""
        self._info("Starting background scheduler loop")
        if self._coordinator is None:
            self._coordinator = LocalCoordinator(self.runner)
        use_overlap_loop = self._overlap_loop_enabled()
        if self._runner_verbose:
            logger.info(
                "Using %s eSurge scheduler lifecycle (async_scheduling=%s, overlap_execution=%s)",
                "async-overlap" if use_overlap_loop else "synchronous",
                self._async_scheduling,
                self._overlap_execution,
            )
        self._run_overlap() if use_overlap_loop else self._run_sync()

    def _run_sync(self) -> None:
        """Synchronous loop body: schedule -> execute_sync -> commit -> emit."""
        coordinator = self._coordinator
        consecutive_errors, max_errors = 0, MAX_CONSECUTIVE_SCHEDULER_ERRORS
        diag_iter, diag_last_log = 0, time.time()
        diag_debug = int(getattr(logger, "level", logging.INFO)) <= logging.DEBUG

        while self._running:
            try:
                if self._between_steps:
                    self._service_between_steps()
                diag_iter += 1
                prof_loop_t0 = time.perf_counter()
                scheduler_output = self._schedule_step()
                prof_sched = time.perf_counter() - prof_loop_t0
                num_sched = len(scheduler_output.num_scheduled_tokens) if scheduler_output else 0
                now = time.time()
                if diag_debug and (num_sched > 0 or (now - diag_last_log) > 30):
                    logger.debug(
                        "loop iter=%d sched=%d run=%d wait=%d",
                        diag_iter,
                        num_sched,
                        self.core.num_running,
                        self.core.num_waiting,
                    )
                    diag_last_log = now
                self._heartbeat()
                coordinator.check_health()
                if scheduler_output.total_num_scheduled_tokens == 0 and not self._zero_schedule_needs_update(
                    scheduler_output
                ):
                    self._mark_idle()
                    self._idle_scheduler_tick()
                    consecutive_errors = 0
                    continue
                self._mark_busy()
                prof_execute, prof_update, prof_process, prof_end = self._execute_sync_and_commit(scheduler_output)
                if self._runner_verbose and scheduler_output.total_num_scheduled_tokens > 0:
                    logger.info(
                        "[esurge-prof-core] it=%06d tok=%d reqs=%d sched=%.3fms "
                        "dispatch=%.3fms execute=%.3fms update=%.3fms process=%.3fms total=%.3fms",
                        diag_iter,
                        int(scheduler_output.total_num_scheduled_tokens),
                        len(scheduler_output.num_scheduled_tokens),
                        prof_sched * 1e3,
                        0.0,
                        prof_execute * 1e3,
                        prof_update * 1e3,
                        prof_process * 1e3,
                        (prof_end - prof_loop_t0) * 1e3,
                    )
                consecutive_errors = 0
                self._heartbeat()
            except KeyboardInterrupt:
                self._info("Scheduler loop interrupted by user")
                break
            except self._closed_error:
                self._info("Scheduler loop stopping: the engine core is shut down")
                break
            except Exception as e:
                consecutive_errors += 1
                if self._handle_loop_error(e, consecutive_errors, max_errors):
                    break
        self._info("Background scheduler loop stopped")

    def _run_overlap(self) -> None:
        """Async-overlap loop body: dispatch next step before draining the previous."""
        coordinator = self._coordinator
        consecutive_errors, max_errors = 0, MAX_CONSECUTIVE_SCHEDULER_ERRORS
        pending_execution: tuple[typing.Any, SchedulerOutput] | None = None
        prefetched_schedule: SchedulerOutput | None = None

        if not coordinator.supports_overlap:
            raise ValueError(
                "Distributed step synchronization failure: overlap_execution=True is not supported "
                "with remote distributed workers."
            )

        def _can_dispatch_next_before_drain(current: SchedulerOutput) -> bool:
            try:
                return bool(self.runner.can_dispatch_next_before_async_drain(current))
            except Exception:
                return False

        def _can_prefetch_next(current: SchedulerOutput) -> bool:
            return not current.async_scheduling and self._can_prefetch_scheduler_output(self.core, current)

        def _execute_zero_token_schedule(scheduler_output: SchedulerOutput) -> None:
            if self._runner_verbose and self._zero_schedule_needs_update(scheduler_output):
                logger.info("[esurge-loop] executing zero-token scheduler output")
            self._execute_sync_and_commit(scheduler_output)

        def _execute_positive_schedule(scheduler_output: SchedulerOutput) -> tuple[typing.Any, SchedulerOutput] | None:
            defer_safe = self.runner.can_dispatch_next_before_async_drain(scheduler_output)
            if self._runner_verbose:
                logger.info(
                    "[esurge-loop] dispatch tok=%d reqs=%d async=%s defer_safe=%s",
                    int(scheduler_output.total_num_scheduled_tokens or 0),
                    len(scheduler_output.num_scheduled_tokens),
                    bool(scheduler_output.async_scheduling),
                    bool(defer_safe),
                )
            if defer_safe:
                return coordinator.execute_async(scheduler_output), scheduler_output
            self._execute_sync_and_commit(scheduler_output)
            return None

        @contextlib.contextmanager
        def _guard_overlap(phase: str, *, drain_on_error: tuple[typing.Any, SchedulerOutput] | None = None):
            try:
                yield
            except self._closed_error:
                raise
            except Exception as e:
                logger.critical("%s failed after scheduler state advanced; aborting scheduler.", phase)
                if drain_on_error is not None:
                    try:
                        self._drain(*drain_on_error)
                    except Exception:
                        logger.debug("Best-effort drain of in-flight step failed during abort", exc_info=True)
                raise _FatalOverlapError(e) from e

        while self._running:
            try:
                if self._between_steps:
                    if pending_execution is not None:
                        pending, pending_execution = pending_execution, None
                        with _guard_overlap("Overlap drain before between-steps call"):
                            self._drain(*pending)
                    self._service_between_steps()
                coordinator.check_health()

                if pending_execution is not None:
                    future, prev_sched_out = pending_execution
                    if _can_dispatch_next_before_drain(prev_sched_out):
                        next_sched_out = self._schedule_step()
                        self._heartbeat()
                        if next_sched_out.total_num_scheduled_tokens > 0:
                            next_pending: tuple[typing.Any, SchedulerOutput] | None = None
                            with _guard_overlap("Async dispatch", drain_on_error=(future, prev_sched_out)):
                                if self.runner.can_dispatch_next_before_async_drain(next_sched_out):
                                    next_pending = (coordinator.execute_async(next_sched_out), next_sched_out)
                            with _guard_overlap("Async deferred drain"):
                                self._drain(future, prev_sched_out)
                            if next_pending is None:
                                with _guard_overlap("Follow-up schedule execution"):
                                    next_pending = _execute_positive_schedule(next_sched_out)
                            pending_execution, consecutive_errors = next_pending, 0
                            self._heartbeat()
                            continue
                        with _guard_overlap("Async drain after empty follow-up schedule"):
                            self._drain(future, prev_sched_out)
                            if self._zero_schedule_needs_update(next_sched_out):
                                _execute_zero_token_schedule(next_sched_out)
                        pending_execution, consecutive_errors = None, 0
                        self._heartbeat()
                        continue

                    if prefetched_schedule is None and _can_prefetch_next(prev_sched_out):
                        prefetched_schedule = self._schedule_step()
                    with _guard_overlap("Overlap drain"):
                        self._drain(future, prev_sched_out)
                    pending_execution = None

                if prefetched_schedule is not None:
                    scheduler_output, prefetched_schedule = prefetched_schedule, None
                else:
                    scheduler_output = self._schedule_step()

                if self._runner_verbose and (
                    scheduler_output.total_num_scheduled_tokens > 0 or self._zero_schedule_needs_update(scheduler_output)
                ):
                    logger.info(
                        "[esurge-loop] scheduled tok=%d reqs=%d running=%d waiting=%d async=%s",
                        int(scheduler_output.total_num_scheduled_tokens or 0),
                        len(scheduler_output.num_scheduled_tokens),
                        self.core.num_running,
                        self.core.num_waiting,
                        bool(scheduler_output.async_scheduling),
                    )
                self._heartbeat()

                if scheduler_output.total_num_scheduled_tokens == 0:
                    if self._zero_schedule_needs_update(scheduler_output):
                        self._mark_busy()
                        with _guard_overlap("Zero-token schedule execution"):
                            _execute_zero_token_schedule(scheduler_output)
                    else:
                        self._mark_idle()
                        self._idle_scheduler_tick()
                        pending_execution = None
                else:
                    self._mark_busy()
                    with _guard_overlap("Schedule dispatch/execution"):
                        pending_execution = _execute_positive_schedule(scheduler_output)

                consecutive_errors = 0
                self._heartbeat()
            except KeyboardInterrupt:
                self._info("Scheduler loop interrupted by user")
                break
            except self._closed_error:
                pending_execution = None
                self._info("Scheduler loop stopping: the engine core is shut down")
                break
            except _FatalOverlapError as fatal:
                pending_execution = prefetched_schedule = None
                self._on_fatal(fatal.cause)
                break
            except Exception as e:
                pending_execution = prefetched_schedule = None
                consecutive_errors += 1
                if self._handle_loop_error(e, consecutive_errors, max_errors):
                    break

        if pending_execution is not None:
            try:
                self._drain(*pending_execution)
            except Exception as e:
                traceback.print_exc()
                logger.error("Error processing pending batch: %s", e)

        self._info("Background scheduler loop stopped")
