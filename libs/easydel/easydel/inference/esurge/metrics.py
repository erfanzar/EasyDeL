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

"""eSurge metrics collection, aggregation, snapshot helpers, and logging."""

from __future__ import annotations

import json
import logging
import math
import time
from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from statistics import fmean
from threading import Lock
from typing import Any

from eformer.paths import ePath

_PHASE_STEP_HISTORY = 65536


@dataclass
class RequestMetrics:
    """Timing, token counts, and throughput metrics for a single request."""

    request_id: str
    start_time: float
    end_time: float | None = None
    first_token_time: float | None = None
    prompt_tokens: int = 0
    generated_tokens: int = 0
    total_tokens: int = 0
    tokens_per_second: float = 0.0
    time_to_first_token: float | None = None
    total_latency: float | None = None
    finish_reason: str | None = None
    error: str | None = None
    model_name: str | None = None
    cache_read_tokens: int = 0

    @property
    def uncached_input_tokens(self) -> int:
        """Prompt tokens prefilled because the prefix cache did not hold them."""
        return max(0, int(self.prompt_tokens) - int(self.cache_read_tokens))


def split_phase_tokens(scheduled: int, num_computed_tokens: int, num_prompt_tokens: int) -> tuple[int, int]:
    """Split a request's scheduled tokens in one step into ``(prefill, decode)`` tokens."""
    scheduled = max(0, int(scheduled))
    prefill = min(scheduled, max(0, int(num_prompt_tokens) - int(num_computed_tokens)))
    return prefill, scheduled - prefill


def _percentile(values: list[float], fraction: float) -> float | None:
    """Nearest-rank percentile of ``values`` (``None`` when empty)."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, min(len(ordered), math.ceil(fraction * len(ordered))))
    return float(ordered[rank - 1])


def observe_new_entries(
    entries: Sequence[Any] | deque[Any],
    cursor: Any,
    observe_fn: Callable[[Any], None],
) -> Any:
    """Invoke ``observe_fn`` on entries after ``cursor`` (or all if evicted); return latest entry."""
    if not entries:
        return None
    pending: list[Any] = []
    found = False
    for item in entries:
        if found:
            observe_fn(item)
        elif item is cursor:
            found = True
        else:
            pending.append(item)
    if not found:
        for item in pending:
            observe_fn(item)
    return entries[-1]


def summarize_requests(
    finished: list[RequestMetrics], window_seconds: float = 300.0, recent_limit: int = 20
) -> dict[str, Any]:
    """Aggregate finished requests over a recent time window."""
    cutoff = time.time() - float(window_seconds)
    rows = [r for r in finished if float(r.end_time or 0.0) >= cutoff]
    ok = [r for r in rows if not r.error]
    prompt_tokens = sum(int(r.prompt_tokens) for r in ok)
    completion_tokens = sum(int(r.generated_tokens) for r in ok)
    cache_read = sum(int(r.cache_read_tokens) for r in ok)
    cache_hits = sum(r.cache_read_tokens > 0 for r in ok)
    ttfts = [float(r.time_to_first_token) for r in ok if r.time_to_first_token is not None]
    latencies = [float(r.total_latency) for r in ok if r.total_latency is not None]
    prefill_time = sum(float(r.time_to_first_token) for r in ok if r.time_to_first_token)
    prefill_tokens = sum(r.uncached_input_tokens for r in ok if r.time_to_first_token)

    def _dec_span(r: RequestMetrics) -> float:
        return (
            float(r.total_latency) - float(r.time_to_first_token)
            if r.total_latency is not None and r.time_to_first_token is not None
            else 0.0
        )

    decode_pairs = [(_dec_span(r), int(r.generated_tokens) - 1) for r in ok if r.generated_tokens > 1]
    decode_time = sum(s for s, _ in decode_pairs if s > 0)
    decode_tokens = sum(n for s, n in decode_pairs if s > 0)
    span = (max(float(r.end_time) for r in ok) - min(float(r.start_time) for r in ok)) if ok else 0.0

    recent = [
        {
            "request_id": r.request_id,
            "end_time": r.end_time,
            "finish_reason": r.finish_reason,
            "error": r.error,
            "prompt_tokens": int(r.prompt_tokens),
            "completion_tokens": int(r.generated_tokens),
            "ttft_s": r.time_to_first_token,
            "latency_s": r.total_latency,
            "decode_tps": (int(r.generated_tokens) - 1) / ds
            if (ds := _dec_span(r)) > 0 and r.generated_tokens > 1
            else None,
            "cache_hit": r.cache_read_tokens > 0,
            "cache_read_tokens": int(r.cache_read_tokens),
            "uncached_input_tokens": r.uncached_input_tokens,
        }
        for r in sorted(finished, key=lambda x: float(x.end_time or 0.0), reverse=True)[: max(0, int(recent_limit))]
    ]
    return {
        "window_seconds": float(window_seconds),
        "aggregate": {
            "completed": len(ok),
            "failed": len(rows) - len(ok),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cache_hits": cache_hits,
            "cache_hit_rate": cache_hits / len(ok) if ok else None,
            "cache_read_tokens": cache_read,
            "uncached_input_tokens": sum(r.uncached_input_tokens for r in ok),
            "token_cache_hit_rate": cache_read / prompt_tokens if prompt_tokens else None,
            "ttft_p50_s": _percentile(ttfts, 0.50),
            "ttft_p99_s": _percentile(ttfts, 0.99),
            "latency_p50_s": _percentile(latencies, 0.50),
            "latency_p99_s": _percentile(latencies, 0.99),
            "prefill_tps": prefill_tokens / prefill_time if prefill_time > 0 else None,
            "decode_tps": decode_tokens / decode_time if decode_time > 0 else None,
            "output_tps": completion_tokens / span if span > 0 else None,
        },
        "recent_requests": recent,
    }


@dataclass
class SchedulerMetrics:
    """Point-in-time scheduler state and latency metrics."""

    timestamp: float
    num_waiting_requests: int = 0
    num_running_requests: int = 0
    num_scheduled_tokens: int = 0
    num_preempted_requests: int = 0
    batch_size: int = 0
    schedule_time: float = 0.0


@dataclass
class ModelRunnerMetrics:
    """Point-in-time model execution performance and memory usage."""

    timestamp: float
    execution_time: float = 0.0
    batch_size: int = 0
    num_tokens: int = 0
    tokens_per_second: float = 0.0
    memory_usage: dict[str, Any] | None = None


@dataclass
class CacheMetrics:
    """Point-in-time KV cache utilization and hit-rate metrics."""

    timestamp: float
    total_pages: int = 0
    used_pages: int = 0
    free_pages: int = 0
    cache_hit_rate: float = 0.0
    page_allocation_rate: float = 0.0
    page_free_rate: float = 0.0


@dataclass
class SystemMetrics:
    """Windowed system-wide request performance summary."""

    timestamp: float
    total_requests_completed: int = 0
    total_requests_failed: int = 0
    total_tokens_generated: int = 0
    average_latency: float = 0.0
    average_ttft: float = 0.0
    average_throughput: float = 0.0
    requests_per_second: float = 0.0


@dataclass(frozen=True)
class MetricsSnapshot:
    """Consistent locked snapshot shared by Prometheus, Eyvan, and Console exporters."""

    system: SystemMetrics
    live_tps: float
    total_completed: int
    total_failed: int
    total_tokens_generated: int
    active_requests: int
    latest_scheduler: SchedulerMetrics | None
    latest_runner: ModelRunnerMetrics | None
    latest_cache: CacheMetrics | None
    new_requests: list[RequestMetrics]
    new_scheduler_entries: list[SchedulerMetrics]
    new_runner_entries: list[ModelRunnerMetrics]
    recent_requests: list[RequestMetrics]
    completions_cursor: int
    last_scheduler_entry: Any
    last_runner_entry: Any


def _next_entries(entries: deque[Any], cursor: Any) -> tuple[list[Any], Any]:
    if not entries:
        return [], cursor
    new: list[Any] = []
    return new, observe_new_entries(entries, cursor, new.append)


def collect_metrics_snapshot(
    collector: MetricsCollector,
    *,
    completions_cursor: int = 0,
    last_scheduler_entry: Any = None,
    last_runner_entry: Any = None,
    recent_limit: int = 0,
    window_seconds: float = 60.0,
) -> MetricsSnapshot:
    """Read a consistent snapshot + delta entries from ``collector`` under a single lock."""
    has_locked_sys = hasattr(collector, "_compute_system_metrics_locked")
    system_metrics = None if has_locked_sys else collector.get_system_metrics(window_seconds)

    with collector._lock:
        if has_locked_sys:
            system_metrics = collector._compute_system_metrics_locked(window_seconds)
        assert system_metrics is not None

        latest_sched = collector.scheduler_metrics[-1] if collector.scheduler_metrics else None
        latest_runner = collector.runner_metrics[-1] if collector.runner_metrics else None
        latest_cache = collector.cache_metrics[-1] if collector.cache_metrics else None

        runner_tps = (
            float(latest_runner.tokens_per_second)
            if latest_runner is not None and (latest_sched is None or latest_sched.num_running_requests > 0)
            else 0.0
        )
        live_tps = runner_tps if runner_tps > 0 else max(0.0, float(system_metrics.average_throughput))

        total_completed = int(collector.counters["total_completed"])
        total_failed = int(collector.counters["total_failed"])
        total_now = total_completed + total_failed
        cursor = 0 if total_now < completions_cursor else completions_cursor
        num_new = min(total_now - cursor, len(collector.completed_requests))

        new_sched, next_sched = _next_entries(collector.scheduler_metrics, last_scheduler_entry)
        new_runner, next_runner = _next_entries(collector.runner_metrics, last_runner_entry)
        return MetricsSnapshot(
            system=system_metrics,
            live_tps=live_tps,
            total_completed=total_completed,
            total_failed=total_failed,
            total_tokens_generated=int(collector.counters["total_tokens_generated"]),
            active_requests=len(collector.request_metrics),
            latest_scheduler=latest_sched,
            latest_runner=latest_runner,
            latest_cache=latest_cache,
            new_requests=list(collector.completed_requests)[-num_new:] if num_new > 0 else [],
            new_scheduler_entries=new_sched,
            new_runner_entries=new_runner,
            recent_requests=list(collector.completed_requests)[-recent_limit:] if recent_limit > 0 else [],
            completions_cursor=total_now,
            last_scheduler_entry=next_sched,
            last_runner_entry=next_runner,
        )


class MetricsCollector:
    """Thread-safe metrics collector and logger for eSurge."""

    def __init__(
        self,
        log_file: str | None = None,
        log_interval: float = 10.0,
        history_size: int = 1000,
        enable_detailed_logging: bool = True,
    ):
        self.log_file, self.log_interval, self.history_size, self.enable_detailed_logging = (
            log_file,
            log_interval,
            history_size,
            enable_detailed_logging,
        )
        self._lock = Lock()
        self.request_metrics: dict[str, RequestMetrics] = {}
        self.completed_requests: deque[RequestMetrics] = deque(maxlen=history_size)
        self.scheduler_metrics: deque[SchedulerMetrics] = deque(maxlen=history_size)
        self.runner_metrics: deque[ModelRunnerMetrics] = deque(maxlen=history_size)
        self.cache_metrics: deque[CacheMetrics] = deque(maxlen=history_size)
        self.counters: defaultdict[str, int] = defaultdict(int)
        self.cache_events: deque[tuple[float, str, dict[str, Any] | None]] = deque(maxlen=history_size)
        self.phase_steps: deque[tuple[float, int, int]] = deque(maxlen=max(history_size, _PHASE_STEP_HISTORY))
        self.created_at = self.last_log_time = time.time()
        self.logger = logging.getLogger("eSurge.metrics")
        self._file_handler: logging.FileHandler | None = None
        if log_file:
            handler = logging.FileHandler(log_file)
            handler.setFormatter(logging.Formatter("%(asctime)s - %(message)s"))
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
            self._file_handler = handler

    def close(self) -> None:
        """Detach and close any FileHandler owned by this collector."""
        handler = getattr(self, "_file_handler", None)
        if handler is not None:
            for op in (lambda: self.logger.removeHandler(handler), handler.close):
                try:
                    op()
                except Exception:
                    pass
            self._file_handler = None

    def cancel_request(self, request_id: str) -> None:
        """Remove an admitted request whose enqueue failed without counting completion/failure."""
        with self._lock:
            removed = self.request_metrics.pop(request_id, None)
            if removed is not None and self.counters["total_requests"] > 0:
                self.counters["total_requests"] -= 1

    def start_request(self, request_id: str, prompt_tokens: int = 0, model_name: str | None = None) -> None:
        """Start tracking metrics for a new request."""
        with self._lock:
            self.request_metrics[request_id] = RequestMetrics(
                request_id=request_id,
                start_time=time.time(),
                prompt_tokens=prompt_tokens,
                total_tokens=prompt_tokens,
                model_name=model_name,
            )
            self.counters["total_requests"] += 1

    def record_cache_read(self, request_id: str, cached_tokens: int) -> None:
        """Record how many prompt tokens a request read from the prefix cache."""
        with self._lock:
            metrics = self.request_metrics.get(request_id)
            if metrics is not None:
                metrics.cache_read_tokens = max(0, min(int(cached_tokens), int(metrics.prompt_tokens)))

    def record_first_token(self, request_id: str) -> None:
        """Record first-token arrival time for an active request."""
        with self._lock:
            metrics = self.request_metrics.get(request_id)
            if metrics is not None:
                now = time.time()
                metrics.first_token_time = now
                metrics.time_to_first_token = now - metrics.start_time

    def add_generated_tokens(self, request_id: str, num_tokens: int) -> None:
        """Add generated tokens to an active request's metrics."""
        with self._lock:
            metrics = self.request_metrics.get(request_id)
            if metrics is not None:
                metrics.generated_tokens += num_tokens
                metrics.total_tokens = metrics.prompt_tokens + metrics.generated_tokens

    def complete_request(
        self,
        request_id: str,
        finish_reason: str | None = None,
        error: str | None = None,
    ) -> None:
        """Finalize metrics for a request and move it to completed history."""
        with self._lock:
            metrics = self.request_metrics.pop(request_id, None)
            if metrics is None:
                return
            metrics.end_time = time.time()
            metrics.total_latency = metrics.end_time - metrics.start_time
            metrics.finish_reason = finish_reason
            metrics.error = error

            if metrics.generated_tokens > 0 and metrics.time_to_first_token is not None:
                gen_time = metrics.total_latency - metrics.time_to_first_token
                if gen_time > 0:
                    metrics.tokens_per_second = metrics.generated_tokens / gen_time

            self.completed_requests.append(metrics)
            if error:
                self.counters["total_failed"] += 1
            else:
                self.counters["total_completed"] += 1
                self.counters["total_tokens_generated"] += metrics.generated_tokens

    def record_scheduler_metrics(
        self,
        num_waiting: int,
        num_running: int,
        num_scheduled_tokens: int,
        num_preempted: int = 0,
        batch_size: int = 0,
        schedule_time: float = 0.0,
    ) -> None:
        with self._lock:
            self.scheduler_metrics.append(
                SchedulerMetrics(
                    time.time(), num_waiting, num_running, num_scheduled_tokens, num_preempted, batch_size, schedule_time
                )
            )

    def record_runner_metrics(
        self, execution_time: float, batch_size: int, num_tokens: int, memory_usage: dict[str, Any] | None = None
    ) -> None:
        with self._lock:
            tps = num_tokens / execution_time if execution_time > 0 else 0
            self.runner_metrics.append(
                ModelRunnerMetrics(time.time(), execution_time, batch_size, num_tokens, tps, memory_usage)
            )

    def record_step_tokens(self, prefill_tokens: int, decode_tokens: int) -> None:
        prefill, decode = max(0, int(prefill_tokens)), max(0, int(decode_tokens))
        if prefill == 0 and decode == 0:
            return
        with self._lock:
            self.phase_steps.append((time.time(), prefill, decode))
            self.counters["prefill_tokens_total"] += prefill
            self.counters["decode_tokens_total"] += decode
            self.counters["engine_steps_total"] += 1

    def phase_summary(self, window_seconds: float = 300.0) -> dict[str, Any]:
        """Summarize prefill/decode step throughput over a recent wall-clock window."""
        now = time.time()
        cutoff = now - float(window_seconds)
        with self._lock:
            rows = [row for row in self.phase_steps if row[0] >= cutoff]
            p_tot, d_tot, s_tot = (
                int(self.counters.get("prefill_tokens_total", 0)),
                int(self.counters.get("decode_tokens_total", 0)),
                int(self.counters.get("engine_steps_total", 0)),
            )
            span = min(float(window_seconds), now - self.created_at)
        prefill, decode = sum(r[1] for r in rows), sum(r[2] for r in rows)
        return {
            "window_seconds": float(window_seconds),
            "prefill_tokens": prefill,
            "decode_tokens": decode,
            "prefill_tps": prefill / span if span > 0 else None,
            "decode_tps": decode / span if span > 0 else None,
            "steps": len(rows),
            "prefill_steps": sum(bool(r[1] and not r[2]) for r in rows),
            "decode_steps": sum(bool(r[2] and not r[1]) for r in rows),
            "mixed_steps": sum(bool(r[1] and r[2]) for r in rows),
            "prefill_tokens_total": p_tot,
            "decode_tokens_total": d_tot,
            "steps_total": s_tot,
        }

    def record_cache_metrics(
        self,
        total_pages: int,
        used_pages: int,
        cache_hit_rate: float = 0.0,
        page_allocation_rate: float = 0.0,
        page_free_rate: float = 0.0,
    ) -> None:
        with self._lock:
            self.cache_metrics.append(
                CacheMetrics(
                    time.time(),
                    total_pages,
                    used_pages,
                    total_pages - used_pages,
                    cache_hit_rate,
                    page_allocation_rate,
                    page_free_rate,
                )
            )

    def record_cache_event(self, event: str, details: dict[str, Any] | None = None) -> None:
        """Record a KV cache lifecycle event."""
        with self._lock:
            self.counters[f"cache_event_{event}"] += 1
            self.cache_events.append((time.time(), event, dict(details) if details is not None else None))

    def get_system_metrics(self, window_seconds: float = 60.0) -> SystemMetrics:
        """Return aggregated system metrics over ``window_seconds``."""
        with self._lock:
            return self._compute_system_metrics_locked(window_seconds)

    def _compute_system_metrics_locked(self, window_seconds: float = 60.0) -> SystemMetrics:
        """Aggregate system metrics; caller must already hold ``self._lock``."""
        now = time.time()
        cutoff = now - window_seconds
        recent = [req for req in self.completed_requests if req.end_time and req.end_time >= cutoff]
        if not recent:
            return SystemMetrics(timestamp=now)

        ok = [req for req in recent if not req.error]
        total_completed = len(ok)
        latencies = [req.total_latency for req in ok if req.total_latency is not None]
        ttfts = [req.time_to_first_token for req in ok if req.time_to_first_token is not None]
        throughputs = [req.tokens_per_second for req in ok if req.tokens_per_second > 0]
        return SystemMetrics(
            timestamp=now,
            total_requests_completed=total_completed,
            total_requests_failed=len(recent) - total_completed,
            total_tokens_generated=sum(req.generated_tokens for req in ok),
            average_latency=fmean(latencies) if latencies else 0.0,
            average_ttft=fmean(ttfts) if ttfts else 0.0,
            average_throughput=fmean(throughputs) if throughputs else 0.0,
            requests_per_second=total_completed / window_seconds if window_seconds > 0 else 0.0,
        )

    def snapshot(self, **kwargs: Any) -> MetricsSnapshot:
        """Capture a consistent locked snapshot with incremental exporter cursors."""
        return collect_metrics_snapshot(self, **kwargs)

    def model_summary(
        self,
        model_name: str | None,
        window_seconds: float = 300.0,
        recent_limit: int = 20,
    ) -> dict[str, Any]:
        """Aggregate completed requests of one model over a recent time window."""
        return summarize_requests(self.finished_requests(model_name), window_seconds, recent_limit)

    def finished_requests(self, model_name: str | None) -> list[RequestMetrics]:
        """Completed requests for ``model_name`` (``None`` selects untagged requests), oldest first."""
        with self._lock:
            return [req for req in self.completed_requests if req.model_name == model_name and req.end_time is not None]

    def request_rows(self, model_name: str | None, window_seconds: float = 300.0, recent_limit: int = 20) -> list[dict]:
        """Return plain-dict rows needed by :func:`summarize_requests` to reproduce :meth:`model_summary`."""
        finished = self.finished_requests(model_name)
        cutoff = time.time() - float(window_seconds)
        newest = set(map(id, sorted(finished, key=lambda r: float(r.end_time or 0.0))[-max(0, int(recent_limit)) :]))
        return [asdict(req) for req in finished if float(req.end_time or 0.0) >= cutoff or id(req) in newest]

    def log_summary(self, force: bool = False) -> None:
        """Log a JSON metrics summary if ``force`` or ``log_interval`` has elapsed."""
        now = time.time()
        if not force and now - self.last_log_time < self.log_interval:
            return
        with self._lock:
            summary = {
                "timestamp": now,
                "system": asdict(self._compute_system_metrics_locked()),
                "scheduler": asdict(self.scheduler_metrics[-1]) if self.scheduler_metrics else None,
                "runner": asdict(self.runner_metrics[-1]) if self.runner_metrics else None,
                "cache": asdict(self.cache_metrics[-1]) if self.cache_metrics else None,
                "active_requests": len(self.request_metrics),
            }
            if self.enable_detailed_logging and self.logger:
                self.logger.info(f"METRICS_SUMMARY: {json.dumps(summary)}")
            self.last_log_time = now

    def export_metrics(self, file_path: str, format: str = "json") -> None:  # noqa: A002
        """Export all retained metrics to ``file_path`` as JSON."""
        if format.lower() != "json":
            raise ValueError(f"Unsupported format: {format}")
        with self._lock:
            data = {
                "timestamp": time.time(),
                "system_metrics": asdict(self._compute_system_metrics_locked()),
                "completed_requests": [asdict(r) for r in self.completed_requests],
                "scheduler_metrics": [asdict(m) for m in self.scheduler_metrics],
                "runner_metrics": [asdict(m) for m in self.runner_metrics],
                "cache_metrics": [asdict(m) for m in self.cache_metrics],
                "cache_events": [{"timestamp": ts, "event": n, "details": d} for ts, n, d in self.cache_events],
                "counters": dict(self.counters),
            }
        ePath(file_path).write_text(json.dumps(data, indent=2))

    def reset_metrics(self) -> None:
        """Clear all stored metrics, histories, and counters."""
        with self._lock:
            for store in (
                self.request_metrics,
                self.completed_requests,
                self.scheduler_metrics,
                self.runner_metrics,
                self.cache_metrics,
                self.counters,
                self.cache_events,
                self.phase_steps,
            ):
                store.clear()
            self.created_at = time.time()


_global_metrics_collector: MetricsCollector | None = None


def get_metrics_collector() -> MetricsCollector | None:
    return _global_metrics_collector


def initialize_metrics(
    log_file: str | None = None,
    log_interval: float = 10.0,
    history_size: int = 1000,
    enable_detailed_logging: bool = True,
) -> MetricsCollector:
    """Create and register the global MetricsCollector instance."""
    global _global_metrics_collector
    if _global_metrics_collector is not None:
        _global_metrics_collector.close()
    _global_metrics_collector = MetricsCollector(log_file, log_interval, history_size, enable_detailed_logging)
    return _global_metrics_collector


def log_metrics_summary() -> None:
    if _global_metrics_collector:
        _global_metrics_collector.log_summary()
